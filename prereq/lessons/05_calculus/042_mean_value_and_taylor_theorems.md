# 042 Mean value and Taylor theorems

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the algebra and arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. Three things get the most room: counterexamples show why the mean value theorem needs continuity and differentiability across the whole interval; Taylor polynomials are built term by term while the error is measured and plotted against the proved bound; and a second-order Taylor model is used to derive the learning-rate threshold of gradient descent on a quadratic, below which the steps converge.

## Prerequisites

Complete lessons 037–041. You need the extreme value theorem for continuous functions on closed bounded intervals, derivative definitions and rules, factorials, and elementary derivatives. This lesson proves its approximation theorem using Rolle's theorem; it does not assume integration or a theorem about infinite Taylor series.

## Learning goals

Prove Fermat's stationary-point result, Rolle's theorem, and the mean value theorem with their hypotheses. Infer monotonicity and change bounds from derivative information. Construct Taylor polynomials, prove the Lagrange remainder formula by repeated Rolle, and turn derivative bounds into explicit approximation guarantees. Explain why a smooth function need not equal its Taylor series.

## An interior differentiable extremum has zero derivative

A **local maximum** at c means that f(c) is at least every nearby allowed value; a **local minimum** reverses the inequality. These are local comparisons, not necessarily the largest or smallest value on the entire domain. Suppose c is an interior point and f is differentiable there.

At a local maximum, for small positive h the numerator `f(c+h)−f(c)` is nonpositive, so its quotient by h is nonpositive. For small negative h, the same numerator sign divided by a negative denominator makes the quotient nonnegative. Both sides approach the one derivative f′(c). It must therefore be both nonpositive and nonnegative, hence zero. Applying the argument to −f handles a local minimum. This is **Fermat's theorem**.

Its converse fails: f(x)=x³ has f′(0)=0 but is negative just left of zero and positive just right, so zero is neither a local minimum nor maximum. A zero derivative is a **stationary point**, not automatically an optimum. Also, |x| has a minimum at zero but no derivative there, and f(x)=x on [0,1] has an endpoint minimum with derivative one. Differentiability and an interior point are essential hypotheses.

### Step by step: Fermat's theorem on interior extrema

The section above proves one implication: at an interior point where f is differentiable and has a local maximum or minimum, the derivative is zero. It then shows that the implication cannot be reversed and that neither hypothesis can be dropped. This part takes the definition, the proof and the three warnings one at a time.

Words used throughout this lesson. A **closed interval** `[a,b]` contains its endpoints a and b; an **open interval** `(a,b)` does not ([lesson 009](../02_algebra/009_sets_intervals_and_logic.md)). An **interior point** of an interval is a point that is not an endpoint, so some small step in both directions stays inside. The **difference quotient** of f at c with increment h is `[f(c+h)−f(c)]/h`; the derivative `f′(c)` is its limit as h→0 ([lesson 039](039_derivatives_as_local_linear_maps.md)). A **secant line** (or secant) is the straight line through two points of a graph, `(p, f(p))` and `(q, f(q))`; its slope `[f(q)−f(p)]/(q−p)` is a difference quotient. A **local extremum** (plural **extrema**) is a local maximum or a local minimum; the word covers both cases at once.

**Say it aloud.** Read "f has a local maximum at c" as "f of c is at least as large as f of x for every allowed x near c". Read `f′(c)=0` as "f prime of c equals zero"; by meaning, "at c the tangent line is horizontal: to first order, a small change of input does not change the output". Say the theorem with its hypotheses every time: "if c is an interior point, f is differentiable at c, and f has a local extremum at c, then f prime of c is zero". Do not say "the derivative is zero at a maximum" with nothing else: it is false at an endpoint and meaningless at a corner. Do not say "the derivative is zero, so it is a maximum or a minimum": that is the converse, and it is false.

**How to think about it.**

1. *What kind of statement is this?* An implication with three hypotheses and one conclusion. It is a **necessary condition** for an interior differentiable extremum: such an extremum cannot happen unless the derivative is zero. It is not a sufficient condition.
2. *What is "local"?* A comparison with nearby inputs only. A function can have a local maximum that is far below its largest value elsewhere.
3. *Why does "interior" matter?* The proof looks at the quotient for positive h and for negative h. At an endpoint only one side exists.
4. *Why does "differentiable" matter?* The proof needs the two one-sided limits to be the same number. At a corner they differ.
5. *What is the smallest example?* `f(x)=1−(x−2)²`, a downward parabola with its top at c=2.
6. *What is it not saying?* It gives no information at points where `f′≠0` beyond "no interior extremum here", and it says nothing about what kind of point a zero derivative marks.

**By hand, every step.** First the concrete parabola, then the general argument.

Concrete. `f(x)=1−(x−2)²` and c=2.

1. `f(2)=1−0=1`. (Substitute.)
2. `f(2+h)=1−(2+h−2)²=1−h²`. (Substitute and simplify the bracket.)
3. Numerator: `f(2+h)−f(2)=(1−h²)−1=−h²`. It is negative for every h≠0. (Subtract. A square is positive for h≠0.)
4. Quotient: `−h²/h=−h`. (Divide by the nonzero number h.)
5. For h>0 the quotient `−h` is negative. For h<0 the quotient `−h` is positive. (Sign of −h.)
6. As h→0 the quotient `−h→0`. So `f′(2)=0`.

General. Assume c is an interior point, f is differentiable at c, and `f(c)≥f(x)` for all x near c.

1. For small h (positive or negative), `f(c+h)−f(c)≤0`. (Definition of a local maximum. *Hypothesis used:* local maximum; and c interior, so `c+h` is allowed for small h of both signs.)
2. For small h>0: a nonpositive number divided by a positive number is nonpositive. So `[f(c+h)−f(c)]/h≤0`.
3. For small h<0: a nonpositive number divided by a negative number is nonnegative. So `[f(c+h)−f(c)]/h≥0`.
4. The quotient has the limit `f′(c)` as h→0, from both sides. (*Hypothesis used:* f is differentiable at c.)
5. A limit of nonpositive numbers is nonpositive. So from step 2, `f′(c)≤0`. (Limits keep non-strict inequalities, [lesson 038](038_limits_and_continuity.md).)
6. A limit of nonnegative numbers is nonnegative. So from step 3, `f′(c)≥0`.
7. The only number that is both `≤0` and `≥0` is 0. So `f′(c)=0`.

For a local minimum, apply the result to `−f`, which has a local maximum at c and derivative `−f′(c)`; then `−f′(c)=0` gives `f′(c)=0`. Exercise 1 asks for the direct version.

Check by a different route: the derivative rules give `f′(x)=−2(x−2)`, which is 0 at x=2. The two routes agree.

**In Python, line by line.**

<!-- run:042-01 -->
```python
def f(x):
    return 1 - (x - 2) ** 2

c = 2.0
print("f(x) = 1 - (x-2)^2 has a local maximum at c = 2, f(c) =", f(c))
print("      h     f(c+h)-f(c)   quotient")
for h in [0.5, 0.1, 0.01, -0.01, -0.1, -0.5]:
    numerator = f(c + h) - f(c)
    print(f"{h:7.2f}   {numerator:10.4f}   {numerator / h:8.4f}")

print()
print("x^3 at 0: derivative 3*0^2 =", 3 * 0**2)
for x in [-0.1, -0.01, 0.0, 0.01, 0.1]:
    print(f"  x = {x:5.2f}   x^3 = {x**3:10.6f}")
```
<!-- out:042-01 -->
```text
f(x) = 1 - (x-2)^2 has a local maximum at c = 2, f(c) = 1.0
      h     f(c+h)-f(c)   quotient
   0.50      -0.2500    -0.5000
   0.10      -0.0100    -0.1000
   0.01      -0.0001    -0.0100
  -0.01      -0.0001     0.0100
  -0.10      -0.0100     0.1000
  -0.50      -0.2500     0.5000

x^3 at 0: derivative 3*0^2 = 0
  x = -0.10   x^3 =  -0.001000
  x = -0.01   x^3 =  -0.000001
  x =  0.00   x^3 =   0.000000
  x =  0.01   x^3 =   0.000001
  x =  0.10   x^3 =   0.001000
```

Line by line:

- `def f(x): return 1 - (x - 2) ** 2` is the parabola. `**` is the power operator.
- `c = 2.0` is the point under study.
- The loop takes three positive and three negative increments. `numerator = f(c + h) - f(c)` is the output change; `numerator / h` is the difference quotient.
- The last loop prints `x**3` at five points around zero.

Read the first table. The middle column is never positive: every nearby value is below `f(c)`. The last column changes sign: `−0.5, −0.1, −0.01` for positive h and `0.01, 0.1, 0.5` for negative h. Both groups shrink toward 0. That is steps 2, 3 and 7 of the proof in numbers. Read the second table: `x³` has derivative 0 at 0, and its values go from negative to positive through 0. Zero is neither a local maximum nor a local minimum. The converse of Fermat's theorem fails.

**Picture.** Look at the first panel on the left (the other three belong to the next part). The solid blue curve is the parabola and the black dot is its top at c=2. The dashed red segment joins the top to a point on its right: it goes downhill, slope below zero. The dotted orange segment joins the top to a point on its left: read from left to right it goes uphill, slope above zero. The dash-dot green line is the tangent at c, with slope 0. Conclude that a number squeezed between "at most zero" and "at least zero" has to be zero, and that the argument needs a secant on each side.

![Four panels. First: a parabola with a secant of negative slope to the right of its top, a secant of positive slope to the left, and a horizontal tangent. Second: Rolle's theorem holding for x squared minus x. Third and fourth: Rolle's conclusion failing for the absolute value and for a function with a jump at an endpoint](../../figures/042_fermat_rolle.png)

**Common mistake.** Searching for the largest value of a function on a closed interval by solving `f′(x)=0` and stopping there.

<!-- run:042-02 -->
```python
def f(x):
    return x**3 - 3 * x

def f_slope(x):
    return 3 * x**2 - 3

print("stationary points inside [0, 3]: solve 3x^2 - 3 = 0, so x = 1 (x = -1 is outside)")
print("f'(1) =", f_slope(1), "  f(1) =", f(1))

grid = [k / 1000 for k in range(0, 3001)]
values = [f(x) for x in grid]
largest = max(values)
smallest = min(values)
print("largest value on the grid: ", largest, "at x =", grid[values.index(largest)])
print("smallest value on the grid:", smallest, "at x =", grid[values.index(smallest)])
print("slope at the right endpoint: f'(3) =", f_slope(3))
```
<!-- out:042-02 -->
```text
stationary points inside [0, 3]: solve 3x^2 - 3 = 0, so x = 1 (x = -1 is outside)
f'(1) = 0   f(1) = -2
largest value on the grid:  18.0 at x = 3.0
smallest value on the grid: -2.0 at x = 1.0
slope at the right endpoint: f'(3) = 24
```

For `f(x)=x³−3x` on [0, 3] the only stationary point inside is x=1, where f is −2. That is the smallest value, not the largest. The largest value, 18, is at the endpoint x=3, where the slope is 24, not 0. Fermat's theorem does not apply at an endpoint. Notice the mistake by evaluating f at the endpoints as well. The repair is a complete candidate list: stationary interior points, interior points where f is not differentiable, and both endpoints. Then compare the values.

**Why a researcher cares.** Training a neural network is a search for a point where the gradient of the loss is zero, and Fermat's theorem is the reason: an interior minimum of a differentiable loss must have zero gradient. The theorem also sets the limits of that search. A zero gradient marks a **stationary point**, which can be a minimum, a maximum, or neither. In many dimensions the "neither" case is a saddle point, and a plateau in a loss curve can be a region of small gradient that is not a minimum; the main tutorial's [Chapter 18, section 18.10](../../../tutorial/18_optimization_deep_dive.md) reads such curves, and [Math foundations 3, item 24](../../../tutorial/00_math_foundations_3_calculus_optimization.md) states what a stationary point does and does not guarantee. The second limit is differentiability: ReLU networks have corners, where the theorem is silent. A researcher who reports "the gradient norm is near zero, so training converged to a minimum" has used the false converse.

## Rolle's theorem connects equal endpoint values

Suppose f is continuous on [a,b], differentiable on (a,b), and a<b, with f(a)=f(b). **Rolle's theorem** states that some c in (a,b) has f′(c)=0.

The extreme value theorem supplies an attained maximum and minimum on [a,b]. If f is constant, its derivative is zero everywhere inside. Otherwise some function value differs from the common endpoint value. Then either an attained maximum is strictly above both endpoints or an attained minimum is strictly below them. That extremum must lie in the interior. Fermat's theorem applies there, proving the result.

For `f(x)=x²−x` on [0,1], both endpoint values are zero and f′(x)=2x−1 vanishes at 1/2. By contrast, |x| on [−1,1] has equal endpoints but derivatives −1 and one wherever it is differentiable, never zero. Its failure of differentiability at zero is exactly the missing hypothesis; Rolle's conclusion cannot be inferred from the drawing alone.

Continuity at the endpoints matters too. Define f(0)=0 and f(x)=x−1 for 0<x≤1. Its endpoints are both zero, but its derivative is one throughout (0,1). The jump at zero violates the theorem's closed-interval continuity requirement.

### Step by step: Rolle's theorem

**Say it aloud.** Rolle is pronounced "roll". Say the theorem in full: "if f is continuous on the closed interval from a to b, differentiable on the open interval from a to b, and f of a equals f of b, then there exists a point c strictly between a and b where f prime of c is zero". By meaning: "a smooth curve that starts and ends at the same height has a horizontal tangent somewhere in between". Say "there exists": the theorem does not say where c is, and it does not say there is only one.

**How to think about it.**

1. *What kind of statement?* An **existence** statement. It guarantees at least one c. It gives no formula for c.
2. *What are the hypotheses, as a list?* (H1) continuous on `[a,b]`, endpoints included. (H2) differentiable on `(a,b)`; nothing is required of the derivative at the endpoints. (H3) `f(a)=f(b)`. Keep these three separate. Each is used at a different place in the proof.
3. *Where does existence come from?* From the extreme value theorem of lesson 038: a continuous function on a closed bounded interval attains a largest and a smallest value. That is a global fact about the interval. Fermat's theorem then converts "an extreme value is attained inside" into "the derivative is zero there".
4. *What would break it?* A corner inside (H2 fails), a jump at an endpoint (H1 fails), or different endpoint heights (H3 fails). The section gives the first two; a straight line `f(x)=x` on [0, 1] gives the third.
5. *What is the smallest example?* `f(x)=x²−x` on [0, 1].

**By hand, every step.** The proof, with each hypothesis marked where it is used.

1. f attains a maximum value and a minimum value on `[a,b]`. (Extreme value theorem. *Uses H1.*)
2. Case A: the maximum and the minimum are equal. Then f is constant on `[a,b]`, every difference quotient is 0, and `f′(c)=0` at every interior c. Done.
3. Case B: they differ. Then at least one of them is different from the common endpoint value `f(a)=f(b)`. (If both equalled the endpoint value they would equal each other. *Uses H3.*)
4. Say the maximum is larger than the endpoint value. Then the point c where it is attained is not a and not b. So c is in the open interval `(a,b)`: an interior point. (The other case, a minimum below the endpoint value, is the same with the inequalities reversed.)
5. f is differentiable at c. (*Uses H2.*)
6. c is an interior point, f is differentiable at c, and f has a maximum there (a maximum over the whole interval is in particular a local maximum). So `f′(c)=0`. (Fermat's theorem.)

The example `f(x)=x²−x` on [0, 1].

1. `f(0)=0−0=0` and `f(1)=1−1=0`. H3 holds.
2. f is a polynomial, so it is continuous on [0, 1] and differentiable on (0, 1). H1 and H2 hold.
3. `f′(x)=2x−1`. Solve `2x−1=0`: add 1 to both sides, `2x=1`; divide by 2, `x=1/2`.
4. `1/2` is strictly between 0 and 1. So c=1/2 is the guaranteed point. There `f(1/2)=1/4−1/2=−1/4`, the lowest point of the curve.

Check by a different route: complete the square, `x²−x=(x−1/2)²−1/4`. The square is smallest, zero, at x=1/2, so the minimum is at 1/2 with value −1/4.

The two counterexamples of the section.

1. `f(x)=|x|` on [−1, 1]. H1 holds (the absolute value is continuous). H3 holds (`f(−1)=f(1)=1`). H2 fails at the single interior point 0. For x<0 the slope is −1; for x>0 the slope is +1; no point has slope 0. The conclusion fails.
2. `f(0)=0` and `f(x)=x−1` for `0<x≤1`. H3 holds (`f(0)=0` and `f(1)=0`). H2 holds (on (0, 1) the function is `x−1`, with derivative 1). H1 fails at the endpoint 0: immediately to the right of 0 the values are near −1, not near `f(0)=0`. The slope is 1 everywhere inside; no point has slope 0.

**In Python, line by line.**

<!-- run:042-03 -->
```python
def slope_scan(slope, points):
    values = [slope(x) for x in points]
    return min(values), max(values)

points = [k / 1000 for k in range(1, 1000)]

low, high = 0.0, 1.0
for _ in range(60):
    middle = (low + high) / 2
    if 2 * middle - 1 < 0:
        low = middle
    else:
        high = middle
print("f(x) = x^2 - x on [0, 1]: f(0) =", 0**2 - 0, " f(1) =", 1**2 - 1, " f'(c) = 0 at c =", round(middle, 6))

abs_points = [-1 + 2 * k / 1000 for k in range(1, 1000) if k != 500]
abs_slope = lambda x: 1.0 if x > 0 else -1.0
print("f(x) = |x| on [-1, 1]: f(-1) =", abs(-1), " f(1) =", abs(1),
      " slopes found away from 0 (min, max):", slope_scan(abs_slope, abs_points))

def jump(x):
    return 0.0 if x == 0 else x - 1

h = 1e-6
jump_slopes = [(jump(x + h) - jump(x - h)) / (2 * h) for x in points]
print("jump function on [0, 1]: f(0) =", jump(0), " f(1) =", jump(1),
      " slopes inside (min, max):", (round(min(jump_slopes), 6), round(max(jump_slopes), 6)))
print("values right of 0:    ", [round(jump(x), 3) for x in (0.001, 0.01, 0.1)])
```
<!-- out:042-03 -->
```text
f(x) = x^2 - x on [0, 1]: f(0) = 0  f(1) = 0  f'(c) = 0 at c = 0.5
f(x) = |x| on [-1, 1]: f(-1) = 1  f(1) = 1  slopes found away from 0 (min, max): (-1.0, 1.0)
jump function on [0, 1]: f(0) = 0.0  f(1) = 0  slopes inside (min, max): (1.0, 1.0)
values right of 0:     [-0.999, -0.99, -0.9]
```

Line by line:

- `slope_scan(slope, points)` evaluates a slope function at every point of a list and returns the smallest and largest slope found. `[slope(x) for x in points]` is a list comprehension.
- `points` holds 999 points strictly inside (0, 1).
- The `for _ in range(60)` loop is a **bisection** on `f′(x)=2x−1`: it keeps an interval `[low, high]` with a negative slope at `low` and a nonnegative slope at `high`, and makes 60 attempts to halve it. In this run the first 54 attempts halve the interval; after that the midpoint rounds to `high` and the endpoints stop changing. They finish at `low=0.49999999999999994` and `high=0.5`, with width `2⁻⁵⁴≈5.55×10⁻¹⁷`, rather than the exact-arithmetic width `2⁻⁶⁰`. The name `_` is a convention for a loop variable that is not used.
- `abs_points` holds points strictly inside (−1, 1) with 0 left out, and `abs_slope` is the slope of `|x|` away from 0. `lambda x: ...` defines a small unnamed function.
- `jump(x)` is the second counterexample. Its slopes are measured by a central difference `[f(x+h)−f(x−h)]/(2h)` with a small h, at points far enough from 0 that both evaluation points are on the same piece. The central difference is the slope of the secant through the two points at x−h and x+h, which sit symmetrically on either side of x; lesson 041 used it for all its checks, and Problem 6 at the end of this lesson shows with Taylor's theorem why it is close to `f′(x)` for small h. On a straight piece such as `x−1` it equals the slope exactly.

Read the output. For `x²−x`, the bisection finds `c = 0.5`. For `|x|`, the smallest and largest slopes found are −1.0 and 1.0. The printed pair alone would not rule out values in between; what does is the code, because `abs_slope` can return only −1.0 or 1.0 (snippet 042-05 below prints the set of distinct slopes, `[-1.0, 1.0]`). For the jump function, the slope is 1.0 everywhere inside, and the last line shows the values immediately right of 0: `−0.999, −0.99, −0.9`, nowhere near `f(0)=0`. A scan of finitely many points is evidence, not proof; the proofs are the two hand arguments above.

**Picture.** Look at the second, third and fourth panels of the picture in the previous part. Second panel: the curve `x²−x` between two black dots at equal height, with a green diamond at its lowest point, where the dash-dot tangent is horizontal. Third panel: `|x|` between two black dots at equal height; the red cross marks the corner, and the two labels give the only slopes, −1 and +1. Fourth panel: the two black dots are at height 0, and the curve itself starts at an open circle at height −1 and climbs with slope +1; the open circle means "this point is not on the graph". Conclude that equal endpoint heights alone force nothing. The horizontal tangent is forced only when the curve is unbroken up to both endpoints and smooth in between.

**Common mistake.** Checking H3 and forgetting H1 and H2. Example: "`f(x)=1/x²` has `f(−1)=f(1)=1`, so by Rolle some c in (−1, 1) has `f′(c)=0`." But `f′(x)=−2/x³` is never zero. The function is not defined at 0, so it is not continuous on [−1, 1]; H1 fails. Notice the mistake by asking, before using any theorem, "is the function defined and continuous at every point of the closed interval?" Problem 3 at the end works this example in full.

**Why a researcher cares.** Rolle's theorem is the engine of every later result in this lesson: the mean value theorem is Rolle applied to a tilted function, and the Taylor error formula is Rolle applied n+1 times. It is also the first example of a pattern that appears all through machine-learning theory: a guarantee of the form "there exists a point where ..." obtained from continuity on a closed bounded set. The practical habit to take from it is hypothesis-checking. A loss built from ReLU units is continuous and has corners; a loss with a hard threshold has jumps. Before quoting a calculus theorem about such a function, list the hypotheses and check each one, as the counterexamples above do.

## The mean value theorem turns average change into an attained rate

Suppose f is continuous on [a,b] and differentiable on (a,b), with a<b. Let `m=[f(b)−f(a)]/(b−a)`, the slope of the line joining its endpoint values. Subtract that line:

```text
g(x)=f(x)−[f(a)+m(x−a)].
```

Then g(a)=g(b)=0, and g has the continuity and differentiability required by Rolle. At some c in (a,b), `g′(c)=f′(c)−m=0`. Consequently the **mean value theorem**, abbreviated MVT, gives

```text
f(b)−f(a)=f′(c)(b−a), for some a<c<b.
```

The theorem is an existence statement. It does not usually identify c, assert that c is unique, or place c at the midpoint. For f(x)=x³ on [0,2], the average slope is four. The derivative equation `3c²=4` gives `c=2/√3`, which lies in the interval but is not its midpoint one.

If f represents position over a time interval, its average velocity equals an instantaneous velocity somewhere inside, provided the hypotheses hold. The theorem does not claim the velocity was constant or that an arbitrary sampled time has that value. A finite dataset without a justified differentiable model does not automatically satisfy the theorem's assumptions.

### Step by step: the mean value theorem, and what each hypothesis is for

**Say it aloud.** Read `m=[f(b)−f(a)]/(b−a)` as "m equals f of b minus f of a, all over b minus a"; by meaning, "the average rate of change of f over the interval", which is the slope of the **secant line** through the two endpoints of the graph. Read `f(b)−f(a)=f′(c)(b−a), for some a<c<b` as "f of b minus f of a equals f prime of c times the quantity b minus a, for some c strictly between a and b" ("the quantity" marks the bracket; without it a listener could write `f′(c)·b−a`). By meaning: "the total change equals the length of the interval times the instantaneous rate at some interior point". Say "for some c". Do not say "f prime of c is the average of f prime", and do not say "c is the midpoint".

**How to think about it.**

1. *What kind of statement?* Existence again. There is at least one interior c whose tangent is parallel to the secant.
2. *What are the hypotheses?* (H1) f is continuous on the closed interval `[a,b]`. (H2) f is differentiable on the open interval `(a,b)`. These conditions require the domain to contain the entire **interval**, one unbroken piece from a to b. Continuity on a disconnected domain does not satisfy H1 on `[a,b]`. Also require a<b.
3. *What is the idea of the proof?* Tilt the picture until the secant is horizontal. Subtracting the secant line from f gives a function g with equal endpoint values, and Rolle applies to g.
4. *What is fixed and what varies?* a, b and f are fixed, so m is one fixed number. The point c is what the theorem asserts to exist.
5. *What is it not saying?* It does not locate c. It does not say c is unique. It does not apply to a list of data points, which is not a differentiable function on an interval.

**By hand, every step.** The proof.

1. Define the secant line `L(x)=f(a)+m(x−a)`. It passes through `(a,f(a))` because `L(a)=f(a)+0`. It passes through `(b,f(b))` because `L(b)=f(a)+m(b−a)=f(a)+[f(b)−f(a)]=f(b)`. (Substitute the definition of m; the factor `b−a` cancels, and it is nonzero because a<b.)
2. Define `g(x)=f(x)−L(x)`, the vertical gap between the curve and the secant.
3. `g(a)=f(a)−L(a)=0` and `g(b)=f(b)−L(b)=0`. So `g(a)=g(b)`. (Step 1.)
4. g is continuous on `[a,b]`: it is f minus a linear function. (*Uses H1.*) g is differentiable on `(a,b)` for the same reason. (*Uses H2.*)
5. By Rolle's theorem there is a c in `(a,b)` with `g′(c)=0`. (Steps 3 and 4 are exactly Rolle's three hypotheses.)
6. `g′(x)=f′(x)−m`, because the derivative of `f(a)+m(x−a)` with respect to x is m. (Sum rule; `f(a)` and `ma` are constants.)
7. So `f′(c)−m=0`, that is `f′(c)=m`. Multiply both sides by `b−a`: `f′(c)(b−a)=f(b)−f(a)`.

The example `f(x)=x³` on [0, 2].

1. `f(0)=0` and `f(2)=8`. Average slope: `m=(8−0)/(2−0)=4`.
2. `f′(x)=3x²`. Solve `3c²=4`: divide by 3, `c²=4/3`; take square roots, `c=2/√3` or `c=−2/√3`.
3. `2/√3≈2/1.73205≈1.1547`. It lies in (0, 2). The negative root does not. So `c=2/√3`.
4. The midpoint of [0, 2] is 1, where the slope is `3·1²=3`, not 4. The point c is not the midpoint.

Check by a different route: `g(x)=x³−4x` is the gap function. `g(0)=0`, `g(2)=8−8=0`, and `g′(x)=3x²−4` is zero at the same `c=2/√3`.

First remove H2 alone, then H1 alone. The third example shows what fails when the domain has a gap. For each case: which hypothesis fails, what the average slope is, which slopes actually occur, and so why no c exists.

1. *Drop H2 at one interior point.* `f(x)=|x|` on [−1, 2]. Continuous on the closed interval: yes. Differentiable on (−1, 2): no, not at 0. Average slope: `(|2|−|−1|)/(2−(−1))=(2−1)/3=1/3`. Slopes that occur: −1 for x<0 and +1 for x>0. Neither is 1/3. No c exists.
2. *Drop H1 at one endpoint.* `f(0)=0` and `f(x)=x−1` for `0<x≤1`. Differentiable on (0, 1): yes, slope 1. Continuous on [0, 1]: no, there is a jump at 0. Average slope: `(f(1)−f(0))/(1−0)=(0−0)/1=0`. The only slope that occurs is 1. No c exists.
3. *Leave a gap in the domain.* `f(x)=0` for x<0 and `f(x)=1` for x>0, with no value at 0. On its own domain f is continuous and differentiable everywhere, with derivative 0. Take a=−1 and b=1. Average slope: `(1−0)/(1−(−1))=1/2`. The only slope that occurs is 0. No c exists. The domain has a gap at 0, so `[−1,1]` is not inside it. Since f(0) is undefined, f is neither continuous on `[−1,1]` nor differentiable on `(−1,1)`: both H1 and H2 fail as stated.

The first two examples show that H1 and H2 are each needed. The third shows why checking those properties only on the pieces of a disconnected domain is insufficient.

**In Python, line by line.**

<!-- run:042-04 -->
```python
import math
import sympy as sp

def f(x):
    return x**3

a, b = 0.0, 2.0
m = (f(b) - f(a)) / (b - a)
print("average slope m =", m)

c = math.sqrt(m / 3)
print("solve 3c^2 = m:  c =", round(c, 6), "  2/sqrt(3) =", round(2 / math.sqrt(3), 6))
print("is a < c < b?", a < c < b, "  f'(c) =", round(3 * c**2, 6), "  midpoint =", (a + b) / 2)

def g(x):
    return f(x) - (f(a) + m * (x - a))

print("g(a) =", g(a), "  g(b) =", g(b), "  g'(c) = f'(c) - m =", round(3 * c**2 - m, 12))

t = sp.symbols("t", real=True)
print("SymPy solutions of 3t^2 = 4:", sp.solve(sp.Eq(3 * t**2, 4), t))
```
<!-- out:042-04 -->
```text
average slope m = 4.0
solve 3c^2 = m:  c = 1.154701   2/sqrt(3) = 1.154701
is a < c < b? True   f'(c) = 4.0   midpoint = 1.0
g(a) = 0.0   g(b) = 0.0   g'(c) = f'(c) - m = 0.0
SymPy solutions of 3t^2 = 4: [-2*sqrt(3)/3, 2*sqrt(3)/3]
```

Line by line:

- `m = (f(b) - f(a)) / (b - a)` is the average slope, `4.0`.
- `c = math.sqrt(m / 3)` solves `3c²=m` for the positive root.
- `a < c < b` is a chained comparison; it prints `True`. The same line prints `f'(c)` and the midpoint.
- `g(x)` is the gap between the curve and the secant, as in step 2 of the proof.
- `sp.symbols`, `sp.Eq` and `sp.solve` come from SymPy, a library that does algebra on symbols. `sp.Eq(3 * t**2, 4)` is the equation `3t²=4`, and `sp.solve` returns its exact solutions.

Read the output: `c = 1.154701`, inside the interval, with `f'(c) = 4.0`, while the midpoint is `1.0`. The gap function is 0 at both ends and has slope 0 at c. SymPy returns both roots, `−2√3/3` and `2√3/3`; `2√3/3` is another way to write `2/√3`. Choosing the root that lies in the interval is the reader's job, not the solver's.

<!-- run:042-05 -->
```python
def scan(slope, points, target):
    values = sorted({slope(x) for x in points})
    nearest = min(abs(v - target) for v in values)
    return values, nearest

print("1. f(x) = |x| on [-1, 2]: differentiable everywhere inside except at 0")
target = (abs(2) - abs(-1)) / (2 - (-1))
points = [-1 + 3 * k / 3000 for k in range(1, 3000) if k != 1000]
found, gap = scan(lambda x: 1.0 if x > 0 else -1.0, points, target)
print(f"   average slope {target:.4f}; slopes that occur {found}; closest miss {gap:.4f}")

print("2. f(0) = 0 and f(x) = x - 1 for 0 < x <= 1: not continuous at the endpoint 0")
target = ((1 - 1) - 0) / (1 - 0)
points = [k / 1000 for k in range(1, 1000)]
found, gap = scan(lambda x: 1.0, points, target)
print(f"   average slope {target:.4f}; slopes that occur {found}; closest miss {gap:.4f}")

print("3. f = 0 for x < 0 and f = 1 for x > 0, no value at 0: the domain is not an interval")
target = (1 - 0) / (1 - (-1))
points = [-1 + 2 * k / 2000 for k in range(1, 2000) if k != 1000]
found, gap = scan(lambda x: 0.0, points, target)
print(f"   average slope {target:.4f}; slopes that occur {found}; closest miss {gap:.4f}")
```
<!-- out:042-05 -->
```text
1. f(x) = |x| on [-1, 2]: differentiable everywhere inside except at 0
   average slope 0.3333; slopes that occur [-1.0, 1.0]; closest miss 0.6667
2. f(0) = 0 and f(x) = x - 1 for 0 < x <= 1: not continuous at the endpoint 0
   average slope 0.0000; slopes that occur [1.0]; closest miss 1.0000
3. f = 0 for x < 0 and f = 1 for x > 0, no value at 0: the domain is not an interval
   average slope 0.5000; slopes that occur [0.0]; closest miss 0.5000
```

Line by line:

- `scan(slope, points, target)` collects the distinct slope values that occur at the listed points (`{...}` builds a **set**, which keeps each value once; `sorted` turns it into an ordered list) and computes how close any of them comes to the target average slope.
- Each of the three blocks sets `target` to the average slope computed by hand above, lists points strictly inside the interval (leaving out the point 0 where needed), and passes the slope of that function away from its bad point.

Read the three results. Average slope `0.3333`, slopes that occur `[-1.0, 1.0]`, closest miss `0.6667`. Average slope `0.0000`, slopes `[1.0]`, miss `1.0000`. Average slope `0.5000`, slopes `[0.0]`, miss `0.5000`. In each case the mean value theorem's conclusion fails by a clear margin. The first two examples each lack one of H1 and H2. The third lacks both interval-wide conditions because f(0) is undefined.

**Picture.** Read the four panels from left to right. First panel: the solid blue curve `x³` on [0, 2], the dashed red secant of slope 4 through the two black endpoint dots, and the dash-dot green tangent at the diamond `c=1.1547`. The tangent and the secant are parallel. The dotted grey vertical line marks the midpoint 1, which is not c. Second panel: `|x|` on [−1, 2] with a secant of slope 1/3 and a red cross at the corner; the graph has only the slopes −1 and +1. Third panel: the jump function; the secant between the two black dots is horizontal, and the graph climbs at slope 1 from an open circle. Fourth panel: two horizontal pieces with a gap between the open circles; the secant has slope 1/2 and the graph is flat. Conclude: when all hypotheses hold some tangent is parallel to the secant; a corner, a jump at an endpoint, or a gap in the domain each lets the graph avoid the secant's slope.

![Four panels. First: the curve x cubed on zero to two with its secant of slope four and a parallel tangent at c equals 1.1547. Second: the absolute value with a secant of slope one third. Third: a function with a jump at an endpoint and a horizontal secant. Fourth: a two-piece constant function with a gap in its domain and a secant of slope one half](../../figures/042_mvt.png)

**Common mistake.** Treating c as known. A typical wrong line: "by the mean value theorem, `f(b)−f(a)=f′((a+b)/2)(b−a)`". For `x³` on [0, 2] that gives `3·1²·2=6`, and the true change is 8. Notice the mistake by testing the claimed equality on a cubic. The repair is to use the theorem the way it is meant to be used: when all that is known is a bound on `f′` over the whole interval, the unknown c does not matter, because the bound holds at c too. The next section does exactly that.

**Why a researcher cares.** Every finite-difference check of a gradient is an instance of the mean value theorem. The quotient `[f(x+h)−f(x)]/h` is not an approximation of some vague kind: it is exactly `f′(c)` for some unknown c between x and x+h, provided f is continuous on the closed interval and differentiable inside. So a finite difference reports the true derivative at a nearby point, and its error is the amount by which `f′` changes over a distance h. That explains two facts from [lesson 041](041_elementary_and_inverse_derivatives.md): the check works well where the derivative varies slowly, and it fails at a ReLU corner, where the hypothesis "differentiable inside" is false. The main tutorial's gradient checker is `numerical_gradient` in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 457, discussed in [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md).

## Derivative signs control change on an interval

If f′(x)≥0 throughout an interval's interior, choose any a<b in that interval and apply MVT. Since b−a>0, `f(b)−f(a)=f′(c)(b−a)≥0`. Thus f is **nondecreasing**. If the derivative is strictly positive everywhere inside, the difference is strictly positive and f is strictly increasing. Negative signs give the corresponding decreasing conclusions.

Strict increase does not require a positive derivative at every point: x³ is strictly increasing despite derivative zero at zero. The implication from positive derivative is sufficient, not necessary. If f′ is zero everywhere on an interval, MVT proves f is constant there. The interval condition matters: a function equal to zero for x<0 and one for x>0 has zero derivative throughout its domain but different constants on its two disconnected components.

More generally, if `|f′(x)|≤M` between a and b, then

```text
|f(b)−f(a)|≤M|b−a|.
```

This gives a guaranteed change bound. A function satisfying such a bound is called **Lipschitz** on that region, with constant M. If a timing model's derivative is bounded by three seconds per record over a specified continuous input interval, an input difference of two records changes its output by at most six seconds within that model. The bound depends on the derivative bound covering the whole interval, not just the initial point.

### Step by step: from the sign and size of the derivative to the behaviour on an interval

The mean value theorem turns information about `f′` at every point of an interval into information about f between any two points of it. The section above draws three consequences: a sign gives monotonicity, a zero derivative gives a constant, and a bound on the size of `f′` gives a bound on the change of f. This part proves each in steps and shows where the word "interval" is needed.

**A correction to the text above.** The section states the three consequences with hypotheses on `f′` only ("If f′(x)≥0 throughout an interval's interior", "if `|f′(x)|≤M` between a and b"). The mean value theorem also needs f to be continuous on each closed sub-interval `[a,b]`, and at an endpoint of the interval nothing in "f′ ≥ 0 in the interior" provides that. Without it the conclusions are false. The jump function of the Rolle section, `f(0)=0` and `f(x)=x−1` for `0<x≤1`, has `f′(x)=1>0` at every interior point of [0, 1], yet `f(0)=0>f(1/2)=−1/2`, so it is not nondecreasing on [0, 1]. Likewise `f(0)=1` and `f(x)=0` for `0<x≤1` has `f′=0` at every interior point and is not constant on [0, 1]. The correct statements add "f is continuous on the interval I" (for the size bound: "f is continuous on `[a,b]` and differentiable on `(a,b)`, with `|f′|≤M` there"). At interior points continuity comes for free from differentiability; only the endpoints need the extra words. The steps below carry the hypothesis.

**Say it aloud.** Read "f is nondecreasing" as "whenever a is less than b, f of a is at most f of b". Read "strictly increasing" as "whenever a is less than b, f of a is less than f of b". Read `|f(b)−f(a)| ≤ M|b−a|` as "the absolute value of f of b minus f of a is at most M times the absolute value of b minus a"; by meaning, "outputs can differ by at most M times the amount the inputs differ". Read "f is Lipschitz with constant M" ("LIP-shits") as "f never changes faster than M units of output per unit of input, between any two points of the region".

**How to think about it.**

1. *What kind of statements are these?* Each is "for every pair of points a<b in the interval, ...". The mean value theorem is applied once for each pair, on the sub-interval `[a,b]`.
2. *What are the units?* If f takes records to seconds, `f′` and M have units seconds per record, and `M|b−a|` has units seconds. The bound is dimensionally consistent.
3. *What must cover what?* The hypothesis on `f′` must hold at every point between a and b, because the theorem's c could be any of them. A bound checked only at a is not enough.
4. *What would break it?* A domain that is not an interval: then some `[a,b]` is not inside the domain and the theorem cannot be applied to it.
5. *What is it not saying?* "Positive derivative implies strictly increasing" has a false converse: `x³` is strictly increasing with derivative 0 at 0.

**By hand, every step.** Sign.

1. Assume f is continuous on an interval I and `f′(x)≥0` at every interior point of I. Pick any a<b in I. (Setup.)
2. f is differentiable on `(a,b)` and continuous on `[a,b]`, so the mean value theorem applies on `[a,b]`. (Differentiability at a point implies continuity there, lesson 039; at an endpoint of I that is also a or b, continuity is the hypothesis "f is continuous on I" of step 1. This is the step the jump function fails.)
3. `f(b)−f(a)=f′(c)(b−a)` for some c in `(a,b)`. (Mean value theorem.)
4. `f′(c)≥0` and `b−a>0`, so the product is `≥0`. (Sign of a product.)
5. So `f(b)≥f(a)`. Since a<b were arbitrary, f is nondecreasing on I.

With `f′>0` in step 1, step 4 gives a positive product, so `f(b)>f(a)`: strictly increasing.

Zero derivative.

1. Assume f is continuous on an interval I and `f′(x)=0` at every interior point of I. Pick any a<b in I.
2. `f(b)−f(a)=f′(c)(b−a)=0·(b−a)=0`. (Mean value theorem, then substitute.)
3. So `f(b)=f(a)` for every pair: f is constant on I.

On a domain made of two separate pieces this argument works inside each piece and gives one constant per piece. Between a point of one piece and a point of the other, the theorem is not available, and the two constants can differ. That is the function "0 for x<0 and 1 for x>0".

Size.

1. Assume f is continuous on `[a,b]`, differentiable on `(a,b)`, and `|f′(x)|≤M` for every x in `(a,b)`. (The mean value theorem's hypotheses, and the coverage assumption.)
2. `f(b)−f(a)=f′(c)(b−a)` for some c between a and b. (Mean value theorem.)
3. Take absolute values: `|f(b)−f(a)|=|f′(c)|·|b−a|`. (The absolute value of a product is the product of the absolute values.)
4. `|f′(c)|≤M`, because c is between a and b. (Step 1. This is why the bound must cover the whole interval.)
5. So `|f(b)−f(a)|≤M|b−a|`.

With numbers. The timing model: `M=3` seconds per record and `|b−a|=2` records give a change of at most `3×2=6` seconds. The sine function: `|(sin x)′|=|cos x|≤1` everywhere, so `|sin b−sin a|≤|b−a|` for all real a and b. The sigmoid of lesson 041: its derivative `σ(1−σ)` is at most 1/4 (lesson 041 completed the square: with p=σ(x), `p(1−p)=1/4−(p−1/2)²`, and a square is never negative), so `|σ(b)−σ(a)|≤|b−a|/4`. For a=0.3 and b=0.32 the bound is `0.02/4=0.005`.

**In Python, line by line.**

<!-- run:042-06 -->
```python
import math
import random

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

random.seed(0)
worst_sin = 0.0
worst_sigmoid = 0.0
for _ in range(100000):
    a = random.uniform(-10, 10)
    b = random.uniform(-10, 10)
    if a == b:
        continue
    worst_sin = max(worst_sin, abs(math.sin(b) - math.sin(a)) / abs(b - a))
    worst_sigmoid = max(worst_sigmoid, abs(sigmoid(b) - sigmoid(a)) / abs(b - a))

print(f"largest |sin b - sin a| / |b - a| over 100000 pairs:      {worst_sin:.6f}   (bound M = 1)")
print(f"largest |sigmoid b - sigmoid a| / |b - a|:                 {worst_sigmoid:.6f}   (bound M = 1/4)")

a, b = 0.3, 0.32
print(f"one pair: |sigmoid(0.32) - sigmoid(0.3)| = {abs(sigmoid(b) - sigmoid(a)):.6f} <= (1/4)(0.02) = {0.25 * 0.02:.6f}")
print("timing model: |f'| <= 3 s per record, inputs differ by 2 records: change <=", 3 * 2, "s")
```
<!-- out:042-06 -->
```text
largest |sin b - sin a| / |b - a| over 100000 pairs:      0.999988   (bound M = 1)
largest |sigmoid b - sigmoid a| / |b - a|:                 0.249967   (bound M = 1/4)
one pair: |sigmoid(0.32) - sigmoid(0.3)| = 0.004882 <= (1/4)(0.02) = 0.005000
timing model: |f'| <= 3 s per record, inputs differ by 2 records: change <= 6 s
```

Line by line:

- `import random` loads the standard library's random number generator. `random.seed(0)` fixes its starting state, so the same pairs are drawn on every run and the output is reproducible.
- `random.uniform(-10, 10)` returns a float between −10 and 10.
- `if a == b: continue` skips a pair with equal points, which would divide by zero.
- `worst_sin = max(worst_sin, ...)` keeps the largest ratio `|f(b)−f(a)|/|b−a|` seen so far.

Read the output. Over 100000 random pairs the largest ratio for sine is `0.999988`, below the bound 1. For the sigmoid it is `0.249967`, below 1/4. Both come close to their bound and neither passes it. For the single pair, the change is `0.004882`, within `0.005`. What this run shows and does not show: it found no violation among the pairs tried. The proof above is what excludes a violation for every pair.

**Common mistake.** Bounding the derivative at the starting point only. Example: `f(x)=x²` with a=0 and b=10. At the start, `f′(0)=0`, and a careless reading "the slope is 0, so f barely changes" predicts a change near 0. The true change is 100. The slope `2x` grows to 20 across the interval, so the correct bound uses `M=20`: `|f(10)−f(0)|≤20·10=200`, and 100 is within it. Notice the mistake by asking "where is c allowed to be?" The repair is to bound `|f′|` over the entire segment.

**Why a researcher cares.** A Lipschitz constant is a guarantee about sensitivity: if a model's output is M-Lipschitz in its input, an input perturbation of size δ changes the output by at most Mδ. That is the quantity behind robustness arguments and behind gradient clipping, which caps the size of an update. The same idea applied to the gradient itself, "the gradient does not change faster than L per unit of parameter change", is the hypothesis under which gradient descent with a small enough step is guaranteed to lower the loss; this course proves it in [lesson 048](048_convexity_smoothness_and_gradient_descent.md) (section "A Lipschitz gradient controls the approximation error"), and the main tutorial states it as the descent lemma in [Math foundations 3, item 23](../../../tutorial/00_math_foundations_3_calculus_optimization.md). The one-variable form of that guarantee is derived later in this lesson from Taylor's theorem. The failure to avoid: quoting a Lipschitz constant measured on the training data's range for inputs outside that range. The bound holds where the derivative bound was established and nowhere else.

## A Taylor polynomial matches derivatives at its center

A **Taylor polynomial** of degree at most n about a is

```text
T_n(x)=Σ_(k=0)^n [f^(k)(a)/k!] (x−a)^k.
```

Here `f^(k)` denotes the k-th derivative, not the k-th power of f. Define `f^(0)=f` and `0!=1`. The k=0 term is the constant f(a), interpreted directly. For n=1 this is the local tangent-line approximation `f(a)+f′(a)(x−a)` from lesson 039.

Repeated differentiation of `(x−a)^k` gives k! at x=a after k derivatives. Higher powers still contain a factor x−a and vanish there; lower powers have already differentiated to zero. Therefore `T_n^(k)(a)=f^(k)(a)` for each k≤n. These matching conditions determine the coefficients of the polynomial. They say exactly how the approximation agrees locally; they do not yet bound its error away from a.

For exp centered at zero, every derivative there is one, so `T_2(x)=1+x+x²/2`. For sin centered at zero, derivative values cycle `0,1,0,−1,0,...`, giving `T_3(x)=x−x³/6`. A truncated polynomial is a finite, exactly defined expression. Calling it an approximation obliges us to quantify where and how closely it represents the function.

### Step by step: building a Taylor polynomial term by term

A Taylor polynomial is a polynomial manufactured to agree with a function f at one point a, the **centre**, in value, in slope, in second derivative, and so on up to order n. This part reads the formula, shows where the factorials come from, builds three polynomials by hand one term at a time, and measures the error after each added term.

#### Idea 1: reading the formula

**Say it aloud.** Read `f^(k)(a)` as "the k-th derivative of f, evaluated at a". It is not "f to the power k". Read `f^(k)(a)/k!` as "the k-th derivative at a, divided by k factorial". Read `T_n(x)=Σ_(k=0)^n f^(k)(a)/k! (not included in public edition)^k` as "T sub n of x equals the sum, for k from zero to n, of the k-th derivative of f at a, over k factorial, times the quantity x minus a, to the k". By meaning: "the polynomial of degree at most n that has the same value and the same first n derivatives as f at the centre a".

**How to think about it.**

1. *What kind of object is `T_n`?* A polynomial in x. For a fixed f, a and n it is a finite, exactly defined expression.
2. *What kind of object is each coefficient?* A number: `f^(k)(a)/k!`. All the information about f that enters `T_n` is the list of n+1 numbers `f(a), f′(a), f″(a), ..., f^(n)(a)`, taken at the single point a.
3. *What varies and what is fixed?* a and n are fixed when the polynomial is built. Then x varies. The polynomial is written in powers of `(x−a)`, the displacement from the centre, not in powers of x.
4. *What are the units?* If x is in seconds and f in metres, `f^(k)(a)` has units metres per second to the k, and `(x−a)^k` has units seconds to the k. Every term is in metres.
5. *What is the smallest example?* n=0: `T_0(x)=f(a)`, a constant. n=1: `T_1(x)=f(a)+f′(a)(x−a)`, the tangent line of lesson 039.
6. *What is it not saying?* The formula says nothing about how close `T_n(x)` is to `f(x)` when x≠a. That needs the next two sections.

#### Idea 2: where the factorial comes from

**How to think about it.** The aim is a polynomial `c_0+c_1(x−a)+c_2(x−a)²+...+c_n(x−a)^n` whose k-th derivative at a equals `f^(k)(a)`. Differentiate one power `(x−a)^k` repeatedly and watch what it contributes at x=a.

**By hand, every step.** The power `(x−a)³`.

1. First derivative: `3(x−a)²`. (Power rule and chain rule; the inner derivative of `x−a` is 1.) At x=a: 0.
2. Second derivative: `3·2(x−a)=6(x−a)`. At x=a: 0.
3. Third derivative: `3·2·1=6=3!`. At x=a: 6. (A constant.)
4. Fourth derivative: 0. (Derivative of a constant.)

So `(x−a)³` contributes nothing at a to the derivatives of order 0, 1, 2 (a factor `(x−a)` is still present and vanishes), contributes exactly `3!` to the third derivative, and contributes nothing to higher derivatives (it has been differentiated away). In general `(x−a)^k` contributes `k!` to the k-th derivative at a and 0 to every other derivative there. Therefore the k-th derivative at a of the whole polynomial is `c_k·k!`. Setting `c_k·k!=f^(k)(a)` gives `c_k=f^(k)(a)/k!`. The factorial is there to cancel the `k!` that differentiation produces.

#### Idea 3: three polynomials built by hand

**By hand, every step.** First `exp` about a=0, evaluated at x=1/2.

1. Every derivative of exp is exp, and `exp(0)=1`. So `f^(k)(0)=1` for every k. (Lesson 041: `E′=E`.)
2. Coefficients `1/k!`: for k=0, 1, 2, 3 they are `1, 1, 1/2, 1/6`. (`0!=1`, `1!=1`, `2!=2`, `3!=6`.)
3. Terms at x=1/2: `1`; `1/2`; `(1/2)(1/2)²=1/8`; `(1/6)(1/2)³=1/48`. (Substitute.)
4. Running totals: `T_0=1`. `T_1=1+1/2=3/2`. `T_2=3/2+1/8=12/8+1/8=13/8`. `T_3=13/8+1/48=78/48+1/48=79/48`. (Common denominators.)
5. As decimals: `1`, `1.5`, `1.625`, `1.645833`. The true value is `exp(0.5)≈1.648721`. Errors: `0.649`, `0.149`, `0.024`, `0.0029`.

Second, `sin` about a=0.

1. `sin 0=0`. First derivative `cos`, and `cos 0=1`. Second derivative `−sin`, value 0. Third derivative `−cos`, value −1. Fourth derivative `sin` again, value 0. The values cycle `0, 1, 0, −1`. (Lesson 041.)
2. Coefficients: `0/0!=0`, `1/1!=1`, `0/2!=0`, `−1/3!=−1/6`.
3. `T_3(x)=x−x³/6`. And `T_4=T_3`, because the k=4 coefficient is 0.
4. At x=1/2: `1/2−(1/8)/6=1/2−1/48=24/48−1/48=23/48≈0.479167`. The true value is `sin(0.5)≈0.479426`. Error `0.00026`.

Third, a centre that is not zero: `f(x)=√x` about a=4, used to estimate `√5`.

1. `f(x)=x^(1/2)`, so `f(4)=2`. (Square root of 4.)
2. `f′(x)=(1/2)x^(−1/2)`, so `f′(4)=(1/2)(1/2)=1/4`. (Power rule for real exponents, lesson 041; `4^(−1/2)=1/2`.)
3. `f″(x)=(1/2)(−1/2)x^(−3/2)=−(1/4)x^(−3/2)`, so `f″(4)=−(1/4)(1/8)=−1/32`. (`4^(−3/2)=1/8`.)
4. `f‴(x)=−(1/4)(−3/2)x^(−5/2)=(3/8)x^(−5/2)`, so `f‴(4)=(3/8)(1/32)=3/256`. (`4^(−5/2)=1/32`.)
5. Coefficients: `2`; `1/4`; `(−1/32)/2!=−1/64`; `(3/256)/3!=3/1536=1/512`.
6. `T_3(x)=2+(x−4)/4−(x−4)²/64+(x−4)³/512`.
7. At x=5 the displacement is `x−4=1`: `T_3(5)=2+1/4−1/64+1/512=1024/512+128/512−8/512+1/512=1145/512≈2.236328`.
8. The true value is `√5≈2.236068`. Error about `0.00026`.

Check by a different route: square the estimate. `2.236328²≈5.00116`, close to 5.

**In Python, line by line.** Exact fractions for the coefficients and terms, floats only for the comparison with the library's value.

<!-- run:042-07 -->
```python
from fractions import Fraction
from math import exp, factorial, sin

x = Fraction(1, 2)
print("exp about 0: every derivative at 0 is 1, so the coefficient of x^k is 1/k!")
total = Fraction(0)
for k in range(6):
    coefficient = Fraction(1, factorial(k))
    term = coefficient * x**k
    total = total + term
    error = exp(0.5) - float(total)
    print(f"  k = {k}  coefficient {str(coefficient):>5}  term {str(term):>6}  T_{k}(1/2) = {str(total):>9} = {float(total):.6f}  error {error:.2e}")

print("sin about 0: derivative values at 0 cycle 0, 1, 0, -1")
cycle = [0, 1, 0, -1]
total = Fraction(0)
for k in range(8):
    coefficient = Fraction(cycle[k % 4], factorial(k))
    total = total + coefficient * x**k
    error = sin(0.5) - float(total)
    print(f"  k = {k}  f^(k)(0) = {cycle[k % 4]:2d}  coefficient {str(coefficient):>7}  T_{k}(1/2) = {float(total):.8f}  error {error:9.2e}")
```
<!-- out:042-07 -->
```text
exp about 0: every derivative at 0 is 1, so the coefficient of x^k is 1/k!
  k = 0  coefficient     1  term      1  T_0(1/2) =         1 = 1.000000  error 6.49e-01
  k = 1  coefficient     1  term    1/2  T_1(1/2) =       3/2 = 1.500000  error 1.49e-01
  k = 2  coefficient   1/2  term    1/8  T_2(1/2) =      13/8 = 1.625000  error 2.37e-02
  k = 3  coefficient   1/6  term   1/48  T_3(1/2) =     79/48 = 1.645833  error 2.89e-03
  k = 4  coefficient  1/24  term  1/384  T_4(1/2) =   211/128 = 1.648438  error 2.84e-04
  k = 5  coefficient 1/120  term 1/3840  T_5(1/2) = 6331/3840 = 1.648698  error 2.34e-05
sin about 0: derivative values at 0 cycle 0, 1, 0, -1
  k = 0  f^(k)(0) =  0  coefficient       0  T_0(1/2) = 0.00000000  error  4.79e-01
  k = 1  f^(k)(0) =  1  coefficient       1  T_1(1/2) = 0.50000000  error -2.06e-02
  k = 2  f^(k)(0) =  0  coefficient       0  T_2(1/2) = 0.50000000  error -2.06e-02
  k = 3  f^(k)(0) = -1  coefficient    -1/6  T_3(1/2) = 0.47916667  error  2.59e-04
  k = 4  f^(k)(0) =  0  coefficient       0  T_4(1/2) = 0.47916667  error  2.59e-04
  k = 5  f^(k)(0) =  1  coefficient   1/120  T_5(1/2) = 0.47942708  error -1.54e-06
  k = 6  f^(k)(0) =  0  coefficient       0  T_6(1/2) = 0.47942708  error -1.54e-06
  k = 7  f^(k)(0) = -1  coefficient -1/5040  T_7(1/2) = 0.47942553  error  5.37e-09
```

Line by line:

- `x = Fraction(1, 2)` is the exact number one half.
- `coefficient = Fraction(1, factorial(k))` is `1/k!`. `term = coefficient * x**k` is the k-th term at x=1/2. `total = total + term` is the running Taylor polynomial `T_k(1/2)`.
- `error = exp(0.5) - float(total)` is the measured error, true value minus approximation.
- For sine, `cycle = [0, 1, 0, -1]` holds the derivative values at 0, and `cycle[k % 4]` picks the right one: `%` is the remainder operator, so k=5 uses position 1.

Read the first block: `T_2(1/2) = 13/8` and `T_3(1/2) = 79/48`, the hand results. Each added term cuts the error by a factor between about 4.4 and 12.2 (the five ratios are `4.36`, `6.27`, `8.21`, `10.18` and `12.15`): `6.49e-01`, `1.49e-01`, `2.37e-02`, `2.89e-03`, `2.84e-04`, `2.34e-05`. Read the second block: the even-order rows add nothing (coefficient 0), so `T_2=T_1` and `T_4=T_3`. The error changes sign at each row that adds a nonzero term, k = 1, 3, 5, 7 (`−2.06e-02`, `2.59e-04`, `−1.54e-06`, `5.37e-09`), and each even row repeats the error of the row above it: the polynomials alternately overshoot and undershoot.

<!-- run:042-08 -->
```python
import sympy as sp

x = sp.symbols("x", positive=True)
f = sp.sqrt(x)
a = 4

T = 0
print(" k   f^(k)(4)   coefficient f^(k)(4)/k!")
for k in range(4):
    derivative_at_a = sp.diff(f, x, k).subs(x, a)
    coefficient = derivative_at_a / sp.factorial(k)
    T = T + coefficient * (x - a) ** k
    print(f" {k}   {str(derivative_at_a):>8}   {coefficient}")

print("T_3(x) =", T)
print("matching at 4:", [sp.diff(T, x, k).subs(x, a) == sp.diff(f, x, k).subs(x, a) for k in range(4)])
print("fourth derivative: T_3 gives", sp.diff(T, x, 4).subs(x, a), " f gives", sp.diff(f, x, 4).subs(x, a))
estimate = T.subs(x, 5)
print("T_3(5) =", estimate, "=", float(estimate), "  sqrt(5) =", float(sp.sqrt(5)))
```
<!-- out:042-08 -->
```text
 k   f^(k)(4)   coefficient f^(k)(4)/k!
 0          2   2
 1        1/4   1/4
 2      -1/32   -1/64
 3      3/256   1/512
T_3(x) = x/4 + (x - 4)**3/512 - (x - 4)**2/64 + 1
matching at 4: [True, True, True, True]
fourth derivative: T_3 gives 0  f gives -15/2048
T_3(5) = 1145/512 = 2.236328125   sqrt(5) = 2.23606797749979
```

Line by line:

- `x = sp.symbols("x", positive=True)` creates a symbol that SymPy treats as a positive number, which is the domain of the square root's derivatives.
- `sp.diff(f, x, k)` is the k-th derivative; with k=0 it returns f itself. `.subs(x, a)` substitutes the centre.
- `T = T + coefficient * (x - a) ** k` builds the polynomial one term per pass.
- The "matching" line differentiates the finished polynomial k times and compares with f's k-th derivative at the centre, for k=0, 1, 2, 3.

Read the output: the derivative values `2, 1/4, −1/32, 3/256` and coefficients `2, 1/4, −1/64, 1/512` are the hand results. The printed polynomial `x/4 + (x - 4)**3/512 - (x - 4)**2/64 + 1` looks different from the hand result `2+(x−4)/4−(x−4)²/64+(x−4)³/512` but is the same polynomial. SymPy combined the first two terms, `2+(x−4)/4=2+x/4−1=x/4+1`, and printed the terms in its own order. The hand form, in powers of `(x−4)`, is the one that shows the matching at the centre; the warning after snippet 042-21 is about using the centred coefficients with powers of x, not about rewriting a correct polynomial. All four matching checks print `True`. The fourth derivatives do not match (`0` against `−15/2048`): a degree-3 polynomial has no fourth derivative left, and that mismatch is where the error comes from. `T_3(5) = 1145/512 = 2.236328125` against `√5 = 2.2360679...`.

<!-- run:042-19 -->
```python
import sympy as sp

x = sp.symbols("x")
print("exp:    ", sp.series(sp.exp(x), x, 0, 4))
print("sin:    ", sp.series(sp.sin(x), x, 0, 6))
print("cos:    ", sp.series(sp.cos(x), x, 0, 5))
print("ln(1+x):", sp.series(sp.log(1 + x), x, 0, 4))
print("without the O term:", sp.series(sp.sin(x), x, 0, 6).removeO())
```
<!-- out:042-19 -->
```text
exp:     1 + x + x**2/2 + x**3/6 + O(x**4)
sin:     x - x**3/6 + x**5/120 + O(x**6)
cos:     1 - x**2/2 + x**4/24 + O(x**5)
ln(1+x): x - x**2/2 + x**3/3 + O(x**4)
without the O term: x**5/120 - x**3/6 + x
```

The call `sp.series(expression, x, x0, n)` expands `expression` about the centre `x0` and keeps the powers of `(x−x0)` below n; here every centre is 0. So `sp.series(sp.exp(x), x, 0, 4)` keeps the powers 0 to 3, a polynomial of degree at most 3, and marks the rest as `O(x**4)`. To get `T_n` ask for order `n+1`: the sine line asks for 6 and gets `T_5`. SymPy's `series` produces the same polynomials directly: `1 + x + x**2/2 + x**3/6` for exp and `x - x**3/6 + x**5/120` for sine. The last piece, `O(x**4)`, is SymPy's notation for "terms of order `x⁴` and higher have been left out"; `.removeO()` drops it. Use `series` to check a hand-built polynomial, not to replace building it.

**Picture.** Look at the left panel. The thick black curve is `sin x`. The dashed orange line is `T_1(x)=x`. The dash-dot green curve is `T_3`, the dotted red curve is `T_5`, and the purple dash-dot curve is `T_7`. All of them pass through the black dot at the centre with the same slope. Follow one of them outward: it stays on the black curve for a while and then leaves it for good, and each higher degree stays on longer. Now the right panel: the horizontal axis is x and the vertical axis is the absolute error on a logarithmic scale, so each step down a grid line is a factor of 100. Near the centre the error of `T_7` is below `10⁻¹²`; at x=6 every polynomial shown is wrong by more than 1. Conclude that a Taylor polynomial is a local model: excellent near its centre, and useless far enough away.

![Left: sine with its Taylor polynomials of degree one, three, five and seven about zero, each following sine over a wider range. Right: the absolute error of each polynomial on a logarithmic scale, tiny near zero and growing with distance](../../figures/042_taylor_build.png)

The **radius of convergence** of an infinite power series centred at a describes its range of convergence: the partial sums tend to a finite limit when `|x−a|<r` and fail to converge when `|x−a|>r`. At distance exactly r, each endpoint needs a separate check. Read it as "the distance from the centre within which the infinite series converges". It is not an accuracy guarantee for one finite Taylor polynomial. For the logarithm series about 0, r=1: x=0.5 lies inside and x=2 lies outside. The error-budget part below works through this example. See OpenStax, *Calculus Volume 2*, section 6.1 (source 7).

**Moving picture.** [Build a Taylor polynomial one term at a time](../../viz/pages/042_taylor_polynomials.html) Build the lesson’s polynomials for exp about a = 0, with x fixed at 0.5, and watch the error shrink. Then use ln(1 + x) at x = 2 to see the error grow as terms are added outside its convergence radius. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for degree and x, plus a function choice, 2 questions to answer before you look, and a Python program that prints the same numbers. Build T₂(0.5) and T₃(0.5) for exp by hand first.

**Common mistake.** Two slips with the formula.

<!-- run:042-21 -->
```python
import math

x = 0.1
right = 1 + x + x**2 / 2
no_factorial = 1 + x + x**2
print(f"exp(0.1)               = {math.exp(x):.6f}")
print(f"T_2 with x^2/2!        = {right:.6f}   error {math.exp(x) - right:.6f}")
print(f"without the factorial  = {no_factorial:.6f}   error {math.exp(x) - no_factorial:.6f}")

a = 4.0
t = 5.0
centred = 2 + (t - a) / 4 - (t - a) ** 2 / 64
not_centred = 2 + t / 4 - t**2 / 64
print(f"sqrt(5)                        = {math.sqrt(t):.6f}")
print(f"T_2 about 4 in powers of (x-4) = {centred:.6f}")
print(f"same coefficients, powers of x = {not_centred:.6f}")
```
<!-- out:042-21 -->
```text
exp(0.1)               = 1.105171
T_2 with x^2/2!        = 1.105000   error 0.000171
without the factorial  = 1.110000   error -0.004829
sqrt(5)                        = 2.236068
T_2 about 4 in powers of (x-4) = 2.234375
same coefficients, powers of x = 2.859375
```

First, leaving out the factorial: `1+x+x²` in place of `1+x+x²/2`. At x=0.1 the correct polynomial has error `0.000171`; the wrong one has error `−0.004829`, 28 times larger in size. Second, using the coefficients computed at the centre a=4 with powers of x in place of powers of `(x−4)`: the estimate of `√5` becomes `2.859375` in place of `2.234375`. Notice either slip by the matching test: differentiate your polynomial k times at the centre and compare with `f^(k)(a)`, as snippet 042-08 does.

**Why a researcher cares.** Every local argument about a loss function is a Taylor polynomial. The first-order polynomial `f(a)+f′(a)(x−a)` is the model behind gradient descent: move against the slope. The second-order polynomial adds curvature, and it is the model behind Newton's method, behind the learning-rate limit derived later in this lesson, and behind every statement about "sharp" and "flat" minima. The main tutorial introduces both models in [Math foundations 3, item 22](../../../tutorial/00_math_foundations_3_calculus_optimization.md). Taylor polynomials also explain approximations inside models and numerical code: for a small input, `sin x≈x`, `e^x≈1+x` and `ln(1+x)≈x`, each with an error of order `x²` or smaller. The research mistake to avoid is trusting the local model at a distance: a second-order model fitted at the current weights says little about the loss after a large step.

## Prove the Lagrange remainder with repeated Rolle

Fix x≠a and assume f has n+1 continuous derivatives on an interval containing the segment between a and x. This sufficient hypothesis makes every use of Rolle below valid. Let `R=f(x)−T_n(x)`, the error at this fixed x, and construct an auxiliary function of t:

```text
G(t)=f(t)−T_n(t)−R[(t−a)/(x−a)]^(n+1).
```

We chose the correction so that G(a)=G(x)=0. The derivative-matching property also gives `G′(a)=...=G^(n)(a)=0`: the added power has a zero of order n+1 at a, so its first n derivatives vanish there.

For x>a, Rolle gives a zero of G′ between a and x. If n≥1, G′ also vanishes at a, so applying Rolle again gives a zero of G″ between those two points. Continue through n+1 applications to obtain `G^(n+1)(ξ)=0` at some ξ strictly between a and x. For x<a the same nested-interval argument runs in the reversed order. For n=0, the first application already completes the argument.

The derivative of order n+1 of T_n is zero. Differentiating the correction n+1 times gives `R(n+1)!/(x−a)^(n+1)`. Thus

```text
0=f^(n+1)(ξ)−R(n+1)!/(x−a)^(n+1),
R=f^(n+1)(ξ)(x−a)^(n+1)/(n+1)!.
```

This is **Taylor's theorem with Lagrange remainder**. The unknown ξ depends on f, a, x, and n. It need not be a chosen sampling point. At x=a the error is zero directly; the proof's division by x−a is unnecessary there.

### Step by step: the Lagrange remainder and the repeated-Rolle proof

The previous section built `T_n`. This one answers the question it left open: how far is `T_n(x)` from `f(x)`? The answer is an exact formula for the error in terms of the next derivative, at an unknown point between the centre and x.

**Say it aloud.** ξ is the Greek letter xi, pronounced "ksee" (or "zai"). Read `R=f(x)−T_n(x)` as "R is the error at x: the true value minus the Taylor polynomial". Read `R=f^(n+1)(ξ)(x−a)^(n+1)/(n+1)!` as "the error equals the n-plus-first derivative of f at xi, times the quantity x minus a, to the power n plus one, all over n plus one factorial". By meaning: "the error looks exactly like the next term of the Taylor polynomial, with one change: its derivative is evaluated at some unknown point xi between a and x, not at a". Say "at some xi between a and x". Do not say "at x", and do not say "at a".

**How to think about it.**

1. *What kind of statement?* An equality, and an existence statement: for the given f, a, x and n there exists a ξ strictly between a and x that makes the equality true.
2. *What is fixed?* f, the centre a, the degree n and the point x are all fixed before the proof starts. R is then one fixed number. The proof introduces a new variable t that runs between a and x.
3. *What is the smallest case?* n=0. Then `T_0(x)=f(a)` and the formula reads `f(x)−f(a)=f′(ξ)(x−a)`. That is the mean value theorem. Taylor's theorem is the mean value theorem carried to higher order.
4. *What is the plan of the proof?* Build a function G of t that is zero at t=a and at t=x, and whose first n derivatives are also zero at a. Rolle's theorem then produces a zero of `G′`, then of `G″`, and so on, n+1 times. The last zero is ξ.
5. *What would break it?* f without n+1 derivatives on the segment. The proof differentiates G that many times and applies Rolle each time.
6. *What is it not saying?* It does not tell you ξ. As with the mean value theorem, the formula is used through a bound on `f^(n+1)` over the whole segment.

**By hand, every step.** The proof for a general n, with x>a. *To show:* `R=f^(n+1)(ξ)(x−a)^(n+1)/(n+1)!` for some ξ in `(a,x)`. *May assume:* f has n+1 continuous derivatives on an interval containing `[a,x]`.

1. Define `G(t)=f(t)−T_n(t)−R·w(t)^(n+1)`, where `w(t)=(t−a)/(x−a)`. (w runs from 0 at t=a to 1 at t=x. Division by `x−a` is allowed because x≠a.)
2. `G(x)=f(x)−T_n(x)−R·1=R−R=0`. (At t=x, w=1, and `f(x)−T_n(x)` is R by definition. This is why the correction term was chosen with the factor R.)
3. `G(a)=f(a)−T_n(a)−R·0=0`. (`T_n(a)=f(a)`: value matching. At t=a, w=0.)
4. For k=1,...,n: `G^(k)(a)=f^(k)(a)−T_n^(k)(a)−R·[k-th derivative of w^(n+1) at a]=0−0=0`. (Derivative matching from the previous section makes the first two terms cancel. The k-th derivative of `w^(n+1)` still contains the factor `w^(n+1−k)` with a positive exponent, and w=0 at a.)
5. G is continuous on `[a,x]` and differentiable on `(a,x)`, with `G(a)=G(x)=0`. Rolle's theorem gives a point `c_1` in `(a,x)` with `G′(c_1)=0`. (First use of Rolle.)
6. If n≥1: `G′(a)=0` by step 4 and `G′(c_1)=0` by step 5. Rolle's theorem on `[a,c_1]`, applied to `G′`, gives `c_2` in `(a,c_1)` with `G″(c_2)=0`. (Second use.)
7. Continue. Each time, the new derivative is zero at a (step 4) and at the point found one use earlier, so Rolle gives a zero of the next derivative strictly between them. After n+1 uses there is a point ξ in `(a,x)` with `G^(n+1)(ξ)=0`. (The intervals are nested: `a<ξ<c_n<...<c_1<x`.)
8. Compute `G^(n+1)(t)`. The polynomial `T_n` has degree at most n, so its derivative of order n+1 is 0. The term `R·w^(n+1)=R(t−a)^(n+1)/(x−a)^(n+1)` has derivative of order n+1 equal to `R(n+1)!/(x−a)^(n+1)`, a constant. (The power `(t−a)^(n+1)` differentiated n+1 times gives `(n+1)!`, as in Idea 2 of the previous part.)
9. So `G^(n+1)(t)=f^(n+1)(t)−R(n+1)!/(x−a)^(n+1)`. Put t=ξ and use step 7: `0=f^(n+1)(ξ)−R(n+1)!/(x−a)^(n+1)`.
10. Solve for R: add the second term to both sides, then multiply by `(x−a)^(n+1)/(n+1)!`. `R=f^(n+1)(ξ)(x−a)^(n+1)/(n+1)!`.

For x<a the same steps run on `[x,a]`, with the nested intervals closing toward a from the other side.

Now the smallest interesting case with numbers: `f=exp`, a=0, x=1, n=1.

1. `T_1(1)=1+1=2`, so `R=e−2≈0.718282`. (Tangent line of exp at 0, evaluated at 1.)
2. The formula says `R=f″(ξ)(1−0)²/2!=e^ξ/2` for some ξ in (0, 1). (Every derivative of exp is exp.)
3. Solve: `e^ξ=2R≈1.436564`, so `ξ=ln(1.436564)≈0.3623`. It is between 0 and 1, as promised.

For exp the point ξ can be found because the equation `e^ξ=...` can be solved. For most functions it cannot, and it does not need to be.

**In Python, line by line.** The case `f=exp`, a=0, x=1, n=2, where Rolle is used three times. The snippet writes out G and its three derivatives and finds each zero by bisection.

<!-- run:042-09 -->
```python
import math

a, x, n = 0.0, 1.0, 2

def T(t):
    return 1 + t + t * t / 2

R = math.exp(x) - T(x)
print("R = f(x) - T_2(x) =", round(R, 6))

def G(t, order):
    w = (t - a) / (x - a)
    if order == 0:
        return math.exp(t) - T(t) - R * w**3
    if order == 1:
        return math.exp(t) - (1 + t) - 3 * R * w**2
    if order == 2:
        return math.exp(t) - 1 - 6 * R * w
    return math.exp(t) - 6 * R

def zero_between(order, low, high):
    sign_low = G(low, order) > 0
    for _ in range(80):
        middle = (low + high) / 2
        if (G(middle, order) > 0) == sign_low:
            low = middle
        else:
            high = middle
    return (low + high) / 2

print("G(a) =", G(a, 0), "  G(x) =", round(G(x, 0), 15), "  G'(a) =", G(a, 1), "  G''(a) =", G(a, 2))
c1 = zero_between(1, 0.2, x)
c2 = zero_between(2, 0.2, c1)
xi = zero_between(3, 0.0, c2)
print(f"Rolle 1: G'  = 0 at c1 = {c1:.6f}  (between a = 0 and x = 1)")
print(f"Rolle 2: G'' = 0 at c2 = {c2:.6f}  (between a = 0 and c1)")
print(f"Rolle 3: G''' = 0 at xi = {xi:.6f}  (between a = 0 and c2)")
print("check: f'''(xi) (x-a)^3 / 3! =", round(math.exp(xi) * (x - a) ** 3 / 6, 6), "  R =", round(R, 6))
print("xi from the formula ln(6R) =", round(math.log(6 * R), 6))
```
<!-- out:042-09 -->
```text
R = f(x) - T_2(x) = 0.218282
G(a) = 0.0   G(x) = 0.0   G'(a) = 0.0   G''(a) = 0.0
Rolle 1: G'  = 0 at c1 = 0.759738  (between a = 0 and x = 1)
Rolle 2: G'' = 0 at c2 = 0.517329  (between a = 0 and c1)
Rolle 3: G''' = 0 at xi = 0.269791  (between a = 0 and c2)
check: f'''(xi) (x-a)^3 / 3! = 0.218282   R = 0.218282
xi from the formula ln(6R) = 0.269791
```

Line by line:

- `T(t)` is `T_2(t)=1+t+t²/2`. `R = math.exp(x) - T(x)` is the error at x=1: `e−2.5`.
- `G(t, order)` returns G or one of its derivatives. With `w=t` (because a=0 and x=1): `G=e^t−T(t)−R t³`; `G′=e^t−(1+t)−3R t²`; `G″=e^t−1−6R t`; `G‴=e^t−6R`. Each line is the derivative of the one before.
- `zero_between(order, low, high)` is a bisection: it records the sign at `low` and attempts to halve the interval, keeping the half on which the sign changes. As in snippet 042-03, float rounding can eventually stop the endpoints changing.
- The search for `c1` starts at 0.2, not at 0, because `G′` is also zero at 0 and the bisection needs a sign change; `G′` is negative immediately to the right of 0 and positive at 1.

Read the output. `G(a)`, `G(x)`, `G′(a)` and `G″(a)` are all 0: steps 2, 3 and 4. Then `c1 = 0.759738`, `c2 = 0.517329` and `xi = 0.269791`, each one closer to a than the one before: the nested intervals of step 7. The check line shows `f‴(ξ)(x−a)³/3! = 0.218282`, equal to R. The last line recovers the same ξ from the formula, `ln(6R) = 0.269791`.

**Picture.** Four stacked panels share the horizontal axis t from the centre a=0 to the point x=1. The top panel is G: it starts at 0, dips, and returns to 0 at x; the black dots are its two zeros. The second panel is `G′`: zero at a, and zero again at `c1=0.760`, the point where G was at its lowest. The third is `G″`: zero at a and at `c2=0.517`, between a and `c1`. The bottom panel is `G‴`: it crosses zero once, at `ξ=0.270`, between a and `c2`. The shaded band in each of the first three panels is the interval on which Rolle's theorem was applied to produce the next zero. Conclude that each use of Rolle moves one derivative up and produces a zero closer to the centre, and that the zeros at a (the matching conditions) are what keep the chain going.

![Four stacked plots for exp with n equal to two. G, G prime and G double prime vanish at the centre and again at 1, 0.760 and 0.517 respectively. G triple prime is negative at the centre and crosses zero at xi equal to 0.270](../../figures/042_repeated_rolle.png)

**Common mistake.** Evaluating the remainder's derivative at the centre, that is, writing the error as `f^(n+1)(a)(x−a)^(n+1)/(n+1)!`. That is the next Taylor term, and it is a different number. For exp with a=0, x=1, n=2 it gives `1/6≈0.166667`, while the true error is `0.218282`, which corresponds to `ξ=0.27`. Notice the mistake by computing the actual error once. The repair is to bound `f^(n+1)` over the whole segment, which is the subject of the next section.

**Why a researcher cares.** The remainder formula is what turns "a Taylor model is roughly right near the centre" into a statement with a number in it. Optimization theory uses the n=1 case constantly: `f(x)=f(a)+f′(a)(x−a)+f″(ξ)(x−a)²/2`, exactly, for some ξ in between. If the second derivative is at most L on the segment, the loss after a step is at most the linear prediction plus `L(x−a)²/2`. That one line is the one-variable form of the descent lemma in the main tutorial's [Math foundations 3, item 23](../../../tutorial/00_math_foundations_3_calculus_optimization.md), and the next part uses it to derive the learning-rate threshold below which gradient descent on a quadratic converges. Without the remainder term, a "second-order approximation" is an unsupported guess; with it, the approximation comes with its own error bar.

## Turn the theorem into an explicit error budget

If `|f^(n+1)(t)|≤M` throughout the segment, the remainder obeys

```text
|f(x)−T_n(x)|≤M|x−a|^(n+1)/(n+1)!.
```

This is a domain-specific guarantee, not merely a report that a numerical difference looked small. To approximate exp(0.1), use `T_2(0.1)=1.105`. The third derivative is exp(t). For 0≤t≤0.1, the exponential series is bounded by `Σ t^k=1/(1−t)≤10/9<2`, so M=2 is a valid simple bound. The error is at most `2(0.1)³/6=1/3000`. The third derivative and positive displacement also make the remainder positive.

Predict the output, then compare the numerical observation with the proven bound:

```python
import math

x = 0.1
polynomial = 1 + x + x**2 / 2
observed_error = math.exp(x) - polynomial
bound = 2 * x**3 / 6
print(round(polynomial, 6))
print(round(observed_error, 6))
print(round(bound, 6))
print(abs(observed_error) <= bound)
```

Expect `1.105`, `0.000171`, `0.000333`, and `True`. The numerical result illustrates one input; the exact derivative bound supplies the mathematical guarantee. Rounded displayed endpoints should not be substituted for a rigorous outward error interval without accounting for their own rounding.

For sin x near zero, `T_4(x)=T_3(x)=x−x³/6` because the fourth coefficient is zero. Applying the theorem at order four, whose fifth derivative is cos, gives error at most `|x|⁵/120`. At x=0.2 this is `1/375000`, approximately 0.000002667. Applying only the order-three theorem would give the weaker fourth-order bound; the vanished coefficient justifies using the higher theorem for the same polynomial.

### Step by step: an error budget, measured against the bound, and what it says about one gradient step

The remainder formula contains an unknown point ξ. This part shows how to get a usable number out of it anyway, measures real errors against that number, shows where the bound stops being useful, and then applies the same reasoning to one step of gradient descent.

#### Idea 1: from the formula to a bound

**Say it aloud.** Read `|f(x)−T_n(x)| ≤ M|x−a|^(n+1)/(n+1)!` as "the absolute error of the degree-n Taylor polynomial at x is at most M times the distance from the centre to the n plus one, over n plus one factorial". Say what M is every time: "M is a number that the absolute value of the n-plus-first derivative never exceeds anywhere between a and x". Keep four phrases apart: the **Taylor polynomial** (the approximation), the **remainder** (the true error, usually unknown), the **bound** (a proved ceiling for the size of the remainder), and the **observed error** (what a computer measured at one input).

**How to think about it.**

1. *What kind of statement?* An inequality that holds for every x in the stated range. It is a guarantee, proved before any number is computed.
2. *Where does it come from?* Take absolute values in the remainder formula, and replace the unknown `|f^(n+1)(ξ)|` by its ceiling M. That replacement is legitimate because ξ lies between a and x and M covers that whole segment.
3. *What are the three ingredients?* The size of the next derivative (M), the distance from the centre (`|x−a|`), and the degree (through the power n+1 and the factorial).
4. *What is allowed for M?* Any valid ceiling. A cruder M is still correct; it only gives a weaker guarantee. An M that is too small makes the "guarantee" false.
5. *What is it not saying?* It does not say the error equals the bound. It does not say the error shrinks as n grows: that depends on how M changes with n.

**By hand, every step.** Three budgets.

The section's first example: `exp(0.1)` with `T_2` about 0.

1. `T_2(0.1)=1+0.1+0.1²/2=1+0.1+0.005=1.105`. (Coefficients `1, 1, 1/2`.)
2. n=2, so the derivative needed is the third, and it is `e^t`. (Every derivative of exp is exp.)
3. Ceiling for `e^t` on `0≤t≤0.1`, in four small steps. (a) `e^t=Σ_(k=0)^∞ t^k/k!` (the series of lesson 041). (b) For t≥0 every term satisfies `t^k/k!≤t^k`, because `k!≥1` and dividing a nonnegative number by a number at least 1 does not make it larger. (c) So `e^t≤Σ_(k=0)^∞ t^k=1/(1−t)`, the geometric sum with first term 1 and ratio t, valid because `0≤t<1`. (d) `t≤0.1` gives `1−t≥0.9`, and taking reciprocals of positive numbers reverses the inequality: `1/(1−t)≤1/0.9=10/9`. So `e^t≤10/9<2`. Take `M=2`.
4. Bound: `M|x−a|³/3!=2·(0.1)³/6=2·0.001/6=0.002/6=1/3000≈0.000333`.
5. Sign of the error: `e^ξ>0` and `(0.1)³>0`, so the remainder is positive: the polynomial underestimates.
6. Conclusion: `1.105<exp(0.1)≤1.105+1/3000=1.1053333…<1.105334`. The true value is `1.105171`. Keep the fraction, or round the upper end up: writing `1.105+0.000333=1.105333` would round the bound down, below the proved `1/3000=0.0003333…`, and claim a tighter interval than the theorem gives (the warning after the section's code).

The section's second example: `sin(0.2)` with `T_4=T_3=x−x³/6`.

1. `T_3(0.2)=0.2−0.008/6=0.2−1/750≈0.2−0.001333=0.198667` (six decimals kept; exactly `149/750=0.198666…`).
2. Use n=4, because the polynomial is also `T_4`. The fifth derivative of sine is cosine, and `|cos t|≤1`. Take `M=1`.
3. Bound: `1·(0.2)⁵/5!=0.00032/120=1/375000≈0.000002667`.
4. Had n=3 been used, the bound would be `(0.2)⁴/4!=0.0016/24≈0.0000667`, twenty-five times weaker, for the same polynomial.

A third, at a larger distance: `e=exp(1)` with `T_n` about 0.

1. The derivative of order n+1 is `e^t`, and on `0≤t≤1` it is at most `e<3`. Take `M=3` for every n. (`e<3` is proved in lesson 041 from the series.)
2. Bound: `3·1^(n+1)/(n+1)!=3/(n+1)!`.
3. For n=2: `3/3!=3/6=0.5`. For n=4: `3/5!=3/120=0.025`. For n=8: `3/9!=3/362880≈0.00000827`.

**In Python, line by line.**

<!-- run:042-10 -->
```python
import math
from fractions import Fraction

print("exp at x = 1, with M = 3 as a bound for e^t on [0, 1]")
print(" n    T_n(1)        |error|        bound 3/(n+1)!    error <= bound")
total = Fraction(0)
for n in range(9):
    total = total + Fraction(1, math.factorial(n))
    error = abs(math.e - float(total))
    bound = 3 / math.factorial(n + 1)
    print(f" {n}   {float(total):.8f}   {error:.3e}      {bound:.3e}         {error <= bound}")

print()
print("the lesson's two examples")
x = 0.1
print("exp, T_2(0.1):", round(1 + x + x**2 / 2, 6), " error", round(math.exp(x) - (1 + x + x**2 / 2), 6),
      " bound 2(0.1)^3/6 =", Fraction(2, 6) * Fraction(1, 10) ** 3)
x = 0.2
print("sin, T_4(0.2):", round(x - x**3 / 6, 9), " error", f"{math.sin(x) - (x - x**3 / 6):.3e}",
      " bound (0.2)^5/120 =", Fraction(1, 5) ** 5 / 120, "=", f"{0.2**5 / 120:.3e}")
```
<!-- out:042-10 -->
```text
exp at x = 1, with M = 3 as a bound for e^t on [0, 1]
 n    T_n(1)        |error|        bound 3/(n+1)!    error <= bound
 0   1.00000000   1.718e+00      3.000e+00         True
 1   2.00000000   7.183e-01      1.500e+00         True
 2   2.50000000   2.183e-01      5.000e-01         True
 3   2.66666667   5.162e-02      1.250e-01         True
 4   2.70833333   9.948e-03      2.500e-02         True
 5   2.71666667   1.615e-03      4.167e-03         True
 6   2.71805556   2.263e-04      5.952e-04         True
 7   2.71825397   2.786e-05      7.440e-05         True
 8   2.71827877   3.059e-06      8.267e-06         True

the lesson's two examples
exp, T_2(0.1): 1.105  error 0.000171  bound 2(0.1)^3/6 = 1/3000
sin, T_4(0.2): 0.198666667  error 2.664e-06  bound (0.2)^5/120 = 1/375000 = 2.667e-06
```

Line by line:

- `total = total + Fraction(1, math.factorial(n))` adds the term `1/n!`, so after the n-th pass `total` is `T_n(1)` as an exact fraction.
- `error = abs(math.e - float(total))` is the observed error. `bound = 3 / math.factorial(n + 1)` is the guarantee.
- `error <= bound` is the comparison, printed as `True` or `False`.
- The last two prints redo the section's two examples; `Fraction(2, 6) * Fraction(1, 10) ** 3` computes the bound exactly as `1/3000`.

Read the table. In every row the observed error is below the bound: for n=2, `2.183e-01` against `5.000e-01`; for n=8, `3.059e-06` against `8.267e-06`. The bound is larger than the error by a factor between 1.7 and 2.8. That factor is the price of replacing the unknown `e^ξ` by its ceiling 3: the true `e^ξ` is somewhere between 1 and e. The last two lines reproduce the section's numbers: error `0.000171` under the bound `1/3000`, and error `2.664e-06` under `2.667e-06`. In the sine example the bound is almost exactly attained, because near 0 the fifth derivative `cos ξ` is almost exactly its ceiling 1.

**Picture.** Left panel: both axes are logarithmic. The horizontal axis is x, the distance from the centre 0; the vertical axis is the error of `T_n(x)` for exp. Each colour is one degree: n=1 (orange squares), n=2 (green circles), n=4 (purple triangles). The solid line is the measured error and the dashed line of the same colour is the bound with M=3. Every solid line lies below its dashed line. On logarithmic axes the fixed-M bound is a straight line of slope n+1. For n=4, halving the distance divides that bound by `2⁵=32`. The actual error approaches this scaling as x tends to 0; it is not an exact power law. For example, the actual errors at x=1 and x=0.5 are about `0.009948495126` and `0.000283770700`, a ratio of about `35.0582`. Right panel: x is fixed at 1 and the horizontal axis is the degree n. The measured error (blue circles) and the bound `3/(n+1)!` (red squares) fall together, the bound always above. Conclude that the bound is a ceiling and a good predictor of the rate, not the error itself.

![Left: measured Taylor errors for exp at degrees one, two and four as solid lines on logarithmic axes, each below its dashed bound. The bounds have slopes two, three and five; the actual errors approach those slopes near zero. Right: at x equal to one, the measured error and the bound three over n plus one factorial both falling as the degree grows from zero to twelve](../../figures/042_error_vs_bound.png)

**Common mistake.** Reading a Taylor polynomial far from its centre, or beyond the range where the series converges at all.

<!-- run:042-11 -->
```python
import math

x = 4.0
T3 = x - x**3 / 6
print(f"sin(4) = {math.sin(x):.4f}   T_3(4) = {T3:.4f}   error = {abs(math.sin(x) - T3):.4f}   bound 4^5/120 = {x**5 / 120:.4f}")

print()
print("ln(1+x) about 0 has T_n(x) = x - x^2/2 + x^3/3 - ... ; evaluate at x = 2, where ln 3 =", round(math.log(3), 4))
total = 0.0
for n in range(1, 13):
    total = total + (-1) ** (n + 1) * 2.0**n / n
    if n in (1, 2, 4, 8, 12):
        print(f"  n = {n:2d}   T_n(2) = {total:10.4f}   error = {abs(math.log(3) - total):9.4f}")

total = 0.0
for n in range(1, 13):
    total = total + (-1) ** (n + 1) * 0.5**n / n
print(f"at x = 0.5 the same 12 terms give {total:.6f}; ln 1.5 = {math.log(1.5):.6f}")
```
<!-- out:042-11 -->
```text
sin(4) = -0.7568   T_3(4) = -6.6667   error = 5.9099   bound 4^5/120 = 8.5333

ln(1+x) about 0 has T_n(x) = x - x^2/2 + x^3/3 - ... ; evaluate at x = 2, where ln 3 = 1.0986
  n =  1   T_n(2) =     2.0000   error =    0.9014
  n =  2   T_n(2) =     0.0000   error =    1.0986
  n =  4   T_n(2) =    -1.3333   error =    2.4319
  n =  8   T_n(2) =   -19.3143   error =   20.4129
  n = 12   T_n(2) =  -219.9769   error =  221.0755
at x = 0.5 the same 12 terms give 0.405459; ln 1.5 = 0.405465
```

First line: `sin(4)≈−0.7568` and `T_3(4)=4−64/6=−20/3≈−6.6667`. The bound `4⁵/120=1024/120≈8.5333` is true and useless: it permits an error larger than any value sine can take. A bound is only as good as its three ingredients, and here the distance 4 is too large for degree 3. Second block: for `ln(1+x)` at x=2, adding terms makes the error grow, from `0.9014` with one term to `221.0755` with twelve. At x=0.5 the same twelve terms give `T_12(0.5)≈0.405458691970`, while `ln(1.5)≈0.405465108108`. The absolute error is about `6.41614×10⁻⁶`; printing six decimal places does not mean six-place accuracy. Notice the mistake by computing the bound before trusting the polynomial; the repair is a nearer centre, a smaller distance, or a different method.

The derivative ceiling for the logarithm needs its own calculation.

1. For `f(t)=ln(1+t)`, start with `f′(t)=1/(1+t)`. Repeated use of the power rule gives `f^(n+1)(t)=(−1)^n n!/(1+t)^(n+1)`: each differentiation multiplies by the negative exponent and lowers that exponent by one.
2. On `[0,2]`, the denominator is at least 1, with equality at t=0. Therefore `|f^(n+1)(t)|≤n!`, and `M=n!` is a valid ceiling.
3. At x=2, the bound is `n!·2^(n+1)/(n+1)!=2^(n+1)/(n+1)`, since `(n+1)!=(n+1)n!`. This bound grows with n. That alone does not prove the error grows; the table measures that growth for its listed degrees. The infinite series cannot converge there because its terms `2^k/k` do not tend to zero: consecutive magnitudes have ratio `2k/(k+1)`, at least `4/3` for k≥2.

**Why a researcher cares.** An error bound is what separates "the approximation looked fine on the inputs I tried" from "the approximation is within this tolerance on this range". Numerical libraries choose the degree of their internal polynomial approximations from bounds of this kind, and a finite-difference gradient check has a truncation error of exactly this form (Problem 6 below). In research writing the same distinction appears as the difference between an observed result on a test set and a guarantee. Both are worth reporting; they are different kinds of claim, and the snippet above prints both columns for that reason.

#### Idea 2: the same budget for one step of gradient descent

**Gradient descent** on a function f of one variable repeats the update `x_new = x − η f′(x)`. The positive number η is the **learning rate**: it scales how far each step moves. η is the Greek letter eta, pronounced "AY-tuh". The question: how large can η be before the steps stop lowering f? The answer comes from the n=1 case of Taylor's theorem.

**Say it aloud.** Read `x_new = x − η g` with `g=f′(x)` as "the new point is the old point minus eta times the slope". Read `f(x_new) = f(x) − η g² + (η²/2) f″(ξ) g²` as "the new loss equals the old loss, minus eta times the slope squared, plus eta squared over two times the second derivative at xi times the slope squared". By meaning: "the tangent line predicts a decrease of eta g squared; positive curvature at xi raises the loss relative to that prediction, while negative curvature lowers it further".

**How to think about it.**

1. *What kind of statement?* An exact equality from Taylor's theorem with n=1, centre x and evaluation point `x_new`, for some ξ between them. It is not an approximation.
2. *What competes?* The negative term `−ηg²` competes with a remainder whose sign is the sign of `f″(ξ)`. For the positive-curvature quadratic below, that remainder is positive and eventually dominates as η grows. For a general f, ξ changes with the step and the remainder need not be positive. For example, `f(x)=−x²` at x=1 has g=−2 and `x_new=1+2η`; its loss change is `−(1+2η)²+1=−4η−4η²<0` for every η>0.
3. *What is the smallest example?* A **quadratic** `f(x)=(λ/2)x²` with λ>0 (λ is the Greek letter lambda). Its second derivative is the constant λ, so `f″(ξ)=λ` whatever ξ is, and the second-order Taylor polynomial is the function itself.
4. *What is it not saying?* For a function that is not a quadratic, a positive upper bound L on curvature along the whole step gives a guarantee in one direction: `0<η<2/L` lowers the loss when g≠0. It does not say that a larger η must fail.

**By hand, every step.**

1. Taylor's theorem with n=1 about the centre x, evaluated at `x_new`: `f(x_new)=f(x)+f′(x)(x_new−x)+f″(ξ)(x_new−x)²/2` for some ξ between x and `x_new`. (Lagrange remainder with n=1; needs two continuous derivatives.)
2. Substitute the step `x_new−x=−ηg`: `f(x_new)=f(x)+g(−ηg)+f″(ξ)(−ηg)²/2`.
3. Simplify: `g(−ηg)=−ηg²` and `(−ηg)²=η²g²`. So `f(x_new)=f(x)−ηg²+(η²/2)f″(ξ)g²`.
4. Factor out `ηg²`: `f(x_new)−f(x)=−ηg²[1−ηf″(ξ)/2]`.
5. Assume g≠0 and η>0, so `ηg²>0`. The change is negative exactly when the bracket is positive: `1−ηf″(ξ)/2>0`, that is `ηf″(ξ)<2`.
6. For the quadratic, `f″(ξ)=λ`. The loss falls exactly when `ηλ<2`, that is `η<2/λ`. At `η=2/λ` the loss is unchanged. Above it the loss rises.
7. For a general f with `f″(t)≤L` on the segment (L>0): the bracket is at least `1−ηL/2`, so `f(x_new)≤f(x)−ηg²(1−ηL/2)`, and every `η<2/L` lowers the loss.

The same threshold from the iterates of the quadratic.

1. `f′(x)=λx`. So `x_new=x−ηλx=(1−ηλ)x`. (Factor out x.)
2. Each step multiplies x by the same factor `1−ηλ`. After k steps, `x_k=(1−ηλ)^k x_0`.
3. The powers shrink to 0 exactly when `|1−ηλ|<1`, that is `−1<1−ηλ<1`.
4. The right inequality `1−ηλ<1` says `ηλ>0`. The left inequality `−1<1−ηλ` says `ηλ<2`. Together: `0<η<2/λ`.

With numbers: λ=100, so `f(x)=50x²` and the threshold is `2/100=0.02`. Start at x=1, where the loss is 50 and the slope is g=100.

1. η=0.019: change `=−0.019·100²·[1−0.019·100/2]=−190·[1−0.95]=−190·0.05=−9.5`. New loss `50−9.5=40.5`. Factor `1−1.9=−0.9`.
2. η=0.02: bracket `1−1=0`. Change 0. Factor −1: the point jumps between 1 and −1 for ever.
3. η=0.021: change `=−210·[1−1.05]=−210·(−0.05)=+10.5`. New loss 60.5. Factor −1.1: each step is 10% farther from the minimum.

**In Python, line by line.**

<!-- run:042-13 -->
```python
curvature = 100.0

def loss(x):
    return 0.5 * curvature * x * x

def slope(x):
    return curvature * x

print("f(x) = 50 x^2, f''(x) = 100 everywhere; threshold 2 / f'' =", 2 / curvature)
print("   eta    factor 1-eta*100    x_1       x_2       x_3      x_20        loss_20")
for eta in [0.005, 0.01, 0.015, 0.019, 0.02, 0.021]:
    x = 1.0
    path = [x]
    for _ in range(20):
        x = x - eta * slope(x)
        path.append(x)
    print(f"  {eta:.3f}      {1 - eta * curvature:6.2f}        {path[1]:7.3f}   {path[2]:7.3f}   {path[3]:7.3f}   {path[20]:9.2e}   {loss(path[20]):9.2e}")
```
<!-- out:042-13 -->
```text
f(x) = 50 x^2, f''(x) = 100 everywhere; threshold 2 / f'' = 0.02
   eta    factor 1-eta*100    x_1       x_2       x_3      x_20        loss_20
  0.005        0.50          0.500     0.250     0.125    9.54e-07    4.55e-11
  0.010        0.00          0.000     0.000     0.000    0.00e+00    0.00e+00
  0.015       -0.50         -0.500     0.250    -0.125    9.54e-07    4.55e-11
  0.019       -0.90         -0.900     0.810    -0.729    1.22e-01    7.39e-01
  0.020       -1.00         -1.000     1.000    -1.000    1.00e+00    5.00e+01
  0.021       -1.10         -1.100     1.210    -1.331    6.73e+00    2.26e+03
```

Line by line:

- `loss` and `slope` are `f(x)=50x²` and `f′(x)=100x`.
- The inner loop applies the update 20 times and stores every iterate in `path`.
- `1 - eta * curvature` is the factor predicted by hand.

Read the rows. The factor column is `0.50, 0.00, −0.50, −0.90, −1.00, −1.10`. A positive factor approaches the minimum from one side; a negative factor jumps across it every step (the sign of `x_1, x_2, x_3` alternates). At `η=0.019` the size still shrinks (`x_20=1.22e-01`). At `η=0.020` it stays at 1 and the loss stays at 50. At `η=0.021` it has grown to `6.73` and the loss to `2.26e+03`. The rate `η=0.01=1/λ` reaches the minimum in one step.

<!-- run:042-14 -->
```python
curvature = 100.0

def loss(x):
    return 0.5 * curvature * x * x

x = 1.0
g = curvature * x
print("at x = 1: loss =", loss(x), " slope g =", g, " second derivative =", curvature)
print("   eta    first-order model   second-order model   actual new loss   change")
for eta in [0.005, 0.01, 0.019, 0.02, 0.021]:
    step = -eta * g
    first_order = loss(x) + g * step
    second_order = first_order + 0.5 * curvature * step * step
    actual = loss(x + step)
    print(f"  {eta:.3f}     {first_order:10.2f}         {second_order:10.2f}         {actual:10.2f}     {actual - loss(x):8.2f}")
```
<!-- out:042-14 -->
```text
at x = 1: loss = 50.0  slope g = 100.0  second derivative = 100.0
   eta    first-order model   second-order model   actual new loss   change
  0.005           0.00              12.50              12.50       -37.50
  0.010         -50.00               0.00               0.00       -50.00
  0.019        -140.00              40.50              40.50        -9.50
  0.020        -150.00              50.00              50.00         0.00
  0.021        -160.00              60.50              60.50        10.50
```

Line by line:

- `first_order = loss(x) + g * step` is the tangent-line prediction of the new loss.
- `second_order = first_order + 0.5 * curvature * step * step` adds the curvature term.
- `actual = loss(x + step)` is the loss really obtained.

Read the columns. The first-order model predicts a decrease for every η, and it predicts impossible negative losses (`−140`, `−150`, `−160`): it cannot see overshoot. The second-order model equals the actual new loss in every row, because f is a quadratic. The change column reads `−37.50, −50.00, −9.50, 0.00, 10.50`: negative below 0.02, zero at it, positive above it. These are the hand results.

**Picture.** Left panel: the black curve is the loss `50x²`. Each coloured path shows the first six steps from x=1 for one learning rate, with a marker at each iterate drawn on the curve. The blue path (factor +0.5) walks down one side. The green dashed path (factor −0.5) and the orange path (factor −0.9) jump from side to side while getting lower. The grey path (factor −1) jumps between two points at the same height. The red path (factor −1.1) jumps from side to side and climbs. Right panel: the horizontal axis is the step number and the vertical axis is `|x_k|` on a logarithmic scale, where a constant factor per step is a straight line. Lines for η below 0.02 slope down, the line for 0.02 is level, and the line for 0.021 slopes up. The blue and green lines coincide because the factors +0.5 and −0.5 have the same size. Conclude that the threshold `2/λ` is where the size of the factor passes 1.

![Left: the parabola fifty x squared with gradient-descent paths for five learning rates, the paths with negative factors jumping across the minimum and the path for 0.021 climbing. Right: the distance from the minimum against the step number on a logarithmic scale, falling for rates below 0.02, level at 0.02 and rising at 0.021](../../figures/042_learning_rate.png)

**Common mistake.** Reasoning from the first-order model alone: "the gradient points downhill, so a bigger step goes further downhill". The first-order column above shows where that leads. Notice the mistake when a loss rises immediately after a learning-rate increase. The repair is to remember the second term: the tangent-line decrease is `ηg²`. For this positive-curvature quadratic the remainder `(η²/2)λg²` is a cost; for a general function its sign depends on `f″(ξ)`.

**Why a researcher cares.** This is the smallest complete model of a diverging training run. The main tutorial's [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) uses it on a two-variable quadratic with curvatures 1 and 100. Its words: along a direction with curvature λ, one step "multiplies the coordinate by `(1−ηλ)`", and plain gradient descent is stable only if `ηλ<2` for every direction. The experiment's code, [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py), sets `KAPPA = 100.0` on line 63 and `lr = 0.019` on line 79 with the comment `SGD stability needs lr*KAPPA < 2  ->  lr < 0.02`. That comment is step 4 of the second derivation above with λ=100. With several directions the steepest one sets the limit, and the flattest one then crawls: at η=0.019 the direction with curvature 1 has factor 0.981 and loses under 2% per step. Problem 7 below reproduces the chapter's numbers. This course returns to the same recurrence, with the matrix form and the cases laid out, in [lesson 048](048_convexity_smoothness_and_gradient_descent.md), section "Exact quadratic trajectories show overshoot and instability". Two limits on what has been shown here: a real loss is not a quadratic, so for it the threshold is a statement about the local second-order model; and the tutorial's experiments use Adam with warmup, for which this simple threshold is a guide and not a theorem. The investigation below tests the threshold on a function that is not a quadratic.

## A smooth function need not equal its Taylor series

For fixed n, a remainder bound controls a finite approximation. Equality with an infinite Taylor series additionally requires the remainder to tend to zero as n grows at the point in question. Its derivative bound M can depend strongly on n. The factorial in the denominator alone does not establish that limit.

Consider f(x)=0 for x≤0 and `f(x)=exp(−1/x²)` for x>0. This function has derivatives of every order at zero, all equal to zero, but is positive for every positive x. Here is why the derivative assertion holds. For x>0, successive derivatives have the form `P(1/x)exp(−1/x²)` for a polynomial P, by the product and chain rules. For any fixed nonnegative integer m,

```text
x^(−m) exp(−1/x²) → 0 as x→0 from above.
```

To prove this, the positive exponential series gives `exp(t)≥t^N/N!` for t>0. Put t=1/x² and choose integer N with 2N>m. The expression is bounded above by `N! x^(2N−m)`, which tends to zero. This also controls each derivative's difference quotient at zero, adding one further inverse power of x. Induction therefore establishes the stated derivatives and their continuity at zero.

Every Taylor coefficient at zero is consequently zero. Its Taylor series represents the zero function, not f on a positive neighborhood. **Smooth** means all derivative orders exist continuously; **real analytic** means locally equal to a convergent power series. They are different properties. This does not invalidate Taylor's finite-order theorem: its remainder bounds still depend on the actual derivatives and the chosen interval.

### Step by step: a smooth function that its Taylor series does not describe

Every statement so far was about a fixed degree n. This part is about letting n grow without end, and about a function for which that fails completely.

**Say it aloud.** Read `exp(−1/x²)` as "e to the power minus one over x squared". Read `x^(−m) exp(−1/x²) → 0 as x→0 from above` as "x to the minus m, times e to the minus one over x squared, tends to zero as x tends to zero through positive values"; by meaning, "this function goes to zero faster than any power of x, so dividing it by any power of x still leaves something that goes to zero". Read "smooth" as "has derivatives of every order". Read "real analytic at a" as "equal, near a, to the sum of its own Taylor series about a". Do not say "smooth, so it equals its Taylor series": this section is a counterexample to that sentence.

**How to think about it.**

1. *What is being claimed?* That two properties differ. Smooth: all derivatives exist. Analytic: the Taylor series converges to the function near the centre. Every analytic function is smooth. This example is smooth and not analytic at 0.
2. *What is the Taylor series here?* Every derivative at 0 is 0, so every coefficient is 0 and every Taylor polynomial about 0 is the zero function.
3. *What is the remainder then?* `f(x)−T_n(x)=f(x)−0=f(x)`. For x>0 it is positive and does not depend on n at all. Raising the degree changes nothing.
4. *How can the remainder theorem still be true?* It is. The bound `M|x|^(n+1)/(n+1)!` holds with the correct M for each n, and for this function M grows so fast with n that the bound never goes below `f(x)`.
5. *Why does the function behave this way?* For small positive x the exponent `−1/x²` is a huge negative number. At x=0.1 it is −100, and `e^(−100)` is about `4×10⁻⁴⁴`. That is much smaller than `x¹⁰=10⁻¹⁰`, but not smaller than every power at this fixed x: `x⁴⁴=10⁻⁴⁴<e^(−100)`. The limit statement fixes m first, then lets x approach 0; how close x must be depends on m.

**By hand, every step.** First, numbers.

1. x=0.5: `1/x²=4`, so `f(0.5)=e^(−4)≈0.0183`.
2. x=0.2: `1/x²=25`, so `f(0.2)=e^(−25)≈1.4×10⁻¹¹`.
3. x=0.1: `1/x²=100`, so `f(0.1)=e^(−100)≈3.7×10⁻⁴⁴`.
4. Compare with a power at x=0.1: `x¹⁰=10⁻¹⁰`. The ratio `f(0.1)/x¹⁰≈3.7×10⁻³⁴` is still tiny.

Second, the section's inequality, one step at a time. *To show:* for any fixed whole number m≥0, `x^(−m)exp(−1/x²)→0` as x→0 from above.

1. For t>0 and any whole number N, `exp(t)≥t^N/N!`. (The exponential series of lesson 041 has only positive terms when t>0, so the whole sum is at least any one of its terms.)
2. Take reciprocals of two positive numbers; the inequality reverses: `exp(−t)≤N!/t^N`.
3. Put `t=1/x²`. Then `t^N=1/x^(2N)`, so `exp(−1/x²)≤N!·x^(2N)`.
4. Multiply both sides by the positive number `x^(−m)`: `x^(−m)exp(−1/x²)≤N!·x^(2N−m)`.
5. Choose N with `2N>m`. The exponent `2N−m` is then a positive whole number, and `x^(2N−m)→0` as x→0. N is fixed, so `N!` is a fixed number.
6. The left side is nonnegative and at most a quantity that tends to 0. So it tends to 0. (Squeeze, lesson 038.)

Third, the first derivative at 0, as a check of the pattern.

1. Right-hand quotient at 0, for h>0: `[f(h)−f(0)]/h=exp(−1/h²)/h=h^(−1)exp(−1/h²)`.
2. This is the case m=1 of the inequality. It tends to 0.
3. Left-hand quotient, for h<0: `[0−0]/h=0`.
4. Both one-sided limits are 0. So `f′(0)=0`.

The higher derivatives go the same way: for x>0 each derivative is a polynomial in `1/x` times `exp(−1/x²)`, which is a sum of terms of the form covered by the inequality. One more round shows the pattern.

1. For x>0, write `exp(−1/x²)` with inner function `u=−1/x²=−x^(−2)`, whose derivative is `2x^(−3)=2/x³`. Chain rule: `f′(x)=(2/x³)exp(−1/x²)`. The polynomial in `1/x` is `P_1(y)=2y³` with `y=1/x`.
2. The second derivative at 0, from the definition. For h>0: `[f′(h)−f′(0)]/h=(2/h³)exp(−1/h²)/h=2h^(−4)exp(−1/h²)`. That is twice the case m=4 of the inequality, so it tends to 0. For h<0 the quotient is `(0−0)/h=0`. So `f″(0)=0`. (Uses `f′(0)=0` from the previous list.)
3. For x>0, the product rule on `(2/x³)·exp(−1/x²)` gives `f″(x)=(−6/x⁴)exp(−1/x²)+(2/x³)(2/x³)exp(−1/x²)=(4/x⁶−6/x⁴)exp(−1/x²)`. Again a polynomial in `1/x`, `P_2(y)=4y⁶−6y⁴`, times the same exponential. (SymPy agrees: it prints `-2*(3*x**2 - 2)*exp(-1/x**2)/x**6`.)
4. The induction step in words: if `f^(k)(x)=P_k(1/x)exp(−1/x²)` for x>0 and `f^(k)(0)=0`, then the quotient `f^(k)(h)/h` for h>0 is a sum of terms `h^(−m)exp(−1/h²)`, each tending to 0, so `f^(k+1)(0)=0`. For x>0, differentiating `P_k(1/x)exp(−1/x²)` with the product and chain rules gives another polynomial in `1/x` times `exp(−1/x²)`.

**In Python, line by line.**

<!-- run:042-12 -->
```python
import math

def f(x):
    return math.exp(-1 / x**2) if x > 0 else 0.0

print("    x       f(x)        f(x)/x      f(x)/x^10")
for x in [1.0, 0.5, 0.3, 0.2, 0.1, 0.05]:
    value = f(x)
    print(f"{x:6.2f}  {value:.3e}  {value / x:.3e}  {value / x**10:.3e}")

print()
print("Taylor polynomials about 0 are all zero, so the error at x is f(x) itself:")
for x in [0.1, 0.5, 1.0]:
    print(f"  x = {x}:  T_n(x) = 0 for every n,  f(x) = {f(x):.6e}")
print("f(0.1) > 0:", f(0.1) > 0, "  f(0.03) in floats:", f(0.03))
```
<!-- out:042-12 -->
```text
    x       f(x)        f(x)/x      f(x)/x^10
  1.00  3.679e-01  3.679e-01  3.679e-01
  0.50  1.832e-02  3.663e-02  1.876e+01
  0.30  1.495e-05  4.982e-05  2.531e+00
  0.20  1.389e-11  6.944e-11  1.356e-04
  0.10  3.720e-44  3.720e-43  3.720e-34
  0.05  1.915e-174  3.830e-173  1.961e-161

Taylor polynomials about 0 are all zero, so the error at x is f(x) itself:
  x = 0.1:  T_n(x) = 0 for every n,  f(x) = 3.720076e-44
  x = 0.5:  T_n(x) = 0 for every n,  f(x) = 1.831564e-02
  x = 1.0:  T_n(x) = 0 for every n,  f(x) = 3.678794e-01
f(0.1) > 0: True   f(0.03) in floats: 0.0
```

Line by line:

- `return math.exp(-1 / x**2) if x > 0 else 0.0` is a conditional expression: the first value when x>0, otherwise `0.0`.
- The loop prints f, f divided by x, and f divided by `x¹⁰`, for inputs approaching 0.
- The last line compares `f(0.1)` with 0 and prints `f(0.03)`.

Read the table downward. `f(x)/x` falls toward 0: that is the difference quotient of step 1 above, so the numbers agree with `f′(0)=0`. `f(x)/x^10` first rises to `18.76` at x=0.5 and then collapses to `1.961e-161` at x=0.05: even after dividing by the tenth power, the function goes to 0. The middle block states the point of the section: the Taylor polynomial is 0 for every n, and the function is `3.72e-44` at 0.1, `0.018` at 0.5 and `0.368` at 1. The error does not shrink with n. The last line holds a warning about floats: `f(0.03)` prints `0.0`, because the true value, about `10⁻⁴⁸³`, is smaller than the smallest positive float. The mathematical value is positive; the float is not. A numerical test alone cannot tell this function from the zero function near 0.

**Picture.** Left panel: the solid blue curve is f and the dashed red line is the zero function, which is every Taylor polynomial of f about the black dot at 0. The two agree for x≤0 and visibly separate from about x=0.4. Near 0 the blue curve leaves the axis so gradually that the eye cannot see where it lifts off. Right panel: positive x only, vertical axis logarithmic. The dashed, dash-dot and dotted curves are `x²`, `x⁶` and `x¹²`. The solid blue curve f falls below each of them as x decreases, and falls off the bottom of the plot (below `10⁻⁴⁰`) near x=0.1. Conclude that f is smaller near 0 than any power of x, so no Taylor polynomial about 0 has a nonzero term to offer.

![Left: the function equal to zero for x at most zero and to e to the minus one over x squared for positive x, with the zero function that is all of its Taylor polynomials about zero. Right: on a logarithmic scale the function drops below x squared, x to the sixth and x to the twelfth as x approaches zero](../../figures/042_flat_function.png)

**Common mistake.** "The factorial in the denominator grows faster than any power, so the remainder always goes to 0 as n grows." The factorial is one of three ingredients. Snippet 042-11 already showed the series of `ln(1+x)` failing at x=2, where M grows like `n!`. Here the failure is total: at every x>0 the remainder is `f(x)` for every n. Notice the mistake by asking "what happens to M as n grows?" The repair is to prove that the bound tends to 0 for the function in hand before writing an equality with an infinite series. For exp, sine and cosine on an interval `[−r, r]` about 0 the proof is short, though this lesson has not written it out until here. Every derivative of sine and cosine is ±sin or ±cos, so `M=1` works for every n; every derivative of exp is exp, so `M=e^r` works for every n. The bound is then a fixed number times `r^(n+1)/(n+1)!`, and that is the term of index n+1 of the series `E(r)`. Lesson 041 showed that the ratio of consecutive terms, `r/(k+1)`, falls below 1/2 once k+1≥2r, so from there on each term is at most half the previous one, and the terms tend to 0. So for these three functions the remainder does go to 0 at every x, and each equals its Taylor series about 0. For `ln(1+x)` at x=2 and for the function of this section, no such n-independent M exists.

**Why a researcher cares.** Keep exact flatness separate from small derivatives. A saturated sigmoid can have very small low-order derivatives, but at every finite input `0<σ(x)<1`, so `σ′(x)=σ(x)(1−σ(x))>0`. Its local linear model therefore predicts a small change, not an identically zero change. For each fixed positive derivative order, the derivative tends to zero as the input tends to either extreme; this does not make every order small at one fixed input. To see the pattern, put p=σ(x). The first derivative is `p(1−p)`, and differentiating any polynomial P(p) gives `p(1−p)P′(p)` by the chain rule. Each fixed derivative order is thus a polynomial with the factor `p(1−p)`, which tends to zero as p tends to 0 or 1. A ReLU is exactly constant on the negative half-line, but it has a corner at 0 and is not smooth there. A Taylor model at a negative input describes a constant function nearby; it does not describe the change across that corner. These examples help explain vanishing gradients without identifying them with the smooth function above. Small gradients can also round to zero in floating point, as lesson 041 showed for sigmoid saturation. A vanishing gradient alone does not establish a minimum, and the range of validity of a local model needs its own support.

## Mental model

Rolle and MVT turn global interval facts into an existence statement about a local rate. Taylor matching then builds a finite polynomial whose error is controlled by a higher derivative somewhere on the intervening segment. A polynomial that agrees with many derivatives is a local model; extending that model indefinitely requires a remainder argument, not confidence from a graph or a familiar-looking series.

## Speaking the language

Say “continuous on the closed interval,” “differentiable on its interior,” and “there exists an intermediate point,” preserving the theorem's distinct conditions. Read `f^(k)(a)/k!` as “the k-th derivative at a divided by k factorial.” Distinguish a Taylor polynomial, a remainder bound, a numerical error observation, and an infinite Taylor-series identity.

## Translation practice

“The slope magnitude is at most M throughout the interval” implies `|Δf|≤M|Δx|`; a Python check of one pair would compare `abs(output_b - output_a)` with `M * abs(input_b - input_a)`. Repair “the derivative is zero, so this is a minimum”: stationarity alone does not classify an extremum. Repair “Taylor works because factorials get large”: the higher-derivative bound and the remainder's limit must also be controlled.

## Exercises

1. Prove the minimum version of Fermat's theorem directly using signs of the two difference quotients.
2. Apply Rolle to `f(x)=x²−4x+3` on [1,3], finding the guaranteed point.
3. Apply MVT to x² on [1,3]. Find a matching derivative point and explain why its midpoint location is special to this example.
4. If `|f′|≤5` on an interval and inputs differ by at most 0.02, bound the change in f. State the coverage assumption.
5. Give a function with zero derivative throughout a disconnected domain that is not constant on that whole domain.
6. Find T₃ for exp about zero and bound its error at 0.1 using the valid derivative bound M=2.
7. Find T₂ for cos about zero. Use its equal T₃ polynomial to obtain an error bound at 0.2.
8. In the repeated-Rolle proof, explain why G and its first n derivatives vanish at a, and why G(x)=0 was separately arranged.
9. Explain how the smooth positive function above can have an identically zero Taylor series at zero without contradicting Taylor's theorem.

## Worked solutions

1. At a local minimum the numerator is nonnegative. Positive h gives nonnegative quotients and negative h gives nonpositive quotients. A common finite derivative must be both, hence zero.
2. Both endpoint values are zero. The derivative `2x−4` vanishes at x=2, strictly inside the interval. Polynomial continuity and differentiability supply the hypotheses.
3. Average slope `(9−1)/(3−1)=4`; since f′(c)=2c, c=2. The theorem itself does not select a midpoint; the cubic example in the lesson gives a different location.
4. At most 0.1 in the output's units. The derivative bound must hold at every intervening interior point, and the MVT hypotheses must apply on that segment.
5. On `(-∞,0)∪(0,∞)`, take f=0 on the negative component and f=1 on the positive component. Each component has zero derivative and its own constant; no interval in the domain joins the two sides.
6. `T₃(x)=1+x+x²/2+x³/6`. At 0.1 its error is at most `2(0.1)^4/24=1/120000`, approximately 0.000008333.
7. `T₂(x)=1−x²/2`, and T₃ is the same because the cubic coefficient is zero. The fourth derivative is cos, whose magnitude is at most one, so at 0.2 the error is at most `(0.2)^4/24=1/15000`, approximately 0.000066667.
8. T_n matches f's derivatives through n at a, and the correction power has those derivatives zero there. At x its multiplier equals one, so subtracting the chosen R makes G(x)=0. Those zeros provide the successive pairs needed for Rolle.
9. Every finite Taylor polynomial is zero, and the remainder is the positive function value at a positive point. Smoothness does not ensure that the higher-order bounds force this remainder to zero as the order grows. The theorem's finite-order statement remains valid.

### Step by step: why the square's mean value point is its midpoint

**A correction to the text above.** Worked solution 3 gives c=2 but omits why the midpoint occurs for x². For any a<b, factor the difference of squares: `(b²−a²)/(b−a)=(b−a)(b+a)/(b−a)=a+b`. The cancellation is allowed because b−a≠0. Since `f′(c)=2c`, the MVT equation is `2c=a+b`, so `c=(a+b)/2`. With a=1 and b=3 this is `(1+3)/2=2`. This midpoint rule holds for x² on every such interval; the cubic example shows that it is not a rule for general functions.

## Checkpoint

Explain the logical route from the extreme value theorem to Rolle, MVT, and the Lagrange remainder. Then choose an approximation point, polynomial order, and interval for sin or exp, supply a valid higher-derivative bound, and report an explicit error guarantee. Separate that guarantee from a Python comparison and from any claim about an infinite series.

[Previous lesson](041_elementary_and_inverse_derivatives.md) · [Next lesson](043_integrals_as_limits_of_sums.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Ask these whenever a mean value argument, a Taylor expansion or a "local approximation" appears in a paper, a derivation or your own notes.

1. Which theorem is being used, and what are its hypotheses, as a list? Both Rolle and the mean value theorem require a<b, continuity on `[a,b]`, and differentiability on `(a,b)`. Rolle additionally requires `f(a)=f(b)`. The whole interval must lie in the domain.
2. Does each hypothesis hold for this function on this interval? Look for corners (ReLU, absolute value, max), jumps (thresholds, rounding) and gaps in the domain (division by zero).
3. Is the statement an existence statement? If so, is anyone treating the unknown point (c or ξ) as if it were known?
4. For a Taylor polynomial: what is the centre, what is the degree, and how far from the centre is it being used?
5. What is M, the ceiling on the next derivative, and over which segment was it established? Does that segment contain every point where the approximation is used?
6. Is a number in front of me an observed error at some inputs, or a proved bound for a range? Which one does the argument need?
7. If the degree is being raised "until it converges": what happens to M as n grows? Has the remainder been shown to tend to 0?
8. For an optimization claim: is the second-order model exact here (a quadratic) or local (anything else)? What is the largest curvature along the step, and how does the learning rate compare with 2 divided by it?
9. What is the smallest case I can do by hand to test the claim: a parabola, `x³`, `|x|`, or `exp` at 0?

### Where this lives in real systems

- **Gradient checking.** A finite-difference quotient is a derivative at an unknown nearby point (mean value theorem), and its truncation error has a Taylor form (Problem 6). The main tutorial's checker is `numerical_gradient` in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 457, and [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) treats gradient checking as a discipline. [Neural-network foundations 1](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) asks for the same Taylor argument in an exercise of its gradient-audit section, with the bound `Mh²/6` derived in Problem 6 below.
- **Learning-rate limits.** The threshold `η<2/λ` on a quadratic is [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) and [code/12_optimization_experiments.py](../../../code/12_optimization_experiments.py), lines 63 to 79. The same chapter's section 18.10 gives the practical order of repairs when training diverges; its first item is to lower the peak learning rate and add or lengthen warmup.
- **First- and second-order models.** [Math foundations 3, item 22](../../../tutorial/00_math_foundations_3_calculus_optimization.md) states both models for functions of several variables, and item 23 states the exact quadratic threshold and the descent lemma. In this course the several-variable versions are [lesson 045](045_multivariable_derivatives_and_jacobians.md), [lesson 047](047_hessians_extrema_and_the_spectral_theorem.md) and [lesson 048](048_convexity_smoothness_and_gradient_descent.md).
- **Lipschitz bounds.** The inequality `|f(b)−f(a)|≤M|b−a|` bounds changes in f. In one variable, "the gradient is L-Lipschitz" instead means `|f′(b)−f′(a)|≤L|b−a|`. Apply the change-bound argument to f′: continuous f′ on the segment and `|f″|≤L` inside are sufficient. Lesson 048 uses this gradient bound for its descent guarantee. For example, `f(x)=sin(10x)/10` has `|f′(x)|=|cos(10x)|≤1`, so f is 1-Lipschitz. But `f″(x)=−10sin(10x)` reaches magnitude 10, so its gradient needs Lipschitz constant 10. A bound for f cannot be substituted for a bound for f′.
- **Small-input approximations.** `e^x≈1+x`, `ln(1+x)≈x` and `sin x≈x` are first-order Taylor polynomials. Library functions such as `math.log1p` exist because evaluating `ln(1+x)` naively loses digits for small x, as lesson 041 showed.

### A small investigation

**Question.** The threshold `η<2/f″` was derived for a quadratic, where the second derivative is one constant. Does the largest curvature still set the threshold for a function that is not a quadratic?

**The function.** `f(x)=ln(cosh x)`. Here `cosh x=(e^x+e^(−x))/2` is the **hyperbolic cosine** (say "cosh"), and `tanh x=(e^x−e^(−x))/(e^x+e^(−x))` is the **hyperbolic tangent** (say "tanch" or "tan-h"). By the chain rule and the rules of lesson 041, `f′(x)=(e^x−e^(−x))/(e^x+e^(−x))=tanh x`, and by the quotient rule `f″(x)=1−tanh²x`. The working, with `u=e^x−e^(−x)` and `v=e^x+e^(−x)`: by the chain rule `(e^(−x))′=−e^(−x)`, so `u′=e^x+e^(−x)=v` and `v′=e^x−e^(−x)=u`. Then `cosh x=v/2`, and `(ln cosh x)′=(v′/2)/(v/2)=u/v=tanh x` (the rule `(ln w)′=w′/w` of lesson 041, with w=cosh x>0). The quotient rule gives `(u/v)′=(u′v−uv′)/v²=(v·v−u·u)/v²=1−(u/v)²=1−tanh²x`. (This `tanh` is the one of lesson 041: multiply top and bottom of `u/v` by `e^x` to get `(e^(2x)−1)/(e^(2x)+1)`.) So `f″(0)=1`, and `0<f″(x)≤1` everywhere, because `tanh²x` lies between 0 and 1. The function has its minimum at 0, looks like `x²/2` near 0, and grows like `|x|` far away. Its curvature is largest at the minimum.

**Prediction, written before running.** The threshold is `2/f″(0)=2`. Below it: by step 7 of the gradient-step derivation with L=1, every step with `0<η<2` lowers the loss unless x=0. Convergence to 0 needs a separate argument, given next; the run should converge and the loss should never increase. Above it: near 0 the function is close to `x²/2`, so close to the minimum each step multiplies x by about `1−η`, whose size exceeds 1; the iterates should be pushed away from 0 and should not converge.

**Why convergence follows here.** Decreasing loss alone does not prove convergence of the inputs. For this function and a fixed `0<η<2`, we can prove more.

1. For x>0, apply MVT to tanh on `[0,x]`. Since `tanh(0)=0` and `0<tanh′(t)≤1`, we get `0<tanh(x)/x≤1`. Oddness of tanh gives the same ratio bound for x<0.
2. Write the update as `x_new=x[1−η tanh(x)/x]` for x≠0. The ratio bound and `0<η<2` give `−1<1−η tanh(x)/x<1`. Thus `|x_new|<|x|` whenever x≠0; at x=0 the update stays at 0.
3. The nonnegative magnitudes decrease, so they have a limit ℓ≥0 (lesson 037). Since the update is odd, those magnitudes satisfy `|x_(k+1)|=||x_k|−η tanh(|x_k|)|`.
4. Continuity lets us take limits in this equality: `ℓ=|ℓ−η tanh(ℓ)|`. If ℓ>0, step 2 makes the right side strictly smaller than ℓ, a contradiction. Hence ℓ=0 and x_k→0. This is a proof in real arithmetic; the finite run below checks selected steps in floats.

**Method.** Start at x=0.3. Run 200 steps of `x_new = x − η tanh(x)` for η in `0.5, 1.0, 1.5, 1.9, 2.1, 2.5, 3.0`. Record `|x|` after 200 steps and the number of steps on which the loss increased.

**Criterion, decided before running.** The prediction is confirmed if (a) every η below 2 ends with `|x|<10⁻⁶` and zero loss increases, and (b) every η above 2 ends with `|x|≥10⁻⁶`. Either part failing counts against it.

<!-- run:042-15 -->
```python
import math

def loss(x):
    return math.log(math.cosh(x))

def slope(x):
    return math.tanh(x)

def curvature(x):
    return 1 - math.tanh(x) ** 2

print("f(x) = ln cosh x: f'(x) = tanh x, f''(x) = 1 - tanh^2 x, largest curvature f''(0) =", curvature(0.0))
print("predicted threshold 2 / f''(0) =", 2 / curvature(0.0))
print("  eta    |x| after 200 steps   loss increases in 200 steps   verdict")
results = {}
for eta in [0.5, 1.0, 1.5, 1.9, 2.1, 2.5, 3.0]:
    x = 0.3
    increases = 0
    for _ in range(200):
        new_x = x - eta * slope(x)
        if loss(new_x) > loss(x) + 1e-15:
            increases += 1
        x = new_x
    converged = abs(x) < 1e-6
    results[eta] = (converged, increases)
    print(f"  {eta:.1f}       {abs(x):.6e}             {increases:3d}                   {'converges' if converged else 'does not converge'}")

print("(a) every eta below 2 converges with no loss increase:",
      all(results[e] == (True, 0) for e in [0.5, 1.0, 1.5, 1.9]))
print("(b) every eta above 2 fails to converge:", all(not results[e][0] for e in [2.1, 2.5, 3.0]))
```
<!-- out:042-15 -->
```text
f(x) = ln cosh x: f'(x) = tanh x, f''(x) = 1 - tanh^2 x, largest curvature f''(0) = 1.0
predicted threshold 2 / f''(0) = 2.0
  eta    |x| after 200 steps   loss increases in 200 steps   verdict
  0.5       1.941280e-61               0                   converges
  1.0       0.000000e+00               0                   converges
  1.5       1.662951e-61               0                   converges
  1.9       1.630046e-10               0                   converges
  2.1       3.892410e-01             144                   does not converge
  2.5       8.880147e-01              26                   does not converge
  3.0       1.287839e+00              13                   does not converge
(a) every eta below 2 converges with no loss increase: True
(b) every eta above 2 fails to converge: True
```

**Result.** The finite results match the prediction. For η=0.5, 1.0, 1.5 and 1.9 the final `|x|` is `1.9e-61`, `0`, `1.7e-61` and `1.6e-10`, with no loss increase in 200 steps. For η=2.1, 2.5 and 3.0 the run ends at `|x|=0.389`, `0.888` and `1.288`, with 144, 26 and 13 loss increases.

The count of loss increases is not monotone in η. A count is a coarse summary and does not measure how unstable a run is. Also, one final distance cannot show whether signed iterates settle into a two-cycle (an alternation between two values). To inspect that possibility, record consecutive late iterates in a separate run.

**In Python, line by line.** Keep the full stored input for each calculation; round only for display.

<!-- run:042-22 -->
```python
import math

eta = 2.1
x = 0.3
path = [x]
for _ in range(201):
    x = x - eta * math.tanh(x)
    path.append(x)
for k in range(198, 202):
    print(f"x_{k} = {path[k]:.16f}")
print(f"|x_200 + x_201| = {abs(path[200] + path[201]):.3e}")
for label, value in [("stored x_200", path[200]), ("rounded input 0.389", 0.389)]:
    print(f"{label}: tanh(x) = {math.tanh(value):.10f}; 2x/eta = {2 * value / eta:.10f}")
```
<!-- out:042-22 -->
```text
x_198 = 0.3892410191984245
x_199 = -0.3892410191984244
x_200 = 0.3892410191984245
x_201 = -0.3892410191984244
|x_200 + x_201| = 1.110e-16
stored x_200: tanh(x) = 0.3707057326; 2x/eta = 0.3707057326
rounded input 0.389: tanh(x) = 0.3704978163; 2x/eta = 0.3704761905
```

The loop stores each signed iterate in `path`; the next loop prints four consecutive late values. The residual `abs(path[200] + path[201])` tests how nearly the last pair are negatives of one another. The final loop compares evaluating at the full stored iterate with evaluating at the rounded input 0.389.

These late values alternate near `±0.3892410192`, with a pair residual about `1.11×10⁻¹⁶`. That is numerical evidence of a two-cycle in this run, not a proof of its limiting behaviour for every start or η>2. A symmetric cycle would satisfy `x−η tanh(x)=−x`, hence `tanh(x)=2x/η`. At the full stored positive iterate both sides are approximately `0.3707057326`, which rounds to `0.371`. At the different input x=0.389, both sides instead round to `0.370`. Do not substitute rounded coordinates into an equality checked at unrounded coordinates.

**What would have changed my mind.** A loss increase for some `0<η<2` would contradict a proved inequality, so it would have pointed to a bug in the code or to floating-point effects, and the first check would have been the tolerance in the comparison. Convergence for some `η>2` would have meant that the local quadratic model at the minimum does not govern the long-run behaviour, and the prediction's second half would have been wrong. What this run does not show: it used one starting point and one function. The claim "the largest curvature sets the threshold" is supported here because this function's largest curvature is at its minimum; for a function whose curvature is larger away from the minimum, the guarantee of step 7 uses the larger value and the long-run threshold near the minimum uses the smaller, and the two no longer coincide.

### Say it in one minute

"Fermat's theorem says that at an interior extremum of a differentiable function the derivative is zero; the converse is false. Rolle's theorem adds a closed interval with equal endpoint values and continuity, and concludes that some interior point has zero derivative. The mean value theorem tilts that picture: for a function continuous on a closed interval and differentiable inside, some interior tangent is parallel to the secant. Each hypothesis is needed: a corner, a jump at an endpoint, or a gap in the domain each give a counterexample. The theorem turns a bound on the derivative over an interval into a bound on how much the function can change. A Taylor polynomial of degree n about a centre matches the function's value and first n derivatives there; the factorials cancel what differentiation produces. Its error equals the next term with the derivative taken at an unknown intermediate point, so a ceiling M on that derivative gives a guaranteed error bound. The bound depends on M, the distance from the centre and the degree, and it does not by itself say the series converges: there is a smooth function whose Taylor series is zero while the function is not. Applied to one gradient step, the first-order remainder says the loss changes by minus eta g squared times the quantity one minus eta times the curvature over two, so on a quadratic two over the curvature is the stability threshold: below it the steps converge, exactly at it they bounce between two points for ever, and above it they diverge."

## More practice, fully worked

Try each problem before reading its solution. The first two are by hand.

### Problem 1 (routine, by hand)

Build `T_2` about 0 for `f(x)=ln(1+x)`. Use it to estimate `ln(1.1)`, and give a guaranteed error bound and the sign of the error.

**Worked solution.**

1. `f(x)=ln(1+x)`, so `f(0)=ln 1=0`.
2. `f′(x)=1/(1+x)`, so `f′(0)=1`. (Chain rule; the inner derivative is 1.)
3. `f″(x)=−1/(1+x)²`, so `f″(0)=−1`. (Power rule on `(1+x)^(−1)`.)
4. `f‴(x)=2/(1+x)³`. (Power rule on `−(1+x)^(−2)`.) This is needed for the bound, not for the polynomial.
5. Coefficients: `0/0!=0`, `1/1!=1`, `−1/2!=−1/2`. So `T_2(x)=x−x²/2`.
6. At x=0.1: `0.1−0.01/2=0.1−0.005=0.095`.
7. Ceiling for `|f‴(t)|=2/(1+t)³` on `0≤t≤0.1`: the denominator is smallest at t=0, so the largest value is 2. Take M=2.
8. Bound: `2·(0.1)³/3!=0.002/6=1/3000≈0.000333`.
9. Sign: `f‴(ξ)>0` and `(0.1)³>0`, so the remainder is positive. The estimate is too low.
10. Conclusion: `0.095<ln(1.1)≤0.095+1/3000=0.0953333…<0.095334`. (The upper end is rounded up, not down, for the reason given in the error-budget part.)

Check: the true value is `0.095310`. Snippet 042-20 below confirms it.

### Problem 2 (by hand: find the mean value point)

For `f(x)=√x` on [1, 4], check the hypotheses of the mean value theorem and find every c it promises.

**Worked solution.**

1. Hypotheses: `√x` is continuous on [1, 4] and differentiable on (1, 4), with `f′(x)=1/(2√x)`. (The only problem point of the square root, x=0, is outside the interval.)
2. Average slope: `(√4−√1)/(4−1)=(2−1)/3=1/3`.
3. Solve `1/(2√c)=1/3`. Take reciprocals of both sides: `2√c=3`. Divide by 2: `√c=3/2`. Square: `c=9/4`.
4. `9/4=2.25` lies strictly between 1 and 4. The equation had one solution, so c is unique here.
5. The midpoint of the interval is 2.5. So c is not the midpoint.

<!-- run:042-20 -->
```python
import math

def T2_log(x):
    return x - x * x / 2

x = 0.1
estimate = T2_log(x)
truth = math.log(1 + x)
bound = 2 * x**3 / 6
print(f"T_2(0.1) = {estimate:.6f}   ln(1.1) = {truth:.6f}   error = {truth - estimate:.6f}   bound = {bound:.6f}")
print("error within bound:", abs(truth - estimate) <= bound, "  error is positive:", truth - estimate > 0)

c = 9 / 4
print("MVT for sqrt on [1, 4]: average slope", (math.sqrt(4) - math.sqrt(1)) / (4 - 1), "  f'(9/4) =", 1 / (2 * math.sqrt(c)))
```
<!-- out:042-20 -->
```text
T_2(0.1) = 0.095000   ln(1.1) = 0.095310   error = 0.000310   bound = 0.000333
error within bound: True   error is positive: True
MVT for sqrt on [1, 4]: average slope 0.1234567890053333   f'(9/4) = 0.1234567890053333
```

The first two lines confirm Problem 1: error `0.000310`, within the bound `0.000333`, and positive. The last line confirms Problem 2: both slopes are `0.1234567890053333`.

### Problem 3 (find and repair the error)

A solution reads: "Let `f(x)=1/x²`. Then `f(−1)=1` and `f(1)=1`. The endpoint values are equal, so by Rolle's theorem there is a c in (−1, 1) with `f′(c)=0`." Find the error and repair the argument.

**Worked solution.**

1. Test the conclusion first. `f′(x)=−2/x³`. A fraction with numerator −2 is never 0. So the conclusion is false, and some hypothesis must fail.
2. Go through the hypotheses. Equal endpoint values: yes. Continuous on the closed interval [−1, 1]: no. The function is not defined at x=0, which lies in the interval, and its values grow without bound as x→0.
3. The error: only the endpoint condition was checked.
4. Repair, version one: state the correct conclusion. "f is not continuous on [−1, 1], so Rolle's theorem does not apply, and in fact `f′` has no zero."
5. Repair, version two: choose an interval where the hypotheses hold. On [1, 2], f is continuous and differentiable, but `f(1)=1≠f(2)=1/4`, so Rolle still does not apply; the mean value theorem does, and gives a c with `f′(c)=(1/4−1)/(2−1)=−3/4`, namely `−2/c³=−3/4`, `c³=8/3`, `c≈1.387`, which lies in (1, 2).

The habit: before quoting a theorem, write its hypotheses as a list and tick each one.

### Problem 4 (explain aloud)

A colleague says: "I evaluated my degree-2 approximation at x=0.1 and the error was 0.0002, so the approximation is accurate to within 0.001 on the interval from 0 to 1." Explain aloud, in under a minute, what is wrong and what would make the claim correct.

**Model answer.** "An error of 0.0002 at one input does not certify accuracy throughout an interval. For a degree-2 Taylor polynomial centred at 0, find a ceiling M for the absolute third derivative on [0,1]. Its error bound is M times x cubed over six, at most M over six on that interval. If this ceiling is at most 0.001, it proves the requested tolerance. If it is larger, the bound leaves the claim undecided: the actual error could be much smaller. Try a sharper bound, a higher degree or a shorter interval. For exp about 0, M=3 gives the bound 0.5 at x=1. To disprove the accuracy claim, use the actual error: T₂(1)=2.5 and exp(1)−2.5 is about 0.218282, greater than 0.001, as snippet 042-10 shows. The error disproves the claim; the loose bound alone does not."

### Problem 5 (coding)

Write a function that returns the smallest degree n for which the Taylor bound guarantees `|e−T_n(1)|<10⁻¹⁰`, using M=3. Then compute `T_n(1)` exactly and compare the observed error with the bound.

**Worked solution.**

<!-- run:042-16 -->
```python
import math
from fractions import Fraction

def taylor_exp(x, n):
    total = Fraction(0)
    for k in range(n + 1):
        total = total + Fraction(x) ** k / math.factorial(k)
    return total

def guaranteed_bound(x, n, M):
    return M * abs(Fraction(x)) ** (n + 1) / math.factorial(n + 1)

x = 1
M = 3
target = Fraction(1, 10**10)
n = 0
while guaranteed_bound(x, n, M) >= target:
    n = n + 1
print("smallest n with bound below 1e-10:", n)
print("bound at that n:", f"{float(guaranteed_bound(x, n, M)):.3e}", "  at n - 1:", f"{float(guaranteed_bound(x, n - 1, M)):.3e}")
approximation = taylor_exp(x, n)
print("T_n(1) =", f"{float(approximation):.12f}", "  math.e =", f"{math.e:.12f}")
print("observed error:", f"{abs(math.e - float(approximation)):.3e}")
```
<!-- out:042-16 -->
```text
smallest n with bound below 1e-10: 13
bound at that n: 3.441e-11   at n - 1: 4.818e-10
T_n(1) = 2.718281828447   math.e = 2.718281828459
observed error: 1.229e-11
```

Line by line:

- `taylor_exp(x, n)` adds the terms `x^k/k!` for k from 0 to n as exact fractions.
- `guaranteed_bound(x, n, M)` is `M|x|^(n+1)/(n+1)!`, also exact.
- The `while` loop raises n while the bound is still at least the target. The loop's condition is the negation of what is wanted, so when it stops, the bound is below the target for the first time.

Read the output: the smallest degree is 13. Its bound is `3.441e-11`; one degree lower, the bound is `4.818e-10`, which is not below `1e-10`. The observed error is `1.229e-11`, under the bound. The degree was chosen from the guarantee before the true value was looked at; that order is the point of the exercise.

### Problem 6 (connects to machine learning)

A gradient check uses the central difference `[f(x+h)−f(x−h)]/(2h)`. Use Taylor's theorem to show that its error is about `f‴(x)h²/6`, and test the prediction on the sigmoid at x=1.

**Worked solution.** Assume f has three continuous derivatives near x.

1. Taylor's theorem with n=2, centre x, evaluated at x+h: `f(x+h)=f(x)+f′(x)h+f″(x)h²/2+f‴(ξ₁)h³/6`, for some `ξ₁` between x and x+h.
2. The same at x−h, where the displacement is −h: `f(x−h)=f(x)−f′(x)h+f″(x)h²/2−f‴(ξ₂)h³/6`, for some `ξ₂` between x−h and x. (`(−h)²=h²` and `(−h)³=−h³`.)
3. Subtract the second from the first. The `f(x)` terms cancel. The `f″` terms cancel. `f(x+h)−f(x−h)=2f′(x)h+[f‴(ξ₁)+f‴(ξ₂)]h³/6`.
4. Divide by `2h`: `[f(x+h)−f(x−h)]/(2h)=f′(x)+[f‴(ξ₁)+f‴(ξ₂)]h²/12`.
5. So the error is `[f‴(ξ₁)+f‴(ξ₂)]h²/12`. If `|f‴|≤M` near x, its size is at most `2M·h²/12=Mh²/6`.
6. For small h both ξ are close to x, and `f‴` is continuous, so the error is close to `2f‴(x)h²/12=f‴(x)h²/6`.

<!-- run:042-17 -->
```python
import math
import sympy as sp

t = sp.symbols("t", real=True)
sigma = 1 / (1 + sp.exp(-t))
third = sp.lambdify(t, sp.diff(sigma, t, 3), "math")

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

x = 1.0
exact = sigmoid(x) * (1 - sigmoid(x))
print("third derivative of the sigmoid at 1:", round(third(x), 6))
print("     h      measured error     predicted f'''(x) h^2 / 6     ratio")
for h in [0.1, 0.03, 0.01, 0.003, 0.001]:
    measured = (sigmoid(x + h) - sigmoid(x - h)) / (2 * h) - exact
    predicted = third(x) * h * h / 6
    print(f"  {h:6.3f}    {measured:12.4e}       {predicted:12.4e}            {measured / predicted:.4f}")
```
<!-- out:042-17 -->
```text
third derivative of the sigmoid at 1: -0.035326
     h      measured error     predicted f'''(x) h^2 / 6     ratio
   0.100     -5.8918e-05        -5.8876e-05            1.0007
   0.030     -5.2992e-06        -5.2988e-06            1.0001
   0.010     -5.8876e-07        -5.8876e-07            1.0000
   0.003     -5.2988e-08        -5.2988e-08            1.0000
   0.001     -5.8876e-09        -5.8876e-09            1.0000
```

Line by line:

- `sp.diff(sigma, t, 3)` is the third derivative of the sigmoid as a formula, and `sp.lambdify(t, ..., "math")` turns that formula into an ordinary Python function that uses the `math` module.
- `exact` is the sigmoid's derivative `σ(1−σ)` from lesson 041.
- `measured` is the central difference minus the exact derivative; `predicted` is `f‴(x)h²/6`.

Read the output. `f‴(1)=−0.035326`. The ratio of measured to predicted error is `1.0007` at h=0.1 and `1.0000` from h=0.01 down. The error falls by a factor of 100 when h falls by a factor of 10 (`−5.8876e-07` at 0.01, `−5.8876e-09` at 0.001): second order, as step 5 says. The derivation needed three continuous derivatives; at a ReLU corner that hypothesis fails and the check can report a wrong value, which is the caveat the main tutorial attaches to its own solution of this exercise.

### Problem 7 (hard: two curvatures at once)

The main tutorial's toy loss is `f(x,y)=(1/2)(x²+100y²)`, started at `(−9, 1)`. Gradient descent updates the two coordinates separately: `x_new=(1−η)x` and `y_new=(1−100η)y`. (a) By hand, find the two factors and the loss after 10 steps for η=0.019. (b) Find the η that makes the larger of the two factor sizes as small as possible. (c) Run η=0.019, that η, 0.0201 and 0.021 for 100 steps and explain what you see.

**Worked solution.**

(a) The partial derivative with respect to x is x and with respect to y is `100y` (each coordinate is differentiated with the other held fixed; lesson 045 treats this in full). So each coordinate is a one-variable quadratic with its own curvature: 1 for x and 100 for y.

1. Factor for x: `1−0.019·1=0.981`. Factor for y: `1−0.019·100=−0.9`.
2. After 10 steps: `x_10=−9·0.981^10`. `0.981^10≈0.825449`, so `x_10≈−7.42904`.
3. `|y_10|=0.9^10=0.3486784401` (exact).
4. Loss: `(1/2)(x_10²+100·y_10²)≈(1/2)(55.1906+12.1577)=(1/2)(67.3483)≈33.674`, which is `33.67` to two decimals. (Guard digits matter here: with the four-digit values the sum is `(1/2)(55.19+12.16)=33.675`, which would round to 33.68.)

(b) The factor sizes are `|1−η|` and `|1−100η|`. First rule out η outside the interval from 0.01 to 1. For η≤0, `|1−η|=1−η≥1`. For `0<η≤0.01`, `|1−η|=1−η≥0.99`. For η≥1, `|1−100η|=100η−1≥99`. In each case the larger size is at least 0.99, more than the value `99/101≈0.9802` found below, so the best η lies strictly between 0.01 and 1. For η between 0.01 and 1 they are `1−η` (decreasing in η) and `100η−1` (increasing in η). The larger of the two is smallest where they are equal: `1−η=100η−1`, so `2=101η`, `η=2/101≈0.0198`. Both sizes are then `99/101≈0.9802`.

(c)

<!-- run:042-18 -->
```python
import numpy as np

curvatures = np.array([1.0, 100.0])

def loss(p):
    return 0.5 * float(np.sum(curvatures * p * p))

def run(eta, steps):
    p = np.array([-9.0, 1.0])
    for _ in range(steps):
        p = p - eta * curvatures * p
    return p

print("f(x, y) = 0.5 (x^2 + 100 y^2), start (-9, 1), loss", loss(np.array([-9.0, 1.0])))
print("   eta     factors (x, y)      x_10      |y_10|      loss_10      loss_100")
for eta in [0.019, 2 / 101, 0.0201, 0.021]:
    factors = 1 - eta * curvatures
    p10 = run(eta, 10)
    p100 = run(eta, 100)
    print(f"  {eta:.4f}   ({factors[0]:.4f}, {factors[1]:7.4f})   {p10[0]:7.3f}   {abs(p10[1]):9.3e}   {loss(p10):9.3e}   {loss(p100):9.3e}")
```
<!-- out:042-18 -->
```text
f(x, y) = 0.5 (x^2 + 100 y^2), start (-9, 1), loss 90.5
   eta     factors (x, y)      x_10      |y_10|      loss_10      loss_100
  0.0190   (0.9810, -0.9000)    -7.429   3.487e-01   3.367e+01   8.735e-01
  0.0198   (0.9802, -0.9802)    -7.369   8.187e-01   6.066e+01   1.657e+00
  0.0201   (0.9799, -1.0100)    -7.346   1.105e+00   8.799e+01   3.665e+02
  0.0210   (0.9790, -1.1000)    -7.279   2.594e+00   3.629e+02   9.495e+09
```

Line by line:

- `curvatures = np.array([1.0, 100.0])` holds the two second derivatives. NumPy arithmetic acts element by element, so `p - eta * curvatures * p` updates both coordinates in one line.
- `run(eta, steps)` starts at `(−9, 1)` and applies the update `steps` times.
- `factors = 1 - eta * curvatures` is the pair of per-step factors.

Read the output. For η=0.019: `x_10=−7.429`, `|y_10|=0.3487`, loss 33.67 at step 10 and 0.8735 at step 100. These agree with part (a) and with the plain-gradient-descent row of the table in Chapter 18, section 18.2 (loss 33.67 at step 10, 0.873 at step 100, x=−7.43, |y|=0.349). For η=0.0201 the y factor is −1.01, slightly past the threshold: the loss at step 100 is 366.5 and rising. For η=0.021 it is `9.495e+09`.

The surprise is the second row. The rate `2/101` makes the worst factor as small as possible, and yet its loss at step 100, `1.657`, is higher than the `0.8735` of η=0.019. The reason is the starting point and the horizon. With `2/101` both coordinates shrink at 0.9802 per step, so the y part, which starts with a large loss `100·1²/2=50`, decays slowly. With 0.019 the y part decays at 0.9 per step and is gone within 100 steps, while the x part is only slightly slower (0.981 against 0.9802). "Best worst-case factor" is a statement about the long run from an arbitrary start; a particular start and a fixed number of steps can favour a different rate. Carry that caution to any claim that one learning rate is optimal.

## Notebook

The companion notebook is [pq042_mean_value_and_taylor_theorems.ipynb](../../../notebooks/prereq_steps/pq042_mean_value_and_taylor_theorems.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the interval of the mean value picture, the range of the Taylor-polynomial picture, the centre, point and degree of a hand-built polynomial, the ceiling M in the error-against-bound plot, and the curvature, learning rates and number of steps of the gradient-descent picture. The notebook draws this lesson's figures live from the same script that made the pictures above, and ends with five "Try it" exercises, each with a worked answer in a cell you can run. To open it, start Jupyter from the repository's top folder with `.venv/bin/jupyter lab` and choose the file under `notebooks/prereq_steps/`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The mathematics of this lesson (Fermat's theorem, Rolle's theorem, the mean value theorem, the Lagrange remainder and the learning-rate threshold) is proved in the lesson itself; the sources below are for facts about software, for the published statement of the threshold, and for further reading.

**Primary sources**

1. Gabriel Goh, "Why Momentum Really Works", *Distill*, 4 April 2017, <https://distill.pub/2017/momentum/>, accessed 2026-12-08. For gradient descent on a quadratic, written in the basis of the eigenvectors, the article states that "the iterations break apart, becoming" `x_i^(k+1)=(1−αλ_i)^(k+1) x_i^0`, and that "all workable step-sizes, therefore, fall in the interval" `0<αλ_i<2`. The article writes α for the learning rate that this lesson writes η. It is the source cited by the main tutorial's Chapter 18 for the same condition. Used in Idea 2 of the error-budget part and in Problem 7.
2. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. States that `math.factorial(n)` returns the "factorial of the nonnegative integer n", that `math.exp(x)` returns "e raised to the power x", and that `math.cosh` and `math.tanh` return the hyperbolic cosine and hyperbolic tangent. Used in most snippets.
3. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States "The fractions module provides support for rational number arithmetic." Used in snippets 042-07, 042-10 and 042-16 for exact Taylor sums.
4. Python Software Foundation, "`random` — Generate pseudo-random numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/random.html>, accessed 2026-12-08. States that `random.seed` will "Initialize the random number generator" and that `random.uniform(a, b)` returns "a random floating-point number N such that a <= N <= b for a <= b". Used in snippet 042-06.
5. SymPy Development Team, "Calculus", SymPy introductory tutorial, <https://docs.sympy.org/latest/tutorials/intro-tutorial/calculus.html>, accessed 2026-12-08. States "SymPy can compute asymptotic series expansions of functions around a point", gives the form `f(x).series(x, x0, n)`, and states "If you do not want the order term, use the removeO() method." Used in snippets 042-08, 042-17 and 042-19.
6. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. States that Python floats are IEEE 754 binary64 values with "53 bits of precision". Background for the remark that `f(0.03)` prints `0.0` in snippet 042-12; the smallest positive float itself is not stated on that page and was observed by running Python here.

7. OpenStax, *Calculus Volume 2*, section 6.1 "Power Series and Functions", <https://openstax.org/books/calculus-volume-2/pages/6-1-power-series-and-functions>, accessed 2026-12-08. Defines the "radius of convergence" and states that a series "may converge or diverge" at that distance from the centre. Used for the definition before the moving picture. Section 6.2, <https://openstax.org/books/calculus-volume-2/pages/6-2-properties-of-power-series>, also opened on 2026-12-08, gives the logarithm series for `|x|<1` and checks its endpoints: at x=1 it "converges", and at x=−1 it "diverges".

**Secondary sources to expand with**

- OpenStax, *Calculus Volume 1*, section 4.4 "The Mean Value Theorem", <https://openstax.org/books/calculus-volume-1/pages/4-4-the-mean-value-theorem>: Rolle's theorem and the mean value theorem with the same hypotheses as here (continuous over `[a,b]`, differentiable over `(a,b)`), and the corollaries on zero and positive derivatives, with many drill problems.
- OpenStax, *Calculus Volume 2*, section 6.3 "Taylor and Maclaurin Series", <https://openstax.org/books/calculus-volume-2/pages/6-3-taylor-and-maclaurin-series>: the definition of the n-th Taylor polynomial, "Taylor's Theorem with Remainder" in the same Lagrange form with the same bound `M|x−a|^(n+1)/(n+1)!`, and a proof that also rests on Rolle's theorem.
- Wikipedia, "Non-analytic smooth function", <https://en.wikipedia.org/wiki/Non-analytic_smooth_function>: a longer treatment of smooth functions that are not analytic. Its main example is `e^(−1/x)` for x>0, a close relative of this lesson's `e^(−1/x²)`; the argument is the same and the formulas differ.
- The main tutorial of this repository, [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md): the two-variable quadratic of Problem 7 with momentum and Adam run beside plain gradient descent, and a figure of the three paths.

**Unverified**

- The names attached to the results (Fermat, Rolle, Lagrange, Taylor) are the conventional ones; no historical source was opened, and this lesson makes no historical claim.
- The pronunciations given for "Rolle", "Lipschitz", ξ and η are common English-language classroom usage; no pronunciation source was opened.
- The remark that numerical libraries choose the degree of internal polynomial approximations from error bounds is a general statement about numerical practice; no specific library's source or documentation was opened for it.
- The value "about `10⁻⁴⁸³`" for `f(0.03)` was computed here as `−(1/0.03²)/ln 10≈−482.5` and is not from a source.

[Previous lesson](041_elementary_and_inverse_derivatives.md) · [Next lesson](043_integrals_as_limits_of_sums.md) · [Course map](../../COURSE_MAP.md)
