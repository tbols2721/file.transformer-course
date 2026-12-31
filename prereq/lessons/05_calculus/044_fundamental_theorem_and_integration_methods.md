# 044 The fundamental theorem and integration methods

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete lessons 037–043. You need continuity, derivatives and their rules, the mean-value and Taylor theorems, and the definite integral as a limit of sums. Elementary derivatives include powers, exponential functions, and logarithms. Keep domain restrictions visible when reversing a derivative rule.

## Learning goals

Prove the link between accumulation and instantaneous change. Evaluate definite integrals with antiderivatives while retaining the integral's meaning. Derive substitution and integration by parts, distinguish proper from improper integrals, and obtain a useful numerical error bound instead of trusting a plausible decimal.

## Accumulating a continuous function creates an antiderivative

Let f be continuous on [a,b], and define the accumulation function `G(x)=∫_a^x f(t) dt`. The letter t is the integration variable; x is the variable upper bound. Changing x changes how much of the original interval has been accumulated. This is a function, whereas `∫_a^b f(t) dt` with fixed a,b is one number.

Because f is bounded, say |f|≤M, integral bounds give `|G(y)−G(x)|≤M|y−x|`. Thus G is continuous, including at the endpoints. For an interior x and a sufficiently small nonzero h, additivity gives:

```text
[G(x+h)−G(x)]/h = (1/h) ∫_x^{x+h} f(t) dt.
```

Subtract f(x), treating it as a constant inside the integral. The absolute difference from f(x) is at most the largest value of `|f(t)−f(x)|` between x and x+h. This holds for either sign of h: reversing the interval changes the integral's sign, while division by the negative h changes it back. Continuity makes that largest deviation tend to zero. Therefore `G′(x)=f(x)`.

This is one part of the **fundamental theorem of calculus**: accumulating a continuous rate produces a function whose derivative is that rate. The proof uses shrinking interval averages. It does not assume that f is itself differentiable, nor that every discontinuous function satisfies the conclusion at its discontinuities. At endpoints the analogous statement is one-sided.

### Step by step: the accumulation function and its derivative

This part takes the section above one idea at a time: an integral whose upper limit is a variable, why that function is continuous, why its derivative is the rate, and what happens where the rate has a jump. [Lesson 043](043_integrals_as_limits_of_sums.md) defined the number `∫_a^b f(x) dx` from lower and upper sums. Nothing in that definition mentioned derivatives. This section proves the link.

#### Idea 1: an integral with a variable upper limit is a function

**Say it aloud.** Read `G(x)=∫_a^x f(t) dt` symbol by symbol as "G of x equals the integral from a to x of f of t, d t". By meaning: "G of x is the amount accumulated from the fixed starting point a up to the current point x". There are two letters, and they have different jobs. Say: "t is the integration variable: it runs over the interval from a to x and has no value outside the integral. x is the upper limit: it is the input of the function G." Do not write `∫_a^x f(x) dx`: that uses one letter for both jobs, and then the sentence "x runs from a to x" has no meaning.

**How to think about it.**

1. *What kind of object is `G`?* A function. Its input is a number `x` in `[a, b]`. Its output is a number, the integral over `[a, x]`. By contrast `∫_a^b f(t) dt` with both limits fixed is one number.
2. *What are its units?* The unit of `f` times the unit of `t`. If `f` is litres per minute and `t` is minutes, `G(x)` is litres: the volume delivered by time `x`.
3. *What is fixed and what varies?* The function `f` and the starting point `a` are fixed. The upper limit `x` varies.
4. *What is the smallest example?* A constant rate `f(t) = c` from `a = 0`: `G(x) = cx`, by the constant rule of lesson 043. The accumulated amount grows in proportion to `x`, and its slope is `c`, the rate. That is the whole theorem in the simplest case.
5. *What value does it have at the start?* `G(a) = ∫_a^a f = 0`: nothing has accumulated yet.
6. *What is it not saying?* `G` is not `f`. `G` is built from `f` by accumulating. The claim to be proved is about the slope of `G`.

**By hand, every step.** Take `f(t) = t` and `a = 0`. The region under the graph of `f` from 0 to `x` (for `x ≥ 0`) is a right triangle.

1. Its base runs from 0 to `x`: length `x`.
2. Its height at the right end is `f(x) = x`.
3. Area of a triangle: half of base times height. `G(x) = (1/2) × x × x = x²/2`. (Lesson 043 computed the case `x = 1`, `∫_0^1 x dx = 1/2`, from lower and upper sums.)
4. Values: `G(0) = 0`, `G(1) = 1/2`, `G(2) = 4/2 = 2`, `G(3) = 9/2`.
5. The slope of `x²/2` is `2x/2 = x` (power rule, [lesson 040](040_product_quotient_and_chain_rules.md)). And `x` is `f(x)`. For this example `G′(x) = f(x)`.

Check by a different route, straight from the definition of the derivative, at `x = 3`:

1. `G(3 + h) − G(3) = (3 + h)²/2 − 9/2`. (Substitute.)
2. `(3 + h)² = 9 + 6h + h²`. (Square of a sum.)
3. So the difference is `(9 + 6h + h² − 9)/2 = (6h + h²)/2 = 3h + h²/2`.
4. Divide by `h` (not zero): `[G(3 + h) − G(3)]/h = 3 + h/2`.
5. As `h → 0` this tends to 3, which is `f(3)`.

The quotient `3 + h/2` is the strip's average height. In this linear example it also equals the height at the midpoint, `f(3 + h/2)`. Idea 3 proves the statement about the average height for a general continuous rate; it does not identify that average with the midpoint height. For example, for `f(t) = t²` on `[0, 1]`, the average is `(∫_0^1 t² dt)/1 = 1/3` by lesson 043, while the midpoint height is `f(1/2) = 1/4`. The difference is `1/3 − 1/4 = 1/12`.

**In Python, line by line.** Exact fractions for the triangle example.

<!-- run:044-01 -->
```python
from fractions import Fraction as F


def G(x):
    """Area under f(t) = t from 0 to x: a right triangle with base x and height x."""
    return x * x / 2


x = F(3)
print("G(3) =", G(x), "  f(3) =", x)
print("    h    G(x+h)-G(x)   quotient   quotient - f(x)")
for h in (F(1), F(1, 2), F(1, 10), F(1, 100), F(-1, 100), F(-1, 10)):
    strip = G(x + h) - G(x)
    quotient = strip / h
    print(f"{str(h):>6}   {str(strip):>10}   {str(quotient):>8}   {str(quotient - x):>8}")
```
<!-- out:044-01 -->
```text
G(3) = 9/2   f(3) = 3
    h    G(x+h)-G(x)   quotient   quotient - f(x)
     1          7/2        7/2        1/2
   1/2         13/8       13/4        1/4
  1/10       61/200      61/20       1/20
 1/100    601/20000    601/200      1/200
-1/100   -599/20000    599/200     -1/200
 -1/10      -59/200      59/20      -1/20
```

- Lines 4 to 6 define `G` by the triangle formula.
- Line 9 fixes the point `x = 3`; line 10 prints `G(3) = 9/2` and `f(3) = 3`.
- Line 12 loops over six values of `h`: four positive and two negative.
- Line 13 computes the strip `G(x + h) − G(x)`: the amount accumulated between `x` and `x + h`.
- Line 14 divides by `h`: the difference quotient of `G`.
- Line 15 prints the row; the last column is the quotient minus `f(x)`.

The last column is exactly `h/2` in every row: `1/2, 1/4, 1/20, 1/200`, and `−1/200, −1/20` for negative `h`. For a negative `h` the strip is negative (`−599/20000`): moving the upper limit to the left removes area. Dividing a negative strip by a negative `h` gives a positive quotient, `599/200 = 2.995`, close to 3.

#### Idea 2: the accumulation function is continuous

**Say it aloud.** Read `|G(y)−G(x)|≤M|y−x|` as "the absolute value of G of y minus G of x is at most capital M times the absolute value of y minus x". By meaning: "moving the upper limit a short distance changes the accumulated amount by at most the largest rate times that distance".

**By hand, every step.** *To show:* if `|f(t)| ≤ M` on `[a, b]` then `|G(y) − G(x)| ≤ M|y − x|`, and therefore `G` is continuous. Take `x < y`.

1. `G(y) = ∫_a^y f = ∫_a^x f + ∫_x^y f = G(x) + ∫_x^y f`. (Additivity over neighbouring intervals, lesson 043.)
2. So `G(y) − G(x) = ∫_x^y f`. (Subtract `G(x)`.)
3. `−M ≤ f(t) ≤ M` on `[x, y]`. (The bound on `f`.)
4. `−M(y − x) ≤ ∫_x^y f ≤ M(y − x)`. (The bound rule of lesson 043: `m(b−a) ≤ ∫f ≤ M(b−a)`.)
5. So `|G(y) − G(x)| ≤ M(y − x) = M|y − x|`.
5a. The other orders. If `x > y`, run steps 1 to 5 with the names `x` and `y` swapped: they give `|G(x) − G(y)| ≤ M|x − y|`, which is the same inequality, because `|G(x) − G(y)| = |G(y) − G(x)|` and `|x − y| = |y − x|`. If `x = y`, both sides are 0. So the inequality holds for every pair of points.
6. Continuity: given ε > 0, choose `δ = ε/M` (if `M = 0`, any `δ > 0` works, because then `|G(y) − G(x)| ≤ 0 < ε`). Then `|y − x| < δ` gives `|G(y) − G(x)| ≤ M|y − x| < M(ε/M) = ε`.

Where the hypotheses were used: boundedness of `f` in step 3; integrability so that the integrals exist. Continuity of `f` was not used. So `G` is continuous even when `f` has jumps. A function with this property, a change in output bounded by a constant times the change in input, is called **Lipschitz continuous** with constant `M`; the name returns in [lesson 048](048_convexity_smoothness_and_gradient_descent.md).

#### Idea 3: the derivative of the accumulation function is the rate

**Say it aloud.** Read `[G(x+h)−G(x)]/h = (1/h) ∫_x^{x+h} f(t) dt` as "G of x plus h minus G of x, all over h, equals one over h times the integral from x to x plus h of f of t d t". By meaning: "the difference quotient of the accumulation is the average height of the rate over the thin strip from x to x plus h". Read `G′(x)=f(x)` as "G prime of x equals f of x": "the accumulation's rate of change at x is the rate f at x".

**How to think about it.**

1. *What has to be shown?* A limit: the difference quotient of `G` tends to `f(x)` as `h → 0`.
2. *What is the quotient?* The strip's area divided by its width. Area divided by width is an average height.
3. *Why should the average height tend to `f(x)`?* On a narrow strip next to `x`, a continuous `f` takes values close to `f(x)`. The average of numbers that are all close to `f(x)` is close to `f(x)`.
4. *Which hypothesis does the work?* Continuity of `f` at the point `x`. Without it the values on the strip need not be close to `f(x)` (Idea 4).
5. *What is it not saying?* It does not need `f` to be differentiable. `f` may have corners. It also does not say that `G′ = f` at a point where `f` jumps.

**By hand, every step.** *To show:* if `f` is continuous on `[a, b]` and `x` is an interior point, then `[G(x+h) − G(x)]/h → f(x)` as `h → 0`. *May be assumed:* additivity, linearity and the order rules for integrals (lesson 043), and the definition of continuity ([lesson 038](038_limits_and_continuity.md)).

1. `G(x + h) − G(x) = ∫_x^{x+h} f(t) dt`. (Additivity, as in Idea 2. For `h < 0` the integral runs "backwards" from `x` to `x + h`; lesson 043 defined `∫_b^a f = −∫_a^b f` so that this formula stays true.)
2. Write the number `f(x)` as an average of itself: `f(x) = (1/h) ∫_x^{x+h} f(x) dt`. (The integrand `f(x)` does not depend on `t`; it is a constant, so its integral is `f(x) × h`, and dividing by `h` returns `f(x)`.)
3. Subtract step 2 from the quotient: `[G(x+h) − G(x)]/h − f(x) = (1/h) ∫_x^{x+h} [f(t) − f(x)] dt`. (Linearity of the integral.)
4. Let `E(h)` be the largest value of `|f(t) − f(x)|` for `t` between `x` and `x + h`. (It exists by the extreme value theorem, because `|f(t) − f(x)|` is a continuous function of `t` on a closed interval.)
5. Case `h > 0`: `|∫_x^{x+h} [f(t) − f(x)] dt| ≤ ∫_x^{x+h} |f(t) − f(x)| dt ≤ E(h) × h`. (The rule `|∫f| ≤ ∫|f|`, then the bound rule with the width `h`.) Divide by `h`: the absolute value of the right side of step 3 is at most `E(h)`.
6. Case `h < 0`: the interval between `x + h` and `x` has width `|h|`. Reversing the limits changes the sign of the integral, and the absolute value removes that sign; the bound is `E(h) × |h|`. Dividing by `|h|` gives the same result: at most `E(h)`.
7. So for every nonzero `h`: `|[G(x+h) − G(x)]/h − f(x)| ≤ E(h)`.
8. Continuity of `f` at `x`: for every ε > 0 there is δ > 0 such that `|t − x| < δ` implies `|f(t) − f(x)| < ε`. If `|h| < δ`, every `t` between `x` and `x + h` is within δ of `x`, so `E(h) < ε`. (`E(h)` is one of the values `|f(t) − f(x)|`, by step 4.)
9. Therefore the quotient is within ε of `f(x)` whenever `0 < |h| < δ`. That is the definition of `G′(x) = f(x)`.

Where each hypothesis was used: integrability, so that `G` exists; continuity of `f` on the whole closed strip between `x` and `x + h`, in step 4, so that the extreme value theorem gives a largest value `E(h)`; and continuity of `f` at `x`, in step 8. Continuity at the single point `x` is the one that does the work. If `f` were only integrable and continuous at `x`, step 4 could fail: a largest value need not exist (for example `f(t) = t` for `0 ≤ t < h` with `f(h) = 0` has values arbitrarily close to `h` on `[0, h]` but never reaches `h`). The repair is to let `E(h)` be the supremum of `|f(t) − f(x)|` on the strip, which exists because `f` is bounded (lesson 037's completeness). Steps 5 to 7 use only "every value is at most `E(h)`", which the supremum also gives. To finish with the strict error inequality in the definition, start with any requested `ε > 0` and apply continuity with `ε/2`. Choose `δ > 0` so that `|t − x| < δ` gives `|f(t) − f(x)| < ε/2`. For `0 < |h| < δ`, the supremum satisfies `E(h) ≤ ε/2`, so step 7 gives `|[G(x+h) − G(x)]/h − f(x)| ≤ E(h) ≤ ε/2 < ε`. So the conclusion `G′(x) = f(x)` needs `f` continuous only at `x`. At the end points `a` and `b` only one sign of `h` is available, and the same argument gives a one-sided derivative.

**In Python, line by line.** A rate with no simple formula for its accumulation, `f(t) = e^{−t²}`. The integrals are midpoint sums with 2000 pieces, in plain Python with floats. The snippet prints the average of `f` on the strip, its distance from `f(x)`, and the proof's bound `E(h)`.

<!-- run:044-02 -->
```python
import math


def midpoint_integral(f, a, b, n=2000):
    """Midpoint sum with n equal pieces; the width is negative when b < a, which gives the sign rule."""
    width = (b - a) / n
    return sum(f(a + (k + 0.5) * width) for k in range(n)) * width


def f(t):
    return math.exp(-t * t)            # a continuous rate with no simple antiderivative


def G(x):
    return midpoint_integral(f, 0.0, x)


x = 0.7
print(f"f({x}) = {f(x):.6f}   G({x}) = {G(x):.6f}")
print("     h    average of f on the strip   minus f(x)   largest |f(t)-f(x)| on the strip")
for h in (0.4, 0.1, 0.01, 0.001, -0.001, -0.1):
    average = midpoint_integral(f, x, x + h) / h
    lo, hi = min(x, x + h), max(x, x + h)
    largest = max(abs(f(lo + (hi - lo) * j / 1000) - f(x)) for j in range(1001))
    print(f"{h:>6}    {average:.6f}                    {average - f(x):+.6f}    {largest:.6f}")
```
<!-- out:044-02 -->
```text
f(0.7) = 0.612626   G(0.7) = 0.600686
     h    average of f on the strip   minus f(x)   largest |f(t)-f(x)| on the strip
   0.4    0.448439                    -0.164187    0.314429
   0.1    0.569842                    -0.042785    0.085334
  0.01    0.608338                    -0.004289    0.008577
 0.001    0.612198                    -0.000429    0.000858
-0.001    0.613055                    +0.000429    0.000858
  -0.1    0.655321                    +0.042695    0.085050
```

- Lines 4 to 7 define a midpoint sum. `width` is `(b − a)/n`; when `b < a` it is negative, so the function returns the integral with reversed limits and the correct sign.
- Lines 10 and 11 define the rate. `math.exp(-t * t)` is `e` to the power `−t²`.
- Lines 14 and 15 define `G(x)` as the integral from 0 to `x`.
- Line 18 fixes `x = 0.7`; line 19 prints `f(x)` and `G(x)`.
- Line 21 loops over six strip widths, positive and negative.
- Line 22 computes the strip's integral divided by `h`: the average of `f` on the strip.
- Line 23 names the left and right ends of the strip whatever the sign of `h`.
- Line 24 scans 1001 points of the strip for the largest `|f(t) − f(x)|`, an estimate of `E(h)`.
- Line 25 prints the row.

Read the two right-hand columns. For `h = 0.4` the average differs from `f(x) ≈ 0.612626` by `0.164187`, and the bound `E(h)` is `0.314429`. For `h = 0.001` the difference is `0.000429` and the bound `0.000858`. In every row the difference is smaller than the bound, as step 7 of the proof says, and both shrink in proportion to `h`. The sign of the difference is negative for positive `h` because `f` decreases near 0.7: the strip to the right has lower heights.

**Picture.** Left panel: the rate `f(t) = e^{−t²}`. The striped blue region from 0 to `x = 0.7` is `G(x) ≈ 0.601`. The dotted orange strip from `x` to `x + h = 1.1` is `G(x + h) − G(x) ≈ 0.179` (to six decimals, `0.179376`). The red dashed segment across the strip is at the average height `0.179376/0.4 = 0.44844 ≈ 0.448`: a rectangle of that height on the strip has the same area as the strip. (Dividing the three-digit `0.179` by `0.4` would give `0.4475`; the average is computed from the unrounded area, and it is the `0.448439` printed by the snippet.) The black dot is `f(x) ≈ 0.613`. Right panel: the accumulation function `G`. The red dashed secant joins the points at `x` and `x + h`; its slope is the same number, about `0.448`. The blue dotted line is the tangent at `x`, with slope `f(x) ≈ 0.613`. Conclude: the slope of a secant of `G` is an average height of `f`, and as the strip narrows the average height closes in on `f(x)`, so the secant turns into the tangent.

![Left: a bell-shaped rate with the area from zero to x striped, a dotted strip from x to x plus h, and a dashed segment at the strip's average height; right: the accumulation function with a secant whose slope is that average height and a tangent whose slope is the rate at x](../../figures/044_accumulation.png)

**Moving picture.** [The slope of an accumulated area](../../viz/pages/044_fundamental_theorem.html) Watch G(x) accumulate under f(t) = exp(−t²), then hold x = 0.7 and shrink the orange strip. Its average height approaches f(x), while the matching secant of G approaches the tangent; the triangle and jump examples show the role of sign and continuity. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for x and h, plus a rate choice, 2 questions to answer before you look, and a Python program that prints the same numbers. Derive [G(3 + h) − G(3)]/h = 3 + h/2 for G(x) = x²/2 by hand first.

#### Idea 4: where the rate jumps, the accumulation has a corner

**How to think about it.** The proof used continuity of `f` at `x`. Test what happens without it. Take the step function of lesson 043: `f(t) = 0` for `t < 1/2` and `f(t) = 1` for `t ≥ 1/2`. Nothing accumulates before `1/2`, and after that the amount grows at rate 1: `G(x) = 0` for `x ≤ 1/2` and `G(x) = x − 1/2` for `x ≥ 1/2`.

**By hand, every step.** The two one-sided difference quotients of `G` at `x = 1/2`, for `h > 0`.

1. From the right: `[G(1/2 + h) − G(1/2)]/h = [(1/2 + h − 1/2) − 0]/h = h/h = 1`.
2. From the left: `[G(1/2 − h) − G(1/2)]/(−h) = [0 − 0]/(−h) = 0`.
3. The right limit is 1 and the left limit is 0. They differ, so `G` has no derivative at `1/2`.
4. Yet `G` is continuous there (Idea 2): `G(1/2) = 0` and both formulas give 0 at `1/2`.

<!-- run:044-03 -->
```python
from fractions import Fraction as F


def step(t):
    return 0 if t < F(1, 2) else 1           # jumps at t = 1/2


def G(x):
    """Integral of the step from 0 to x: nothing accumulates before 1/2, then rate 1."""
    return max(F(0), x - F(1, 2))


x = F(1, 2)
print("      h   [G(x+h)-G(x)]/h at x = 1/2")
for h in (F(1, 10), F(1, 100), F(1, 1000)):
    right = (G(x + h) - G(x)) / h
    left = (G(x - h) - G(x)) / (-h)
    print(f"{str(h):>7}   from the right: {right}   from the left: {left}")
print("at x = 3/4, where the step is continuous:")
x = F(3, 4)
for h in (F(1, 10), F(1, 100)):
    print(f"{str(h):>7}   from the right: {(G(x + h) - G(x)) / h}   from the left: {(G(x - h) - G(x)) / (-h)}")
```
<!-- out:044-03 -->
```text
      h   [G(x+h)-G(x)]/h at x = 1/2
   1/10   from the right: 1   from the left: 0
  1/100   from the right: 1   from the left: 0
 1/1000   from the right: 1   from the left: 0
at x = 3/4, where the step is continuous:
   1/10   from the right: 1   from the left: 1
  1/100   from the right: 1   from the left: 1
```

- Lines 4 and 5 define the step. Lines 8 to 10 define its accumulation: `max(F(0), x - F(1, 2))` is 0 until `x` passes `1/2` and `x − 1/2` afterwards.
- Lines 15 to 18 print the right and left quotients at `1/2` for three values of `h`: always 1 and 0.
- Lines 19 to 22 repeat at `x = 3/4`, where the step is continuous: both quotients are 1, which is `f(3/4)`.

**Picture.** Left panel: the rate, 0 and then 1, with a jump at `1/2`. Right panel: its accumulation, flat and then rising with slope 1. The red dot marks the corner at `1/2`: slope 0 from the left, slope 1 from the right. Conclude that integrating smooths: a jump in the rate becomes a corner in the accumulation, which is continuous but not differentiable at that point. The theorem `G′(x) = f(x)` holds at every point where `f` is continuous, and can fail where it is not.

![Left: a step function that jumps from zero to one at one half; right: its accumulation function, flat up to one half and then a straight line of slope one, with the corner marked](../../figures/044_corner.png)

**Common mistake.** Writing `d/dx ∫_a^x f(t) dt = f(x) − f(a)`. This mixes up the two parts of the theorem: `F(x) − F(a)` belongs to evaluation with an antiderivative `F` (next section), and the derivative of the accumulation is `f(x)` alone. Test it on the output of the second snippet above. There `a = 0`, `x = 0.7`, `f(x) ≈ 0.612626` and `f(0) = e⁰ = 1`. The wrong formula predicts a slope of `0.612626 − 1 = −0.387374`. The measured quotients are `0.612198` (for `h = 0.001`) and `0.613055` (for `h = −0.001`): close to `f(x)`, nowhere near `−0.387`. How to notice: the lower limit `a` is a constant; changing `x` does not move it, so it cannot contribute to the rate of change. A second check: `G` must increase wherever `f` is positive, and a negative slope contradicts that.

**Why a researcher cares.** Two places where the accumulation function and its derivative are used under other names.

*Cumulative distribution functions.* For a random quantity with density `p`, the accumulation function `F(t) = ∫_{−∞}^{t} p(x) dx` is called the **cumulative distribution function**, CDF: the probability of landing at or below `t`. (The lower limit `−∞` is an improper integral, defined later in this lesson.) The theorem of this section says that, where the density is continuous, the density is the derivative of the CDF. The main tutorial states the pair in [section 7 of Math Foundations 4](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#density).

*Running totals in code.* For a list of numbers the accumulation is the running total, and the difference of neighbouring running totals returns the original numbers. This is the same theorem for finite sums, and the proof is a telescoping sum.

<!-- run:044-23 -->
```python
import numpy as np

rates = np.array([3, 1, 4, 1, 5, 9])             # six amounts added one after another
running = np.cumsum(rates)                        # running totals: the discrete accumulation
print("amounts       :", rates)
print("running totals:", running)
print("differences   :", np.diff(running, prepend=0))
print("sum of amounts 3 to 5 (positions 2, 3, 4):", rates[2:5].sum(), "= running[4] - running[1] =", running[4] - running[1])
```
<!-- out:044-23 -->
```text
amounts       : [3 1 4 1 5 9]
running totals: [ 3  4  8  9 14 23]
differences   : [3 1 4 1 5 9]
sum of amounts 3 to 5 (positions 2, 3, 4): 10 = running[4] - running[1] = 10
```

- Line 3 holds six amounts. Line 4, `np.cumsum`, returns the running totals: `3`, `3+1`, `3+1+4`, and so on.
- Line 7, `np.diff(running, prepend=0)`, subtracts each running total from the next one (after putting a 0 in front): it returns the original amounts. Differencing undoes accumulating.
- Line 8 computes a sum over a range two ways: directly, and as a difference of two running totals, `running[4] - running[1]`. That is the discrete form of `∫_a^b f = F(b) − F(a)`, the next section's formula.

The same operation appears in text generation. Nucleus (top-p) sampling sorts the next-token probabilities in descending order and keeps a prefix according to its accumulated probability. The implementation in [Chapter 19](../../../tutorial/19_build_a_modern_gpt.md) uses `probs.cumsum(dim=-1) - probs > top_p` (in the code block of its sampling section). Subtracting the current probability leaves the mass before that token. The code drops a token only when that preceding mass is greater than `p`, so exact equality can retain an extra token. For probabilities `[1/2, 1/4, 1/4]` and `p = 3/4`, the preceding masses are `[0, 1/2, 3/4]`. None is greater than `3/4`, so all three tokens stay, although the first two already total `3/4`. This implementation does not always keep the smallest prefix that reaches `p`. What goes wrong when the two roles are confused: a running total is compared with a threshold that was meant for a single probability, or a density is read as a probability. The accumulated quantity and its rate have different units and different meanings.

## Antiderivatives evaluate definite integrals

An **antiderivative** of f on an interval is a differentiable function F satisfying F′=f there. The accumulation function supplies one when f is continuous. Suppose another antiderivative F is continuous on [a,b] and has derivative f in the interior. Then `(F−G)′=0`. By the mean-value theorem, F−G is constant on the interval. Since G(a)=0, this constant is F(a), giving:

```text
∫_a^b f(x) dx = F(b)−F(a).
```

This is the evaluation part of the fundamental theorem. Notation `[F(x)]_a^b` means F(b)−F(a), upper endpoint minus lower endpoint. The theorem explains why reversing differentiation computes an accumulation that was originally defined independently through sums.

For example, F(x)=x³/3 has derivative x², so `∫_0^1 x² dx=1/3`, agreeing with lesson 043's bounds. The agreement connects two proofs of the same quantity. For f(x)=2x on [−1,2], the integral is `2²−(−1)²=3`. Integrating |2x| instead gives five because the negative contribution on [−1,0] is reversed in sign.

The **indefinite integral** notation `∫f(x)dx=F(x)+C` describes a family of antiderivatives, not an unevaluated definite accumulation. On a connected interval, any two antiderivatives differ by a constant, as the mean-value argument proved. On a disconnected domain, each interval component can have its own constant. For 1/x on the nonzero reals, ln|x| is an antiderivative, but a constant chosen on x>0 need not equal the one chosen on x<0.

### Step by step: evaluating a definite integral with an antiderivative

The previous section built one antiderivative of a continuous `f`: its accumulation function. This section shows that any other antiderivative does the same job, which turns the computation of an integral into two substitutions and one subtraction. There are four ideas: what an antiderivative is, the proof of the evaluation formula, how to carry out an evaluation, and what "+ C" means.

#### Idea 1: an antiderivative is a function whose derivative is the given function

**Say it aloud.** Read "F′=f on an interval" as "F prime equals f on the interval": "at every point of the interval, the slope of F is the value of f". Say "F is an antiderivative of f", with "an", not "the": there are many.

**How to think about it.**

1. *What kind of object is an antiderivative?* A function `F`, together with an interval on which `F′(x) = f(x)` at every point.
2. *How do you find one?* By reading a derivative rule backwards. Every derivative rule of [lesson 041](041_elementary_and_inverse_derivatives.md) gives one antiderivative.
3. *How do you check a candidate?* Differentiate it. This check is mechanical and is always available. Guessing an antiderivative is an art; verifying one is a calculation.
4. *What would break it?* A point where `F` has no derivative, or a domain that is not an interval (Idea 4).
5. *What is it not saying?* It does not say that every function has an antiderivative given by a formula. The accumulation function `∫_0^x e^{−t²} dt` of the previous part is an antiderivative of `e^{−t²}`, and no finite formula in powers, exponentials, logarithms and trigonometric functions equals it.

The derivative rules of lessons 040 and 041, read backwards:

| Function `f(x)` | An antiderivative `F(x)` | Check: `F′(x)` | Where |
|---|---|---|---|
| `x^n`, with `n ≠ −1` | `x^(n+1)/(n+1)` | `(n+1)x^n/(n+1) = x^n` | where `x^n` is defined |
| `1/x` | `ln x` | `1/x` | `x > 0` |
| `e^x` | `e^x` | `e^x` | all `x` |
| `e^(kx)`, with `k ≠ 0` | `e^(kx)/k` | `k e^(kx)/k = e^(kx)` (chain rule) | all `x` |
| `cos x` | `sin x` | `cos x` | all `x` |
| `sin x` | `−cos x` | `−(−sin x) = sin x` | all `x` |
| `1/(1+x²)` | `arctan x` | `1/(1+x²)` | all `x` |

**In Python, line by line.** SymPy is a library for exact symbolic algebra (introduced in the step-by-step part of [lesson 011](../02_algebra/011_polynomials_factoring_and_domains.md)). The snippet differentiates each candidate and compares the result with the function.

<!-- run:044-24 -->
```python
import sympy as sp

x = sp.symbols("x", positive=True)
table = [
    ("x**3", x ** 3, x ** 4 / 4),
    ("1/x**2", 1 / x ** 2, -1 / x),
    ("sqrt(x)", sp.sqrt(x), sp.Rational(2, 3) * x ** sp.Rational(3, 2)),
    ("1/x", 1 / x, sp.log(x)),
    ("exp(x)", sp.exp(x), sp.exp(x)),
    ("exp(2x)", sp.exp(2 * x), sp.exp(2 * x) / 2),
    ("cos(x)", sp.cos(x), sp.sin(x)),
    ("sin(x)", sp.sin(x), -sp.cos(x)),
    ("1/(1+x**2)", 1 / (1 + x ** 2), sp.atan(x)),
]
for name, f, F in table:
    passed = sp.simplify(sp.diff(F, x) - f) == 0
    print(f"f = {name:<11} F = {str(F):<12} derivative of F equals f: {passed}")
```
<!-- out:044-24 -->
```text
f = x**3        F = x**4/4       derivative of F equals f: True
f = 1/x**2      F = -1/x         derivative of F equals f: True
f = sqrt(x)     F = 2*x**(3/2)/3 derivative of F equals f: True
f = 1/x         F = log(x)       derivative of F equals f: True
f = exp(x)      F = exp(x)       derivative of F equals f: True
f = exp(2x)     F = exp(2*x)/2   derivative of F equals f: True
f = cos(x)      F = sin(x)       derivative of F equals f: True
f = sin(x)      F = -cos(x)      derivative of F equals f: True
f = 1/(1+x**2)  F = atan(x)      derivative of F equals f: True
```

- Line 3 creates a symbol `x` and tells SymPy that it stands for a positive number, so that `sqrt(x)` and `log(x)` are defined.
- Lines 4 to 14 list triples: a label, a function `f` and a candidate antiderivative `F`. `sp.Rational(2, 3)` is the exact fraction two thirds.
- Line 15 loops over the triples. Line 16 computes `F′ − f` with `sp.diff(F, x)`, simplifies it, and tests whether the result is zero.
- Line 17 prints the verdict.

All nine rows print `True`. SymPy writes the natural logarithm as `log` and arctan as `atan`.

#### Idea 2: the proof that `∫_a^b f = F(b) − F(a)`

**Say it aloud.** Read `∫_a^b f(x) dx = F(b)−F(a)` as "the integral from a to b of f of x d x equals F of b minus F of a". By meaning: "the amount accumulated over the interval equals the rise of any antiderivative from the left end to the right end".

**How to think about it.** There are two antiderivatives in play: the accumulation function `G`, which is tied to the integral by its definition, and some other antiderivative `F` that you found from a table. The proof shows that they differ by a constant, and then the constant cancels in a difference.

**By hand, every step.** *To show:* if `f` is continuous on `[a, b]`, and `F` is continuous on `[a, b]` with `F′ = f` on the open interval `(a, b)`, then `∫_a^b f = F(b) − F(a)`. *May be assumed:* the previous section (`G` is continuous on `[a, b]` and `G′ = f` on `(a, b)`), and the mean value theorem of [lesson 042](042_mean_value_and_taylor_theorems.md).

1. Define `H(x) = F(x) − G(x)` on `[a, b]`. (A new function, the difference.)
2. `H` is continuous on `[a, b]` and differentiable on `(a, b)`. (Differences of such functions are such functions.)
3. `H′(x) = F′(x) − G′(x) = f(x) − f(x) = 0` for every `x` in `(a, b)`. (Derivative of a difference; then both derivatives equal `f`.)
4. Take any `x` with `a < x ≤ b`. The mean value theorem on `[a, x]` gives a point `c` in `(a, x)` with `H(x) − H(a) = H′(c)(x − a)`. (This is where it matters that the domain is an interval: `c` lies between `a` and `x`, and `H′` must exist there.)
5. `H′(c) = 0` by step 3, so `H(x) − H(a) = 0`. So `H(x) = H(a)` for every `x`: `H` is constant.
6. `H(a) = F(a) − G(a) = F(a) − 0 = F(a)`. (`G(a) = ∫_a^a f = 0`.)
7. `H(b) = F(b) − G(b)`, and `H(b) = H(a) = F(a)`. So `F(b) − G(b) = F(a)`.
8. Rearrange: `G(b) = F(b) − F(a)`. And `G(b) = ∫_a^b f`. That is the claim.

Where each hypothesis was used: continuity of `f`, to know `G′ = f` (step 3); the interval, for the mean value theorem (step 4); `F′ = f` at every interior point, in step 3. If `F′ = f` fails at even one interior point, step 4 is not available, and the formula can give a wrong number (see the common mistake below).

#### Idea 3: carrying out an evaluation

**Say it aloud.** Read `[F(x)]_a^b` as "F of x, evaluated from a to b", meaning "F at b minus F at a". Upper limit first, then subtract the value at the lower limit.

**By hand, every step.** `∫_0^1 x² dx`.

1. Find an antiderivative. Power rule backwards with `n = 2`: `F(x) = x³/3`.
2. Check it. `F′(x) = 3x²/3 = x²`. Correct on all of `[0, 1]`.
3. Evaluate at the upper limit: `F(1) = 1³/3 = 1/3`.
4. Evaluate at the lower limit: `F(0) = 0³/3 = 0`.
5. Subtract: `1/3 − 0 = 1/3`.

Check by a different route: lesson 043 found the same number from lower and upper sums, `7/32 ≤ 1/3 ≤ 15/32` at `n = 4` and a gap of `1/n` for every `n`. Two independent arguments give one value.

`∫_{−1}^{2} 2x dx`.

1. Antiderivative: `F(x) = x²`. Check: `F′(x) = 2x`.
2. Upper limit: `F(2) = 4`. Lower limit: `F(−1) = (−1)² = 1`.
3. Subtract: `4 − 1 = 3`.

Check by geometry. On `[0, 2]` the graph of `2x` bounds a triangle with base 2 and height 4, area `1/2 × 2 × 4 = 4`, above the axis. On `[−1, 0]` it bounds a triangle with base 1 and height 2, area 1, below the axis. Signed total: `4 − 1 = 3`.

`∫_{−1}^{2} |2x| dx`. The function `|2x|` is continuous on `[−1, 2]`, so the theorem applies to it, but it is given by two different formulas, `−2x` on `[−1, 0]` and `2x` on `[0, 2]`, so split the interval at 0 (additivity) and use a simple antiderivative on each piece. The corner of `|2x|` at 0 is not the reason for the split: the theorem needs the integrand to be continuous and to have an antiderivative, not to be differentiable itself. (One antiderivative works on the whole interval: `F(x) = x|x|`, whose derivative is `2|x| = |2x|`, including at 0, where `[F(h) − F(0)]/h = h|h|/h = |h| → 0`. It gives `F(2) − F(−1) = 4 − (−1) = 5`, the same as below.)

1. On `[−1, 0]`, `2x ≤ 0`, so `|2x| = −2x`. An antiderivative is `−x²`. `[−x²]_{−1}^{0} = (−0²) − (−(−1)²) = 0 − (−1) = 1`.
2. On `[0, 2]`, `|2x| = 2x`. `[x²]_0^2 = 4 − 0 = 4`.
3. Add: `1 + 4 = 5`.

Check by geometry: the two triangles now both count as positive, `1 + 4 = 5`.

**In Python, line by line.** Exact fractions: the evaluation, the bracket from lesson 043's sums, the effect of a constant, and the two integrals of `2x`.

<!-- run:044-04 -->
```python
from fractions import Fraction as F


def F_anti(x):
    return x ** 3 / 3                 # candidate antiderivative of x*x


def lower_upper(n):
    width = F(1, n)
    lower = sum(F(k, n) ** 2 * width for k in range(n))
    upper = sum(F(k, n) ** 2 * width for k in range(1, n + 1))
    return lower, upper


value = F_anti(F(1)) - F_anti(F(0))
print("F(1) - F(0) =", value)
for n in (4, 100):
    lower, upper = lower_upper(n)
    print(f"n={n}: lower sum {lower} <= {value} <= upper sum {upper}: {lower <= value <= upper}")

for C in (0, 5, F(-7, 2)):
    shifted = (F_anti(F(1)) + C) - (F_anti(F(0)) + C)
    print(f"with C = {C}: [F + C] from 0 to 1 = {shifted}")

print("integral of 2x from -1 to 2:", F(2) ** 2 - F(-1) ** 2)
left_part = 0 - (-(F(-1) ** 2))       # antiderivative -x*x on [-1, 0], where |2x| = -2x
right_part = F(2) ** 2 - 0            # antiderivative x*x on [0, 2], where |2x| = 2x
print("integral of |2x| from -1 to 2:", left_part, "+", right_part, "=", left_part + right_part)
```
<!-- out:044-04 -->
```text
F(1) - F(0) = 1/3
n=4: lower sum 7/32 <= 1/3 <= upper sum 15/32: True
n=100: lower sum 6567/20000 <= 1/3 <= upper sum 6767/20000: True
with C = 0: [F + C] from 0 to 1 = 1/3
with C = 5: [F + C] from 0 to 1 = 1/3
with C = -7/2: [F + C] from 0 to 1 = 1/3
integral of 2x from -1 to 2: 3
integral of |2x| from -1 to 2: 1 + 4 = 5
```

- Lines 4 and 5 define the candidate antiderivative `x³/3`.
- Lines 8 to 12 are lesson 043's lower and upper sums for `x²` with `n` equal pieces.
- Line 15 evaluates `F(1) − F(0)`; line 16 prints `1/3`.
- Lines 17 to 19 check that the value lies between the lower and the upper sum for `n = 4` and `n = 100`.
- Lines 21 to 23 add a constant `C` to the antiderivative and evaluate again. The value is `1/3` each time.
- Line 25 evaluates `[x²]_{−1}^{2}`.
- Lines 26 to 28 evaluate the absolute-value integral in its two parts.

The same three integrals in SymPy, which finds the antiderivatives itself:

<!-- run:044-05 -->
```python
import sympy as sp

x = sp.symbols("x")
print("antiderivative of x**2:", sp.integrate(x ** 2, x))
print("its derivative:", sp.diff(sp.integrate(x ** 2, x), x))
print("integral of x**2 from 0 to 1:", sp.integrate(x ** 2, (x, 0, 1)))
print("integral of 2x from -1 to 2:", sp.integrate(2 * x, (x, -1, 2)))
print("integral of |2x| from -1 to 2:", sp.integrate(sp.Abs(2 * x), (x, -1, 2)))
print("antiderivative of 1/x:", sp.integrate(1 / x, x))
```
<!-- out:044-05 -->
```text
antiderivative of x**2: x**3/3
its derivative: x**2
integral of x**2 from 0 to 1: 1/3
integral of 2x from -1 to 2: 3
integral of |2x| from -1 to 2: 5
antiderivative of 1/x: log(x)
```

- Line 4: `sp.integrate(x ** 2, x)` with a bare symbol returns an antiderivative, `x**3/3`. SymPy does not print a `+ C`.
- Line 5 differentiates that result and gets `x**2` back.
- Lines 6 to 8: with a triple `(x, a, b)`, `sp.integrate` returns the definite integral. `sp.Abs` is the absolute value.
- Line 9: for `1/x` SymPy prints `log(x)`, an antiderivative on `x > 0` only. Idea 4 explains what is missing.

**Picture.** Left panel: the accumulation, the striped area under `x²` from 0 to 1, equal to `1/3`. Right panel: three antiderivatives `x³/3 + C`, with `C = 0`, `0.3` and `−0.2`, drawn with different line styles. They are the same curve moved up or down. The double arrow at the right edge of each curve is its rise from `x = 0` to `x = 1`, and every arrow has the same length, `1/3`. Conclude that the definite integral is the rise of an antiderivative, and that the vertical position of the antiderivative, the constant, does not affect a rise.

![Left: the area under x squared from zero to one; right: three vertically shifted copies of x cubed over three, each with an arrow showing the same rise of one third between zero and one](../../figures/044_evaluation.png)

#### Idea 4: the constant of integration, and domains with a gap

**Say it aloud.** Read `∫f(x)dx=F(x)+C` as "the indefinite integral of f of x d x equals F of x plus C", and by meaning as "the family of all antiderivatives of f on an interval: one of them, plus an arbitrary constant". An indefinite integral is a family of functions. A definite integral is a number. The same sign ∫ is used for both; the limits tell you which one you have.

**How to think about it.**

1. *Why do two antiderivatives on an interval differ by a constant?* The proof in Idea 2, steps 1 to 5, shows it: their difference has derivative zero on an interval, and the mean value theorem makes it constant.
2. *Why does the constant vanish from a definite integral?* `(F(b) + C) − (F(a) + C) = F(b) − F(a)`. The snippet above showed it for three values of `C`.
3. *What if the domain is not an interval?* The mean value theorem compares two points through all the points between them. If the function is undefined somewhere between, the argument stops. Each connected piece of the domain then gets its own constant.

**By hand, every step.** `f(x) = 1/x` on the domain `x ≠ 0`.

1. For `x > 0`: `(ln x)′ = 1/x`. (Lesson 041.)
2. For `x < 0`: `ln(−x)` is defined, and by the chain rule `(ln(−x))′ = (1/(−x)) × (−1) = 1/x`.
3. Both cases are covered by `ln|x|`, so `ln|x|` is an antiderivative of `1/x` on `x ≠ 0`.
4. Define `K(x) = ln|x| + 5` for `x > 0` and `K(x) = ln|x| − 2` for `x < 0`. On each side `K′(x) = 1/x`. So `K` is also an antiderivative on `x ≠ 0`.
5. `K(x) − ln|x|` is 5 on the right and −2 on the left: not one constant. No theorem is contradicted, because the domain `x ≠ 0` is two intervals, and the "differ by a constant" result holds on each interval separately.

**Common mistake.** Applying `F(b) − F(a)` across a point where the function is not defined. Take `f(x) = 1/x²` on `[−1, 1]`. The function is positive wherever it is defined. Its antiderivative from the table is `−1/x`.

<!-- run:044-06 -->
```python
def f(x):
    return 1 / (x * x)                   # positive wherever it is defined; not defined at x = 0


def F_anti(x):
    return -1 / x                        # its derivative is 1/(x*x) on x < 0 and on x > 0


print("formula F(1) - F(-1) =", F_anti(1.0) - F_anti(-1.0))
print("check on [1, 2], where the theorem applies: F(2) - F(1) =", F_anti(2.0) - F_anti(1.0))

for n in (10, 100, 1000, 10000):
    width = 2 / n
    total = sum(f(-1 + (k + 0.5) * width) for k in range(n)) * width
    print(f"midpoint sum on [-1, 1] with n={n:>5}: {total:.1f}")

try:
    print(f(0.0))
except ZeroDivisionError as error:
    print(type(error).__name__ + ":", error)
```
<!-- out:044-06 -->
```text
formula F(1) - F(-1) = -2.0
check on [1, 2], where the theorem applies: F(2) - F(1) = 0.5
midpoint sum on [-1, 1] with n=   10: 47.4
midpoint sum on [-1, 1] with n=  100: 491.5
midpoint sum on [-1, 1] with n= 1000: 4932.8
midpoint sum on [-1, 1] with n=10000: 49346.0
ZeroDivisionError: float division by zero
```

The formula gives `F(1) − F(−1) = −1 − 1 = −2`: a negative "integral" of a positive function. The midpoint sums are `47.4`, `491.5`, `4932.8`, `49346.0`, growing about tenfold each time the number of pieces grows tenfold. The last line shows only that the code cannot evaluate `f(0)`: it raises `ZeroDivisionError`. Divergence needs a separate argument. For even `n`, the two midpoints nearest 0 are `−1/n` and `1/n`. Each has height `n²` and width `2/n`, so those two terms alone total `4n`. Every other term is positive, so the midpoint sums grow without bound.

The function is unbounded near 0, so it is not Riemann integrable on `[−1, 1]`, and `F(x) = −1/x` is not continuous there. The hypotheses of the evaluation theorem fail. To check the improper integral, split at 0 as the later section defines: `∫_{−1}^{−ε} x^{−2} dx = [−1/x]_{−1}^{−ε} = 1/ε − 1`, and `∫_ε^1 x^{−2} dx = [−1/x]_ε^1 = −1 + 1/ε`. Each tends to positive infinity as `ε → 0+`. By contrast, `1/√x` is also undefined at 0, but `∫_ε^1 x^{−1/2} dx = [2√x]_ε^1 = 2 − 2√ε → 2`. An undefined endpoint alone does not decide convergence. On `[1, 2]`, where the evaluation theorem's hypotheses hold, the formula gives the correct `0.5`. How to notice: check the sign and the hypotheses before evaluating, then test each required improper limit separately.

- Lines 1 and 2 define `f`; lines 5 and 6 define the antiderivative `−1/x`.
- Line 9 applies the formula blindly on `[−1, 1]`; line 10 applies it on `[1, 2]`.
- Lines 12 to 15 compute midpoint sums on `[−1, 1]`. With an even number of pieces no midpoint is exactly 0, so no error is raised, and the sum grows without limit.
- Lines 17 to 20 evaluate `f(0.0)` inside `try` and print the name and message of the exception.

**Why a researcher cares.** Closed-form evaluation is how exact reference values are obtained: the normalising constant of a density, the mean of a distribution, the exact value that a numerical routine or a Monte Carlo estimate is tested against. The check "differentiate the proposed antiderivative and compare" is the same discipline as gradient checking in deep learning, where a hand-derived backward pass is compared with a difference quotient of the forward pass; [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) of the main tutorial is titled "Gradient checking as a discipline", and Problem 5 below writes the analogous checker for antiderivatives. What goes wrong when the hypotheses are skipped: a formula is evaluated across a singularity, as in the snippet above, and the code returns a finite, wrong number with no warning.

## Substitution is the chain rule read backward

Suppose f is continuous on an interval and g is continuously differentiable on [α,β], with its values in that interval. “Continuously differentiable” means g′ exists and is continuous. If F′=f, the chain rule gives `(F(g(t)))′=f(g(t))g′(t)`. Applying the fundamental theorem yields:

```text
∫_α^β f(g(t)) g′(t) dt
 = F(g(β))−F(g(α))
 = ∫_{g(α)}^{g(β)} f(u) du.
```

The substitution u=g(t) changes both the expression and the bounds. Writing `du=g′(t)dt` is a compact way to remember this proved relation; it is not permission to cancel undefined infinitesimal objects arbitrarily.

For `∫_0^1 2t/(1+t²) dt`, choose u=1+t². The new endpoints are one and two, and the derivative factor is 2t. The result is `∫_1^2 1/u du=ln 2`. Omitting the factor 2t would describe a different integral. Another example is `∫_0^2 t sqrt(1+t²) dt=(1/3)(5^(3/2)−1)`, using half the derivative factor and the antiderivative `(2/3)u^(3/2)`.

This derivative-form substitution does not require g to be one-to-one: it accounts for orientation through g′. For g(t)=t² on [−1,1], `∫_{−1}^1 2t f(t²)dt=∫_1^1 f(u)du=0`. If instead you try to express t uniquely as a function of u, monotonicity or splitting into monotone pieces becomes necessary. Later probability and multivariable change-of-variables formulas will introduce absolute Jacobian factors for unsigned density measures. Those are related formulas with different hypotheses, not a reason to insert an absolute value into this signed one-dimensional identity.

### Step by step: substitution, with every step named

Substitution is one identity, proved from the chain rule and the evaluation theorem. This part restates the proof, then works each example of the section as a numbered procedure in which every step has a name. There are four ideas: the identity and its proof, the procedure, what happens when `g` is not one-to-one, and the two mistakes that the procedure prevents.

#### Idea 1: the identity and why it is true

**Say it aloud.** Read `∫_α^β f(g(t)) g′(t) dt = ∫_{g(α)}^{g(β)} f(u) du` as "the integral from alpha to beta of f of g of t, times g prime of t, d t, equals the integral from g of alpha to g of beta of f of u, d u". By meaning: "if the integrand is an outer function of an inner function, multiplied by the derivative of the inner function, then the inner function can be renamed as one new variable, provided the limits are converted to that variable". α and β are the Greek letters alpha and beta; they are the limits in the old variable `t`.

**How to think about it.**

1. *What kind of statement is it?* An equality of two numbers: two definite integrals over two different intervals, with two different integrands.
2. *What are the hypotheses?* `g` is continuously differentiable on `[α, β]` (its derivative exists and is continuous). `f` is continuous on an interval that contains every value `g(t)`. These make both integrands continuous, so both integrals exist.
3. *Where does it come from?* The chain rule says `(F(g(t)))′ = F′(g(t)) g′(t)`. If `F′ = f`, the right side is `f(g(t)) g′(t)`: the integrand on the left of the identity. So `F(g(t))` is an antiderivative of that integrand.
4. *What is `du = g′(t) dt`?* A bookkeeping rule that reproduces the identity: when `u = g(t)`, replace `g′(t) dt` by `du`. The original text is careful: it is a compact way to remember a proved relation, not a division of infinitely small numbers.
5. *What does it mean in a picture?* A short piece of the `t` axis of width `Δt` near `t` (read "delta t": the capital Greek letter Δ marks a width or change in `t`, as in the widths `Δx_i` of lesson 043) is carried by `g` to a piece of the `u` axis of width about `g′(t)Δt` (the derivative as local stretching factor, [lesson 039](039_derivatives_as_local_linear_maps.md)). The height `f(u)` times that stretched width equals `f(g(t)) g′(t)` times `Δt`. The factor `g′(t)` in the integrand pays for the change of width.

**By hand, every step.** *To show* the identity under the hypotheses of point 2. Let `F` be an antiderivative of `f` (one exists: the accumulation function of `f`).

1. Define `K(t) = F(g(t))` on `[α, β]`. (A composition.)
2. `K′(t) = F′(g(t)) g′(t) = f(g(t)) g′(t)`. (Chain rule, [lesson 040](040_product_quotient_and_chain_rules.md); then `F′ = f`.)
3. `K′` is continuous, because `f`, `g` and `g′` are. So the evaluation theorem applies to the left integral with the antiderivative `K`: `∫_α^β f(g(t)) g′(t) dt = K(β) − K(α)`.
4. `K(β) − K(α) = F(g(β)) − F(g(α))`. (Definition of `K`.)
5. The evaluation theorem applied to `f` with the antiderivative `F` between the limits `g(α)` and `g(β)`: `∫_{g(α)}^{g(β)} f(u) du = F(g(β)) − F(g(α))`.
6. Steps 3 to 5: both integrals equal the same number. That is the identity.

Notice that step 5 works whether `g(α)` is smaller or larger than `g(β)`: the evaluation formula and the orientation rule `∫_b^a = −∫_a^b` agree.

#### Idea 2: the procedure, on the section's two examples

**By hand, every step.** `∫_0^1 2t/(1+t²) dt`.

1. *Spot the inner function.* The denominator `1 + t²` is an expression inside another operation (a reciprocal), and its derivative `2t` is present as a factor. Candidate: `g(t) = 1 + t²`.
2. *Name the new variable.* `u = 1 + t²`.
3. *Differentiate the inner function.* `du/dt = 2t`, recorded as `du = 2t dt`. (Power rule.)
4. *Identify the outer function.* The integrand is `(1/(1+t²)) × 2t = f(g(t)) g′(t)` with `f(u) = 1/u`.
5. *Check the hypotheses.* `g` is a polynomial, so `g′(t) = 2t` is continuous. For `t` in `[0, 1]`, `g(t)` runs from 1 to 2, and `f(u) = 1/u` is continuous on `[1, 2]` because `u` is never 0 there.
6. *Convert the limits.* Lower: `t = 0` gives `u = 1 + 0² = 1`. Upper: `t = 1` gives `u = 1 + 1² = 2`.
7. *Rewrite the integral in u.* `∫_1^2 (1/u) du`. No `t` is left anywhere.
8. *Find an antiderivative.* `ln u`, valid for `u > 0`. (Table.)
9. *Evaluate.* `[ln u]_1^2 = ln 2 − ln 1 = ln 2 − 0 = ln 2 ≈ 0.693147`.

Check by a different route: go back to `t` and differentiate. The antiderivative in `t` is `ln(1 + t²)`. Its derivative by the chain rule is `(1/(1 + t²)) × 2t`, the integrand. And `[ln(1 + t²)]_0^1 = ln 2 − ln 1 = ln 2`. The same number.

`∫_0^2 t √(1+t²) dt`.

1. *Spot the inner function.* `1 + t²` is inside a square root. Its derivative is `2t`. The factor present is `t`, which is half of `2t`.
2. *Name.* `u = 1 + t²`.
3. *Differentiate.* `du = 2t dt`.
4. *Adjust the constant.* `t dt = (1/2)(2t dt) = (1/2) du`. (Multiply and divide by 2; a constant factor may be moved outside an integral by linearity. Only constants can be adjusted this way. A missing factor that depends on `t` cannot be supplied.)
5. *Check the hypotheses.* `g′` is continuous; for `t` in `[0, 2]`, `u` runs from 1 to 5; `√u` is continuous there.
6. *Convert the limits.* `t = 0` gives `u = 1`. `t = 2` gives `u = 1 + 4 = 5`.
7. *Rewrite.* `∫_1^5 √u × (1/2) du = (1/2) ∫_1^5 u^(1/2) du`.
8. *Antiderivative.* Power rule backwards with `n = 1/2`: `u^(3/2)/(3/2) = (2/3) u^(3/2)`.
9. *Evaluate.* `(1/2) × (2/3) × [u^(3/2)]_1^5 = (1/3)(5^(3/2) − 1^(3/2)) = (1/3)(5^(3/2) − 1)`.
10. *Decimal.* `5^(3/2) = 5 × √5 ≈ 5 × 2.236068 = 11.180340`. So the value is about `10.180340/3 ≈ 3.393447`.

Check by a different route: differentiate `(1/3)(1 + t²)^(3/2)`. Chain rule: `(1/3) × (3/2)(1 + t²)^(1/2) × 2t = t(1 + t²)^(1/2)`. That is the integrand.

**In Python, line by line.** Plain Python with floats. The first snippet computes the original integral in `t` and the transformed integral in `u` numerically and compares them with `ln 2`. Then it compares them piece by piece.

<!-- run:044-07 -->
```python
import math


def midpoint_integral(f, a, b, n=1000):
    width = (b - a) / n
    return sum(f(a + (k + 0.5) * width) for k in range(n)) * width


in_t = midpoint_integral(lambda t: 2 * t / (1 + t * t), 0.0, 1.0)     # the original integral
in_u = midpoint_integral(lambda u: 1 / u, 1.0, 2.0)                   # after u = 1 + t*t
print(f"integral in t from 0 to 1: {in_t:.8f}")
print(f"integral in u from 1 to 2: {in_u:.8f}")
print(f"ln 2                     : {math.log(2):.8f}")

print("piece by piece, four pieces in t:")
for k in range(4):
    t0, t1 = k / 4, (k + 1) / 4
    u0, u1 = 1 + t0 * t0, 1 + t1 * t1
    area_t = midpoint_integral(lambda t: 2 * t / (1 + t * t), t0, t1)
    area_u = midpoint_integral(lambda u: 1 / u, u0, u1)
    print(f"  t from {t0} to {t1}  ->  u from {u0} to {u1}:  area in t {area_t:.6f}   area in u {area_u:.6f}")
```
<!-- out:044-07 -->
```text
integral in t from 0 to 1: 0.69314726
integral in u from 1 to 2: 0.69314715
ln 2                     : 0.69314718
piece by piece, four pieces in t:
  t from 0.0 to 0.25  ->  u from 1.0 to 1.0625:  area in t 0.060625   area in u 0.060625
  t from 0.25 to 0.5  ->  u from 1.0625 to 1.25:  area in t 0.162519   area in u 0.162519
  t from 0.5 to 0.75  ->  u from 1.25 to 1.5625:  area in t 0.223144   area in u 0.223144
  t from 0.75 to 1.0  ->  u from 1.5625 to 2.0:  area in t 0.246860   area in u 0.246860
```

- Lines 4 to 6 define a midpoint sum with 1000 pieces.
- Line 9 integrates `2t/(1+t²)` over `t` from 0 to 1. The `lambda` writes the integrand in place.
- Line 10 integrates `1/u` over `u` from 1 to 2.
- Lines 11 to 13 print both and `math.log(2)`. `math.log` is the natural logarithm.
- Line 16 loops over four pieces of the `t` interval. Line 17 names the ends of the piece.
- Line 18 converts both ends to `u` with `u = 1 + t²`.
- Lines 19 and 20 integrate each integrand over its own piece; line 21 prints the pair.

The two totals, `0.69314726` and `0.69314715`, agree with `ln 2 ≈ 0.69314718` to six decimals: all three round to `0.693147`. They do not agree to seven: rounded to seven decimals (from the unrounded values) they are `0.6931473`, `0.6931471` and `0.6931472`, and the first total is about `8.3 × 10⁻⁸` from `ln 2`. The remaining difference is the error of the midpoint rule. The piece-by-piece lines are the stronger statement: the piece `t` from 0.25 to 0.5 has area `0.162519`, and its image, `u` from 1.0625 to 1.25, has the same area `0.162519`. The identity holds on every sub-interval, not only on the whole.

**Picture.** Left panel: the integrand in `t`, with the interval `[0, 1]` cut into four pieces of equal width; each piece has its own hatch pattern and is labelled with its number and area. Right panel: the integrand `1/u` on `[1, 2]`, cut at the images of the same points: `1, 1.0625, 1.25, 1.5625, 2`. The pieces now have unequal widths: piece 1 is narrow because `g′(t) = 2t` is small near `t = 0`, and piece 4 is wide because `g′` is large near `t = 1`. Compare the labels: piece `k` on the left and piece `k` on the right have the same area. Conclude that substitution reshapes each piece (wider and lower, or narrower and taller) and keeps its area.

![Left: the curve two t over one plus t squared on zero to one divided into four pieces with different hatch patterns; right: the curve one over u on one to two divided into the four corresponding pieces of unequal width, each with the same area as its partner](../../figures/044_substitution.png)

#### Idea 3: the inner function does not have to be one-to-one

**How to think about it.** The identity was proved without assuming that `g` increases. If `g` goes up and then comes back, the `u` integral covers some ground forwards and then the same ground backwards, and those contributions cancel. The signed factor `g′(t)` does the accounting: it is negative while `g` decreases.

**By hand, every step.** `∫_{−1}^{1} 2t(1 + t²) dt` with `u = t²`.

1. `u = t²`, `du = 2t dt`, `f(u) = 1 + u`.
2. Limits: `t = −1` gives `u = 1`. `t = 1` gives `u = 1`.
3. `∫_1^1 (1 + u) du = 0`. (Equal limits.)

Check by a different route: expand, `2t(1 + t²) = 2t + 2t³`, with antiderivative `t² + t⁴/2`. `[t² + t⁴/2]_{−1}^{1} = (1 + 1/2) − (1 + 1/2) = 0`. The same.

What it is not saying: the formula with `g′(t)` is the signed one-dimensional rule. The original text warns that the change-of-variables formula for probability densities uses `|g′|` instead (there `g` is the map from the variable whose density you want back to the variable whose density you know; the worked example below makes this concrete); that is a different formula for a different object (an unsigned density), met under "Why a researcher cares" below.

#### Idea 4: the two mistakes the procedure prevents

**Common mistake.** First: converting the integrand to `u` and leaving the limits in `t`. Second: forgetting the factor `g′(t)`. The snippet shows the output of each, and checks the two other results of this part.

<!-- run:044-08 -->
```python
import math


def midpoint_integral(f, a, b, n=1000):
    width = (b - a) / n
    return sum(f(a + (k + 0.5) * width) for k in range(n)) * width


right = math.log(2) - math.log(1)                 # limits changed: u runs from 1 to 2
print(f"limits changed to u = 1 and u = 2: {right:.6f}")

try:
    wrong = math.log(1) - math.log(0)             # limits left at t = 0 and t = 1
    print(wrong)
except ValueError as error:
    print("limits left at 0 and 1:", type(error).__name__ + ":", error)

no_factor = midpoint_integral(lambda t: 1 / (1 + t * t), 0.0, 1.0)
print(f"without the factor 2t the integral is {no_factor:.6f}; pi/4 = {math.pi / 4:.6f}")

second = midpoint_integral(lambda t: t * math.sqrt(1 + t * t), 0.0, 2.0)
print(f"t*sqrt(1+t*t) from 0 to 2: numeric {second:.6f}   formula {(5 ** 1.5 - 1) / 3:.6f}")

loop = midpoint_integral(lambda t: 2 * t * (1 + t * t), -1.0, 1.0)
print(f"2t(1+t*t) from -1 to 1: numeric {loop:.6f}   (u = t*t runs from 1 back to 1)")
```
<!-- out:044-08 -->
```text
limits changed to u = 1 and u = 2: 0.693147
limits left at 0 and 1: ValueError: math domain error
without the factor 2t the integral is 0.785398; pi/4 = 0.785398
t*sqrt(1+t*t) from 0 to 2: numeric 3.393446   formula 3.393447
2t(1+t*t) from -1 to 1: numeric 0.000000   (u = t*t runs from 1 back to 1)
```

- Line 9 is the correct evaluation with converted limits: `ln 2 − ln 1`.
- Lines 12 to 16 evaluate `ln u` at the old limits 0 and 1. `math.log(0)` raises `ValueError`, and the `except` clause prints its name and message.
- Line 18 integrates `1/(1+t²)` with the factor `2t` left out; line 19 prints it beside `π/4`.
- Lines 21 and 22 check the second example numerically against `(5^(3/2) − 1)/3`.
- Lines 24 and 25 check the integral over `[−1, 1]` of Idea 3.

Leaving the limits at 0 and 1 asks for `ln 0`, which does not exist: Python reports `ValueError: math domain error`. This time the mistake is loud. With other functions it is silent: the wrong limits give a finite wrong number. How to notice: after step 7 of the procedure, no `t` may remain, and that includes the limits; say "u runs from 1 to 2" aloud. Leaving out the factor `2t` gives `0.785398`, which is `π/4`: the integral of `1/(1+t²)` is `arctan 1`, a different integral with a different value from `ln 2 ≈ 0.693147`. How to notice: differentiate your answer; the chain rule will produce the factor that the integrand must contain.

**Why a researcher cares.** Changing variables in a probability density is this identity. Suppose a random quantity `X` has the density `p(x) = 2x` on `[0, 1]` (the example of lesson 043), and `Y = 2X + 3`. Then `Y` lies in `[3, 5]`, and the probability that `Y ≤ 4` is the probability that `X ≤ 1/2`:

1. `P(X ≤ 1/2) = ∫_0^{1/2} 2x dx = [x²]_0^{1/2} = 1/4`.
2. Substitute `y = 2x + 3`, so `x = (y − 3)/2` and `dx = (1/2) dy`. Limits: `x = 0` gives `y = 3`; `x = 1/2` gives `y = 4`.
3. `∫_0^{1/2} 2x dx = ∫_3^4 2 × ((y − 3)/2) × (1/2) dy = ∫_3^4 (y − 3)/2 dy`.
4. So the density of `Y` is `p_Y(y) = (y − 3)/2` on `[3, 5]`: the old density evaluated at `(y − 3)/2`, times the factor `1/2`.
5. Check: `∫_3^4 (y − 3)/2 dy = [(y − 3)²/4]_3^4 = 1/4 − 0 = 1/4`. And the total, `[(y − 3)²/4]_3^5 = 4/4 = 1`: a density.

The factor `1/2` is the reason a density is not transformed by plugging in alone: stretching the axis by 2 spreads the same probability over twice the width, so the height halves. The main tutorial works the same pattern in the exercises of [section 7 of Math Foundations 4](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#density) ("Substitution in its probability integral gives dx=dy/|a|"). In the substitution identity's names, the map here is `x = g(y) = (y − 3)/2`, from the new variable `y` back to the old variable `x`, and the factor is `g′(y) = 1/2`; it is not the derivative 2 of the forward map `y = 2x + 3`, it is one over it. For a decreasing map the factor is `|g′(y)|`, with the same `g` (the map back from `y` to `x`), because a density is unsigned. For example `Y = −2X + 3` sends `[0, 1]` to `[1, 3]`, and `x = g(y) = (3 − y)/2` has `g′(y) = −1/2`. The signed identity flips the limits (`x = 0` gives `y = 3`, `x = 1/2` gives `y = 2`), and flipping them back turns `−1/2` into `+1/2 = |g′(y)|`. So `p_Y(y) = 2 × ((3 − y)/2) × (1/2) = (3 − y)/2` on `[1, 3]`, and `∫_1^3 (3 − y)/2 dy = [−(3 − y)²/4]_1^3 = 0 − (−1) = 1`. What goes wrong in research when the factor is dropped: a model that transforms a random variable (a normalising flow, a reparameterised sample) reports densities that do not integrate to one, and its log-likelihoods are wrong by the missing log of the stretching factor. The repository's test [code/nn/test_nn_nn3.py](../../../code/nn/test_nn_nn3.py), lines 79 to 83, checks exactly this for the map `z = (x − 1)/2`: the density includes a division by 2, and the test asserts that it integrates to 1.

## Integration by parts reverses the product rule

For continuously differentiable u and v on [a,b], `(uv)′=u′v+uv′`. Integrate and rearrange:

```text
∫_a^b u(x)v′(x) dx
 = [u(x)v(x)]_a^b − ∫_a^b u′(x)v(x) dx.
```

This is **integration by parts**. Choose u so differentiation simplifies it and choose v′ so an antiderivative v is available. It transforms the problem; it does not guarantee every choice makes the new integral easier.

For `∫_0^1 x e^x dx`, set u=x and v′=e^x. Then u′=1 and v=e^x, so the result is `e−∫_0^1 e^x dx=e−(e−1)=1`. The boundary term is essential. Dropping it would produce the wrong sign and magnitude.

For x>0, an antiderivative of ln x follows by taking u=ln x and v′=1: `∫ln x dx=x ln x−x+C`. Differentiating the proposed answer is a useful verification step: the product rule gives ln x+1, and subtracting the derivative of x removes the extra one. State the domain before treating a logarithmic expression as a real-valued function.

### Step by step: integration by parts, with every step named

Integration by parts is the product rule integrated once. This part proves the formula, sets out a fixed procedure, and applies it to each example of the section, naming every step. There are four ideas: the formula and its proof, the procedure, the choice of the two factors, and the trick of using `v′ = 1`.

#### Idea 1: the formula and why it is true

**Say it aloud.** Read `∫_a^b u(x)v′(x) dx = [u(x)v(x)]_a^b − ∫_a^b u′(x)v(x) dx` as "the integral from a to b of u times v prime equals u times v evaluated from a to b, minus the integral from a to b of u prime times v". By meaning: "to integrate a product, move the derivative from one factor to the other; the price is a boundary term and a minus sign". The term `[u v]_a^b` is called the **boundary term**, because it uses only the values at the two ends.

**How to think about it.**

1. *What kind of statement is it?* An equality of numbers. It does not compute an integral. It trades one integral for another one, which you hope is easier.
2. *What are the hypotheses?* `u` and `v` are continuously differentiable on `[a, b]`: both have continuous derivatives. Then every integrand in the formula is continuous.
3. *Where does it come from?* The product rule `(uv)′ = u′v + uv′` ([lesson 040](040_product_quotient_and_chain_rules.md)), integrated over `[a, b]`.
4. *When is it useful?* When `u′v` is easier to integrate than `uv′`: typically when differentiating `u` makes it simpler (a power of `x` loses a degree; `ln x` becomes `1/x`) and integrating `v′` does not make it worse (`e^x` stays `e^x`).
5. *What is it not saying?* It is not `∫uv′ = (∫u)(∫v′)`. There is no rule that the integral of a product is the product of the integrals.

**By hand, every step.** *To show* the formula under the hypotheses of point 2.

1. `(uv)′(x) = u′(x)v(x) + u(x)v′(x)` for every `x` in `[a, b]`. (Product rule.)
2. Both sides are continuous functions, so both can be integrated over `[a, b]`: `∫_a^b (uv)′ dx = ∫_a^b u′v dx + ∫_a^b uv′ dx`. (Linearity of the integral, lesson 043.)
3. The left side: `uv` is an antiderivative of `(uv)′`, so by the evaluation theorem `∫_a^b (uv)′ dx = u(b)v(b) − u(a)v(a) = [uv]_a^b`.
4. So `[uv]_a^b = ∫_a^b u′v dx + ∫_a^b uv′ dx`.
5. Subtract `∫_a^b u′v dx` from both sides: `∫_a^b uv′ dx = [uv]_a^b − ∫_a^b u′v dx`.

#### Idea 2: the procedure, on `∫_0^1 x e^x dx`

**By hand, every step.**

1. *Split the integrand into two factors.* `x e^x = u × v′` with `u(x) = x` and `v′(x) = e^x`. (Why this way round: differentiating `x` gives the constant 1, which removes the factor `x`.)
2. *Differentiate u.* `u′(x) = 1`. (Power rule.)
3. *Integrate v′.* `v(x) = e^x`. Check: `(e^x)′ = e^x`. (Any one antiderivative will do; take the constant as 0.)
4. *Check the hypotheses.* `x` and `e^x` have continuous derivatives on `[0, 1]`.
5. *Write the four pieces in a table* before substituting anything:

   | | function | value at `x = 0` | value at `x = 1` |
   |---|---|---|---|
   | `u` | `x` | `0` | `1` |
   | `v` | `e^x` | `1` | `e` |
   | `u′` | `1` | | |
   | `v′` | `e^x` | | |

6. *Boundary term.* `[uv]_0^1 = u(1)v(1) − u(0)v(0) = 1 × e − 0 × 1 = e`.
7. *Remaining integral.* `∫_0^1 u′v dx = ∫_0^1 1 × e^x dx = [e^x]_0^1 = e − 1`.
8. *Subtract.* `∫_0^1 x e^x dx = e − (e − 1) = e − e + 1 = 1`.

Check by a different route: find the antiderivative and differentiate it. From steps 6 and 7 with a variable upper end, the antiderivative is `x e^x − e^x = (x − 1)e^x`. Product rule: `((x − 1)e^x)′ = 1 × e^x + (x − 1)e^x = x e^x`. That is the integrand. And `[(x − 1)e^x]_0^1 = 0 × e − (−1) × 1 = 1`.

**In Python, line by line.** Plain Python with floats: every term of the formula as a number.

<!-- run:044-09 -->
```python
import math


def midpoint_integral(f, a, b, n=1000):
    width = (b - a) / n
    return sum(f(a + (k + 0.5) * width) for k in range(n)) * width


e = math.e
boundary = 1 * e - 0 * 1                                   # u(1)v(1) - u(0)v(0) with u = x, v = e**x
remaining = midpoint_integral(lambda x: 1 * math.exp(x), 0.0, 1.0)    # integral of u'v
direct = midpoint_integral(lambda x: x * math.exp(x), 0.0, 1.0)       # integral of u v'
print(f"boundary term [uv]: {boundary:.6f}")
print(f"integral of u'v   : {remaining:.6f}   (e - 1 = {e - 1:.6f})")
print(f"boundary - integral of u'v: {boundary - remaining:.6f}")
print(f"direct numeric integral of x*e**x: {direct:.6f}")
print(f"boundary term dropped: {-remaining:.6f}")

other = midpoint_integral(lambda x: math.exp(x) * x * x / 2, 0.0, 1.0)   # the other choice: u = e**x, v = x*x/2
print(f"other choice: [e**x * x*x/2] - integral of e**x * x*x/2 = {e / 2:.6f} - {other:.6f} = {e / 2 - other:.6f}")
```
<!-- out:044-09 -->
```text
boundary term [uv]: 2.718282
integral of u'v   : 1.718282   (e - 1 = 1.718282)
boundary - integral of u'v: 1.000000
direct numeric integral of x*e**x: 1.000000
boundary term dropped: -1.718282
other choice: [e**x * x*x/2] - integral of e**x * x*x/2 = 1.359141 - 0.359141 = 1.000000
```

- Lines 4 to 6 define a midpoint sum with 1000 pieces.
- Line 10 computes the boundary term from the table: `1 × e − 0 × 1`.
- Line 11 integrates `u′v = 1 × e^x` numerically. Line 12 integrates the original product `x e^x` numerically.
- Lines 13 to 16 print the boundary term, the remaining integral, their difference, and the direct value.
- Line 17 prints what is left when the boundary term is forgotten.
- Lines 19 and 20 try the other split, discussed in Idea 3.

The boundary term `2.718282` minus the remaining integral `1.718282` is `1.000000`, and the direct numerical integral is `1.000000`.

**Picture.** A way to see the formula as areas. Two shorthands first, the same bookkeeping as `du = g′(t) dt` in substitution: `du` stands for `u′(x) dx` and `dv` for `v′(x) dx`. So `∫ v du` means `∫_0^1 v(x) u′(x) dx`, the integral of `u′v` in the formula, and `∫ u dv` means `∫_0^1 u(x) v′(x) dx`, the integral of `uv′`. Plot the point `(u(x), v(x)) = (x, e^x)` as `x` goes from 0 to 1: the black path from `(0, 1)` to `(1, e)`. The rectangle with corners `(0, 0)` and `(1, e)` has area `u(1)v(1) = e`. The path cuts it in two. The blue striped region below the path is `∫ v du = ∫_0^1 e^x × 1 dx = e − 1 ≈ 1.718`: for each small step `du` along the horizontal axis, a strip of height `v`. The orange dotted region to the left of the path is `∫ u dv = ∫_0^1 x e^x dx = 1`: for each small step `dv` up the vertical axis, a strip of length `u`. The two regions fill the big rectangle, apart from the start rectangle with corners `(0, 0)` and `(u(0), v(0))`, which here has area `0 × 1 = 0`. So `e − 0 = 1 + (e − 1)`: that is the formula `[uv] = ∫u dv + ∫v du`. Conclude: the boundary term is the area of a rectangle, and the two integrals are the two parts into which the path divides it.

![A rectangle from the origin to the point one, e, divided by a rising curve into a striped region below the curve and a dotted region to its left](../../figures/044_parts_rectangle.png)

#### Idea 3: choosing which factor is u

**How to think about it.** The formula is true for either split. One split helps and the other does not. Ask two questions before choosing: "which factor becomes simpler when I differentiate it?" (that one is `u`) and "can I integrate the other factor?" (that one is `v′`). A common guide lists function types in the order in which they make a good `u`: logarithms, inverse trigonometric functions, powers of `x`, trigonometric functions, exponentials. It is a guide and not a theorem.

**By hand, every step.** The other split for `∫_0^1 x e^x dx`: `u = e^x`, `v′ = x`.

1. `u′ = e^x`, `v = x²/2`.
2. Boundary term: `[e^x × x²/2]_0^1 = e/2 − 0 = e/2 ≈ 1.359141`.
3. Remaining integral: `∫_0^1 e^x × x²/2 dx`. The power of `x` went up from 1 to 2. This is harder than the integral you started with.

The last line of the snippet output checks the formula numerically for this split: `1.359141 − 0.359141 = 1.000000`. This choice raises the polynomial degree and makes the remaining integral harder. The snippet evaluates it numerically, but repeated integration by parts also gives an exact answer. An antiderivative is `A(x) = e^x(x²/2 − x + 1)`: the product rule gives `A′(x) = e^x[(x²/2 − x + 1) + (x − 1)] = x²e^x/2`. Thus the remaining integral is `A(1) − A(0) = e/2 − 1 ≈ 0.3591409142`, and the original expression is `e/2 − (e/2 − 1) = 1`.

**By hand, every step.** Exercise 4 of this lesson, `∫_0^1 x e^{2x} dx`, slowly.

1. *Split.* `u = x`, `v′ = e^{2x}`.
2. *Differentiate u.* `u′ = 1`.
3. *Integrate v′.* `v = e^{2x}/2`. Check with the chain rule: `(e^{2x}/2)′ = 2e^{2x}/2 = e^{2x}`. (The division by 2 is the step most often forgotten.)
4. *Boundary term.* `[x e^{2x}/2]_0^1 = 1 × e²/2 − 0 × 1/2 = e²/2`.
5. *Remaining integral.* `∫_0^1 1 × e^{2x}/2 dx = (1/2) [e^{2x}/2]_0^1 = (1/2)(e²/2 − 1/2) = e²/4 − 1/4`.
6. *Subtract.* `e²/2 − (e²/4 − 1/4) = e²/2 − e²/4 + 1/4 = e²/4 + 1/4 = (e² + 1)/4`.
7. *Decimal.* `e² ≈ 7.389056`, so the value is about `8.389056/4 = 2.097264`.

This agrees with the lesson's solution `(e²+1)/4`.

#### Idea 4: one factor can be the constant 1

**How to think about it.** `ln x` is a single function, not a visible product. Write it as `ln x × 1`. Then `u = ln x` has the simple derivative `1/x`, and `v′ = 1` has the antiderivative `v = x`. This works because differentiating a logarithm removes the logarithm.

**By hand, every step.** `∫ ln x dx` for `x > 0`, as an indefinite integral (the same formula without limits: `∫uv′ = uv − ∫u′v`, plus a constant).

1. *Split.* `u = ln x`, `v′ = 1`.
2. *Differentiate u.* `u′ = 1/x`.
3. *Integrate v′.* `v = x`.
4. *Product term.* `uv = x ln x`.
5. *Remaining integral.* `∫ u′v dx = ∫ (1/x) × x dx = ∫ 1 dx = x`.
6. *Subtract and add the constant.* `∫ ln x dx = x ln x − x + C`.
7. *Check by differentiating.* `(x ln x − x)′ = 1 × ln x + x × (1/x) − 1 = ln x + 1 − 1 = ln x`. (Product rule on `x ln x`.)

A definite value: `∫_1^e ln x dx = [x ln x − x]_1^e = (e × 1 − e) − (1 × 0 − 1) = 0 − (−1) = 1`. (`ln e = 1`, `ln 1 = 0`.)

**In Python, line by line.** SymPy confirms each result of this part.

<!-- run:044-10 -->
```python
import sympy as sp

x = sp.symbols("x", positive=True)
print("x*e**x from 0 to 1:", sp.integrate(x * sp.exp(x), (x, 0, 1)))
print("x*e**(2x) from 0 to 1:", sp.integrate(x * sp.exp(2 * x), (x, 0, 1)))
print("antiderivative of ln x:", sp.integrate(sp.log(x), x))
print("derivative of x*ln(x) - x:", sp.simplify(sp.diff(x * sp.log(x) - x, x)))
print("ln x from 1 to e:", sp.integrate(sp.log(x), (x, 1, sp.E)))
print("x*e**(-x) from 0 to 1:", sp.integrate(x * sp.exp(-x), (x, 0, 1)), "=", round(float(1 - 2 / sp.E), 6))
```
<!-- out:044-10 -->
```text
x*e**x from 0 to 1: 1
x*e**(2x) from 0 to 1: 1/4 + exp(2)/4
antiderivative of ln x: x*log(x) - x
derivative of x*ln(x) - x: log(x)
ln x from 1 to e: 1
x*e**(-x) from 0 to 1: 1 - 2*exp(-1) = 0.264241
```

- Line 3 declares `x` positive so that `log(x)` is defined.
- Line 4: the definite integral of `x e^x`, exactly 1.
- Line 5: Exercise 4. SymPy prints `1/4 + exp(2)/4`, which is `(e² + 1)/4`.
- Line 6: the antiderivative of `ln x`, printed as `x*log(x) - x`.
- Line 7 differentiates that antiderivative and simplifies: `log(x)`.
- Line 8: the integral from 1 to `e`; `sp.E` is SymPy's exact `e`.
- Line 9: `∫_0^1 x e^{−x} dx = 1 − 2/e ≈ 0.264241`, needed for the common mistake below and for Problem 3.

**Common mistake.** Dropping the boundary term, or losing the sign of `v`. *Dropping the boundary term* means writing `∫uv′ = −∫u′v`. For `∫_0^1 x e^x dx` that gives `−1.718282` (the line "boundary term dropped" in the first snippet of this part): a negative value for a function that is positive on `(0, 1]`. How to notice: check the sign against the integrand, and fill in the table of step 5, which has cells for the end values of `u` and `v`. *Losing the sign of v* happens with `v′ = e^{−x}`: the antiderivative is `v = −e^{−x}`, because the chain rule supplies a factor `−1`. Using `v = e^{−x}` for `∫_0^1 x e^{−x} dx` gives `[x e^{−x}]_0^1 − ∫_0^1 e^{−x} dx = e^{−1} − (1 − e^{−1}) = 2/e − 1 ≈ −0.264241`. The correct value is `+0.264241` (last line of the SymPy output). How to notice: differentiate your `v` before using it. Problem 3 below repairs this error line by line.

**Why a researcher cares.** The mean of a continuous random variable is an integral of `x` times a density, and for the most common densities that product is integrated by parts. For the exponential density `p(x) = 2e^{−2x}` on `x ≥ 0`, the mean `∫_0^∞ x × 2e^{−2x} dx` needs integration by parts and an improper integral; the next part works it out and gets `1/2`, and Problem 6 checks it by sampling. More generally, integration by parts is the standard way to move a derivative off a function you cannot differentiate and onto one you can. The boundary term then has to be shown to vanish, or kept; an argument that silently assumes "the boundary term is zero" is one of the first things to check when a derivation in a paper does not reproduce. The Beta-prior example in [Math Foundations 4](../../../tutorial/00_math_foundations_4_probability_statistics_information.md) (search for "Beta prior") uses a density proportional to `p^(α−1)(1−p)^(β−1)`. For whole numbers α and β its normalising constant can be computed by repeated integration by parts, each round lowering one exponent by one; this lesson does not carry that computation out.

## Improper integrals introduce another limit

Lesson 043 defined the proper Riemann integral for bounded functions on finite closed intervals. An unbounded endpoint or an infinite interval requires a new definition. For example:

```text
∫_0^1 f(x) dx := lim_{ε→0+} ∫_ε^1 f(x) dx
∫_1^∞ f(x) dx := lim_{R→∞} ∫_1^R f(x) dx,
```

when the finite-interval integrals exist and these limits are finite. For an expression I(R), the statement `lim_{R→∞} I(R)=L` means: for every ε>0 there is a threshold R₀ such that every R>R₀ satisfies `|I(R)−L|<ε`. Saying I(R) grows to positive infinity instead means that for every height M there is an R₀ after which I(R)>M; this is not a finite limit. These definitions make the endpoint notation precise. The displayed integrals are **improper integrals**. If the required finite limit does not exist, say the integral diverges; do not treat infinity as an ordinary endpoint to substitute into a formula.

For x^−1/2 on (0,1], the truncated integral is `2−2 sqrt(ε)`, tending to two. For 1/x on (0,1], it is `−ln ε`, which grows without bound, so the improper integral diverges. Both functions are unbounded near zero; that fact alone does not decide convergence.

Similarly, for p>1, `∫_1^R x^(−p)dx=(1−R^(1−p))/(p−1)` tends to 1/(p−1). For p=1 the truncated value is ln R, diverging; for p<1 it also grows without bound by the power formula. This is a convergence statement with a parameter condition, not merely an antiderivative lookup.

If there is a singularity inside an interval, split there and require both one-sided improper integrals to converge separately. The expression `∫_{−1}^1 1/x dx` is not a convergent improper integral: each side diverges. Symmetric truncation gives cancellation, but that is a different notion, called a Cauchy principal value. Naming a different limit does not turn it into the original integral.

### Step by step: improper integrals, one limit at a time

The Riemann integral of lesson 043 needs a bounded function on a closed, bounded interval. This part extends it in two directions, an integrand that is unbounded near an end point and an interval of infinite length, and in both cases the extension is a limit of ordinary integrals. There are four ideas: the definition, the power family worked in full, why symmetric cancellation is not convergence, and the exponential density on `[0, ∞)`.

#### Idea 1: an improper integral is a limit of ordinary integrals

**Say it aloud.** Read `∫_0^1 x^{−1/2} dx := lim_{ε→0+} ∫_ε^1 x^{−1/2} dx` as "the integral from zero to one of x to the minus one half, d x, is defined as the limit, as epsilon tends to zero from above, of the integral from epsilon to one of x to the minus one half, d x". The sign `:=`, as in the original text's display, is read "is defined as"; with a plain `=` say "equals". By meaning: "cut off the troublesome end at a small distance epsilon, integrate what remains, and ask whether the result settles as the cut moves to the end". "ε → 0+" is read "epsilon tends to zero from the right" or "from above": ε is positive and shrinking. Read `∫_1^∞ f(x) dx` as "the integral from one to infinity of f": "the limit, as capital R tends to infinity, of the integral from one to R".

**How to think about it.**

1. *What kind of object is it?* A limit of numbers. For each cutoff there is an ordinary integral, which is a number; the improper integral is the limit of those numbers, if the limit exists and is finite.
2. *What are the words?* If the limit exists as a finite number the integral **converges**. Otherwise it **diverges**.
3. *Why is a new definition needed?* `x^{−1/2}` is unbounded on `(0, 1]`, so no upper sum is finite, and lesson 043's definition does not apply. On `[1, ∞)` no partition into finitely many pieces of finite width exists.
4. *What is "∞" here?* Not a number. `R → ∞` means: for every bound, `R` is eventually larger. Nothing is ever evaluated "at infinity".
5. *What does the procedure look like?* Four moves: (a) find every troublesome point (an end at infinity, or a point where the integrand is unbounded); (b) replace it by a cutoff letter; (c) compute the ordinary integral as a formula in the cutoff; (d) take the limit.
6. *What if there are two troublesome points?* Split the integral so that each part has one, and require every part to converge on its own (Idea 3).

**By hand, every step.** `∫_0^1 x^{−1/2} dx`.

1. *Find the trouble.* `x^{−1/2} = 1/√x` grows without bound as `x → 0+`. The right end, 1, is fine.
2. *Cut off.* For `0 < ε < 1` the function is continuous on `[ε, 1]`, so `∫_ε^1 x^{−1/2} dx` is an ordinary integral.
3. *Antiderivative.* Power rule backwards with `n = −1/2`: `x^{1/2}/(1/2) = 2x^{1/2} = 2√x`. Check: `(2√x)′ = 2 × (1/2)x^{−1/2} = x^{−1/2}`.
4. *Evaluate.* `[2√x]_ε^1 = 2√1 − 2√ε = 2 − 2√ε`.
5. *Take the limit.* As `ε → 0+`, `√ε → 0`, so `2 − 2√ε → 2`.
6. *Conclude.* The improper integral converges and equals 2.

`∫_0^1 (1/x) dx`.

1. *Trouble* at `x = 0`.
2. *Cut off* at ε.
3. *Antiderivative* `ln x` on `x > 0`.
4. *Evaluate.* `[ln x]_ε^1 = ln 1 − ln ε = −ln ε`.
5. *Take the limit.* As `ε → 0+`, `ln ε → −∞`, so `−ln ε → +∞`. For example `−ln(10^{−4}) = 4 ln 10 ≈ 9.2103`, and each further factor of 10 adds another `ln 10 ≈ 2.3026`.
6. *Conclude.* The limit is not a finite number. The integral diverges.

Both integrands are unbounded near 0. One has a finite area under it and the other does not. Being unbounded does not decide the matter; the rate of growth does.

#### Idea 2: the power family, both ends

**By hand, every step.** `∫_1^∞ x^{−p} dx` for a positive exponent `p`.

1. *Trouble:* the infinite upper end. *Cut off* at `R > 1`.
2. *Case p ≠ 1. Antiderivative:* `x^{1−p}/(1−p)`. Check: `((1−p)x^{−p})/(1−p) = x^{−p}`.
3. *Evaluate.* `[x^{1−p}/(1−p)]_1^R = (R^{1−p} − 1)/(1 − p)`.
4. *Limit when p > 1.* The exponent `1 − p` is negative, so `R^{1−p} = 1/R^{p−1} → 0`. The integral tends to `(0 − 1)/(1 − p) = 1/(p − 1)`. Converges.
5. *Limit when p < 1.* The exponent `1 − p` is positive, so `R^{1−p} → ∞`. Diverges.
6. *Case p = 1.* `∫_1^R (1/x) dx = ln R → ∞`. Diverges.
7. *Summary on [1, ∞):* converges exactly when `p > 1`, with value `1/(p − 1)`.

Worked numbers: `p = 2` gives `1 − 1/R → 1 = 1/(2 − 1)`. `p = 1/2` gives `(R^{1/2} − 1)/(1/2) = 2√R − 2 → ∞`.

Near zero the comparison reverses. `∫_0^1 x^{−p} dx`, cut off at ε:

1. *Case p ≠ 1.* `[x^{1−p}/(1−p)]_ε^1 = (1 − ε^{1−p})/(1 − p)`.
2. *Limit when p < 1.* The exponent `1 − p` is positive, so `ε^{1−p} → 0`. The integral tends to `1/(1 − p)`. Converges. (With `p = 1/2`: `1/(1/2) = 2`, as in Idea 1.)
3. *Limit when p > 1.* The exponent is negative, so `ε^{1−p} = 1/ε^{p−1} → ∞`. The numerator `1 − ε^{1−p}` therefore tends to `−∞`, and the denominator `1 − p` is negative, so the quotient tends to `+∞` (a large negative number divided by a fixed negative number is a large positive number). That is the sign it must have: `x^{−p}` is positive, so every truncated integral is positive. Diverges.
4. *Case p = 1.* `−ln ε → ∞`. Diverges.
5. *Summary on (0, 1]:* converges exactly when `p < 1`.

A way to remember which is which: `1/x` is the border in both directions and diverges in both. At infinity the function has to fall faster than `1/x` (so `p > 1`); near zero it has to grow more slowly than `1/x` (so `p < 1`).

**In Python, line by line.** The closed forms from the steps above, evaluated for shrinking ε and growing `R`.

<!-- run:044-11 -->
```python
import math

print("left end:    eps   integral of x**-0.5 on [eps,1]   integral of 1/x on [eps,1]")
for k in (1, 2, 4, 8, 16):
    eps = 10.0 ** (-k)
    print(f"          1e-{k:<2}   {2 - 2 * math.sqrt(eps):.8f}                     {-math.log(eps):9.4f}")

print("right end:     R   p = 2: 1 - 1/R   p = 1: ln R   p = 1/2: 2*sqrt(R) - 2")
for k in (1, 2, 4, 8, 16):
    R = 10.0 ** k
    print(f"          1e{k:<2}    {1 - 1 / R:.8f}      {math.log(R):8.4f}      {2 * math.sqrt(R) - 2:.4e}")
```
<!-- out:044-11 -->
```text
left end:    eps   integral of x**-0.5 on [eps,1]   integral of 1/x on [eps,1]
          1e-1    1.36754447                        2.3026
          1e-2    1.80000000                        4.6052
          1e-4    1.98000000                        9.2103
          1e-8    1.99980000                       18.4207
          1e-16   1.99999998                       36.8414
right end:     R   p = 2: 1 - 1/R   p = 1: ln R   p = 1/2: 2*sqrt(R) - 2
          1e1     0.90000000        2.3026      4.3246e+00
          1e2     0.99000000        4.6052      1.8000e+01
          1e4     0.99990000        9.2103      1.9800e+02
          1e8     0.99999999       18.4207      1.9998e+04
          1e16    1.00000000       36.8414      2.0000e+08
```

- Line 4 loops over exponents `k`; line 5 sets `eps` to `10^{−k}`.
- Line 6 prints `2 − 2√ε` and `−ln ε`.
- Lines 9 to 11 do the same for `R = 10^k` and the three formulas `1 − 1/R`, `ln R`, `2√R − 2`. The format `.4e` prints a number as a decimal times a power of ten.

Read down the columns. `2 − 2√ε` goes `1.36754447, 1.80000000, 1.98000000, 1.99980000, 1.99999998`: it settles at 2. `−ln ε` goes `2.3026, 4.6052, 9.2103, 18.4207, 36.8414`: when the exponent `k` doubles, the value doubles, with no ceiling. Notice how slowly the logarithm diverges: at `ε = 10^{−16}`, smaller than the spacing of 64-bit floats near 1, the integral is only about 37. A numerical experiment that stops at any cutoff would report a moderate finite number. **Divergence of this kind cannot be seen by computing; it has to be proved.** On the right end, `1 − 1/R` settles at 1, `ln R` grows without bound, and `2√R − 2` reaches `2.0 × 10^8`.

**Picture.** Left panel: the two truncated integrals near 0 against the cutoff ε on a logarithmic axis, with ε shrinking to the right. The solid blue curve, `2 − 2√ε`, flattens against the dotted line at 2. The dashed orange line, `−ln ε`, is straight on this axis and keeps rising: on a logarithmic axis a logarithm is a straight line, and a straight line with a positive slope has no ceiling. Right panel: the truncated integrals on `[1, R]` for `p = 2` (solid, levels off at 1), `p = 1` (dashed, straight line, rising) and `p = 1/2` (dotted, leaves the plot). Conclude that convergence is a statement about levelling off, and that the border case `1/x` rises so slowly that only the formula, not the eye at a single cutoff, shows it.

![Two panels of truncated integrals against the cutoff on logarithmic axes: on the left one curve levels off at two and one rises as a straight line; on the right one levels off at one, one rises as a straight line and one leaves the plot](../../figures/044_improper.png)

#### Idea 3: cancellation between two divergent parts is not convergence

**Say it aloud.** "Each troublesome point gets its own cutoff, and each part must converge on its own." The phrase **principal value** is read as it is written; it names the particular limit in which the two cutoffs are tied together symmetrically.

**By hand, every step.** `∫_{−1}^{1} (1/x) dx`. The trouble is at 0, in the interior, so split there.

1. Right part with cutoff ε: `∫_ε^1 (1/x) dx = −ln ε`. (Idea 1.) It tends to `+∞`.
2. Left part with cutoff δ (the Greek letter delta): `∫_{−1}^{−δ} (1/x) dx = [ln|x|]_{−1}^{−δ} = ln δ − ln 1 = ln δ`. It tends to `−∞`.
3. Neither part converges. By the definition, the improper integral diverges.
4. Now tie the cutoffs together, `δ = ε`: the sum is `ln ε − ln ε = 0` for every ε. The symmetric limit is 0. This is the principal value.
5. Tie them differently, right cutoff `2ε` and left cutoff `ε`: the sum is `ln ε − ln(2ε) = ln ε − ln 2 − ln ε = −ln 2 ≈ −0.6931` for every ε. (Logarithm of a product, [lesson 014](../02_algebra/014_exponentials_and_logarithms.md).)
6. Two ways of approaching the same point give two different answers, 0 and `−ln 2`. A quantity that depends on how the cutoffs are tied is not a well-defined integral. That is why the definition demands independent limits.

<!-- run:044-12 -->
```python
import math

print("     eps    left part   right part (cut at eps)   sum    right part (cut at 2*eps)   sum")
for k in (1, 3, 6):
    eps = 10.0 ** (-k)
    left = math.log(eps)             # integral of 1/x from -1 to -eps
    right_same = -math.log(eps)      # integral of 1/x from eps to 1
    right_double = -math.log(2 * eps)
    print(f"   1e-{k}    {left:9.4f}   {right_same:9.4f}               {left + right_same:+.4f}   "
          f"{right_double:9.4f}               {left + right_double:+.4f}")
print("-ln 2 =", round(-math.log(2), 4))
```
<!-- out:044-12 -->
```text
     eps    left part   right part (cut at eps)   sum    right part (cut at 2*eps)   sum
   1e-1      -2.3026      2.3026               +0.0000      1.6094               -0.6931
   1e-3      -6.9078      6.9078               +0.0000      6.2146               -0.6931
   1e-6     -13.8155     13.8155               +0.0000     13.1224               -0.6931
-ln 2 = -0.6931
```

- Line 6: the left part, `ln ε`. Line 7: the right part with the same cutoff. Line 8: the right part with cutoff `2ε`.
- Lines 9 and 10 print both sums for `ε = 10^{−1}, 10^{−3}, 10^{−6}`.

The left part goes `−2.3026, −6.9078, −13.8155`: it diverges. The symmetric sum is `+0.0000` in every row, and the sum with the doubled cutoff is `−0.6931` in every row.

**Picture.** Two panels, each the graph of `1/x` on `[−1, 1]` with a grey band cut out around 0; both are drawn with `ε = 0.15`. Left panel, the symmetric cut `(−ε, ε)`: the blue region on the right, striped one way and above the axis, has area `−ln ε = −ln 0.15 ≈ +1.897`; the orange region on the left, striped the other way and below the axis, has signed area `ln ε ≈ −1.897`. They are mirror images and cancel exactly: the title says `sum = +0.000`. Right panel, the cut `(−ε, 2ε)`: the left region is unchanged at `−1.897`, but the right region now starts at `2ε = 0.3` and has area `−ln 0.3 ≈ +1.204`, so the sum is `−0.693`, which is `−ln 2`. Both regions grow without bound as the band closes. Conclude that the symmetric answer 0 comes from the symmetry of the cutting, not from the function being integrable: a different way of cutting gives a different answer.

![Two panels of one over x on minus one to one with a grey band cut out around zero: on the left a symmetric band, with a striped region above the axis on the right and an oppositely striped region below the axis on the left whose areas cancel; on the right a band reaching twice as far to the right, so the right region is smaller and the sum is minus 0.693](../../figures/044_principal_value.png)

#### Idea 4: an infinite interval with a rapidly falling integrand

**How to think about it.** Densities on `[0, ∞)` or on the whole line are normalised by improper integrals. Lesson 043 normalised weights on bounded intervals. Here the interval is infinite and the weight is `q(x) = e^{−2x}`, which falls so fast that the total area is finite.

**By hand, every step.** The normalising constant `Z = ∫_0^∞ e^{−2x} dx`.

1. *Trouble:* the infinite upper end. *Cut off* at `R`.
2. *Antiderivative* of `e^{−2x}`: `−e^{−2x}/2`. Check: `(−e^{−2x}/2)′ = −(−2)e^{−2x}/2 = e^{−2x}`.
3. *Evaluate.* `[−e^{−2x}/2]_0^R = −e^{−2R}/2 − (−1/2) = (1 − e^{−2R})/2`.
4. *Limit.* `e^{−2R} → 0` as `R → ∞`, so `Z = 1/2`.
5. *Normalise.* `p(x) = q(x)/Z = 2e^{−2x}` on `x ≥ 0`. This is the **exponential density** with rate 2.

Its mean, `∫_0^∞ x × 2e^{−2x} dx`, by parts on `[0, R]` and then a limit.

1. *Split.* `u = x`, `v′ = 2e^{−2x}`.
2. *Differentiate u.* `u′ = 1`.
3. *Integrate v′.* `v = −e^{−2x}`. Check: `(−e^{−2x})′ = 2e^{−2x}`. (Mind the sign.)
4. *Boundary term.* `[−x e^{−2x}]_0^R = −R e^{−2R} − 0 = −R e^{−2R}`.
5. *Remaining integral.* `∫_0^R 1 × (−e^{−2x}) dx = −(1 − e^{−2R})/2`. (Step 3 of the previous list, with a minus sign.)
6. *Subtract.* `−R e^{−2R} + (1 − e^{−2R})/2 = 1/2 − e^{−2R}(R + 1/2)`.
7. *Limit.* Needs `R e^{−2R} → 0`. Reason: for `t ≥ 0`, `e^t ≥ 1 + t + t²/2 ≥ t²/2` (the series of `e^t` has only positive terms, lesson 041). With `t = 2R`: `e^{2R} ≥ 2R²`, so `R e^{−2R} ≤ R/(2R²) = 1/(2R) → 0`. The exponential beats the factor `R`.
8. *Conclude.* The mean is `1/2`.

<!-- run:044-13 -->
```python
import math

rate = 2.0                                     # the weight is q(x) = e**(-2x) on x >= 0
print("     R    Z(R) = integral of q on [0,R]    mean(R) = integral of x*p on [0,R]")
for R in (1.0, 2.0, 5.0, 10.0, 20.0):
    Z_R = (1 - math.exp(-rate * R)) / rate                                   # [-e**(-2x)/2] from 0 to R
    mean_R = 1 / rate - math.exp(-rate * R) * (R + 1 / rate)                 # by parts, with p = 2e**(-2x)
    print(f"{R:>6}    {Z_R:.10f}                     {mean_R:.10f}")
print("limits: Z = 1/2, mean = 1/2")


def midpoint_integral(f, a, b, n=20000):
    width = (b - a) / n
    return sum(f(a + (k + 0.5) * width) for k in range(n)) * width


print(f"numeric check on [0, 20]: Z {midpoint_integral(lambda x: math.exp(-2 * x), 0.0, 20.0):.8f}"
      f"   mean {midpoint_integral(lambda x: x * 2 * math.exp(-2 * x), 0.0, 20.0):.8f}")
```
<!-- out:044-13 -->
```text
     R    Z(R) = integral of q on [0,R]    mean(R) = integral of x*p on [0,R]
   1.0    0.4323323584                     0.2969970751
   2.0    0.4908421806                     0.4542109028
   5.0    0.4999773000                     0.4997503004
  10.0    0.4999999990                     0.4999999784
  20.0    0.5000000000                     0.5000000000
limits: Z = 1/2, mean = 1/2
numeric check on [0, 20]: Z 0.49999992   mean 0.50000008
```

- Line 6 is the formula of the first list for `Z(R)`; line 7 is the formula of the second list for the truncated mean.
- Line 8 prints both for `R = 1, 2, 5, 10, 20`.
- Lines 12 to 18 check both by midpoint sums on `[0, 20]`.

At `R = 1` the truncated values are `0.4323` and `0.2970`; at `R = 10` they are `0.4999999990` and `0.4999999784`; at `R = 20` both print as `0.5000000000`. The numerical check on `[0, 20]` gives `0.49999992` and `0.50000008`. The tail beyond `R` contributes `e^{−2R}/2` to `Z`: for `R = 20` that is about `2 × 10^{−18}`, far below the precision shown.

**Common mistake.** Evaluating an antiderivative across an interior singularity, or accepting a cancellation as convergence. The first was shown in the evaluation section: `∫_{−1}^{1} x^{−2} dx` "equals" −2 by blind use of the formula. For `1/x` the blind formula gives `[ln|x|]_{−1}^{1} = 0 − 0 = 0`, which happens to be the principal value and looks reasonable, which makes this case more dangerous: the output of the snippet above shows that a different, equally natural cutoff rule gives `−0.6931`. How to notice: before integrating, list every point where the integrand is unbounded and every infinite end; if there are two, split. A second mistake is to decide convergence from a numerical table. The column `−ln ε` reaches only `36.8` at `ε = 10^{−16}`; nothing in the numbers says "infinite".

**Why a researcher cares.** A probability density on an unbounded range is defined only if its normalising integral converges, and a mean or a variance is defined only if its own integral converges. Heavy-tailed densities are the standard trap: a density proportional to `x^{−2}` on `[1, ∞)` normalises (`p = 2 > 1`, `Z = 1`), but its mean is `∫_1^∞ x × x^{−2} dx = ∫_1^∞ (1/x) dx`, which diverges. Sample averages of such a quantity do not settle as the sample grows, and a table of "mean ± standard error" computed from them is meaningless. The main tutorial's calculus chapter uses `∫_0^R e^{−x} dx = 1 − e^{−R} → 1` as its improper-integral example in [section 25 of Math Foundations 3](../../../tutorial/00_math_foundations_3_calculus_optimization.md#integrals), and energy-based models write a density as `e^{−E(x)}/Z` with `Z = ∫ e^{−E(x)} dx`, an improper integral in many dimensions, in [section 17 of NN Foundations 3](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#energy). The Gaussian normalising integral `∫_{−∞}^{∞} e^{−z²/2} dz = √(2π)` is quoted without proof in [Math Foundations 4](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#gaussian); it is an improper integral at both ends, and its integrand is the one function in this lesson with no elementary antiderivative, so its value comes from a two-dimensional argument that this lesson does not give.

## Numerical quadrature still needs error analysis

**Quadrature** means numerically approximating an integral. The composite trapezoidal rule on n equal intervals of width Δ=(b−a)/n uses:

```text
T_n = Δ [f(a)/2 + Σ_{k=1}^{n−1} f(a+kΔ) + f(b)/2].
```

It integrates the piecewise straight-line interpolant through the sample values. For a nonlinear function the interpolant need not equal f. Here is an exact-rational comparison for x² on [0,1], where the fundamental theorem already established the answer 1/3:

```python
from fractions import Fraction as F

exact = F(1, 3)
for n in (1, 2, 4):
    width = F(1, n)
    heights = F(1, 2) + sum(F(k, n)**2 for k in range(1, n))
    approximation = width * heights
    print(n, approximation, approximation - exact)
```

Expect `1 1/2 1/6`, `2 3/8 1/24`, and `4 11/32 1/96`. There is no rounding error in these Fraction calculations; the discrepancy is discretization error from replacing a curved function by straight segments. For this particular polynomial, expanding the finite sum gives error exactly 1/(6n²).

We can derive a general bound for a different rule, the **midpoint rule**. Suppose f is twice continuously differentiable and |f″|≤M on [a,b]. On a subinterval of width Δ and midpoint m, Taylor's theorem gives `f(x)=f(m)+f′(m)(x−m)+R(x)` with `|R(x)|≤(M/2)(x−m)²`. The linear term integrates to zero by symmetry. Therefore the difference between the integral and f(m)Δ has magnitude at most:

```text
(M/2) ∫_{m−Δ/2}^{m+Δ/2} (x−m)² dx = MΔ³/24.
```

Summing n such bounds gives total error at most `M(b−a)³/(24n²)`. This conclusion depends on a valid bound M over the entire interval, not only at sampled points. Doubling n reduces this upper bound by four. It need not reduce every observed rounded error by exactly four. A production integrator must also address floating-point evaluation, adaptive stopping, singularities, and resource limits.

### Step by step: quadrature rules and their error bounds

The earlier parts computed integrals exactly, with antiderivatives. Most integrals met in practice have no antiderivative formula (`e^{−t²}` was one), or the integrand is only available as sampled values. Then the integral is approximated by a finite sum, and the question becomes: how far off is the sum? This part works the trapezoid rule by hand, proves the midpoint bound slowly, measures both, and then shows the second source of error, floating-point rounding. There are four ideas.

#### Idea 1: the trapezoid rule, term by term

**Say it aloud.** Read `T_n = Δ [f(a)/2 + Σ_{k=1}^{n−1} f(a+kΔ) + f(b)/2]` as "T sub n equals delta times the bracket: half of f at a, plus the sum for k from one to n minus one of f at a plus k delta, plus half of f at b". By meaning: "sample the function at n plus one equally spaced points; the two end samples count half, the interior samples count fully; multiply the total by the spacing". Δ is the capital Greek letter delta, here the width `(b − a)/n` of one piece. "Quadrature" is pronounced KWOD-ruh-chur.

**How to think about it.**

1. *What kind of object is `T_n`?* A number computed from `n + 1` function values. It is an approximation to the integral, not the integral.
2. *Where do the halves come from?* One piece from `x_{k−1}` to `x_k` contributes the area of a trapezoid: width times the average of the two end heights, `Δ(f(x_{k−1}) + f(x_k))/2`. Add the pieces: every interior point belongs to two neighbouring trapezoids and collects `1/2 + 1/2 = 1`; the two end points belong to one trapezoid each and keep `1/2`. (Lesson 043 used the same rule for the ROC curve.)
3. *What is the error?* Two different things can go wrong. **Discretization error** is the difference between the exact integral and the exact value of the finite sum: it comes from replacing the curve by straight segments. **Rounding error** comes from computing the sum with floating-point numbers. Exact fractions have no rounding error, so they show discretization error alone.
4. *What is a bound, as opposed to an error?* The error is the actual difference. A bound is a number proved to be at least as large as the absolute error, from an assumption about the function. A bound can be much larger than the error. It is never smaller, as long as its assumption holds.

**By hand, every step.** `f(x) = x²` on `[0, 1]`, exact value `1/3`.

`n = 1`: `Δ = 1`, sample points 0 and 1.

1. `f(0)/2 = 0`. `f(1)/2 = 1/2`. No interior points.
2. `T_1 = 1 × (0 + 1/2) = 1/2`.
3. Error: `1/2 − 1/3 = 3/6 − 2/6 = 1/6`.

`n = 2`: `Δ = 1/2`, sample points `0, 1/2, 1`.

1. End terms: `0` and `1/2`. Interior: `f(1/2) = 1/4`.
2. Bracket: `0 + 1/4 + 1/2 = 3/4`.
3. `T_2 = (1/2)(3/4) = 3/8`.
4. Error: `3/8 − 1/3 = 9/24 − 8/24 = 1/24`.

`n = 4`: `Δ = 1/4`, sample points `0, 1/4, 1/2, 3/4, 1`.

1. End terms: `0` and `1/2`. Interior: `1/16 + 4/16 + 9/16 = 14/16`.
2. Bracket: `14/16 + 8/16 = 22/16`.
3. `T_4 = (1/4)(22/16) = 22/64 = 11/32`.
4. Error: `11/32 − 1/3 = 33/96 − 32/96 = 1/96`.

The errors `1/6, 1/24, 1/96` are `1/(6 × 1), 1/(6 × 4), 1/(6 × 16)`: exactly `1/(6n²)`, as the section says. Each doubling of `n` divides the error by 4. The error is positive because `x²` curves upward (it is convex), so every straight segment lies above the curve.

**In Python, line by line.** The section's code, extended with `n = 8`, the midpoint rule, and both bounds, all in exact fractions.

<!-- run:044-14 -->
```python
from fractions import Fraction as F

exact = F(1, 3)
print("  n   trapezoid   error    bound 2/(12 n*n)   midpoint    error    bound 2/(24 n*n)")
for n in (1, 2, 4, 8):
    width = F(1, n)
    trapezoid = width * (F(0) / 2 + sum(F(k, n) ** 2 for k in range(1, n)) + F(1, 2))
    midpoint = width * sum(((k + F(1, 2)) * width) ** 2 for k in range(n))
    print(f"{n:3d}   {str(trapezoid):>9}   {str(trapezoid - exact):>6}   {str(F(2, 12 * n * n)):>8}"
          f"           {str(midpoint):>8}   {str(midpoint - exact):>7}   {str(F(2, 24 * n * n)):>7}")
```
<!-- out:044-14 -->
```text
  n   trapezoid   error    bound 2/(12 n*n)   midpoint    error    bound 2/(24 n*n)
  1         1/2      1/6        1/6                1/4     -1/12      1/12
  2         3/8     1/24       1/24               5/16     -1/48      1/48
  4       11/32     1/96       1/96              21/64    -1/192     1/192
  8      43/128    1/384      1/384             85/256    -1/768     1/768
```

- Line 3 stores the exact value. Line 5 loops over four values of `n`; line 6 sets the width.
- Line 7 is the trapezoid rule: half of `f(0) = 0`, the interior squares, half of `f(1) = 1`.
- Line 8 is the midpoint rule: the squares of the midpoints `(k + 1/2)Δ`, times the width.
- Lines 9 and 10 print each value, its error (value minus exact), and the bound for that rule with `M = 2`, because `f″(x) = 2`.

Trapezoid: `1/2, 3/8, 11/32, 43/128` with errors `1/6, 1/24, 1/96, 1/384`. The bound column is `M(b−a)³/(12n²) = 2/(12n²) = 1/(6n²)`: equal to the error. Midpoint: `1/4, 5/16, 21/64, 85/256` with errors `−1/12, −1/48, −1/192, −1/768`; the bound `2/(24n²) = 1/(12n²)` is again equal to the absolute error. For `x²` both bounds are attained, because the second derivative is the constant 2, so every "at most" in the proof below is an equality. Two more things to read off: the midpoint error is negative (the rule undershoots a convex function) and is half the size of the trapezoid error.

#### Idea 2: the midpoint bound, proved slowly

**Say it aloud.** Read `|error| ≤ M(b−a)³/(24n²)` as "the absolute error is at most M times the quantity b minus a, cubed, all over twenty-four n squared". The cues matter: "M times b minus a cubed" sounds like `Mb − a³`, and "all over" says that the whole product is divided by `24n²`. By meaning: "if the second derivative never exceeds M in size, then the midpoint rule with n pieces is off by at most this much; doubling n divides the guarantee by four". A rule whose error bound falls like `1/n²` is called **second order**.

**How to think about it.**

1. *What is the plan?* Bound the error on one piece. Then add the bounds of the `n` pieces.
2. *What is the tool?* Taylor's theorem with remainder ([lesson 042](042_mean_value_and_taylor_theorems.md)): near the midpoint `m`, `f(x)` equals its tangent line plus a remainder of size at most `(M/2)(x − m)²`.
3. *Why does the midpoint beat the left end?* The tangent-line term `f′(m)(x − m)` is positive on one half of the piece and equally negative on the other half, so its integral is zero. With the left end as sample point there is no such cancellation, and the error is first order (lesson 043 measured that).
4. *Which hypothesis does the work?* A bound `|f″(x)| ≤ M` valid at **every** point of `[a, b]`, not only at the sample points.

**By hand, every step.** *To show:* if `f` is twice continuously differentiable and `|f″| ≤ M` on `[a, b]`, then `|∫_a^b f − M_n| ≤ M(b − a)³/(24n²)`, where `M_n` is the midpoint sum with `n` equal pieces.

One piece, from `m − Δ/2` to `m + Δ/2`:

1. Taylor's theorem about `m`: `f(x) = f(m) + f′(m)(x − m) + R(x)`, with `|R(x)| ≤ (M/2)(x − m)²`. (Lesson 042: the remainder is `f″(c)(x − m)²/2` for some `c` between `m` and `x`, and `|f″(c)| ≤ M`.)
2. Integrate each term over the piece. (Linearity.)
3. First term: `∫ f(m) dx = f(m) × Δ`. (A constant times the width.) This is exactly the rule's rectangle.
4. Second term: `∫_{m−Δ/2}^{m+Δ/2} f′(m)(x − m) dx = f′(m) [(x − m)²/2]_{m−Δ/2}^{m+Δ/2} = f′(m) ((Δ/2)²/2 − (−Δ/2)²/2) = f′(m) × 0 = 0`. (The square removes the sign, so the two end values are equal.)
5. So `∫ f dx − f(m)Δ = ∫ R(x) dx`. (Steps 2 to 4.)
6. `|∫ R(x) dx| ≤ ∫ |R(x)| dx ≤ (M/2) ∫_{m−Δ/2}^{m+Δ/2} (x − m)² dx`. (`|∫f| ≤ ∫|f|`, then the bound of step 1.)
7. Compute that integral by the substitution `s = x − m`, `ds = dx`; the limits become `−Δ/2` and `Δ/2`: `∫_{−Δ/2}^{Δ/2} s² ds = [s³/3]_{−Δ/2}^{Δ/2} = (Δ/2)³/3 − (−Δ/2)³/3 = Δ³/24 + Δ³/24 = Δ³/12`. (`(Δ/2)³ = Δ³/8`, and `Δ³/8 ÷ 3 = Δ³/24`; the cube keeps the sign, so the lower end contributes `−(−Δ³/24)`.)
8. So the error on one piece is at most `(M/2)(Δ³/12) = MΔ³/24`.

All pieces:

9. The total error is the sum of the `n` piece errors, and the absolute value of a sum is at most the sum of the absolute values (triangle inequality): at most `n × MΔ³/24`.
10. Substitute `Δ = (b − a)/n`: `n × M(b − a)³/(24n³) = M(b − a)³/(24n²)`.

Check on a case with a known answer: `f(x) = x²` on `[0, 1]`, `M = 2`, `n = 4`: the bound is `2/(24 × 16) = 1/192`, and the measured error in the output above is `−1/192`. For the trapezoid rule the same kind of argument gives `M(b − a)³/(12n²)`, twice as large; this lesson states that bound and does not prove it.

Exercise 9 again, slowly: for `x²` on `[0, 1]` find `n` with bound at most `1/1200`.

1. Bound: `2 × 1³/(24n²) = 1/(12n²)`.
2. Requirement: `1/(12n²) ≤ 1/1200`.
3. Both sides are positive, so taking reciprocals reverses the inequality: `12n² ≥ 1200`.
4. Divide by 12: `n² ≥ 100`.
5. `n` is positive: `n ≥ 10`.

**Picture.** One piece for `f(x) = e^x`. The black curve is `f`. The dotted red horizontal line is the top of the midpoint rectangle, at height `f(m)`. The dashed blue line is the tangent at `m`. Look at the two triangles between the horizontal line and the tangent: on the left the tangent is below the rectangle top, on the right it is above, and the two triangles are congruent. So the area under the tangent line (blue stripes) equals the area of the rectangle: that is step 4 of the proof. What the rule misses is the dotted orange sliver between the curve and the tangent, whose height is at most `(M/2)(x − m)²`: zero at the midpoint and growing towards the ends. Conclude that the midpoint rule integrates the tangent line exactly, and its error is only the curvature sliver.

![One piece of an upward-curving function with its tangent line at the midpoint and the flat top of the midpoint rectangle; the two triangles between the tangent and the flat top are equal, and a thin sliver between the curve and the tangent is shaded](../../figures/044_midpoint_tangent.png)

#### Idea 3: measuring the order

**In Python, line by line.** `f(x) = e^x` on `[0, 1]`. The exact value is `e − 1` by the evaluation theorem. `f″(x) = e^x ≤ e` on `[0, 1]`, so `M = e`.

<!-- run:044-15 -->
```python
import math

exact = math.e - 1                  # integral of e**x from 0 to 1, by the evaluation theorem
M = math.e                          # the second derivative e**x is at most e on [0, 1]
print("     n   midpoint error   bound M/(24 n*n)   error/bound   ratio to the row above")
previous = None
for n in (1, 2, 4, 8, 16, 32, 64, 128):
    width = 1 / n
    total = sum(math.exp((k + 0.5) * width) for k in range(n)) * width
    error = abs(total - exact)
    bound = M / (24 * n * n)
    ratio = "-" if previous is None else f"{error / previous:.4f}"
    print(f"{n:>6}   {error:.3e}        {bound:.3e}          {error / bound:.3f}         {ratio}")
    previous = error
```
<!-- out:044-15 -->
```text
     n   midpoint error   bound M/(24 n*n)   error/bound   ratio to the row above
     1   6.956e-02        1.133e-01          0.614         -
     2   1.777e-02        2.832e-02          0.628         0.2554
     4   4.467e-03        7.079e-03          0.631         0.2514
     8   1.118e-03        1.770e-03          0.632         0.2503
    16   2.796e-04        4.424e-04          0.632         0.2501
    32   6.992e-05        1.106e-04          0.632         0.2500
    64   1.748e-05        2.765e-05          0.632         0.2500
   128   4.370e-06        6.913e-06          0.632         0.2500
```

- Line 3: the exact value. Line 4: the bound on the second derivative.
- Line 7 loops over `n = 1, 2, 4, …, 128`. Line 9 is the midpoint sum.
- Line 10: the absolute error. Line 11: the proved bound `M/(24n²)`.
- Line 12 prepares the ratio of this error to the previous row's error; line 13 prints the row.

Three things to read. The error is below the bound in every row (`6.956e-02` against `1.133e-01` at `n = 1`; `4.370e-06` against `6.913e-06` at `n = 128`). The column error/bound rises from `0.614` to `0.632` and stays there: the bound overestimates by a steady factor, because it uses the largest value `e` of `f″` everywhere while the true `f″` ranges from 1 to `e`. The ratio column goes `0.2554, 0.2514, 0.2503, 0.2501, 0.2500`: each doubling of `n` divides the error by 4, closer and closer. It is not exactly 4 at small `n`; the section's sentence "it need not reduce every observed rounded error by exactly four" is visible in the first rows.

Where the steady factor `0.632` comes from, and a sharper estimate than the bound. The proof of Idea 2 replaced `f″(c)` by its largest size `M` on every piece. Keep it instead, for narrow pieces.

1. On the piece with midpoint `m`, the remainder is `R(x) = f″(c)(x − m)²/2` with `c` between `m` and `x` (step 1 of the proof). When the piece is narrow, `c` is close to `m`, and `f″` is continuous, so `R(x) ≈ f″(m)(x − m)²/2`.
2. Integrate over the piece: `∫ R ≈ (f″(m)/2) × Δ³/12 = f″(m)Δ³/24`. (The integral `∫ (x − m)² dx = Δ³/12` is step 7 of the proof.)
3. Add over the `n` pieces: `∫_a^b f − M_n ≈ Σ_k f″(m_k)Δ³/24 = (Δ²/24) × Σ_k f″(m_k)Δ`. (Take out the common factor `Δ²/24`.)
4. `Σ_k f″(m_k)Δ` is the midpoint sum of `f″`, so for large `n` it is close to `∫_a^b f″ = f′(b) − f′(a)` (the evaluation theorem, with the antiderivative `f′` of `f″`).
5. So `∫_a^b f − M_n ≈ (f′(b) − f′(a))(b − a)²/(24n²)`, using `Δ = (b − a)/n`.
6. For `e^x` on `[0, 1]`: `f′(1) − f′(0) = e − 1`, so the error is about `(e − 1)/(24n²)`, positive (the rule undershoots). At `n = 128` this is `4.370 × 10⁻⁶`, the measured error to the printed digits.
7. Divide by the bound `e/(24n²)`: the ratio is `(e − 1)/e ≈ 0.632`, the steady value of the error/bound column.

This is an estimate for large `n` (steps 1 and 4 each replace a quantity by a nearby value), not a bound; the proved guarantee is still the bound of Idea 2. Idea 4 uses the estimate.

**Picture.** Log–log axes (introduced in lesson 043: both axes are spaced by powers, so an error proportional to `1/n²` is a straight line of slope −2). Green squares: the measured midpoint error for `e^x`. Dashed green line above them: the midpoint bound. Red triangles: the measured trapezoid error. Dotted red line: the trapezoid bound. The two bound lines have slope −2; the measured error curves approach that slope as `n` increases in this plot. For example, the first midpoint-error ratio is about `0.255448093`, giving slope `log₂(0.255448093) ≈ −1.96889793`, rather than exactly −2. Each measured error lies below its own bound, and the trapezoid error is about twice the midpoint error. Conclude: both rules are second order, the bounds hold, and the distance between a measured curve and its bound is the price of using a worst-case `M`.

![Log–log plot of midpoint and trapezoid errors for the exponential function; the two bound lines have slope minus two, and the measured error curves approach that slope while staying below their bounds](../../figures/044_quadrature_error.png)

#### Idea 4: rounding error puts a floor under the discretization error

**How to think about it.** The bound `M(b − a)³/(24n²)` goes to zero as `n` grows. A computed sum does not follow it all the way: each floating-point addition rounds, and the rounding errors of `n` additions accumulate. A 64-bit float carries about 16 significant decimal digits and a 32-bit float about 7 (floats were introduced in [lesson 002](../01_foundations/002_numbers_and_place_value.md)). The total error is the discretization error plus the rounding error, and beyond some `n` the second one dominates.

<!-- run:044-16 -->
```python
import math
import numpy as np

exact = math.e - 1
print("      n   error with 64-bit floats   error with 32-bit floats")
for n in (10, 100, 1000, 10000, 100000):
    heights = [math.exp((k + 0.5) / n) for k in range(n)]
    total64 = 0.0
    total32 = np.float32(0.0)
    for height in heights:
        total64 = total64 + height                       # Python float: 64 bits
        total32 = total32 + np.float32(height)           # NumPy float32: 32 bits
    error64 = abs(total64 / n - exact)
    error32 = abs(float(total32) / n - exact)
    print(f"{n:>7}   {error64:.0e}                      {error32:.0e}")
print("discretization error predicted by (e - 1)/(24 n*n) at n = 100000:", f"{(math.e - 1) / (24 * 1e10):.0e}")
```
<!-- out:044-16 -->
```text
      n   error with 64-bit floats   error with 32-bit floats
     10   7e-04                      7e-04
    100   7e-06                      7e-06
   1000   7e-08                      6e-07
  10000   7e-10                      1e-06
 100000   7e-12                      7e-07
discretization error predicted by (e - 1)/(24 n*n) at n = 100000: 7e-12
```

- Line 7 computes the `n` midpoint heights as ordinary Python floats (64 bits).
- Lines 8 to 12 add them up twice, one number at a time: once into a Python float and once into a NumPy `float32`, a 32-bit float. `np.float32(height)` rounds the height to 32 bits before adding.
- Lines 13 and 14 form the two errors (sum divided by `n`, minus the exact value); line 15 prints them to one significant digit.
- Line 16 prints what the discretization error should be at the largest `n`, from the leading-order estimate `(e − 1)/(24n²)` derived at the end of Idea 3: `(e − 1)/(24 × 10¹⁰) ≈ 7.16 × 10⁻¹²`, printed to one digit as `7e-12`.

The 64-bit column falls by a factor of 100 for each factor of 10 in `n`: `7e-04, 7e-06, 7e-08, 7e-10, 7e-12`, matching the prediction `7e-12` at `n = 100000`. The 32-bit column follows it for two rows, `7e-04, 7e-06`, and then stops improving: `6e-07, 1e-06, 7e-07`. More pieces no longer help; the rounding error of the 32-bit additions, around `1e-06`, has become larger than the discretization error. What it is not saying: 32-bit floats are not "wrong". They are the normal choice for training neural networks. The point is that an error analysis has two terms, and the theorem of Idea 2 covers only one of them.

**Common mistake.** Reading an error bound as the error, or applying the bound where its assumption fails. *Bound as error:* for `e^x` at `n = 8` the bound is about `1.8e-03` and the measured error `1.118e-03`; quoting the bound as "the error" overstates it by the factor `1/0.63`. In the other direction, an observed error below a target on one test function does not prove the bound for other functions. *Assumption fails:* the bound needs `|f″| ≤ M` on the whole interval. For `f(x) = √x` on `[0, 1]`, `f″(x) = −(1/4)x^{−3/2}` is unbounded near 0: no `M` exists, so the theorem promises nothing. The investigation in "Thinking like a researcher" below measures what happens: the error still shrinks, but with slope about −1.5 instead of −2. How to notice: before quoting a rate, differentiate the integrand twice and look for points where the result is unbounded.

**Why a researcher cares.** Three places.

*Metrics computed by a quadrature rule.* The area under a ROC curve is computed by the trapezoid rule over the measured operating points (lesson 043, and [section 27 of Classical ML Foundations](../../../tutorial/00_classical_ml_foundations.md#metrics)). The rule integrates the straight segments joining those points exactly. If those segments approximate a curved ROC curve, the approximation error depends on the grid and the curve between the points. Different threshold grids can change the reported area, so compare the grids and the interpolation rule. They need not change it: the diagonal from `(0, 0)` to `(1, 1)` has trapezoidal area `1 × (0 + 1)/2 = 1/2`. Adding `(1/2, 1/2)` gives `(1/2)(0 + 1/2)/2 + (1/2)(1/2 + 1)/2 = 1/8 + 3/8 = 1/2`, the same area.

*Energy from sampled power.* The speech-to-text chapter integrates sampled power over time by the trapezoid rule to report energy ([Speech to Text on Spark](../../../tutorial/00_speech_to_text_on_spark.md), "Energy is power integrated over time"). The sampling interval is the Δ of this section.

*Tests of probability code.* The repository test [code/nn/test_nn_nn3.py](../../../code/nn/test_nn_nn3.py) integrates a Gaussian density with `torch.trapezoid` on a grid and asserts that the result is close to 1. The tolerance in such a test has to be larger than the discretization error of the grid plus the rounding error of the float type, which is exactly the two-term analysis above. What goes wrong when it is ignored: a correct density fails its test because the grid is coarse, or a wrong one passes because the tolerance was loosened until the test went green.

## Mental model

The definite integral accumulates; its variable-limit version differentiates back to the rate. Antiderivatives, substitution, and integration by parts are derived tools for evaluating that accumulation. Numerical rules replace it with finite approximations whose errors need separate arguments.

## Speaking the language

Read `[F(x)]_a^b` as “F at b minus F at a.” Say “antiderivative on this interval,” “constant of integration,” “change both variable and bounds,” “boundary term,” and “improper limit.” Distinguish an integration variable from a variable endpoint and a convergence condition from a computational convenience.

## Translation practice

“Accumulate f from zero to the current x” becomes `G(x)=∫_0^x f(t)dt`; “differentiate the accumulated amount” becomes G′(x)=f(x) under continuity. Repair “the plus C matters when evaluating a definite integral”: the same constant cancels in F(b)−F(a). Repair “symmetric cancellation proves an improper integral converges”: the required one-sided limits must exist separately.

## Exercises

1. For `G(x)=∫_1^x (t²+2)dt`, find G′(x), G(1), and G(2).
2. Evaluate `∫_{−1}^2 2x dx`, then `∫_{−1}^2 |2x|dx`.
3. Evaluate `∫_0^1 3x²/(1+x³)dx` by substitution, stating the new limits.
4. Evaluate `∫_0^1 x e^(2x)dx` by parts.
5. Differentiate x ln x−x and state its real domain.
6. Does `∫_0^1 x^(−3/4)dx` converge? Compute its value from a truncated interval.
7. Determine for which real p the integral `∫_1^∞ x^(−p)dx` converges.
8. Why is a principal value of zero for 1/x across zero not evidence of a convergent improper integral?
9. For f(x)=x² on [0,1], use M=2 to choose n so the midpoint error bound is at most 1/1200.
10. Explain why two antiderivatives of 1/x can differ by one constant on x>0 and another on x<0.

## Worked solutions

1. G′(x)=x²+2, G(1)=0, and `G(2)=[t³/3+2t]_1^2=7/3+2=13/3`. The upper-bound variable changes, while the lower bound stays fixed.
2. The signed integral is `[x²]_{−1}^2=3`. Split the absolute-value integral at zero: `∫_{−1}^0 −2x dx+∫_0^2 2x dx=1+4=5`.
3. Set u=1+x³, so the endpoints are one and two. The result is `∫_1^2 du/u=ln 2`.
4. With u=x and v=e^(2x)/2, the result is `e²/2−(e²−1)/4=(e²+1)/4`. Equivalently evaluate `e^(2x)(x/2−1/4)` at the endpoints.
5. The derivative is ln x+1−1=ln x for x>0. The real logarithm in this expression excludes zero and negative x.
6. `∫_ε^1 x^(−3/4)dx=4(1−ε^(1/4))`, tending to four. The proper integral's boundedness hypothesis fails at zero, but this separate improper limit exists.
7. Exactly p>1, giving 1/(p−1). For p=1 logarithmic growth diverges; for p<1 the positive power of the cutoff diverges.
8. Separate integrals on each side have divergent limits. Pairing their cutoffs imposes an additional cancellation rule that is not the definition of the improper integral.
9. The bound is `2/(24n²)=1/(12n²)`. Taking n≥10 makes it at most 1/1200. This is a sufficient bound under the derivative assumption, not a claim about arbitrary integrands.
10. The mean-value theorem compares points within an interval on which the function is continuous and differentiable. It cannot cross zero for 1/x. Each connected component has its own allowable additive constant.

## Checkpoint

Explain both parts of the fundamental theorem without saying merely “integration undoes differentiation.” Derive one substitution and one integration-by-parts calculation, inspect an improper endpoint, and state an actual numerical error bound with its assumptions. You should be able to distinguish the mathematical value, its exact symbolic evaluation, and a finite computational approximation.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever an integral is evaluated by a formula, transformed, or computed numerically, in a paper, in a derivation of your own, or in code.

1. **Is this a number or a function?** A definite integral with fixed limits is a number. An integral with a variable upper limit is a function of that limit. An indefinite integral is a family of functions. Say which one you have.
2. **Is the integrand defined, bounded and Riemann integrable on the finite closed interval?** Continuity is sufficient, but a bounded jump does not by itself require an improper limit. The step in the first section has a proper integral on `[0, 1]`: `0 × (1/2) + 1 × (1/2) = 1/2`, despite its jump. Boundedness alone does not guarantee integrability (lesson 043). For an unbounded singularity or an infinite endpoint, split as needed and test the separate improper limits. If only a point value is missing and a finite extension makes the function Riemann integrable, that extension gives a proper integral; changing one finite point value does not affect it (lesson 043).
3. **Has the antiderivative been checked?** Differentiate it. Check that it is an antiderivative on the whole interval, not on a part of it.
4. **For a substitution: where did the factor `g′` go, and were the limits converted?** No old variable may remain, including in the limits.
5. **For integration by parts: what is the boundary term?** Write the values of `u` and `v` at both ends. If the boundary term is said to vanish, say why.
6. **For an improper integral: is there a proof of convergence?** A table of truncated values is not one. Compare with a power `x^{−p}`.
7. **For a numerical value: which rule, how many pieces, what order, and what float type?** Is there a bound with a stated `M`, or only a measured error on a test case? Is the second derivative bounded on the interval?
8. **Does a second route agree?** A numerical sum against the formula, the formula against a derivative check, a symbolic result against a numerical one, a sample average against an exact mean.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The fundamental theorem and an improper integral in the main tutorial.** [Math Foundations 3, section 25](../../../tutorial/00_math_foundations_3_calculus_optimization.md#integrals) states the theorem, sketches its proof, and computes `∫_0^R e^{−x} dx = 1 − e^{−R} → 1`.
- **Densities, cumulative distribution functions and the change-of-variable factor.** [Math Foundations 4, section 7](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#density); its worked solution 4 reads "Substitution in its probability integral gives dx=dy/|a|".
- **A transformed density tested with a quadrature rule.** [code/nn/test_nn_nn3.py](../../../code/nn/test_nn_nn3.py), lines 79 to 83: `z=(x-1)/2`, a density divided by 2, and `assert torch.trapezoid(density,x).item()==pytest.approx(1,abs=1e-10)`.
- **The Gaussian normalising integral.** [Math Foundations 4](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#gaussian) quotes `√(2π)` for `e^{−z²/2}`.
- **A normalising constant that is an improper integral in many dimensions.** [Neural-network foundations 3, section 17](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#energy).
- **Running totals in a sampler.** [Chapter 19](../../../tutorial/19_build_a_modern_gpt.md): `drop = probs.cumsum(dim=-1) - probs > top_p`.
- **Checking a derivative against a difference quotient.** [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md), "Gradient checking as a discipline".
- **Monte Carlo estimates and their variance.** [Math Foundations 4, section 33](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#monte_carlo).
- **Trapezoid-rule metrics.** [Classical machine-learning foundations, section 27](../../../tutorial/00_classical_ml_foundations.md#metrics) (ROC area) and [Speech to text on the Spark](../../../tutorial/00_speech_to_text_on_spark.md) (energy from sampled power).

### A small investigation

**Question.** The midpoint bound needs a bounded second derivative. What does the midpoint rule do for `f(x) = √x` on `[0, 1]`, where `f″(x) = −(1/4)x^{−3/2}` is unbounded near 0?

**Prediction, written before running.** The error still tends to zero, because `√x` is continuous on `[0, 1]` and therefore integrable, so every sample-point sum converges (lesson 043). But the order should be lower than 2. Reason: away from 0 the function is smooth and the pieces there behave as in the theorem. The first piece, `[0, Δ]`, is different. On it the exact integral is `(2/3)Δ^{3/2}` and the rule gives `√(Δ/2) × Δ = Δ^{3/2}/√2 ≈ 0.7071 Δ^{3/2}`. Their difference is about `0.04 Δ^{3/2}`, which is proportional to `n^{−3/2}`, and no cancellation removes it. So the error should fall like `n^{−1.5}`: each doubling of `n` should multiply the error by about `2^{−1.5} ≈ 0.354` and not by `0.25`.

**Method.** Exact value `2/3` from the antiderivative `(2/3)x^{3/2}`. Midpoint sums in floats for `n = 4, 8, …, 1024`. Print the ratio of each error to the previous one and its base-2 logarithm, which is the measured slope on log–log axes.

**Criterion, decided before running.** The prediction holds if the slopes lie between −1.4 and −1.6 for the larger `n` and move towards −1.5. It fails if they approach −2 (the theorem's rate) or −1 (first order).

<!-- run:044-17 -->
```python
import math

exact = 2 / 3                       # integral of sqrt(x) from 0 to 1: [(2/3) x**1.5]
print("     n   midpoint error   ratio to the row above   slope")
previous = None
for n in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
    width = 1 / n
    total = sum(math.sqrt((k + 0.5) * width) for k in range(n)) * width
    error = abs(total - exact)
    if previous is None:
        print(f"{n:>6}   {error:.4e}")
    else:
        print(f"{n:>6}   {error:.4e}       {error / previous:.4f}                {math.log2(error / previous):+.3f}")
    previous = error
print("2**-1.5 =", round(2 ** -1.5, 4), "  2**-2 =", 2 ** -2)
```
<!-- out:044-17 -->
```text
     n   midpoint error   ratio to the row above   slope
     4   6.3107e-03
     8   2.3655e-03       0.3748                -1.416
    16   8.7001e-04       0.3678                -1.443
    32   3.1602e-04       0.3632                -1.461
    64   1.1384e-04       0.3602                -1.473
   128   4.0774e-05       0.3582                -1.481
   256   1.4547e-05       0.3568                -1.487
   512   5.1762e-06       0.3558                -1.491
  1024   1.8383e-06       0.3551                -1.494
2**-1.5 = 0.3536   2**-2 = 0.25
```

**Result.** The ratios run from `0.3748` at `n = 8` to `0.3551` at `n = 1024`, and the slopes from `−1.416` to `−1.494`. They lie inside the band and move towards −1.5, where the ratio would be `0.3536`. The criterion is met. The error at `n = 1024` is `1.8383e-06`; a second-order rule starting from the same error at `n = 4` would have reached about `6.3107e-03/256² ≈ 9.6e-08`, about nineteen times smaller.

**Picture.** Log–log axes. Green squares: the midpoint error for `x²`, a line of slope −2. Red triangles: the midpoint error for `√x`, a line of slope about −1.5. The grey dotted line shows where the `√x` errors would lie if they had slope −2 from the same starting point. The two lines separate steadily: the loss of half an order costs more at every doubling.

![Log–log plot of midpoint-rule error against the number of pieces for x squared, slope minus two, and for the square root of x, slope about minus one and a half, with a dotted reference line of slope minus two](../../figures/044_order_drop.png)

**What would have changed my mind.** Slopes settling at −2 would have shown that the unbounded second derivative does not matter in practice and that the argument about the first piece was wrong. Slopes settling at −1 would have shown a larger loss than one piece can explain. The slopes approach −1.5 slowly and from above (−1.416 first), which the one-piece argument did not predict in detail: the pieces next to the first one also have large second derivatives and add their own share. The practical lesson: an error rate is a property of the rule together with the integrand. Before trusting "second order", look at the second derivative at the ends of the interval.

### Say it in one minute

"The fundamental theorem has two parts. First: if I accumulate a continuous rate f from a fixed start up to x, I get a function G of x, and the slope of G at x is f of x, because the difference quotient of G is the average height of f over a thin strip, and by continuity that average tends to f of x. Second: any other antiderivative F differs from G by a constant on an interval, by the mean value theorem, so the integral from a to b is F of b minus F of a, and the constant cancels. Substitution is the chain rule integrated: I rename an inner function as u, I need its derivative as a factor, and I convert the limits. Integration by parts is the product rule integrated: I move the derivative from one factor to the other and pay a boundary term and a minus sign. If the integrand is unbounded or the interval is infinite, the integral is a limit of ordinary integrals, each troublesome point with its own limit, and one over x is the border case that diverges at both ends. When no formula exists I use a sum. The midpoint and trapezoid rules have error bounds proportional to one over n squared times a bound on the second derivative; the bound is a guarantee, not the error, and it says nothing when the second derivative is unbounded or when rounding dominates."

## More practice, fully worked

Eight problems. Cover each solution and try the problem on paper first. The numbers in the solutions are checked by the snippets shown.

### Problem 1 (routine, by hand)

Evaluate `∫_1^2 (3x² − 4x + 1) dx`.

**Solution.**

1. *Antiderivative, term by term* (linearity and the power rule backwards): `3x²` gives `x³`; `−4x` gives `−2x²`; `1` gives `x`. So `F(x) = x³ − 2x² + x`.
2. *Check.* `F′(x) = 3x² − 4x + 1`. Correct, and `F` is a polynomial, so it is an antiderivative on all of `[1, 2]`.
3. *Upper limit.* `F(2) = 8 − 8 + 2 = 2`.
4. *Lower limit.* `F(1) = 1 − 2 + 1 = 0`.
5. *Subtract.* `2 − 0 = 2`.

A plausibility check: the integrand is `(3x − 1)(x − 1)`, which is 0 at `x = 1` and `5 × 1 = 5` at `x = 2`, and positive between. An area between 0 and `5 × 1` is reasonable; 2 lies in that range. The first line of the snippet under Problem 3 confirms the value numerically.

### Problem 2 (by hand, substitution)

Evaluate `∫_0^1 x e^{−x²} dx`. Name every step.

**Solution.**

1. *Spot the inner function.* `−x²` sits inside the exponential, and a factor `x` is present; the derivative of `x²` is `2x`.
2. *Name.* `u = x²`.
3. *Differentiate.* `du = 2x dx`.
4. *Adjust the constant.* `x dx = (1/2) du`.
5. *Check the hypotheses.* `g(x) = x²` has the continuous derivative `2x`; `e^{−u}` is continuous everywhere.
6. *Convert the limits.* `x = 0` gives `u = 0`. `x = 1` gives `u = 1`. (They happen to be the same numbers. They still had to be computed.)
7. *Rewrite.* `∫_0^1 e^{−u} (1/2) du = (1/2) ∫_0^1 e^{−u} du`.
8. *Antiderivative.* `−e^{−u}`. Check: `(−e^{−u})′ = −(−1)e^{−u} = e^{−u}`.
9. *Evaluate.* `(1/2)[−e^{−u}]_0^1 = (1/2)(−e^{−1} − (−1)) = (1/2)(1 − e^{−1})`.
10. *Decimal.* `e^{−1} ≈ 0.3678794`, so `1 − e^{−1} ≈ 0.6321206`, and the value is about `0.6321206/2 = 0.3160603 ≈ 0.316060`. (Seven decimals are carried so that the last rounding is honest: `0.632121/2` is `0.3160605`, which does not round to the six-decimal value `0.316060` of `(1 − e^{−1})/2 = 0.3160602794…`.)

Check by differentiating the answer in `x`: `(−e^{−x²}/2)′ = −(−2x)e^{−x²}/2 = x e^{−x²}`. Notice the contrast with `∫_0^1 e^{−x²} dx`, which has no factor `x`: there the substitution has nothing to pair with `du`, and no formula exists.

### Problem 3 (find and repair the error)

A student writes:

> `∫_0^1 x e^{−x} dx`. Take `u = x`, `v′ = e^{−x}`, so `u′ = 1`, `v = e^{−x}`. Then `[x e^{−x}]_0^1 − ∫_0^1 e^{−x} dx = e^{−1} − [e^{−x}]_0^1 = e^{−1} − (e^{−1} − 1) = 1`.

Find every error and give the correct value.

**Solution.** There are two errors, and they do not cancel into the right answer.

1. *First error: the sign of v.* `(e^{−x})′ = −e^{−x}`, not `e^{−x}`. The correct antiderivative of `v′ = e^{−x}` is `v = −e^{−x}`.
2. *Second error: the same sign again*, in the remaining integral: the student used `[e^{−x}]` as an antiderivative of `e^{−x}`.
3. *How to notice without redoing it.* On `[0, 1]` the integrand `x e^{−x}` is at most `1 × 1 = 1` and is 0 at `x = 0`, so it is below 1 on most of the interval. Its integral over an interval of length 1 must be less than 1. The answer 1 is impossible.
4. *Repair.* `u = x`, `u′ = 1`, `v′ = e^{−x}`, `v = −e^{−x}`.
5. *Boundary term.* `[−x e^{−x}]_0^1 = −e^{−1} − 0 = −e^{−1}`.
6. *Remaining integral.* `∫_0^1 1 × (−e^{−x}) dx = [e^{−x}]_0^1 = e^{−1} − 1`. (An antiderivative of `−e^{−x}` is `e^{−x}`.)
7. *Subtract.* `−e^{−1} − (e^{−1} − 1) = 1 − 2e^{−1} ≈ 1 − 0.735759 = 0.264241`.

If only the first error is made (the wrong `v` used consistently), the result is `2/e − 1 ≈ −0.264241`: the right size with the wrong sign, as in the common mistake of the integration-by-parts section.

<!-- run:044-18 -->
```python
import math


def midpoint_integral(f, a, b, n=2000):
    width = (b - a) / n
    return sum(f(a + (k + 0.5) * width) for k in range(n)) * width


# Problem 1
F1 = lambda x: x ** 3 - 2 * x ** 2 + x
print("P1: F(2) =", F1(2), " F(1) =", F1(1), " value =", F1(2) - F1(1),
      " numeric:", round(midpoint_integral(lambda x: 3 * x * x - 4 * x + 1, 1.0, 2.0), 6))
# Problem 2
print("P2: formula", round((1 - math.exp(-1)) / 2, 6),
      " numeric:", round(midpoint_integral(lambda x: x * math.exp(-x * x), 0.0, 1.0), 6))
# Problem 3
right = 1 - 2 / math.e
wrong = 2 / math.e - 1
print("P3: wrong", round(wrong, 6), " right", round(right, 6),
      " numeric:", round(midpoint_integral(lambda x: x * math.exp(-x), 0.0, 1.0), 6))
```
<!-- out:044-18 -->
```text
P1: F(2) = 2  F(1) = 0  value = 2  numeric: 2.0
P2: formula 0.31606  numeric: 0.31606
P3: wrong -0.264241  right 0.264241  numeric: 0.264241
```

The three lines check Problems 1, 2 and 3 against midpoint sums: `2`, `0.31606`, and `0.264241` with the wrong-sign value `−0.264241` beside it.

### Problem 4 (explain aloud)

The Checkpoint asks you to explain both parts of the fundamental theorem "without saying merely 'integration undoes differentiation'". Say an explanation aloud, in about a minute, to someone who knows what a derivative and a Riemann sum are. Then compare with the model answer.

**Model answer.** "There are two statements, and each needs a hypothesis. The first starts from a continuous function f. I define a new function G: G of x is the integral of f from a fixed point a up to x. Then G is differentiable and its derivative at x is f of x. The reason is that G of x plus h minus G of x is the integral of f over the strip from x to x plus h; dividing by h gives the average height of f on the strip; and because f is continuous at x, that average is squeezed towards f of x as the strip narrows. So accumulating and then differentiating returns the function I started with. The second statement starts from any function F whose derivative is f on the whole interval from a to b. Then the integral of f from a to b equals F of b minus F of a. The reason is that F and G have the same derivative, so their difference has derivative zero on an interval and is constant, by the mean value theorem; the constant cancels when I subtract. So differentiating and then integrating returns the function up to a constant, and returns its net change exactly. The slogan hides three things: continuity of f, without which G can have a corner; the interval, without which two antiderivatives can differ by different constants on different pieces; and the constant itself."

What makes this a good answer: it names the object each part is about (`G` in one, `F` in the other), gives the one-line reason for each, and says what each hypothesis is for.

### Problem 5 (coding)

Write a function `check_antiderivative(F, f, points)` that tests numerically whether `F′ = f` at the given points and returns the largest disagreement. Use it on three candidates for an antiderivative of `ln x`: `x ln x − x`, `x ln x`, and `1/x`. Then use the one that passes to evaluate `∫_1^e ln x dx`.

**Solution.** Approximate `F′(x)` by the central difference quotient `[F(x + h) − F(x − h)]/(2h)` with `h > 0`, and compare it with `f(x)`. Keep the whole interval `[x − h, x + h]` inside the domain. If `F` has three continuous derivatives there and `|F‴| ≤ B`, the quotient's truncation error is at most `Bh²/6`. Rounding error is additional. Thus `h = 10^{−5}` alone cannot guarantee agreement within `10^{−6}`. For the correct candidate at the four points below, the measured largest gap is about `6.98 × 10⁻¹¹`, below the chosen tolerance.

The cancellation, written out with Taylor's theorem ([lesson 042](042_mean_value_and_taylor_theorems.md)) for an `F` with three continuous derivatives:

1. `F(x + h) ≈ F(x) + F′(x)h + F″(x)h²/2 + F‴(x)h³/6`.
2. `F(x − h) ≈ F(x) − F′(x)h + F″(x)h²/2 − F‴(x)h³/6`. (Replace `h` by `−h`: odd powers change sign, even powers do not.)
3. Subtract: `F(x + h) − F(x − h) ≈ 2F′(x)h + F‴(x)h³/3`. The `F(x)` terms and the `h²` terms cancel.
4. Divide by `2h`: the quotient is about `F′(x) + F‴(x)h²/6`. This describes the leading error for a fixed `x` as `h` shrinks; the coefficient depends on `x` and can be zero.

The one-sided quotient `[F(x + h) − F(x)]/h` keeps the `h²/2` term, so after dividing by `h` its error is about `F″(x)h/2`, proportional to `h`.

To justify a tolerance, use Taylor's remainder bound rather than only the leading term:

1. Write `F(x + h) = F(x) + F′(x)h + F″(x)h²/2 + R_+` and `F(x − h) = F(x) − F′(x)h + F″(x)h²/2 + R_−`.
2. The bound `|F‴| ≤ B` on the whole interval gives `|R_+| ≤ Bh³/6` and `|R_−| ≤ Bh³/6` (Taylor's theorem).
3. Subtract and divide by `2h`. The error is `(R_+ − R_−)/(2h)`, whose size is at most `(Bh³/6 + Bh³/6)/(2h) = Bh²/6`.
4. For `F(x) = x ln x − x`, `F′(x) = ln x`, `F″(x) = 1/x`, and `F‴(x) = −1/x²`. Since `x > h`, one valid bound is `B = 1/(x − h)²`. It grows near 0.
5. Floating-point evaluation adds error. If the two computed function values have errors `δ_+` and `δ_−`, their contribution to the quotient is `(δ_+ − δ_−)/(2h)`, before allowing for rounding in subtraction and division. Small `h` can amplify those errors. Subtracting nearby values can also leave few reliable digits. The Python documentation states that "every float operation can suffer a new rounding error" ([Python 3.13, floating-point arithmetic](https://docs.python.org/3.13/tutorial/floatingpoint.html), accessed 2026-12-08).

A counterexample to a fixed tolerance: take the correct `F` above at `x = 2h`. Both sample points, `h` and `3h`, are positive. Expanding `ln(3h) = ln 3 + ln h` gives the quotient `ln h + (3/2)ln 3 − 1`. The true derivative is `ln(2h) = ln h + ln 2`. Their difference is `(3/2)ln 3 − 1 − ln 2 ≈ −0.0452287476`, already far larger in magnitude than `10^{−6}` in exact arithmetic. This does not contradict convergence at a fixed positive `x`: here the test point moves towards 0 with `h`.

<!-- run:044-19 -->
```python
import math


def check_antiderivative(F, f, points, h=1e-5):
    """Compare the central difference quotient of F with f at each point; return the largest gap."""
    worst = 0.0
    for x in points:
        slope = (F(x + h) - F(x - h)) / (2 * h)
        worst = max(worst, abs(slope - f(x)))
    return worst


points = [0.5, 1.0, 2.0, 5.0]
candidates = {
    "x*ln(x) - x": lambda x: x * math.log(x) - x,
    "x*ln(x)": lambda x: x * math.log(x),
    "1/x": lambda x: 1 / x,
}
for name, F in candidates.items():
    gap = check_antiderivative(F, math.log, points)
    verdict = "passes" if gap < 1e-6 else "fails"
    shown = "below 1e-06" if gap < 1e-6 else f"{gap:.2f}"
    print(f"{name:>12}: largest gap {shown}  -> {verdict}")

F = candidates["x*ln(x) - x"]
print("integral of ln x from 1 to e by F(e) - F(1):", round(F(math.e) - F(1.0), 12))
```
<!-- out:044-19 -->
```text
 x*ln(x) - x: largest gap below 1e-06  -> passes
     x*ln(x): largest gap 1.00  -> fails
         1/x: largest gap 3.31  -> fails
integral of ln x from 1 to e by F(e) - F(1): 1.0
```

- Lines 4 to 10 define the checker. Line 8 is the central difference quotient; line 9 keeps the largest gap seen.
- Line 13 lists four test points; each is greater than `h`, so both central-difference samples stay in the domain `x > 0`.
- Lines 14 to 18 hold the three candidates in a dictionary from a label to a function.
- Lines 19 to 23 run the checker on each and print a verdict with the threshold `10^{−6}`.
- Lines 25 and 26 evaluate `F(e) − F(1)` with the candidate that passed.

`x*ln(x) - x` passes at these four points. `x*ln(x)` fails with a gap of `1.00`: its derivative is `ln x + 1`, off by exactly 1 everywhere. `1/x` fails with a gap of `3.31`: it is the derivative of `ln x`, not an antiderivative, a common confusion of direction. The integral is `1.0`, as computed by hand in the integration-by-parts section. A limit of this checker: it tests finitely many points. Passing is evidence and not a proof; a failure also needs an error analysis before it can rule out the candidate. The near-zero counterexample shows how a correct candidate can fail.

### Problem 6 (connects to machine learning)

A waiting time `X ≥ 0` has a density proportional to `e^{−2x}`. (a) Find the normalising constant and the density. (b) Find the mean. (c) Find `P(X > 1)`. (d) Find the cumulative distribution function `F`, and use it to turn uniform random numbers into samples of `X`. Check (b) and (c) with samples.

**Solution.**

(a) and (b) were computed in the improper-integrals section: `Z = ∫_0^∞ e^{−2x} dx = 1/2`, so `p(x) = 2e^{−2x}`, and the mean is `1/2`.

(c) `P(X > 1) = ∫_1^∞ 2e^{−2x} dx`.

1. Cut off at `R`. An antiderivative of `2e^{−2x}` is `−e^{−2x}`.
2. `[−e^{−2x}]_1^R = −e^{−2R} + e^{−2}`.
3. As `R → ∞`, `e^{−2R} → 0`. So `P(X > 1) = e^{−2} ≈ 0.135335`.

(d) The cumulative distribution function is the accumulation function of the density.

1. `F(x) = ∫_0^x 2e^{−2t} dt = [−e^{−2t}]_0^x = 1 − e^{−2x}` for `x ≥ 0`.
2. Check with the first part of the fundamental theorem: `F′(x) = 2e^{−2x} = p(x)`. And `F(0) = 0`, `F(x) → 1` as `x → ∞`.
3. To sample: draw `u` uniformly from `[0, 1)` and solve `F(x) = u` for `x`. `1 − e^{−2x} = u`, so `e^{−2x} = 1 − u`, so `−2x = ln(1 − u)`, so `x = −ln(1 − u)/2`.
4. Why this works: `P(X ≤ x) = P(−ln(1 − U)/2 ≤ x) = P(U ≤ 1 − e^{−2x}) = 1 − e^{−2x}` for `x ≥ 0`. That is the required `F`. The method is called **inverse-transform sampling**. The middle step solves an inequality, and the last uses a fact about uniform numbers; both need care:
   - (i) `−ln(1 − U)/2 ≤ x` holds exactly when `−ln(1 − U) ≤ 2x`. (Multiply both sides by the positive number 2: the direction stays.)
   - (ii) That holds exactly when `ln(1 − U) ≥ −2x`. (Multiply both sides by −1: the direction flips.)
   - (iii) That holds exactly when `1 − U ≥ e^{−2x}`. (Apply the exponential, which is increasing, so the direction stays. `1 − U` is in `(0, 1]` because `U` is in `[0, 1)`, so its logarithm exists.)
   - (iv) That holds exactly when `U ≤ 1 − e^{−2x}`. (Add `U − e^{−2x}` to both sides.)
   - (v) For `x ≥ 0`, `2x ≥ 0`, so `0 < e^{−2x} ≤ 1`, so `c = 1 − e^{−2x}` satisfies `0 ≤ c < 1`. For `U` uniform on `[0, 1)` and such a `c`, `P(U ≤ c) = c`: the density is 1 on `[0, 1)`, and `∫_0^c 1 du = c`. (For `x < 0` the number `1 − e^{−2x}` is negative, `P(U ≤ c)` is 0, not `c`, and `X` is never negative anyway, so `F(x) = 0` there.)

<!-- run:044-20 -->
```python
import numpy as np

rng = np.random.default_rng(0)
print("       N   mean of samples   error      share above 1")
for N in (100, 10000, 1000000):
    u = rng.random(N)                      # uniform on [0, 1)
    x = -np.log(1 - u) / 2                 # solve u = 1 - e**(-2x) for x
    print(f"{N:>8}   {x.mean():.5f}           {x.mean() - 0.5:+.5f}   {(x > 1).mean():.5f}")
print("exact mean 1/2; exact P(X > 1) = e**-2 =", round(float(np.exp(-2)), 5))
```
<!-- out:044-20 -->
```text
       N   mean of samples   error      share above 1
     100   0.60642           +0.10642   0.20000
   10000   0.49943           -0.00057   0.13150
 1000000   0.50063           +0.00063   0.13579
exact mean 1/2; exact P(X > 1) = e**-2 = 0.13534
```

- Line 3 creates a seeded generator. Line 6 draws `N` uniform numbers.
- Line 7 applies the formula of step 3 to the whole array.
- Line 8 prints the sample mean, its error against `1/2`, and the share of samples above 1.

With `N = 100` the sample mean is `0.60642`, off by `+0.10642`, and the share above 1 is `0.20000`. With `N = 1000000` they are `0.50063` (off by `+0.00063`) and `0.13579`, against the exact `0.5` and `e^{−2} ≈ 0.13534`. The errors shrink roughly like `1/√N`, as lesson 043 measured for Monte Carlo estimates: a factor `10^4` in `N` reduced the error of the mean by a factor of about 170, of the order of `√(10^4) = 100` (one run at each size, so the factor is itself noisy).

The figure shows both views. Left panel: the density, with the striped area `P(X ≤ 1) ≈ 0.865` and the dotted tail `P(X > 1) ≈ 0.135`, and the mean at `1/2` as a dashed line. Right panel: a histogram of 20000 samples produced by the formula, with the density drawn over it and the sample mean marked. The histogram follows the curve: the samples have the intended density.

![Left: a falling exponential density with the area up to one and the tail beyond one shaded differently and the mean marked; right: a histogram of samples lying along the same density curve](../../figures/044_exponential_density.png)

### Problem 7 (hard: an improper integral that needs integration by parts)

Decide whether `∫_0^1 ln x dx` converges, and find its value if it does.

**Solution.**

1. *Find the trouble.* `ln x → −∞` as `x → 0+`. The integrand is unbounded near 0 (and negative on `(0, 1)`).
2. *Cut off.* `∫_ε^1 ln x dx` for `0 < ε < 1`.
3. *Antiderivative* (integration-by-parts section): `x ln x − x`.
4. *Evaluate.* `[x ln x − x]_ε^1 = (1 × 0 − 1) − (ε ln ε − ε) = −1 − ε ln ε + ε`.
5. *Limit of the last term.* `ε → 0`.
6. *Limit of ε ln ε.* This is a product of a factor tending to 0 and a factor tending to `−∞`, so it needs an argument. Write `ε = e^{−t}` with `t → ∞`. Then `ε ln ε = e^{−t} × (−t) = −t e^{−t}`. From `e^t ≥ t²/2` for `t ≥ 0` (used in the improper-integrals section), `t e^{−t} ≤ t/(t²/2) = 2/t → 0`. So `ε ln ε → 0`.
7. *Conclude.* The limit is `−1 − 0 + 0 = −1`. The integral converges, and `∫_0^1 ln x dx = −1`.

A way to believe the sign and the size: `ln x` is negative on `(0, 1)`, so the integral is negative; and the logarithm grows more slowly than any power `x^{−p}` near 0, so it is on the convergent side of the power family.

<!-- run:044-21 -->
```python
import math

print("     eps     eps*ln(eps)    integral of ln x on [eps, 1] = -1 - eps*ln(eps) + eps")
for k in (1, 2, 4, 8):
    eps = 10.0 ** (-k)
    print(f"   1e-{k}    {eps * math.log(eps):+.8f}    {-1 - eps * math.log(eps) + eps:+.8f}")

n = 200000
width = 1 / n
total = sum(math.log((k + 0.5) * width) for k in range(n)) * width
print("midpoint sum of ln x on [0, 1] with 200000 pieces:", round(total, 5))
```
<!-- out:044-21 -->
```text
     eps     eps*ln(eps)    integral of ln x on [eps, 1] = -1 - eps*ln(eps) + eps
   1e-1    -0.23025851    -0.66974149
   1e-2    -0.04605170    -0.94394830
   1e-4    -0.00092103    -0.99897897
   1e-8    -0.00000018    -0.99999981
midpoint sum of ln x on [0, 1] with 200000 pieces: -1.0
```

- Lines 4 to 6 print `ε ln ε` and the truncated integral for four cutoffs.
- Lines 8 to 11 compute a midpoint sum over `[0, 1]` with 200000 pieces. No midpoint is 0, so `math.log` is never asked for `ln 0`.

`ε ln ε` goes `−0.23025851, −0.04605170, −0.00092103, −0.00000018`: towards 0, slowly at first. The truncated integral goes `−0.66974149, −0.94394830, −0.99897897, −0.99999981`: towards −1. The midpoint sum prints `−1.0`. What the midpoint sum does not give you is a guarantee: its bound needs a bounded second derivative, and `(ln x)″ = −1/x²` is unbounded near 0. The value −1 is established by steps 1 to 7, and the sum agrees with it.

### Problem 8 (connects to machine learning: the constant in the Monte Carlo error)

Lesson 043 estimated `∫_0^1 x² dx = 1/3` by averaging `u²` over `N` uniform random numbers `u`, and measured a root-mean-square error close to `0.3/√N`. It promised that this lesson would compute the constant exactly. Compute it.

**Solution.** The constant is the **standard deviation** of one sampled height `Y = U²`, a measure of how spread out the heights are. Two definitions are needed. The **variance** of `Y` is the mean of the squared distance from the mean, `Var(Y) = E[(Y − μ)²]` with `μ = E[Y]`. The standard deviation is its square root. (Lessons 055 and 058 treat both in full.)

1. *A formula for the variance.* Expand the square: `(Y − μ)² = Y² − 2μY + μ²`. Take means term by term (a mean of a continuous quantity is an integral, and integrals are linear): `E[Y²] − 2μE[Y] + μ² = E[Y²] − 2μ² + μ² = E[Y²] − μ²`.
2. *The mean of Y.* `U` is uniform on `[0, 1]`: its density is 1 there. `μ = E[U²] = ∫_0^1 u² × 1 du = [u³/3]_0^1 = 1/3`.
3. *The mean of Y².* `E[U⁴] = ∫_0^1 u⁴ du = [u⁵/5]_0^1 = 1/5`.
4. *Variance.* `1/5 − (1/3)² = 1/5 − 1/9 = 9/45 − 5/45 = 4/45 ≈ 0.0889`.
5. *Standard deviation.* Write `σ` (the Greek letter sigma) for the standard deviation of one sampled height: `σ = √(4/45) = 2/√45 ≈ 0.2981`.
6. *The mean of the estimate.* Write `I_N = (Y₁ + ⋯ + Y_N)/N`, where each sampled height has mean `1/3`. By linearity, `E[I_N] = (E[Y₁] + ⋯ + E[Y_N])/N = (N × (1/3))/N = 1/3`. Its mean equals the target integral. This property is called **unbiasedness**.
7. *The law and the error.* The average of `N` independent samples with this common distribution has standard deviation `σ/√N` (proved in lesson 058; quoted here). The root-mean-square error against the target is `√E[(I_N − 1/3)²]`. Since `E[I_N] = 1/3`, the quantity under that square root is `Var(I_N)` by the definition of variance. So the root-mean-square error is `σ/√N = 2/√(45N) ≈ 0.2981/√N`. If the estimate's mean differed from the target, standard deviation alone would not give this error.

<!-- run:044-22 -->
```python
from fractions import Fraction as F
import numpy as np

second_moment = F(1, 5)                  # integral of x**4 from 0 to 1 = [x**5/5]
mean = F(1, 3)                           # integral of x**2 from 0 to 1
variance = second_moment - mean ** 2
print("variance of u*u for uniform u:", variance, "=", float(variance))
print("standard deviation:", round(float(variance) ** 0.5, 4))

rng = np.random.default_rng(1)
print("     N   RMS error over 2000 runs   RMS error * sqrt(N)")
for N in (10, 100, 1000):
    estimates = (rng.random((2000, N)) ** 2).mean(axis=1)
    rms = float(np.sqrt(np.mean((estimates - 1 / 3) ** 2)))
    print(f"{N:>6}   {rms:.5f}                    {rms * N ** 0.5:.4f}")
```
<!-- out:044-22 -->
```text
variance of u*u for uniform u: 4/45 = 0.08888888888888889
standard deviation: 0.2981
     N   RMS error over 2000 runs   RMS error * sqrt(N)
    10   0.09664                    0.3056
   100   0.03012                    0.3012
  1000   0.00922                    0.2917
```

- Lines 4 to 6 compute the variance in exact fractions from the two integrals.
- Line 10 seeds a generator. Line 13 draws 2000 independent runs of `N` samples each, squares them, and averages each run.
- Line 14 computes the root-mean-square distance of the 2000 estimates from `1/3`. Line 15 prints it and its product with `√N`.

The exact variance is `4/45` and the standard deviation is approximately `0.2981`. The measured products `RMS × √N` are `0.3056, 0.3012, 0.2917` for `N = 10, 100, 1000`: within about 3 percent of `0.2981` in these 2000-run estimates. The "constant near 0.3" of lesson 043 is `2/√45`, and it came from two integrals evaluated with the fundamental theorem. What this buys a researcher: the cost of a Monte Carlo estimate can be planned before running it. To make the root-mean-square error over repeated runs at most `0.001`, require `√((4/45)/N) ≤ 0.001`. Squaring and rearranging gives `N ≥ (4/45)/(0.001)² = 800000/9`, so the smallest integer is `88889`, about `88900` samples. This is a root-mean-square target, not a guaranteed error for any one run; an individual estimate can miss by more than `0.001`. For comparison, the midpoint rule with `n = 10` has deterministic discretization error `1/(12n²) = 1/1200 ≈ 0.00083`, below `0.001` for this integrand in exact arithmetic. Here in one dimension quadrature needs far fewer evaluations. Monte Carlo is used when the dimension is high, because its `1/√N` rate does not depend on the dimension.

## Notebook

The companion notebook is the lesson's workbench: [pq044_fundamental_theorem_and_integration_methods.ipynb](../../../notebooks/prereq_steps/pq044_fundamental_theorem_and_integration_methods.ipynb) (its source of truth is the paired file `pq044_fundamental_theorem_and_integration_methods.py` in the same folder). It follows the order of this lesson. Before each code cell it says what the cell does, gives a line to say aloud and a prediction to write down; after the cell it says what to notice. Values you can change are marked `# <- edit me`: the point `x` and the strip width `h`, the constants added to an antiderivative, the number of pieces in a substitution, the cutoffs of an improper integral, the number of quadrature pieces, and the rate and sample count of the exponential density. It draws this lesson's figures from your numbers and ends with five "Try it" exercises with worked answers that run.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. Jiří Lebl, *Basic Analysis: Introduction to Real Analysis*, section 5.3 "Fundamental theorem of calculus", <https://www.jirka.org/ra/html/sec_ftc.html>, accessed 2026-12-08. Theorem 5.3.1 (first form: `F` continuous on `[a,b]`, differentiable on `(a,b)`, `f` Riemann integrable with `f = F′` on `(a,b)`, then `∫_a^b f = F(b) − F(a)`), Theorem 5.3.3 (second form: `F(x) := ∫_a^x f` is continuous, and if `f` is continuous at `c` then `F′(c) = f(c)`), Theorem 5.3.5 (change of variables: `g` continuously differentiable, `f` continuous, `g([a,b]) ⊂ [c,d]`), and Exercise 5.3.5 (integration by parts). Used in the first four step-by-step parts. Lebl's first form assumes only that `f` is Riemann integrable; this lesson proves the version with `f` continuous.
2. Jiří Lebl, *Basic Analysis*, section 5.5 "Improper integrals", <https://www.jirka.org/ra/html/sec_impropriemann.html>, accessed 2026-12-08. Definition 5.5.1 (the improper integral as a limit, "if the limit exists"), Proposition 5.5.2 (the p-test: on `[1, ∞)` the integral of `1/x^p` "converges to 1/(p−1) if p > 1 and diverges if 0 < p ≤ 1"; on `(0, 1]` it "converges to 1/(1−p) if 0 < p < 1 and diverges if p ≥ 1"), and Example 5.5.11 (a symmetric limit that is 0 although the integral does not converge; one "must be careful to take the limits independently"). Used in "Step by step: improper integrals".
3. OpenStax, *Calculus Volume 1*, section 5.3 "The Fundamental Theorem of Calculus", <https://openstax.org/books/calculus-volume-1/pages/5-3-the-fundamental-theorem-of-calculus>, accessed 2026-12-08. Theorem 5.4 (Part 1) and Theorem 5.5 (Part 2, the evaluation theorem). Used for the names and the order of the two parts.
4. OpenStax, *Calculus Volume 1*, section 5.5 "Substitution", <https://openstax.org/books/calculus-volume-1/pages/5-5-substitution>, accessed 2026-12-08. Theorem 5.8, "Substitution with Definite Integrals": "Let u=g(x) and let g′ be continuous over an interval [a,b], and let f be continuous over the range of u=g(x)". Used for the hypotheses and the limit-conversion step of the substitution procedure.
5. OpenStax, *Calculus Volume 2*, section 3.1 "Integration by Parts", <https://openstax.org/books/calculus-volume-2/pages/3-1-integration-by-parts>, accessed 2026-12-08. Theorem 3.1 (integration by parts), Theorem 3.2 (for definite integrals), and the mnemonic for choosing `u` (logarithmic, inverse trigonometric, algebraic, trigonometric, exponential), presented there as a guide. Used in "Step by step: integration by parts".
6. OpenStax, *Calculus Volume 2*, section 3.6 "Numerical Integration", <https://openstax.org/books/calculus-volume-2/pages/3-6-numerical-integration>, accessed 2026-12-08. Theorem 3.5: error bounds `M(b−a)³/(24n²)` for the midpoint rule and `M(b−a)³/(12n²)` for the trapezoidal rule, with `M` a bound on `|f″|`. Used for the trapezoid bound, which this lesson states and does not prove.
7. OpenStax, *Calculus Volume 2*, section 3.7 "Improper Integrals", <https://openstax.org/books/calculus-volume-2/pages/3-7-improper-integrals>, accessed 2026-12-08. "we may define an improper integral as a limit", and for an integral with two troublesome ends: "If either one or both of these two integrals diverge, then" the integral diverges. Used for the rule that each part must converge on its own.
8. SymPy Development Team, "Integrals", SymPy 1.14.0 documentation, <https://docs.sympy.org/latest/modules/integrals/integrals.html>, accessed 2026-12-08. "integrate(f, x) returns the indefinite integral" and "integrate(f, (x, a, b)) returns the definite integral". Used in snippets 044-05 and 044-10.
9. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. `math.log`: "With one argument, return the natural logarithm of x (to base e)." `math.exp`: "Return e raised to the power x". CPython implementation detail: "The current implementation will raise ValueError for invalid operations like sqrt(-1.0) or log(0.0)". Used in snippets 044-02, 044-07 and 044-08 (the `math domain error`).
10. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. The module "provides support for rational number arithmetic". Used in every snippet that builds a `Fraction`.
11. NumPy Developers, "`numpy.cumsum`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html>, accessed 2026-12-08. "Return the cumulative sum of the elements along a given axis." Used in snippet 044-23.
12. NumPy Developers, "Data types", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.types.html>, accessed 2026-12-08. `numpy.float32`: "Platform-defined single precision float: typically sign bit, 8 bits exponent, 23 bits mantissa." `numpy.float64`: "Platform-defined double precision float: typically sign bit, 11 bits exponent, 52 bits mantissa." Used in snippet 044-16.
13. NumPy Developers, "`numpy.random.Generator.random`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.random.html>, accessed 2026-12-08. "Return random floats in the half-open interval [0.0, 1.0)." Used in snippets 044-20 and 044-22.
14. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 documentation, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. Used in Problem 5 to separate floating-point rounding from the central difference's truncation error.

**Secondary sources to expand with**

- 3Blue1Brown, "Integration and the fundamental theorem of calculus" (Calculus series, chapter 11), <https://www.3blue1brown.com/lessons/integration>: an animated account of the area function and why its derivative is the height of the graph; a visual companion to the first two sections.
- Wikipedia, "Inverse transform sampling", <https://en.wikipedia.org/wiki/Inverse_transform_sampling>: describes the method as "a basic method for pseudo-random number sampling" and gives the exponential example with `F(x) = 1 − e^(−λx)` and `x = −(1/λ) ln(1 − y)`, the formula of Problem 6 with λ = 2.
- Wikipedia, "Nonelementary integral", <https://en.wikipedia.org/wiki/Nonelementary_integral>: defines a nonelementary antiderivative as one "that is, itself, not an elementary function" and lists `e^(−x²)` ("error function, Gaussian integral") among the examples. This is the source for the statement that `e^{−t²}` has no antiderivative given by a finite formula; the lesson does not prove it.
- Wikipedia, "Monte Carlo integration", <https://en.wikipedia.org/wiki/Monte_Carlo_integration>: the variance of the estimate "decreases asymptotically to zero as 1/N", and "this result does not depend on the number of dimensions of the integral", the remark at the end of Problem 8.
- Jiří Lebl, *Basic Analysis*, section 5.2 "Properties of the integral", <https://www.jirka.org/ra/html/sec_rintprop.html>: additivity, linearity and monotonicity of the integral, the three properties every proof in this lesson uses.

**Unverified**

- Nothing in the added text rests on an unopened source. Four statements are quoted or measured here and not proved in this lesson: that `e^{−t²}` has no elementary antiderivative (Wikipedia, above); the trapezoid bound `M(b−a)³/(12n²)` (OpenStax Theorem 3.5; verified exactly for `x²` in snippet 044-14 and numerically for `e^x` in the error figure); the law that an average of `N` independent samples has standard deviation `σ/√N` (lesson 058; measured in snippet 044-22); and the remark that the normalising constant of a Beta density with whole-number exponents can be found by repeated integration by parts (not carried out). The rate `n^{−1.5}` for the midpoint rule on `√x` is a measurement with a heuristic argument, not a theorem proved here.

[Previous lesson](043_integrals_as_limits_of_sums.md) · [Next lesson](045_multivariable_derivatives_and_jacobians.md) · [Course map](../../COURSE_MAP.md)
