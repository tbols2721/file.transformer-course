# 057 Continuous laws densities and transformations

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the calculation by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete probability 051–056 and calculus through 044, including improper integrals, substitution, and inverse derivatives. We use the CDF, monotone-event continuity, and jump formula from 053. This lesson develops one-dimensional density calculations. General measure construction and measure-theoretic integration remain explicit later obligations; they are not hidden inside a claim that every function drawn as a curve is a valid probability law.

## Learning goals

Distinguish a density from a point probability and derive interval probabilities from a CDF. Normalize uniform and exponential models, calculate their moments, and transform variables using inverse derivatives or direct event calculations. Handle many-to-one maps, atoms mixed with densities, and normalized laws whose expectations diverge.

## A density specifies interval probabilities through area

Suppose X is a real-valued random variable. A **probability density** p for X specifies

```text
P(a<X≤b) = ∫ from a to b of p(x) dx,   a<b,
p(x)≥0,   ∫ over the real line of p(x) dx = 1.
```

The models here use piecewise continuous densities with convergent improper integrals where needed. The displayed interval rule is an assumption defining the model's probabilities. **Borel events** belong to the smallest sigma-algebra containing all open intervals. The general theorem extending a normalized density into a probability measure on that event family is deferred to the measure-theory track. We do not need that unproved construction theorem to deduce the following interval and transformation identities from an assumed density model.

The probability is an area, not the height p(x). A uniform law on (0,1/4) has density four there. An interval of width 1/8 inside the support has probability four times 1/8, or 1/2. Density values greater than one are valid; an event probability greater than one is not.

If x has units of seconds, p(x) has units inverse seconds, so p(x)dx is dimensionless. A change of units changes density heights while preserving probabilities. Replacing a density's value at a finite number of points does not change its integrals, by the finite-point-change property from lesson 043. A density height at one location therefore cannot be that location's probability.

### Step by step: a density is a height, a probability is an area

This part takes the section above one idea at a time: what the interval rule says, why the probability is an area and how rectangles build that area, what a density height does measure, and why units and single points matter. Lessons 051 to 056 worked with **discrete** variables: a list of possible values, each with its own probability (its mass). Here a **continuous** law means one whose CDF is continuous, so no single point carries positive probability. We study the narrower class of laws described by a density. In these models, integrating the density gives interval probabilities. A continuous CDF alone does not guarantee a density; the next section keeps that distinction explicit. Two words in the original text come from lesson 051: a **sigma-algebra** is the family of sets that are allowed to have a probability (it contains the whole space and is closed under complements and countable unions), and the **Borel events** are the smallest such family that contains every open interval. Every event this lesson computes is an interval or is built from a few intervals, so nothing beyond that is needed here.

#### Idea 1: the interval rule

**Say it aloud.** Read `P(a<X≤b) = ∫ from a to b of p(x) dx` symbol by symbol as "the probability that X is greater than a and at most b equals the integral from a to b of p of x, d x". Read it by meaning as "to find the chance that X lands between a and b, measure the area under the density curve between a and b". Read `p(x)≥0` as "p of x is at least zero for every x": the curve never goes below the axis. Read `∫ over the real line of p(x) dx = 1` as "the integral of p over the whole real line equals one": the total area under the curve is one. Do not read `p(x)` as "the probability of x". Say "the density at x" or "the density of X at x".

**How to think about it.** Ask these questions in order.

1. *What kind of object is each symbol?* `X` is a random variable: a quantity whose value is decided by chance (lesson 053). `a` and `b` are fixed numbers, the ends of an interval. `p` is a function: it takes a number `x` and returns a number, the height of the curve above `x`. `P(a<X≤b)` is one number between 0 and 1.
2. *What are the units?* If `x` is in seconds, the height `p(x)` is in "probability per second", and the width `b − a` is in seconds. Height times width is "per second" times "seconds": the units cancel, and a probability has no unit.
3. *What is fixed and what varies?* The density `p` is fixed by the model. The interval ends `a` and `b` vary with the question you ask.
4. *What would break it?* A negative value violates our convention `p(x) ≥ 0`. If the function is continuous at a point where it is negative, it stays negative on a small interval, giving that interval a negative integral. An isolated negative value need not do so: changing the flat height `4` to `−1` only at `x = 1/8` changes no integral, by the finite-point-change rule above. We still choose nonnegative values at every point when writing a density. A function whose total area is not one (the event "X is some real number" must have probability one).
5. *What is the smallest example?* A flat density: height `4` on the interval from `0` to `1/4`, and height `0` everywhere else. The area under a flat piece is a rectangle, so no calculus is needed. The set of values where a density is positive, here the interval `(0, 1/4)`, is called the **support** of the density. It is the continuous counterpart of the discrete support of lesson 053 (the values with positive mass), and the original text uses the word from its second paragraph on. Probability can be found only on intervals that overlap the support.
6. *What is it not saying?* It does not say `P(X = x) = p(x)`. It does not say `p(x) ≤ 1`. It says nothing about single points at all; it speaks only about intervals.

**By hand, every step.** `X` has the flat density of height `4` on `(0, 1/4)`. Find `P(1/16 < X ≤ 3/16)`.

1. Check that the model is a density. The height `4` is not negative. (First condition, `p(x) ≥ 0`.)
2. The total area is a rectangle: width `1/4 − 0 = 1/4`, height `4`. Area `= 4 × 1/4 = 1`. (Second condition, total area one. Area of a rectangle is width times height.)
3. The interval from `1/16` to `3/16` lies inside `(0, 1/4)`, because `0 < 1/16` and `3/16 < 4/16 = 1/4`. So the density is `4` on all of it. (Compare fractions with the common denominator 16.)
4. Width of the interval: `3/16 − 1/16 = 2/16 = 1/8`. (Subtract fractions with equal denominators; simplify.)
5. Area above the interval: `4 × 1/8 = 4/8 = 1/2`. (Rectangle area.)
6. So `P(1/16 < X ≤ 3/16) = 1/2`. (The interval rule.)

Check by a different route. The part of `(0, 1/4)` outside the interval is two pieces: from `0` to `1/16` and from `3/16` to `4/16`. Each has width `1/16` and area `4 × 1/16 = 1/4`. Together they hold `1/4 + 1/4 = 1/2`. The whole is `1`, so the interval holds `1 − 1/2 = 1/2`. The check agrees.

Notice what happened: a height of `4` produced a probability of `1/2`. The height is above one. No probability is.

**In Python, line by line.** The snippet uses `Fraction` (exact arithmetic with fractions, lesson 004 and the Python lessons). It is plain Python: no library beyond the standard one.

<!-- run:057-01 -->
```python
from fractions import Fraction

lower, upper = Fraction(0), Fraction(1, 4)
height = 1 / (upper - lower)
print("density height on (0, 1/4):", height)
print("is the height above 1?", height > 1)

a, b = Fraction(1, 16), Fraction(3, 16)
width = b - a
probability = height * width
print("interval:", a, "to", b, " width:", width)
print("probability = height * width =", probability)
print("total area = height * support length =", height * (upper - lower))

for width in [Fraction(1, 8), Fraction(1, 80), Fraction(1, 800), Fraction(1, 8000)]:
    probability = height * width
    print("width", width, " probability", probability, " probability / width", probability / width)
```
<!-- out:057-01 -->
```text
density height on (0, 1/4): 4
is the height above 1? True
interval: 1/16 to 3/16  width: 1/8
probability = height * width = 1/2
total area = height * support length = 1
width 1/8  probability 1/2  probability / width 4
width 1/80  probability 1/20  probability / width 4
width 1/800  probability 1/200  probability / width 4
width 1/8000  probability 1/2000  probability / width 4
```

Line by line:

- `from fractions import Fraction` makes the name `Fraction` available. Say: "from fractions import Fraction".
- `lower, upper = Fraction(0), Fraction(1, 4)` assigns two names at once. `lower` holds `0` and `upper` holds `1/4`. Say: "lower and upper get zero and one quarter".
- `height = 1 / (upper - lower)` computes the height that makes the total area one: one divided by the length of the interval. `height` holds `4`. Say: "height gets one divided by the quantity upper minus lower".
- The first two `print` lines show the height and the answer to the question "is it above one?". `height > 1` is a comparison; its value is `True`.
- `a, b = Fraction(1, 16), Fraction(3, 16)` are the ends of the interval in the hand calculation. `width = b - a` holds `1/8`.
- `probability = height * width` is the rectangle area. It holds `1/2`. Say: "probability gets height times width".
- `height * (upper - lower)` is the total area, `1`.
- The `for` loop takes four widths in turn, each ten times smaller than the one before. Inside it, `probability = height * width` is the probability of an interval of that width, and `probability / width` divides it by the width again.

Read the last four output lines. The probability shrinks with the width: `1/2`, `1/20`, `1/200`, `1/2000`. The ratio `probability / width` stays at `4`. That ratio is the density. This is the reading to keep: **a density height is a probability per unit of width**, the same kind of quantity as a speed (distance per unit of time) from lesson 005.

**Picture.** Look first at the thick outline: it is the density, zero outside `(0, 0.25)` and at height 4 inside. Then find the dashed horizontal line at height 1. The density is far above it; that is allowed. Then look at the hatched rectangle: its width is `0.125` (the horizontal arrow) and its height is `4` (the vertical arrow), so its area is `0.5`. That area is the probability. The horizontal axis is the value `x`; the vertical axis is the density in probability per unit of `x`. Conclude that the probability is read from an area, and an area can be small while the height is large.

![A flat density of height 4 on the interval from 0 to 0.25, a dashed line at height 1, and a hatched rectangle of width 0.125 whose area 0.5 is the probability](../../figures/057_density_above_one.png)

**Moving picture.** [Probability is area, even after a change of variable](../../viz/pages/057_density_area_and_change_of_variable.html) A density of height 4 gives probability 1/2 between 1/16 and 3/16; drag the endpoints and compare the area with the CDF difference. Then carry a uniform strip through Y = −ln(1 − U)/2 and compare the new density with a fixed seeded histogram. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, endpoint sliders, draggable rings and a choice of the lesson’s density examples, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute 4 × (3/16 − 1/16) and find the inverse of y = −ln(1 − u)/2.

#### Idea 2: when the density is not flat, the area is built from rectangles

The flat density needed one rectangle. A sloping or curved density needs the integral. Lesson 043 defined the integral as the number that lower sums and upper sums of rectangles close in on. This idea reuses that definition for probability.

**Say it aloud.** Read `∫ from 1 to 2 of x/2 dx` as "the integral from one to two of x over two, d x". By meaning: "cut the interval from one to two into thin strips; in each strip, multiply the height of the curve by the width of the strip; add the strips; let the strips get thinner". The symbol `∫` is a stretched letter S, for "sum". The `dx` is the width of one strip.

**How to think about it.**

1. *Why rectangles?* Probability of a strip is height times width when the height is constant. On a thin strip the height is almost constant. So a thin strip's probability is about its height times its width, and the error shrinks as the strip gets thinner.
2. *Which height do I use for a strip, when the curve slopes?* Use the smallest height in the strip and you get a rectangle that fits under the curve: an underestimate. Use the largest height and the rectangle covers the curve: an overestimate. The true area is trapped between the two sums.
3. *When am I done?* When the two sums are as close as the accuracy you need. For this density the gap can be computed exactly.

**By hand, every step.** Take the density of exercise 1: `p(x) = x/2` on `0 < x < 2`, and zero elsewhere. (The exercise finds the constant `1/2`: the area under `cx` from 0 to 2 is a triangle with base 2 and height `2c`, area `(1/2) × 2 × 2c = 2c`, and `2c = 1` gives `c = 1/2`.) Find `P(1 < X ≤ 2)` with two rectangles, then exactly.

1. Cut `(1, 2]` into two strips of width `1/2`: from `1` to `3/2`, and from `3/2` to `2`. (Equal partition.)
2. The density rises as `x` rises, so in each strip the smallest height is at the left end and the largest is at the right end. (`p(x) = x/2` is increasing.)
3. Heights at the three cut points: `p(1) = 1/2`, `p(3/2) = 3/4`, `p(2) = 1`. (Substitute into `x/2`. The value at the endpoint 2 is the limit of the density from the left; one point does not change the area.)
4. Lower sum: `(1/2)(1/2) + (3/4)(1/2) = 1/4 + 3/8 = 2/8 + 3/8 = 5/8`. (Left heights times widths.)
5. Upper sum: `(3/4)(1/2) + (1)(1/2) = 3/8 + 4/8 = 7/8`. (Right heights times widths.)
6. So `5/8 ≤ P(1 < X ≤ 2) ≤ 7/8`. The gap is `7/8 − 5/8 = 1/4`. (The area lies between the two sums.)
7. Exact value, by the antiderivative (lesson 044): an antiderivative of `x/2` is `x²/4`, because the derivative of `x²/4` is `2x/4 = x/2`. Evaluate at the ends and subtract: `2²/4 − 1²/4 = 4/4 − 1/4 = 3/4`. (Fundamental theorem of calculus.)

Check by a different route: geometry. The region under the line between `x = 1` and `x = 2` is a trapezoid with parallel sides `1/2` and `1` and width `1`. Its area is the average of the two sides times the width: `((1/2 + 1)/2) × 1 = (3/2)/2 = 3/4`. The check agrees, and `3/4 = 6/8` lies between `5/8` and `7/8`.

**In Python, line by line.**

<!-- run:057-02 -->
```python
from fractions import Fraction

def density(x):
    return x / 2

a, b = Fraction(1), Fraction(2)
for pieces in [1, 2, 4, 8, 16, 1000]:
    width = (b - a) / pieces
    lower_sum = Fraction(0)
    upper_sum = Fraction(0)
    for k in range(pieces):
        left = a + k * width
        right = left + width
        lower_sum = lower_sum + density(left) * width
        upper_sum = upper_sum + density(right) * width
    print(f"{pieces:>5} rectangles: lower {float(lower_sum):.6f}  upper {float(upper_sum):.6f}  gap {upper_sum - lower_sum}")
print("exact area from the antiderivative x*x/4:", b * b / 4 - a * a / 4)
```
<!-- out:057-02 -->
```text
    1 rectangles: lower 0.500000  upper 1.000000  gap 1/2
    2 rectangles: lower 0.625000  upper 0.875000  gap 1/4
    4 rectangles: lower 0.687500  upper 0.812500  gap 1/8
    8 rectangles: lower 0.718750  upper 0.781250  gap 1/16
   16 rectangles: lower 0.734375  upper 0.765625  gap 1/32
 1000 rectangles: lower 0.749750  upper 0.750250  gap 1/2000
exact area from the antiderivative x*x/4: 3/4
```

Line by line:

- `def density(x): return x / 2` defines the density as a function. It is used only for `x` between 1 and 2, where the formula applies.
- `a, b = Fraction(1), Fraction(2)` are the ends of the interval. Because they are `Fraction` values, every later sum is exact.
- `for pieces in [1, 2, 4, 8, 16, 1000]:` repeats the calculation with more and more rectangles. `width = (b - a) / pieces` is the width of one strip.
- `lower_sum = Fraction(0)` and `upper_sum = Fraction(0)` start two running totals at zero. Say: "lower sum gets zero".
- `for k in range(pieces):` visits the strips, numbered `0` to `pieces − 1`. `left = a + k * width` is the left end of strip `k`, and `right = left + width` is its right end.
- `lower_sum = lower_sum + density(left) * width` adds one lower rectangle: left height times width. The next line adds one upper rectangle: right height times width. Say: "lower sum gets lower sum plus the density at left times width".
- The `print` line uses an **f-string**: text with `{...}` holes that are filled with values. `{pieces:>5}` prints `pieces` right-aligned in five characters; `{float(lower_sum):.6f}` converts the exact fraction to a decimal with six places.
- The last line evaluates the antiderivative at the two ends and subtracts.

Read the output. With 2 rectangles the sums are `0.625` and `0.875`: the hand values `5/8` and `7/8`. Each doubling of the number of rectangles halves the gap: `1/2`, `1/4`, `1/8`, `1/16`, `1/32`. With 1000 rectangles the gap is `1/2000` and both sums agree with `0.75` to three decimal places. The gap has a formula here: every upper rectangle is taller than its lower rectangle by the rise of the curve across the strip, and the rises add up to `p(2) − p(1) = 1/2`, so the gap is `(1/2) × width`.

**Picture.** Look first at the left panel. The solid line is the density. The four hatched rectangles fit under it between `x = 1` and `x = 2`; their total area is the lower sum `0.6875`. The dashed outlines rise above the line; their total area is the upper sum `0.8125`. Then move right: with 16 and with 64 rectangles the staircase hugs the line and the two sums in each title close in on `0.75`. The horizontal axis is `x`; the vertical axis is the density. Conclude that "probability is the area under the density" has an operational meaning: add height times width over thin strips.

![Three panels showing 4, 16 and 64 rectangles under the density x over 2 between x equals 1 and x equals 2, with lower and upper sums approaching 0.75](../../figures/057_rectangles.png)

#### Idea 3: what a density height does measure

**Say it aloud.** Say: "for a short interval of width w around x, the probability is approximately p of x times w". In symbols, `P(x − w/2 < X ≤ x + w/2) ≈ p(x) · w` when `w` is small and `p` is continuous at `x`. Turn it round: "the density at x is the probability of a short interval around x, divided by its width".

**How to think about it.** A probability can be estimated from data: draw many values, count the share that lands in an interval. Divide that share by the interval's width and you have an estimate of the density there. This is what a **histogram** does: it cuts the axis into intervals called bins, counts the share of values in each bin, and (when it is drawn as a density) divides each share by the bin's width. The question to ask of any histogram is "is the vertical axis a count, a share, or a share per unit width?"

**In Python, line by line.** The snippet draws 200,000 values from the flat density of Idea 1 and estimates the density at `0.125` from intervals of shrinking width. `random` is Python's standard module for pseudo-random numbers; `random.random()` returns a float in the range `0.0 <= X < 1.0`, and dividing by 4 moves it into `[0, 0.25)`.

<!-- run:057-03 -->
```python
import random

random.seed(57)
draws = [random.random() / 4 for _ in range(200_000)]
print(f"smallest draw {min(draws):.8f}   largest draw {max(draws):.8f}")
centre = 0.125
print("draws exactly equal to 0.125:", sum(1 for x in draws if x == centre))
for width in [0.1, 0.05, 0.01, 0.002]:
    count = sum(1 for x in draws if centre - width / 2 < x <= centre + width / 2)
    share = count / len(draws)
    print(f"width {width:<6} count {count:>6}  share {share:.5f}  share / width {share / width:.3f}")
```
<!-- out:057-03 -->
```text
smallest draw 0.00000022   largest draw 0.24999839
draws exactly equal to 0.125: 0
width 0.1    count  80082  share 0.40041  share / width 4.004
width 0.05   count  39863  share 0.19931  share / width 3.986
width 0.01   count   7951  share 0.03975  share / width 3.975
width 0.002  count   1641  share 0.00821  share / width 4.103
```

Line by line:

- `random.seed(57)` fixes the starting state of the generator, so every run prints the same numbers. Say: "seed the generator with fifty-seven".
- `draws = [random.random() / 4 for _ in range(200_000)]` is a **list comprehension**: it builds a list by repeating the expression `random.random() / 4` two hundred thousand times. The name `_` is a convention for "a loop variable I do not use". The underscore in `200_000` is only a separator for the eye.
- `sum(1 for x in draws if x == centre)` counts the draws that are exactly equal to `0.125`: it adds a `1` for every `x` that passes the test. The count is `0`.
- Inside the loop, `count` is the number of draws in the interval of the given width centred on `0.125`; `share` is that count divided by the number of draws; `share / width` is the estimate of the density.

Read the output. No draw equals `0.125` exactly, although 200,000 draws were made and the density there is 4. The share of draws in the interval falls with the width (`0.40`, `0.20`, `0.04`, `0.008`), and the ratio `share / width` stays near `4`: `4.004`, `3.986`, `3.975`, `4.103`. The last estimate is the roughest because only 1641 draws fell in that narrow interval. This is a trade-off in every histogram: narrow bins follow the curve closely and are noisy; wide bins are steady and blur the curve.

#### Idea 4: units change the height, and single points carry nothing

**Say it aloud.** Read "p(x) has units inverse seconds" as "the density is measured in probability per second". Read `p(x)dx` as "p of x times d x": a height times a width, with no unit left.

**How to think about it.** Ask "if I measure the same quantity in a different unit, which numbers must stay the same and which may change?" Probabilities of events must stay the same: "the wait is at most 0.05 seconds" and "the wait is at most 50 milliseconds" are one event. The widths change by the conversion factor (0.05 becomes 50, a factor of 1000). So the heights must change by the inverse factor, or the areas would not match.

**By hand, every step.** A wait is uniform on `(0, 0.1)` seconds (exercise 10).

1. In seconds the support has length `0.1`, so the height is `1/0.1 = 10` per second. (Total area one.)
2. In milliseconds the support is `(0, 100)`, because `0.1 s × 1000 ms/s = 100 ms`. Its length is `100`, so the height is `1/100` per millisecond. (Unit conversion, lesson 005.)
3. The ratio of the heights is `10 ÷ (1/100) = 1000`: the conversion factor. (Division by a fraction.)
4. `P(wait ≤ 0.05 s) = 10 × 0.05 = 1/2`. (Height times width, in seconds.)
5. `P(wait ≤ 50 ms) = (1/100) × 50 = 1/2`. (Height times width, in milliseconds.)

The two probabilities agree. The two heights, `10` and `0.01`, differ by a factor of a thousand and describe the same law.

**In Python, line by line.**

<!-- run:057-04 -->
```python
from fractions import Fraction

seconds_low, seconds_high = Fraction(0), Fraction(1, 10)
height_per_second = 1 / (seconds_high - seconds_low)
ms_low, ms_high = seconds_low * 1000, seconds_high * 1000
height_per_ms = 1 / (ms_high - ms_low)
print("density in seconds:", height_per_second, "per second on (0, 1/10)")
print("density in milliseconds:", height_per_ms, "per millisecond on (0, 100)")
print("ratio of the two heights:", height_per_second / height_per_ms)
print("P(wait <= 0.05 s) in seconds:      ", height_per_second * Fraction(5, 100))
print("P(wait <= 50 ms) in milliseconds:  ", height_per_ms * 50)

height = Fraction(4)
points = [Fraction(k, 100) for k in range(1, 25)]
wrong_total = sum(height for x in points)
print("sum of the density heights at", len(points), "points:", wrong_total, " valid probability?", 0 <= wrong_total <= 1)
right_total = sum(height * Fraction(1, 100) for x in points)
print("sum of height * width over", len(points), "cells of width 1/100:", right_total)
```
<!-- out:057-04 -->
```text
density in seconds: 10 per second on (0, 1/10)
density in milliseconds: 1/100 per millisecond on (0, 100)
ratio of the two heights: 1000
P(wait <= 0.05 s) in seconds:       1/2
P(wait <= 50 ms) in milliseconds:   1/2
sum of the density heights at 24 points: 96  valid probability? False
sum of height * width over 24 cells of width 1/100: 24/25
```

Line by line:

- The first block repeats the hand steps with exact fractions: `height_per_second` holds `10`, `height_per_ms` holds `1/100`, and both probabilities print as `1/2`.
- `points = [Fraction(k, 100) for k in range(1, 25)]` lists the 24 points `1/100, 2/100, …, 24/100` inside `(0, 1/4)`.
- `wrong_total = sum(height for x in points)` adds the density height `4` once for each point, as if each height were the probability of its point. The total is `96`. The comparison `0 <= wrong_total <= 1` is `False`.
- `right_total` multiplies each height by a width of `1/100` before adding. It is `24/25`: the probability of the 24 cells, which cover `(0, 0.24]`, almost the whole support.

**Common mistake.** Treating a density height as the probability of a point, and then adding heights. The wrong total above is `96`, which no probability can be. The same mistake appears in speech as "a density of four means a 400 percent chance", the sentence the Translation practice section asks you to repair. Notice the mistake by checking units (a height is "per unit of x"; a probability has no unit) and by checking the range (a probability is between 0 and 1). The repair: integrate the density over the interval. Height times width is exact for a constant height, as here, or for the average density over the interval. A height at one point times a short width is only an approximation when the density varies little there. For the sloping density `x/2` above, the interval `(1, 2]` has probability `3/4`; its left height times its width is only `(1/2) × 1 = 1/2`. A second form of the mistake is to compare density heights measured in different units: `10` per second and `0.01` per millisecond are the same density.

**Why a researcher cares.** A language model's output over tokens is discrete: a softmax gives each token a probability, and those numbers add to one. A model of continuous data (a pixel intensity, an audio sample, a latent vector) gives a density, and its "log-likelihood" is a log of a density height. That number can be positive, because a height can exceed one, and it changes when the data are rescaled: dividing 8-bit pixel values by 255 multiplies every density height by 255 and adds `ln 255 ≈ 5.54` to the log density per pixel. Two papers that scale their data differently report log-likelihoods that cannot be compared until the scaling is undone. The main tutorial states the area rule and the unit rule in [Math 4, item 7, "Densities and continuous variables"](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#density), and its generative-model chapter uses densities throughout ([NN foundations 3, section 13](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#vae)). A researcher who reads a density as a probability will think a positive log-likelihood is a bug, or will "fix" a correct model.

## A density determines a continuous CDF

Let a decrease without bound in the interval rule. The events {a<X≤t} increase to {X≤t}; every outcome of a real-valued X is finite. Probability continuity from below gives

```text
F_X(t)=P(X≤t)=∫ from −∞ to t of p(x) dx.
```

The cumulative integral is continuous. On intervals where p is bounded, shrinking an integration interval makes its absolute integral at most the bound times its length. At an integrable endpoint singularity, the convergent improper integral similarly makes the remaining small endpoint integral tend to zero. These observations cover the density class used here.

The CDF jump formula now gives P(X=t)=F_X(t)−F_X(t−)=0. Thus it makes no probability difference whether a finite endpoint is included in an interval. This conclusion relies on the density model. It fails for variables with point masses.

At points where p is continuous, the fundamental theorem gives F_X′(t)=p(t). A CDF with a corner need not be differentiable at that corner, even if a density exists. Density values assigned at those finitely many points still do not affect the law. CDF continuity and existence of a density are different conditions: we have proved the latter implies the former, not a converse classification of every continuous CDF.

To find an interval probability, subtract CDF values: P(a<X≤b)=F_X(b)−F_X(a). Integrating a density first and then differentiating its CDF at a regular point is a consistency check. Neither operation turns a density height into a probability by itself.

A **median** is a number m with P(X≤m)≥1/2 and P(X≥m)≥1/2. For a continuous CDF these two inequalities reduce to F_X(m)=1/2, because singleton probabilities vanish. If that CDF is strictly increasing where it crosses one half, the median is unique; a flat region can allow several medians. A median is a probability threshold, distinct from an expectation computed by weighting numerical values.

### Step by step: from the density to the CDF and back

The **cumulative distribution function** (CDF) of lesson 053 is `F_X(t) = P(X ≤ t)`: the probability collected up to the threshold `t`. This part shows how a density produces a CDF, why that CDF has no jumps, how the density comes back as a slope, and how to use the CDF for interval probabilities and the median.

#### Idea 1: the CDF is the area to the left of the threshold

**Say it aloud.** Read `F_X(t) = P(X≤t) = ∫ from −∞ to t of p(x) dx` as "F sub X of t equals the probability that X is at most t, which equals the integral from minus infinity to t of p of x, d x". By meaning: "the CDF at t is the area under the density to the left of t". The symbol `−∞` is not a number. "From minus infinity" means "start so far to the left that moving the start further left changes nothing in the limit"; lesson 044 called this an improper integral.

**How to think about it.**

1. *What kind of object is `F_X`?* A function. Its input `t` is a threshold with the same unit as `X`. Its output is a probability, with no unit, between 0 and 1.
2. *How does the output change as `t` moves right?* It can only grow or stay level, because moving the threshold right can only add area. A CDF never decreases.
3. *Where does it start and end?* Far to the left there is no area yet: `F` is near 0. Far to the right all the area is collected: `F` is near 1.
4. *Why a limit as `a` decreases?* The interval rule gives `P(a < X ≤ t)` for a finite left end `a`. The events `{a < X ≤ t}` grow as `a` moves left, and together they make up `{X ≤ t}`, since every value of `X` is a finite number and so is above some `a`. Lesson 053 proved "continuity from below": the probabilities of growing events converge to the probability of their union. That is the step that turns the interval rule into the CDF formula.
5. *What is the smallest example?* The density `p(x) = x/2` on `(0, 2)`. To the left of `0` there is no area. Between `0` and `2` the area grows. To the right of `2` everything is collected.

**By hand, every step.** Find the CDF of `p(x) = x/2` on `(0, 2)`.

1. Case `t ≤ 0`. The density is zero everywhere to the left of `t`. The area is `0`. So `F(t) = 0`. (Integral of the zero function.)
2. Case `0 < t < 2`. The area to the left of `t` is the area from `0` to `t`, because nothing lies to the left of `0`. `F(t) = ∫ from 0 to t of x/2 dx`. (Split the integral at 0; the left piece is zero.)
3. An antiderivative of `x/2` is `x²/4`. Evaluate at the ends: `t²/4 − 0²/4 = t²/4`. So `F(t) = t²/4`. (Fundamental theorem, lesson 044.)
4. Case `t ≥ 2`. All the area is to the left of `t`. `F(t) = 2²/4 = 1`. (Total area one.)
5. Collect: `F(t) = 0` for `t ≤ 0`; `F(t) = t²/4` for `0 < t < 2`; `F(t) = 1` for `t ≥ 2`. (A piecewise function, one formula per case.)

Check by a different route: geometry. For `0 < t < 2` the region under the line from `0` to `t` is a triangle with base `t` and height `p(t) = t/2`. Its area is `(1/2) × t × (t/2) = t²/4`. The check agrees. Check the joins too: at `t = 0`, `0²/4 = 0` matches the first case; at `t = 2`, `2²/4 = 1` matches the third. The pieces meet with no gap.

#### Idea 2: a single point has probability zero, so endpoints do not matter

**Say it aloud.** Read `P(X=t) = F_X(t) − F_X(t−) = 0` as "the probability that X equals t is F of t minus the left limit of F at t, which is zero". `F_X(t−)` is read "F of t minus" or "the left-hand limit of F at t": the value that `F(s)` approaches as `s` comes up to `t` from below. By meaning: "the CDF does not jump at t, so no probability sits exactly at t".

**How to think about it.** What is to be shown: `P(X = t) = 0` for every `t`. What may be assumed: the interval rule, and that the density is bounded near `t` (say `p(x) ≤ M` there). The steps, each with its reason:

1. Take `n` large enough that `(t − 1/n, t]` lies in the neighbourhood where `p ≤ M`. For every such `n`, the event `{X = t}` is contained in the event `{t − 1/n < X ≤ t}`: if `X` equals `t`, then `X` is certainly in that interval. (Set inclusion.)
2. A contained event has probability at most that of the containing event. So `P(X = t) ≤ P(t − 1/n < X ≤ t)`. (Monotonicity of probability, lesson 051.)
3. The right side is an area: `∫ from t − 1/n to t of p(x) dx`. The height is at most `M` and the width is `1/n`, so the area is at most `M/n`. (Interval rule; a region fits inside a rectangle of height `M`. This is where the bound on the density is used.)
4. So `0 ≤ P(X = t) ≤ M/n` for every sufficiently large `n`. The right side can be made smaller than any positive number by taking `n` large. The only number that is at least `0` and at most all these bounds is `0`. (Squeeze, lesson 038.)

What the proof does not need: any particular formula for `p`. What this proof does need: a density that is bounded near `t`, because step 3 uses the bound `M`. The conclusion `P(X = t) = 0` still holds for a density that is unbounded near `t` but has a convergent improper integral there, by the original text's second argument: the area over a shrinking interval next to `t` tends to zero because the improper integral converges, with no constant bound needed. An example comes later in this lesson: `Y = X²` with `X ~ Uniform(−1, 1)` has density `1/(2√y)`, unbounded near `0`, and `P(Y = 0) ≤ P(Y ≤ ε) = √ε` for every `0 < ε ≤ 1`. Letting `ε` decrease to zero forces `P(Y = 0) = 0`. For `ε > 1` the CDF is already 1; the square-root formula no longer applies. A variable with a point mass at `t` has no density near `t` at all, bounded or not, and the conclusion fails for it; the section on atoms below shows this.

With numbers, for `p(x) = x/2` and `t = 1`: `P(1 − 1/n < X ≤ 1) = F(1) − F(1 − 1/n) = 1/4 − (1 − 1/n)²/4`. For `n = 10` that is `1/4 − (9/10)²/4 = 100/400 − 81/400 = 19/400`. For `n = 100` it is `10000/40000 − 9801/40000 = 199/40000`. The run below continues the list to one in two million.

The consequence: for a variable with a density, `P(a < X ≤ b)`, `P(a ≤ X ≤ b)`, `P(a < X < b)` and `P(a ≤ X < b)` are all equal. Adding or removing an endpoint adds or removes probability zero. For the discrete variables of lesson 053 this was false: there, `P(a ≤ X ≤ b)` exceeded `P(a < X ≤ b)` by the mass at `a`.

#### Idea 3: the density is the slope of the CDF

**Say it aloud.** Read `F_X′(t) = p(t)` as "F sub X prime of t equals p of t". By meaning: "the rate at which the CDF collects probability, at the threshold t, is the density at t".

**How to think about it.** The CDF collects area as the threshold moves right. Moving the threshold right by a small `h` adds a thin strip of area about `p(t) × h`. So the CDF rises by about `p(t) × h`, and the rise divided by `h` is about `p(t)`. That is the definition of a derivative (lesson 039) and the content of the fundamental theorem (lesson 044). It needs `p` to be continuous at `t`. At a point where `p` jumps, the CDF has a corner: a left slope and a right slope that differ, and no single derivative.

**By hand, every step.** For `F(t) = t²/4` at `t = 1`, compute the difference quotient for `0 < h < 1`, so `1 + h` stays in the middle CDF branch `(0, 2)`.

1. `F(1 + h) = (1 + h)²/4`. (Substitute.)
2. Expand the square: `(1 + h)² = 1 + 2h + h²`. (Square of a sum.)
3. `F(1 + h) − F(1) = (1 + 2h + h²)/4 − 1/4 = (2h + h²)/4`. (Subtract fractions with the same denominator.)
4. Divide by `h`: `(2h + h²)/(4h) = (2 + h)/4 = 1/2 + h/4`. (Cancel the common factor `h`, which is not zero.)
5. As `h` shrinks to zero, `h/4` shrinks to zero, and the quotient approaches `1/2`. (Limit.)
6. `p(1) = 1/2`. The slope of the CDF at 1 equals the density at 1. (Compare.)

Check with numbers: for `h = 1/10` the formula gives `1/2 + 1/40 = 21/40 = 0.525`; the run below prints the same.

Now the corner. At `t = 2` the CDF is `t²/4` on the left, with slope `2t/4 = 1` as `t` approaches 2, and constant `1` on the right, with slope `0`. The left slope `1` and the right slope `0` differ, so `F` has no derivative at `2`. A density still exists; its value at the single point `2` can be set to anything without changing any probability.

#### Idea 4: interval probabilities by subtraction, and the median

**Say it aloud.** Read `P(a<X≤b) = F_X(b) − F_X(a)` as "the probability that X is greater than a and at most b equals F sub X of b minus F sub X of a". Keep the "greater than" and the "at most": `F_X(b) − F_X(a)` is exactly the probability of `a < X ≤ b`. For a variable with a density the endpoints carry probability zero (Idea 2), so "between a and b" gives the same number; for a law with an atom at `a` it does not (the section on atoms shows `P(0 < Z ≤ 1/2) = 1/3` but `P(0 ≤ Z ≤ 1/2) = 2/3`). By meaning: "area up to b, minus area up to a, leaves the area between". Read "a median `m` satisfies `F_X(m) = 1/2`" as "the median is the threshold with half the probability on each side".

**How to think about it.** The CDF is a table of "area so far". Any interval's probability is a difference of two table entries; no new integral is needed. The median answers a different question from the mean: the mean weights each value by its size (lesson 054); the median only asks on which side of a threshold the value falls. A few huge values move the mean a great deal and the median hardly at all.

**By hand, every step.** For `F(t) = t²/4` on `(0, 2)`:

1. `P(1 < X ≤ 2) = F(2) − F(1) = 1 − 1/4 = 3/4`. (Subtract CDF values. This matches Idea 2 of the previous part, where rectangles gave the same `3/4`.)
2. `P(1/2 < X ≤ 3/2) = F(3/2) − F(1/2) = (9/4)/4 − (1/4)/4 = 9/16 − 1/16 = 8/16 = 1/2`. (Square each threshold, divide by 4, subtract.)
3. Median: solve `m²/4 = 1/2`. Multiply both sides by 4: `m² = 2`. Take the positive square root, since `m` lies in `(0, 2)`: `m = √2 ≈ 1.414`. (Reversible steps on an equation, lesson 007.)
4. The CDF is strictly increasing on `(0, 2)`, so it crosses `1/2` once, and the median is unique. (Strict monotonicity.)

Check the median by a different route: the area to the right of `√2` must also be one half. `F(2) − F(√2) = 1 − 2/4 = 1/2`. It is. Compare with the mean, `E[X] = 4/3 ≈ 1.333` (exercise 11): the median `1.414` is larger than the mean here, because the density leans toward large values, with a long thin side toward zero.

**In Python, line by line.**

<!-- run:057-05 -->
```python
import math
from fractions import Fraction

def density(x):
    return x / 2 if 0 < x < 2 else Fraction(0)

def cdf(t):
    if t <= 0:
        return Fraction(0)
    if t >= 2:
        return Fraction(1)
    return t * t / 4

for t in [Fraction(-1), Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2), Fraction(3)]:
    print("t =", t, " F(t) =", cdf(t))

print("P(1 < X <= 2) = F(2) - F(1) =", cdf(Fraction(2)) - cdf(Fraction(1)))
print("P(1/2 < X <= 3/2) = F(3/2) - F(1/2) =", cdf(Fraction(3, 2)) - cdf(Fraction(1, 2)))

t = Fraction(1)
for h in [Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)]:
    slope = (cdf(t + h) - cdf(t)) / h
    print("h =", h, " (F(1 + h) - F(1)) / h =", slope, "=", float(slope))
print("density at 1:", density(Fraction(1)))

for n in [10, 100, 1000, 1000000]:
    print("P(1 - 1/n < X <= 1) for n =", n, ":", cdf(t) - cdf(t - Fraction(1, n)), "=", float(cdf(t) - cdf(t - Fraction(1, n))))

print("right:  P(1/2 < X <= 1) = F(1) - F(1/2) =", cdf(Fraction(1)) - cdf(Fraction(1, 2)))
print("wrong:  p(1) - p(1/2) =", density(Fraction(1)) - density(Fraction(1, 2)))

median = math.sqrt(2)
print("median sqrt(2) =", round(median, 6), " F(median) =", round(median * median / 4, 12))
```
<!-- out:057-05 -->
```text
t = -1  F(t) = 0
t = 0  F(t) = 0
t = 1/2  F(t) = 1/16
t = 1  F(t) = 1/4
t = 3/2  F(t) = 9/16
t = 2  F(t) = 1
t = 3  F(t) = 1
P(1 < X <= 2) = F(2) - F(1) = 3/4
P(1/2 < X <= 3/2) = F(3/2) - F(1/2) = 1/2
h = 1/10  (F(1 + h) - F(1)) / h = 21/40 = 0.525
h = 1/100  (F(1 + h) - F(1)) / h = 201/400 = 0.5025
h = 1/1000  (F(1 + h) - F(1)) / h = 2001/4000 = 0.50025
density at 1: 1/2
P(1 - 1/n < X <= 1) for n = 10 : 19/400 = 0.0475
P(1 - 1/n < X <= 1) for n = 100 : 199/40000 = 0.004975
P(1 - 1/n < X <= 1) for n = 1000 : 1999/4000000 = 0.00049975
P(1 - 1/n < X <= 1) for n = 1000000 : 1999999/4000000000000 = 4.9999975e-07
right:  P(1/2 < X <= 1) = F(1) - F(1/2) = 3/16
wrong:  p(1) - p(1/2) = 1/4
median sqrt(2) = 1.414214  F(median) = 0.5
```

Line by line:

- `density(x)` returns `x / 2` inside `(0, 2)` and zero outside. The form `A if condition else B` is a **conditional expression**: its value is `A` when the condition is true and `B` otherwise.
- `cdf(t)` has three branches, one per case of the hand derivation. `return` ends the function at once, so the third `return` is reached only when neither `if` test was true.
- The first loop prints the CDF at seven thresholds. Look at `t = 0` and `t = 2`: the values `0` and `1` join the middle formula with no jump.
- The two `print` lines after it are the interval probabilities of the hand steps: `3/4` and `1/2`.
- The loop over `h` prints the difference quotient `(F(1 + h) − F(1)) / h` for three values of `h`: `0.525`, `0.5025`, `0.50025`. Each is `1/2 + h/4`. The next line prints the density at 1, `1/2`.
- The loop over `n` prints `P(1 − 1/n < X ≤ 1)`: `0.0475`, then about `0.005`, `0.0005` and `0.0000005`. These intervals all contain the point 1, and their probabilities shrink toward zero. So `P(X = 1)`, which is below every one of them, is zero.
- The lines marked `right` and `wrong` compare two calculations of `P(1/2 < X ≤ 1)`; see the common mistake below.
- The last line checks the median with floats: `F(√2)` prints as `0.5`.

**Picture.** Look first at the upper panel: the density `x/2`, with the area from 0 to 1 hatched. That area is `0.25`. Now look straight down the dotted vertical line to the lower panel: the CDF passes through the square marker at height `0.25`. The thick vertical bar under the marker has the same length as the hatched area's value. The dashed line through the marker is the tangent to the CDF; its slope is `0.5`, the height of the density at the round marker in the upper panel. Both panels share the horizontal axis. The upper vertical axis is a density (per unit of `x`); the lower one is a probability. Conclude: read the CDF's *height* to get a probability, and its *slope* to get the density; read the density's *area* to get a probability, never its height.

![Two stacked panels: the density x over 2 with the area up to 1 hatched, and below it the CDF t squared over 4 with the point at t equals 1, height 0.25, and its tangent of slope 0.5](../../figures/057_density_and_cdf.png)

**Common mistake.** Subtracting density heights instead of CDF values. For `P(1/2 < X ≤ 1)` the wrong calculation is `p(1) − p(1/2) = 1/2 − 1/4 = 1/4`; the right one is `F(1) − F(1/2) = 1/4 − 1/16 = 3/16`. The run above prints both. A difference of heights is not an area. Notice the mistake by asking "did I integrate, or use a CDF, anywhere?" If neither, the result is not a probability. A second mistake: assuming every continuous CDF comes from a density. The original text is careful here: a density implies a continuous CDF; the reverse is not claimed.

**Why a researcher cares.** A **quantile** generalises the median. For a number `q` between 0 and 1, a `q`-quantile of `X` is a threshold `t` with `P(X ≤ t) ≥ q` and `P(X ≥ t) ≥ 1 − q`; for a continuous CDF this reduces to `F_X(t) = q`, as the median's two inequalities reduced to `F_X(m) = 1/2`. The `q`-quantile is also called the `100q`-th **percentile**: the median is the `0.5`-quantile, the 50th percentile, and the 95th percentile is the `t` with `F_X(t) = 0.95`. For `F(t) = t²/4` above, the 95th percentile solves `t²/4 = 0.95`, so `t = √3.8 ≈ 1.949`. Quantiles are read from a CDF: the median latency of an inference server, the 95th percentile of a gradient norm, the threshold below which half the loss values fall. Sampling uses the CDF as well: the main tutorial's [Math 4, item 21, "Sampling and decoding"](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#sampling) picks a token by laying the cumulative sums of the token probabilities along a ruler and finding where a uniform number lands, which is the discrete form of the inverse-CDF method later in this lesson. A researcher who reports a mean where the distribution has a long tail (training-time per step, tokens per document) describes a value that few observations are near; the median and a high quantile, both read from the CDF, describe the data better.

## The uniform density models equal probability per unit length

For a<b, define p(x)=1/(b−a) on a<x<b and zero outside. Its integral is one. This is the **uniform distribution on an interval**, denoted Uniform(a,b). Its CDF is

```text
0                         when t≤a,
(t−a)/(b−a)               when a<t<b,
1                         when t≥b.
```

Uniformity refers to length in this coordinate. A nonlinear transformation will generally not preserve it. Equal-length subintervals inside the support receive equal probabilities; equal-length intervals extending outside the support need not.

For density calculations in this lesson, define the expectation of g(X) by the weighted improper integral

```text
E[g(X)] = ∫ g(x)p(x) dx
```

when ∫|g(x)|p(x)dx is finite. For nonnegative g, allow the value +∞ if the integral diverges. A signed expression with infinite positive and negative parts has no expectation under this definition; a symmetric cancellation prescription is not a substitute for integrability.

This extends the finite weighted-sum definition. For bounded continuous g on a compact support [a,b], its relation to partitioned averages can be proved directly. Partition the interval and multiply each cell's probability by the minimum and maximum of g on that cell. The weighted lower and upper sums bracket any representative-cell average, and their difference is at most the largest cell oscillation times the total probability one. Uniform continuity makes that oscillation tend to zero as the mesh shrinks. The integral ∫gp lies between the same bounds, so those discrete averages converge to it. More general expectation constructions and interchange theorems require the later measure-theory treatment.

Uniform moments follow from ordinary integrals:

```text
E[X] = (b²−a²)/[2(b−a)] = (a+b)/2,
E[X²] = (b³−a³)/[3(b−a)] = (a²+ab+b²)/3,
Var(X) = E[X²]−E[X]² = (b−a)²/12.
```

The units of the variance are squared state units. The midpoint is the expected value, but an individual observation is not required to equal it.

### Step by step: the uniform law and expectation as a weighted integral

This part slows down three things: the uniform density and its CDF, what "uniform" does and does not promise, and the definition of expectation for a variable with a density, with the uniform moments worked out.

#### Idea 1: one flat height, three CDF branches

**Say it aloud.** Read `p(x) = 1/(b−a) on a<x<b` as "p of x equals one over the quantity b minus a, for x between a and b". By meaning: "the density is the same at every point of the interval, and its height is one divided by the interval's length". Read `X ~ Uniform(a, b)` as "X is distributed uniformly on the interval from a to b"; the symbol `~` is read "is distributed as" or "has the law". Read `(t−a)/(b−a)` as "the quantity t minus a, over the quantity b minus a": the fraction of the interval that lies to the left of `t`.

**How to think about it.**

1. *What kind of object is `Uniform(a, b)`?* A probability law with two parameters, the ends of the interval. It is a family: each choice of `a < b` gives one law.
2. *Why is the height `1/(b − a)`?* The area must be one. A rectangle of width `b − a` has area one only when its height is `1/(b − a)`.
3. *What is the unit of the height?* The inverse of the unit of `x`. A uniform wait on `(0, 0.1)` seconds has height 10 per second.
4. *What would break it?* `b ≤ a`: a zero or negative length. The Translation practice code raises `ValueError` for that.
5. *What is the smallest example?* `Uniform(0, 1)`: height 1, and `P(X ≤ t) = t` for `t` between 0 and 1.

**By hand, every step.** For `X ~ Uniform(−1, 2)`, find the height and `F(0)`, `F(1)`.

1. Length of the interval: `2 − (−1) = 2 + 1 = 3`. (Subtracting a negative adds, lesson 003.)
2. Height: `1/3`. (Total area one.)
3. `F(0)` is the area to the left of `0`: a rectangle from `−1` to `0`, width `0 − (−1) = 1`, height `1/3`. `F(0) = 1 × 1/3 = 1/3`. (Rectangle area.)
4. By the formula: `(t − a)/(b − a) = (0 − (−1))/(2 − (−1)) = 1/3`. (Substitute `t = 0`, `a = −1`, `b = 2`.)
5. `F(1) = (1 − (−1))/3 = 2/3`. (Same formula.)
6. `P(0 < X ≤ 1) = F(1) − F(0) = 2/3 − 1/3 = 1/3`. (Subtract CDF values.)

Check by a different route: the interval `(0, 1]` has length 1 out of a total length 3, so it holds `1/3` of the probability. The check agrees with step 6 and with the Translation practice output, which prints `uniform 0 1/3` and `uniform 1 2/3`.

#### Idea 2: what "uniform" promises

**How to think about it.** "Uniform" means: inside the support, intervals of equal length have equal probability. It is a statement about length *in this coordinate*. Three things it does not mean. (a) It does not mean every interval of that length has that probability: an interval that sticks out of the support holds less. For `Uniform(−1, 2)`, the interval `(1.5, 2.5]` has length 1, but only the half from `1.5` to `2` is inside the support, so its probability is `(1/3) × (1/2) = 1/6`, not `1/3`. (b) It does not survive a nonlinear change of coordinate: if `U` is uniform on `(0, 1)`, then `U²` is not uniform. The run below shows half of the values of `U²` in the first quarter of the interval. (c) It does not mean "nothing is known" in any coordinate-free sense, for the same reason: uniform in `x` is not uniform in `x²` or in `ln x`.

#### Idea 3: expectation is a weighted integral

**Say it aloud.** Read `E[g(X)] = ∫ g(x)p(x) dx` as "the expectation of g of X equals the integral of g of x times p of x, d x". By meaning: "average the values g(x), weighting each by the probability near x". Read the condition `∫|g(x)|p(x)dx is finite` as "the integral of the absolute value of g of x, times p of x, is finite".

**How to think about it.** Lesson 054 defined the expectation of a discrete variable as a weighted sum: each value times its probability, added. A density has no probabilities at points, so build the same sum from thin strips. A strip of width `dx` at `x` has probability about `p(x) dx`. On it, `g(X)` is about `g(x)`. The strip contributes `g(x) × p(x) dx`. Adding the strips and letting them shrink gives the integral. Three questions to ask every time:

1. *What is being averaged?* The function `g`. For the mean, `g(x) = x`. For the second moment, `g(x) = x²`.
2. *What are the weights?* The density `p(x)` times the width `dx`. The weights add to one because the total area is one.
3. *Is the expectation finite?* A finite expectation requires the integral of `|g| p` to be finite. The absolute value prevents a positive infinite part and a negative infinite part from being "cancelled" by a choice of how to take the limit. For nonnegative `g`, our convention also allows the expectation `+∞`. The last section gives such a model: its mean is `+∞`, not an undefined signed expectation.

**How to think about it: the original text's partition paragraph, one step at a time.** That paragraph proves that the integral `∫ g p` is the limit of discrete weighted averages like those of lesson 054, for a bounded continuous `g` and a density that is zero outside a closed bounded interval `[a, b]`. The original calls such a support **compact**: closed and bounded, the kind of interval on which lesson 038's compactness arguments work. The other words are from lessons 038 and 043.

1. Cut `[a, b]` into cells by a partition (lesson 043). The partition's **mesh** is the width of its widest cell. (Definition of mesh, lesson 043.)
2. On cell `i`, let `m_i` and `M_i` be the smallest and largest values of `g` there; they exist because `g` is continuous on a closed bounded cell (extreme value theorem, lesson 038). Let `P_i = ∫ over cell i of p(x) dx` be the cell's probability. The lower sum is `Σ m_i P_i` and the upper sum is `Σ M_i P_i`. (Definitions.)
3. A discrete average that takes one value `g(x_i)` from each cell, `Σ g(x_i) P_i`, lies between the two sums, because `m_i ≤ g(x_i) ≤ M_i` and `P_i ≥ 0`. (Multiply an inequality by a nonnegative number; add.)
4. The integral lies between them too: on cell `i`, `m_i p(x) ≤ g(x) p(x) ≤ M_i p(x)`, and integrating over the cell gives `m_i P_i ≤ ∫ over cell i of g p ≤ M_i P_i`. (A larger integrand has a larger integral, lesson 043; add over the cells.)
5. The **oscillation** of `g` on cell `i` is `M_i − m_i` (lesson 043). The gap between the sums is `Σ (M_i − m_i) P_i`, which is at most `(largest oscillation) × Σ P_i = (largest oscillation) × 1`. (Replace each oscillation by the largest; the cell probabilities add to one.)
6. `g` is continuous on the closed bounded interval `[a, b]`, so it is **uniformly continuous** (lesson 038): for every `ε > 0` there is one `δ > 0`, the same at every location, such that inputs closer than `δ` have outputs closer than `ε`. Once the mesh is below `δ`, every oscillation is at most `ε`. (Definition of uniform continuity.)
7. The integral and the discrete average lie in one interval of length at most `ε`, so they differ by at most `ε`. Since `ε` can be any positive number, the discrete averages converge to the integral as the mesh shrinks. (Squeeze, lesson 038.)

With numbers: `g(x) = x²` on `Uniform(−1, 2)` with 300 cells, each of width `3/300 = 1/100`. On a cell the slope `2x` is at most `4` in size, so by the mean value theorem (lesson 042) the oscillation is at most `4 × 1/100 = 0.04`. The guarantee: the midpoint average is within `0.04` of `E[X²] = 1`. Snippet 057-06 below gets `119999/120000`, which is within `1/120000`: the bound holds with room to spare.

**By hand, every step.** Moments of `X ~ Uniform(−1, 2)`, where `p(x) = 1/3` on `(−1, 2)`.

1. `E[X] = ∫ from −1 to 2 of x · (1/3) dx`. (Definition with `g(x) = x`; the density is zero outside the interval.)
2. Move the constant out: `(1/3) ∫ from −1 to 2 of x dx`. (Linearity of the integral, lesson 043.)
3. An antiderivative of `x` is `x²/2`. At the ends: `2²/2 − (−1)²/2 = 4/2 − 1/2 = 3/2`. (Fundamental theorem. Note `(−1)² = 1`.)
4. `E[X] = (1/3)(3/2) = 1/2`. (Multiply.)
5. `E[X²] = (1/3) ∫ from −1 to 2 of x² dx`. An antiderivative of `x²` is `x³/3`. At the ends: `2³/3 − (−1)³/3 = 8/3 − (−1/3) = 9/3 = 3`. So `E[X²] = (1/3)(3) = 1`. (Note `(−1)³ = −1`, and subtracting `−1/3` adds `1/3`.)
6. `Var(X) = E[X²] − E[X]² = 1 − (1/2)² = 1 − 1/4 = 3/4`. (Shortcut formula for the variance, lesson 055.)

Check by a different route: the general formulas. `(a + b)/2 = (−1 + 2)/2 = 1/2`. `(a² + ab + b²)/3 = (1 − 2 + 4)/3 = 1`. `(b − a)²/12 = 3²/12 = 9/12 = 3/4`. All three agree.

Now the general symbols, with the two factoring steps the original text passes over.

1. `E[X] = (1/(b − a)) (b²/2 − a²/2) = (b² − a²)/(2(b − a))`. (Same steps as above with `a`, `b`.)
2. `b² − a² = (b − a)(b + a)`. (Difference of squares, lesson 011. Check by expanding: `b² + ba − ab − a² = b² − a²`.)
3. Cancel `b − a`, which is not zero because `a < b`: `E[X] = (a + b)/2`. (The midpoint.)
4. `E[X²] = (b³ − a³)/(3(b − a))`, and `b³ − a³ = (b − a)(b² + ab + a²)`. (Difference of cubes. Check by expanding: `b³ + ab² + a²b − ab² − a²b − a³ = b³ − a³`.) Cancel: `E[X²] = (a² + ab + b²)/3`.
5. `Var(X) = (a² + ab + b²)/3 − (a + b)²/4`. Put both over 12: `(4a² + 4ab + 4b²)/12 − (3a² + 6ab + 3b²)/12 = (a² − 2ab + b²)/12 = (b − a)²/12`. (Common denominator; then recognise the square of a difference.)

The variance depends only on the length `b − a`, not on where the interval sits. Shifting the interval moves the mean and leaves the spread alone.

**In Python, line by line.**

<!-- run:057-06 -->
```python
import random
from fractions import Fraction

a, b = Fraction(-1), Fraction(2)
mean = (a + b) / 2
second = (a * a + a * b + b * b) / 3
variance = second - mean ** 2
print("E[X] =", mean, " E[X^2] =", second, " Var(X) =", variance, " (b-a)^2/12 =", (b - a) ** 2 / 12)

pieces = 300
width = (b - a) / pieces
height = 1 / (b - a)
m1 = Fraction(0)
m2 = Fraction(0)
for k in range(pieces):
    midpoint = a + (k + Fraction(1, 2)) * width
    m1 = m1 + midpoint * height * width
    m2 = m2 + midpoint ** 2 * height * width
print("300 midpoint rectangles: E[X] =", m1, " E[X^2] =", m2, "=", float(m2))

random.seed(57)
draws = [random.uniform(-1, 2) for _ in range(100_000)]
sample_mean = sum(draws) / len(draws)
sample_var = sum((x - sample_mean) ** 2 for x in draws) / len(draws)
print("100000 draws: mean", round(sample_mean, 4), " variance", round(sample_var, 4))
inside = sum(1 for x in draws if 0 < x <= 1) / len(draws)
print("share of draws in (0, 1]:", round(inside, 4), " model:", Fraction(1 - 0, 3))
squares = [random.random() ** 2 for _ in range(100_000)]
print("share of U*U in (0, 0.25]:", round(sum(1 for s in squares if s <= 0.25) / len(squares), 4), " a uniform law on (0, 1) would give 0.25")
outside = sum(1 for x in draws if 1.5 < x <= 2.5) / len(draws)
print("share of draws in (1.5, 2.5]:", round(outside, 4), " model:", Fraction(1, 3) * Fraction(1, 2))
```
<!-- out:057-06 -->
```text
E[X] = 1/2  E[X^2] = 1  Var(X) = 3/4  (b-a)^2/12 = 3/4
300 midpoint rectangles: E[X] = 1/2  E[X^2] = 119999/120000 = 0.9999916666666666
100000 draws: mean 0.4998  variance 0.7478
share of draws in (0, 1]: 0.3353  model: 1/3
share of U*U in (0, 0.25]: 0.4983  a uniform law on (0, 1) would give 0.25
share of draws in (1.5, 2.5]: 0.1661  model: 1/6
```

Line by line:

- The first block evaluates the three closed formulas with exact fractions and prints `1/2`, `1`, `3/4`, `3/4`.
- The second block rebuilds the two moments from the definition, with 300 strips. `midpoint` is the middle of strip `k`; `height * width` is the strip's probability, `1/300`; `midpoint * height * width` is the strip's contribution to the mean. The mean comes out exactly `1/2`. The second moment comes out `119999/120000`, slightly below `1`: a rectangle with the midpoint height does not match the curved function `x²` exactly, and the error shrinks as the strips get thinner.
- `random.uniform(-1, 2)` draws from the uniform law. The sample mean `0.4998` and sample variance `0.7478` are near the model values `1/2` and `3/4`. They are not equal to them: these are statistics of 100,000 draws, and lesson 055 separated a data summary from a model moment.
- `inside` is the share of draws in `(0, 1]`: `0.3353`, near `1/3`.
- `squares` holds 100,000 values of `U²` for `U` uniform on `(0, 1)`. The share at or below `0.25` is `0.4983`, near one half. A uniform law on `(0, 1)` would put one quarter there. So `U²` is not uniform. (The reason: `U² ≤ 1/4` exactly when `U ≤ 1/2`.)
- `outside` is the share of the first sample in `(1.5, 2.5]`: `0.1661`, near `1/6`. The interval has length 1, but half of it lies outside the support.

**Common mistake.** Assuming a function of a uniform variable is uniform. The run above gives the evidence: `0.4983` where uniformity would give `0.25`. Notice the mistake by testing one interval whose probability you can compute both ways. The repair is the change-of-variables rule later in this lesson. A second mistake is to read the two arguments of a sampler without checking what they mean: `random.uniform(a, b)` and NumPy's `uniform(low, high)` take the two ends, while the normal samplers met below take a centre and a spread.

**Why a researcher cares.** Uniform random numbers are the raw material of every sampler: dropout keeps or zeroes a unit by comparing a uniform number with a threshold, and a token is sampled by finding where a uniform number falls among cumulative probabilities ([Math 4, item 17, "Uniform distributions"](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#uniform)). Weight initialisation uses the variance formula directly. For a dense layer written `y = Wx`, `n_in` (also called `fan_in`, read "fan in") counts input coordinates, and `n_out` (`fan_out`, "fan out") counts output coordinates. The weight matrix `W` has shape `(fan_out, fan_in)`: one row per output and one column per input. A `512 × 512` matrix has both counts equal to 512, so their sum is `512 + 512 = 1024`. In this repository, [code/transformer.py](../../../code/transformer.py), line 298, calls `nn.init.xavier_uniform_(p)` for every weight matrix except the embedding tables; that function draws from `Uniform(−a, a)`, whose variance by the formula above is `(2a)²/12 = a²/3`. The main tutorial's [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md) uses that `a²/3` to explain the bound `a = √(6/(n_in + n_out))`. A researcher who does not know `(b − a)²/12` cannot check that an initialisation has the variance its paper claims.

## Exponential densities model a particular continuous wait

For λ>0, define p(x)=λ exp(−λx) for x≥0 and zero for x<0. Integrating from zero to R gives 1−exp(−λR), which tends to one. The **exponential distribution** has CDF zero below zero and 1−exp(−λt) for t≥0. Its **survival probability** is P(X>t)=exp(−λt) for t≥0.

Integration by parts gives its first two moments. To justify the boundary terms, for any nonnegative integer m the exponential series implies

```text
exp(λx) ≥ (λx)^{m+1}/(m+1)!    for x>0,
```

so xᵐexp(−λx) tends to zero as x→∞. Put I_m=∫₀^∞ xᵐ λexp(−λx)dx. We have I₀=1. For m≥1, integration by parts on a finite interval and then passage to the convergent limit yields I_m=(m/λ)I_{m−1}. Consequently,

```text
E[X]=1/λ,   E[X²]=2/λ²,   Var(X)=1/λ².
```

The same recurrence establishes convergence for these nonnegative integrals: the finite-interval identity expresses each in terms of its predecessor plus a vanishing boundary term. It does not assume a moment exists before proving the finite limit.

For s,t≥0,

```text
P(X>s+t | X>s)=exp(−λ(s+t))/exp(−λs)=exp(−λt).
```

Thus the exponential law is memoryless. If x measures time, λ is a rate with inverse-time units. A density name does not establish that a machine's actual waiting time is memoryless. Changing rates or accumulated wear can invalidate this model. The relationship with a Poisson process requires process assumptions beyond the Poisson count law introduced in 056.

### Step by step: the exponential law, its moments and its lack of memory

The exponential density is the first density in this lesson whose support has no right end. Every step that involves "all the way to infinity" is an improper integral: integrate up to a finite `R`, then let `R` grow (lesson 044).

#### Idea 1: normalisation is a limit

**Say it aloud.** Read `p(x) = λ exp(−λx) for x ≥ 0` as "p of x equals lambda times e to the minus lambda x, for x at least zero". `λ` is the Greek letter lambda. By meaning: "the density starts at height lambda at zero and decays by the same factor over every equal step of x". Read `1 − exp(−λR)` as "one minus e to the minus lambda R".

**How to think about it.**

1. *What kind of object is `λ`?* A positive number, the **rate**. If `x` is in seconds, `λ` is "per second", so that the product `λx` in the exponent has no unit. (The exponential function takes a pure number.)
2. *What is the height at zero?* `λ exp(0) = λ`. For `λ = 2` the density starts at height 2: above one, and valid.
3. *What is fixed and what varies?* `λ` is fixed by the model; `x` varies.
4. *What would break it?* `λ ≤ 0`: with `λ = 0` the function is zero and has no area; with `λ < 0`, the factor `exp(−λx)` grows but the prefactor `λ` is negative. The whole function is negative for every `x ≥ 0` and tends to `−∞`. For `λ = −1` it is `−exp(x)`, already `−1` at zero, so it cannot be a density.
5. *What is it not saying?* It does not say that a real waiting time has this law. That is a modelling assumption to be tested.

**By hand, every step.** Show the total area is one, for a general `λ > 0`, then put `λ = 2`.

1. Area up to `R`: `∫ from 0 to R of λ exp(−λx) dx`. (Truncate the infinite interval.)
2. An antiderivative of `λ exp(−λx)` is `−exp(−λx)`. Check by differentiating: the derivative of `−exp(−λx)` is `−exp(−λx) × (−λ) = λ exp(−λx)`. (Chain rule, lesson 040.)
3. Evaluate at the ends: `−exp(−λR) − (−exp(0)) = −exp(−λR) + 1 = 1 − exp(−λR)`. (`exp(0) = 1`.)
4. As `R` grows, `λR` grows without bound and `exp(−λR)` shrinks toward zero. So the area tends to `1 − 0 = 1`. (Limit of the exponential, lesson 041.)
5. With `λ = 2` and `R = 1`: `1 − exp(−2) ≈ 1 − 0.1353 = 0.8647`. With `R = 5`: `1 − exp(−10) ≈ 0.99995`. (The run below prints these.)

Step 3 is also the CDF: for `t ≥ 0`, `F(t) = 1 − exp(−λt)`. The **survival probability** is what is left: `P(X > t) = 1 − F(t) = exp(−λt)`. For `λ = 2`, `P(X > 1) = exp(−2) ≈ 0.1353`, the first answer of exercise 3.

#### Idea 2: the moments, by parts, with the boundary term watched

**Say it aloud.** Read `I_m = ∫₀^∞ xᵐ λexp(−λx)dx` as "I sub m equals the integral from zero to infinity of x to the m, times lambda e to the minus lambda x, d x". By meaning: "the m-th moment, the expectation of X to the power m". Read `I_m = (m/λ) I_{m−1}` as "I sub m equals m over lambda times I sub m minus one": a **recurrence**, a rule that gives each term from the one before (lesson 015).

**How to think about it.** What is to be shown: `I_m = (m/λ) I_{m−1}` for `m ≥ 1`, and that each `I_m` is finite. What may be assumed: integration by parts on a finite interval (lesson 044), and `I_0 = 1` (Idea 1). The plan: integrate by parts up to `R`, then show the boundary term dies as `R` grows.

**By hand, every step.**

1. Integration by parts says `∫ u dv = [u v] − ∫ v du`. Choose `u = xᵐ` and `dv = λ exp(−λx) dx`. Then `du = m xᵐ⁻¹ dx` and `v = −exp(−λx)`. (`v` is the antiderivative found in Idea 1.)
2. On `[0, R]`: `∫ from 0 to R of xᵐ λ exp(−λx) dx = [−xᵐ exp(−λx)] from 0 to R + ∫ from 0 to R of m xᵐ⁻¹ exp(−λx) dx`. (Substitute into the parts formula; the two minus signs in `− ∫ v du` make a plus.)
3. The boundary term is `−Rᵐ exp(−λR) − (−0ᵐ exp(0)) = −Rᵐ exp(−λR)`, because `0ᵐ = 0` for `m ≥ 1`. (Evaluate at both ends.)
4. Rewrite the remaining integral so that the density appears: `m xᵐ⁻¹ exp(−λx) = (m/λ) · xᵐ⁻¹ · λ exp(−λx)`. So the integral is `(m/λ) ∫ from 0 to R of xᵐ⁻¹ λ exp(−λx) dx`. (Multiply and divide by `λ`.)
5. Let `R` grow. The boundary term `Rᵐ exp(−λR)` tends to zero: the exponential series gives `exp(λR) ≥ (λR)ᵐ⁺¹/(m+1)!`, so `Rᵐ exp(−λR) ≤ Rᵐ (m+1)!/(λR)ᵐ⁺¹ = (m+1)!/(λᵐ⁺¹ R)`, and that has `R` in the denominator. (This is where the original text's inequality is used. In words: an exponential outgrows every power.)
6. The integral on the right tends to `(m/λ) I_{m−1}`, which is finite if `I_{m−1}` is. So `I_m = (m/λ) I_{m−1}`, and each `I_m` is finite because the one before is, starting from `I_0 = 1`. (Induction, lesson 015. No moment is assumed to exist before it is proved finite.)
7. `I_1 = (1/λ) I_0 = 1/λ`. `I_2 = (2/λ) I_1 = 2/λ²`. `Var(X) = I_2 − I_1² = 2/λ² − 1/λ² = 1/λ²`. (Apply the recurrence twice; shortcut formula.)

With `λ = 2`: `E[X] = 1/2`, `E[X²] = 2/4 = 1/2`, `Var(X) = 1/4`, and the standard deviation is `√(1/4) = 1/2`, equal to the mean. For every exponential law the mean and the standard deviation are equal, both `1/λ`.

Check by a different route: units. If `x` is in seconds then `λ` is per second, `1/λ` is in seconds (right for a mean), and `1/λ²` is in seconds squared (right for a variance).

#### Idea 3: the law has no memory

**Say it aloud.** Read `P(X>s+t | X>s) = exp(−λt)` as "the probability that X exceeds s plus t, given that X exceeds s, equals e to the minus lambda t". By meaning: "if the wait has already lasted s, the chance that it lasts at least t more is the same as the chance that a new wait lasts at least t". The vertical bar is read "given" (lesson 052).

**How to think about it.** Conditional probability is a ratio: `P(A | B) = P(A and B)/P(B)` (lesson 052). Here `A = {X > s + t}` and `B = {X > s}`. If the wait exceeds `s + t` it certainly exceeds `s`, so `A` is contained in `B` and `A and B` is `A`. The ratio is `P(X > s + t)/P(X > s)`.

**By hand, every step.** With `λ = 2`, `s = 0.5`, `t = 0.3`:

1. `P(X > 0.8) = exp(−2 × 0.8) = exp(−1.6) ≈ 0.2019`. (Survival probability.)
2. `P(X > 0.5) = exp(−2 × 0.5) = exp(−1) ≈ 0.3679`. (Survival probability.)
3. Ratio: `exp(−1.6)/exp(−1) = exp(−1.6 − (−1)) = exp(−0.6) ≈ 0.5488`. (Dividing powers of the same base subtracts the exponents, lesson 006.)
4. `P(X > 0.3) = exp(−2 × 0.3) = exp(−0.6) ≈ 0.5488`. (Survival probability of a new wait.)
5. Steps 3 and 4 give the same number. (Compare.)

In general symbols, the ratio is `exp(−λ(s + t))/exp(−λs) = exp(−λt)`: the `s` cancels. That cancellation is the whole property. What it is not saying: it does not say the remaining wait is short, or long. It says the past wait carries no information about the remaining wait. A machine that wears out does not behave like this; a wait that tends to end near a schedule does not either.

**In Python, line by line.**

<!-- run:057-07 -->
```python
import math
import random

rate = 2.0
for R in [0.5, 1, 2, 5, 10]:
    print(f"R = {R:<4} area from 0 to R = 1 - exp(-rate * R) = {1 - math.exp(-rate * R):.10f}")

moment = 1.0
for m in range(1, 5):
    moment = (m / rate) * moment
    print(f"I_{m} = E[X^{m}] = (m / rate) * I_{m - 1} = {moment}")
print("variance = I_2 - I_1 * I_1 =", 2 / rate ** 2 - (1 / rate) ** 2)

width = 0.0001
area = 0.0
mean = 0.0
for k in range(200_000):
    x = (k + 0.5) * width
    p = rate * math.exp(-rate * x)
    area = area + p * width
    mean = mean + x * p * width
print(f"200000 rectangles on (0, 20): area {area:.6f}  mean {mean:.6f}")

random.seed(57)
draws = [random.expovariate(rate) for _ in range(200_000)]
later = [x for x in draws if x > 0.5]
print("P(X > 0.3) simulated:", round(sum(1 for x in draws if x > 0.3) / len(draws), 4), " model:", round(math.exp(-rate * 0.3), 4))
print("P(X > 0.8 | X > 0.5) simulated:", round(sum(1 for x in later if x > 0.8) / len(later), 4), " model:", round(math.exp(-rate * 0.3), 4))
print("number of draws that passed 0.5:", len(later))

import numpy as np
rng = np.random.default_rng(57)
print("random.expovariate(2.0) takes the rate:    mean of draws", round(sum(draws) / len(draws), 3))
print("rng.exponential(2.0) takes the scale 1/rate: mean of draws", round(float(rng.exponential(2.0, 200_000).mean()), 3))
```
<!-- out:057-07 -->
```text
R = 0.5  area from 0 to R = 1 - exp(-rate * R) = 0.6321205588
R = 1    area from 0 to R = 1 - exp(-rate * R) = 0.8646647168
R = 2    area from 0 to R = 1 - exp(-rate * R) = 0.9816843611
R = 5    area from 0 to R = 1 - exp(-rate * R) = 0.9999546001
R = 10   area from 0 to R = 1 - exp(-rate * R) = 0.9999999979
I_1 = E[X^1] = (m / rate) * I_0 = 0.5
I_2 = E[X^2] = (m / rate) * I_1 = 0.5
I_3 = E[X^3] = (m / rate) * I_2 = 0.75
I_4 = E[X^4] = (m / rate) * I_3 = 1.5
variance = I_2 - I_1 * I_1 = 0.25
200000 rectangles on (0, 20): area 1.000000  mean 0.500000
P(X > 0.3) simulated: 0.5497  model: 0.5488
P(X > 0.8 | X > 0.5) simulated: 0.5476  model: 0.5488
number of draws that passed 0.5: 73791
random.expovariate(2.0) takes the rate:    mean of draws 0.5
rng.exponential(2.0) takes the scale 1/rate: mean of draws 2.004
```

Line by line:

- The first loop prints the area up to `R` for five values of `R`, with rate 2. It climbs to `0.9999999979` at `R = 10`: the total area one is a limit that the finite areas approach.
- `moment = 1.0` starts the recurrence at `I_0 = 1`. Each pass multiplies by `m / rate`: the output is `0.5`, `0.5`, `0.75`, `1.5` for `I_1` to `I_4`. The next line prints the variance, `0.25`.
- The loop over `k` adds 200,000 strips of width `0.0001` on `(0, 20)`. `area` accumulates height times width and comes out `1.000000`; `mean` accumulates `x` times height times width and comes out `0.500000`. This is the definition of the expectation, computed with rectangles.
- `random.expovariate(rate)` draws from the exponential law with the given rate. `later` keeps the draws above `0.5`; there are 73,791 of them.
- The two simulated probabilities are `0.5497` (a new wait exceeds 0.3) and `0.5476` (a wait that has passed 0.5 exceeds 0.8). The model value for both is `0.5488`. The two simulated values differ from it in the third decimal place, which is the size of the sampling noise to expect from this many draws (lesson 058 makes that statement precise).
- The last block imports NumPy, the library for arrays of numbers that earlier step-by-step layers have used and that the Scientific Python lessons teach in full (lesson 061 onward). `np.random.default_rng(57)` makes a random generator with seed 57. `rng.exponential(2.0, 200_000)` draws 200,000 values at once into an array, and `.mean()` averages them.

**Common mistake.** Passing a rate where a scale is expected, or the reverse. The last two output lines show it: `random.expovariate(2.0)` takes the rate and gives draws with mean `0.5`; `rng.exponential(2.0)` takes the scale, which is `1/rate`, and gives draws with mean `2.004`. The two calls look alike and differ by a factor of four in the mean. Notice the mistake by checking the sample mean against the mean you intended. The repair is to read the function's documentation for the meaning of its argument and to name the argument in your own code: `scale = 1 / rate`.

**Why a researcher cares.** The exponential law is the standard model of a wait with no memory, used for arrival times of requests at a serving system and for the time to the next event in a simulation. Its tail, `exp(−λt)`, is the yardstick for "light-tailed": lesson 058 proves that the average of bounded independent observations has a tail bound of that exponential kind (Hoeffding's inequality), and the last section of this lesson shows a density whose tail falls so slowly that its mean is infinite. When someone says a quantity "decays exponentially", the question to ask is "at what rate, in what unit?", because `λ` carries a unit and the mean `1/λ` is the natural time scale.

## An affine transformation changes support and density height

Let Y=cX+d with c≠0. For c>0,

```text
F_Y(y)=P(X≤(y−d)/c)=F_X((y−d)/c).
```

For c<0, the inequality reverses. Since the density model gives no point masses,

```text
F_Y(y)=P(X≥(y−d)/c)=1−F_X((y−d)/c).
```

Differentiating at regular points gives the unified formula

```text
p_Y(y) = p_X((y−d)/c) / |c|.
```

The absolute value is essential for a negative scaling. Stretching the axis by |c| reduces the height by the same factor, preserving area. The support moves with the transformation; do not keep the old interval bounds.

Substitution in the expectation integral, or direct linearity once integrability is checked, gives E[Y]=cE[X]+d and Var(Y)=c²Var(X). If c=0, Y is the constant d and has a point mass, so it is not described by the displayed density formula with division by |c|. This is a genuine change of type at the boundary, not a removable numerical error.

### Step by step: shifting and scaling a variable, and the normal law

An **affine** map is "multiply by a constant, then add a constant": `y = cx + d` (lesson 008 called its graph a line). This part derives the density of `Y = cX + d` slowly, then uses the result to define the normal law, which the original lesson does not introduce, and shows the two places where machine learning uses it every day: initialising weights and the reparameterisation `mean + std * noise`.

#### Idea 1: the density of `Y = cX + d`

**Say it aloud.** Read `p_Y(y) = p_X((y−d)/c) / |c|` as "p sub Y of y equals p sub X at the quantity y minus d over c, divided by the absolute value of c". By meaning: "to find the density of Y at y, go back to the x that produced y, take the density of X there, and divide by how much the map stretched the axis". Read `|c|` as "the absolute value of c".

**How to think about it.**

1. *What kind of objects are these?* `X` and `Y` are random variables. `c` and `d` are fixed numbers with `c ≠ 0`. `p_X` and `p_Y` are two different functions; the subscript says whose density it is.
2. *What does the map do to an interval?* It moves it (by `d`) and stretches it (by `|c|`). An interval of `x`-values of width `w` becomes an interval of `y`-values of width `|c| w`.
3. *What stays the same?* The probability. The event "X is in this interval" is the same event as "Y is in the image interval".
4. *So what must happen to the height?* A constant or interval-average density times width gives probability exactly. At a point where the density is continuous, use shrinking intervals to obtain the local rule. The matching width is multiplied by `|c|`, so the corresponding density height must be divided by `|c|`.
5. *What would break it?* `c = 0`. Then `Y = d` always: all the probability sits on one point, and no density describes that (the section on atoms returns to this).
6. *What is it not saying?* It does not say `p_Y(y) = p_X(y)`. The density must be evaluated at the pre-image `(y − d)/c`, and rescaled.

**By hand, every step.** First the derivation, with every step justified. What is to be shown: the formula above. What may be assumed: `X` has density `p_X` and CDF `F_X`; `c ≠ 0`.

Case `c > 0`:

1. `F_Y(y) = P(Y ≤ y)`. (Definition of the CDF.)
2. `= P(cX + d ≤ y)`. (Definition of `Y`.)
3. `= P(cX ≤ y − d)`. (Subtract `d` from both sides; an inequality keeps its direction under subtraction, lesson 007.)
4. `= P(X ≤ (y − d)/c)`. (Divide both sides by `c`; the direction is kept because `c > 0`. This is where the sign of `c` is used.)
5. `= F_X((y − d)/c)`. (Definition of the CDF of `X`.)
6. Differentiate with respect to `y`. The outer function is `F_X`, whose derivative is `p_X`; the inner function is `(y − d)/c`, whose derivative is `1/c`. So `p_Y(y) = p_X((y − d)/c) × (1/c)`. (Chain rule, lesson 040; valid where `p_X` is continuous.)

Case `c < 0`:

1. Steps 1 to 3 are the same: `F_Y(y) = P(cX ≤ y − d)`.
2. `= P(X ≥ (y − d)/c)`. (Dividing by a negative number reverses the inequality, lesson 007.)
3. `= 1 − P(X < (y − d)/c)`. (Complement rule.)
4. `= 1 − F_X((y − d)/c)`. (`P(X < t) = P(X ≤ t)` because single points have probability zero under a density. This is where the density assumption is used.)
5. Differentiate: `p_Y(y) = −p_X((y − d)/c) × (1/c)`. (Chain rule; the constant 1 has derivative 0.)
6. `c` is negative, so `−1/c` is positive and equals `1/|c|`. (Definition of absolute value.)

Both cases give `p_Y(y) = p_X((y − d)/c)/|c|`.

Now numbers: exercise 4. `X ~ Uniform(−1, 2)` and `Y = 3 − 2X`, so `c = −2`, `d = 3`.

1. Support of `Y`: the ends of the support of `X` map to `3 − 2(−1) = 5` and `3 − 2(2) = −1`. The order flips because `c` is negative. `Y` lives on `(−1, 5)`. (Substitute the endpoints.)
2. For `y` in `(−1, 5)`: the pre-image is `x = (y − 3)/(−2)`, which is in `(−1, 2)`, where `p_X = 1/3`. (Solve `y = 3 − 2x` for `x`.)
3. `p_Y(y) = (1/3)/|−2| = (1/3)/2 = 1/6`. (The formula.)
4. `Y` is uniform on `(−1, 5)` with height `1/6`. (A flat density on an interval.)
5. `E[Y] = cE[X] + d = −2(1/2) + 3 = 2`. `Var(Y) = c² Var(X) = 4 × 3/4 = 3`. (Linearity of expectation; variance scales by the square, lesson 055. `E[X] = 1/2` and `Var(X) = 3/4` from the uniform part above.)

Check by a different route: treat `Y` as a uniform variable in its own right. Total area: width `5 − (−1) = 6` times height `1/6` is `1`. Mean of `Uniform(−1, 5)`: `(−1 + 5)/2 = 2`. Variance: `6²/12 = 3`. All agree with steps 3 to 5.

**In Python, line by line.**

<!-- run:057-08 -->
```python
import random
from fractions import Fraction

c, d = Fraction(-2), Fraction(3)

def p_x(x):
    return Fraction(1, 3) if -1 < x < 2 else Fraction(0)

def p_y(y):
    return p_x((y - d) / c) / abs(c)

def p_y_wrong(y):
    return p_x((y - d) / c) / c

print("endpoints of the support of Y:", c * 2 + d, "and", c * (-1) + d)
for y in [Fraction(-2), Fraction(0), Fraction(2), Fraction(4), Fraction(6)]:
    print("y =", y, " x = (y - d) / c =", (y - d) / c, " p_Y(y) =", p_y(y), " without the absolute value:", p_y_wrong(y))
print("area under p_Y on (-1, 5):", Fraction(1, 6) * (5 - (-1)))
print("E[Y] = c * E[X] + d =", c * Fraction(1, 2) + d, "  Var(Y) = c * c * Var(X) =", c ** 2 * Fraction(3, 4))

random.seed(57)
ys = [3 - 2 * random.uniform(-1, 2) for _ in range(100_000)]
mean = sum(ys) / len(ys)
var = sum((y - mean) ** 2 for y in ys) / len(ys)
print("simulated: min", round(min(ys), 3), " max", round(max(ys), 3), " mean", round(mean, 3), " variance", round(var, 3))
share = sum(1 for y in ys if 0 < y <= 3) / len(ys)
print("share in (0, 3]:", round(share, 4), " model: (1/6) * 3 =", Fraction(1, 6) * 3)
```
<!-- out:057-08 -->
```text
endpoints of the support of Y: -1 and 5
y = -2  x = (y - d) / c = 5/2  p_Y(y) = 0  without the absolute value: 0
y = 0  x = (y - d) / c = 3/2  p_Y(y) = 1/6  without the absolute value: -1/6
y = 2  x = (y - d) / c = 1/2  p_Y(y) = 1/6  without the absolute value: -1/6
y = 4  x = (y - d) / c = -1/2  p_Y(y) = 1/6  without the absolute value: -1/6
y = 6  x = (y - d) / c = -3/2  p_Y(y) = 0  without the absolute value: 0
area under p_Y on (-1, 5): 1
E[Y] = c * E[X] + d = 2   Var(Y) = c * c * Var(X) = 3
simulated: min -1.0  max 5.0  mean 2.0  variance 2.991
share in (0, 3]: 0.5021  model: (1/6) * 3 = 1/2
```

Line by line:

- `c, d = Fraction(-2), Fraction(3)` are the two constants of the map.
- `p_x(x)` is the density of `X`: `1/3` inside `(−1, 2)`, zero outside. The test `-1 < x < 2` is a chained comparison: both parts must hold.
- `p_y(y)` is the formula, with `abs(c)`. `p_y_wrong(y)` is the same without the absolute value.
- The first `print` gives the images of the two ends of the support: `-1` and `5`.
- The loop evaluates both versions at five points. At `y = −2` and `y = 6`, outside the support, the pre-images `5/2` and `−3/2` fall outside `(−1, 2)` and the density is `0`. Inside the support the correct formula gives `1/6`. The version without the absolute value gives `−1/6`, a negative density.
- The next two lines print the area `1`, the mean `2` and the variance `3`.
- The simulation transforms 100,000 uniform draws. Their smallest and largest values are `−1.0` and `5.0` to three decimals, the mean is `2.0`, the variance `2.991`, and the share in `(0, 3]` is `0.5021`, near the model value `(1/6) × 3 = 1/2`.

**Picture.** Look at the upper panel first: the density of `X`, a rectangle of width 3 and height `1/3`. Then the lower panel: the density of `Y`, a rectangle of width 6 and height `1/6`. The two panels share the horizontal axis, so the stretch by a factor of 2 is visible directly, and so is the halving of the height. The triangles mark the means, `1/2` and `2`. The two rectangles have the same area, 1; the hatching patterns differ so that the panels can be told apart without colour. Conclude: scaling a variable by `c` stretches the support by `|c|` and divides the height by `|c|`; adding `d` slides the picture and leaves its shape alone.

![Two stacked panels sharing one axis: the density of X, a rectangle from minus 1 to 2 of height one third, and the density of Y equals 3 minus 2X, a rectangle from minus 1 to 5 of height one sixth](../../figures/057_affine.png)

**Common mistake.** Three versions of one slip. (a) Dropping the absolute value: the run above shows `−1/6`, and a negative density is the alarm. (b) Dropping the factor altogether, writing `p_Y(y) = p_X((y − d)/c)`: for this example that gives height `1/3` on an interval of length 6, total area 2. The alarm is the area check. (c) Keeping the old support: writing "`Y` has density `1/6` on `(−1, 2)`", total area `1/2`. The same area check catches it. The repair for all three: after this affine transformation, compute the new interval from the endpoint images and confirm that the new density integrates to one. For a nonmonotone map, endpoints alone do not suffice; find the image of the whole input range, as the square example below does.

#### Idea 2: the normal law, built from one standard curve and an affine map

The original lesson treats the uniform and exponential laws. The normal law is the one used most in machine learning, so it is taught here, in place. This lesson uses no closed formula for the CDF of the standard normal; the areas below come from rectangles and from Python's `math.erf`.

A random variable `Z` has the **standard normal law** when its density is

```text
φ(z) = exp(−z²/2) / √(2π),    for every real z.
```

**Say it aloud.** Read `φ(z) = exp(−z²/2)/√(2π)` as "phi of z equals e to the minus z squared over two, divided by the square root of two pi". `φ` is the Greek letter phi. By meaning: "the density is highest at zero and falls away symmetrically, faster and faster, on both sides". Other names for the same law: the **Gaussian** law, and "the bell curve". Read `X ~ N(μ, σ²)` as "X is normal with mean mu and variance sigma squared"; `μ` is mu, `σ` is sigma. Many libraries take the standard deviation `σ`, not the variance `σ²`, as their second argument. Always say which one you mean.

**How to think about it.**

1. *What kind of object is `φ`?* A function from real numbers to positive numbers. Every real `z` is possible; the support is the whole line.
2. *What is its shape, and why?* The exponent `−z²/2` is zero at `z = 0` and negative elsewhere, so the height is largest at 0, where it is `1/√(2π) ≈ 0.3989`. Replacing `z` by `−z` does not change `z²`, so the curve is symmetric about 0.
3. *What is the constant `√(2π)` for?* It makes the total area one. The fact used is `∫ over the real line of exp(−z²/2) dz = √(2π) ≈ 2.5066`. Its usual proof squares the integral and evaluates a two-variable integral in polar coordinates, which this course has not taught at this point. Here it is taken from the sources at the end of the lesson and checked numerically with rectangles in the run below.
4. *What are its mean and variance?* Mean 0: the integrand `z φ(z)` at `−z` is the negative of its value at `z`, the integral of `|z| φ(z)` is finite, and so the positive and negative halves cancel. Variance 1: shown by parts below. The finiteness is the check the expectation definition of the uniform part demands, and it takes four steps. (a) The derivative of `−φ(z)` is `−φ(z) × (−z) = z φ(z)` (chain rule: the derivative of `exp(−z²/2)` is `exp(−z²/2) × (−z)`). (b) So `∫ from 0 to R of z φ(z) dz = −φ(R) + φ(0)`, which tends to `φ(0) = 1/√(2π)` as `R` grows, because `φ(R)` tends to zero. (c) `|z| φ(z)` takes the same value at `z` and `−z`, so the integral over the whole line is twice the integral over `[0, ∞)`. (d) `∫ |z| φ(z) dz = 2φ(0) = 2/√(2π) = √(2/π) ≈ 0.7979`, a finite number. Only after this are the two halves, each `±1/√(2π)`, allowed to cancel.
5. *What is it not saying?* It does not say real data are normal. It is a model. Its tails fall so fast that it gives almost no probability to values beyond four or five standard deviations, and real measurements often have more extreme values than that.

**By hand, every step.** The variance of `Z`, given the normalisation fact.

1. `Var(Z) = E[Z²] − 0² = ∫ z² φ(z) dz` over the real line. (Shortcut formula; the mean is 0.)
2. Write `z² exp(−z²/2)` as `z × (z exp(−z²/2))`. Integrate by parts with `u = z` and `dv = z exp(−z²/2) dz`. Then `du = dz` and `v = −exp(−z²/2)`, because the derivative of `−exp(−z²/2)` is `−exp(−z²/2) × (−z) = z exp(−z²/2)`. (Chain rule.)
3. `∫ from −R to R of z² exp(−z²/2) dz = [−z exp(−z²/2)] from −R to R + ∫ from −R to R of exp(−z²/2) dz`. (Parts formula on a finite interval.)
4. The boundary term is `−R exp(−R²/2) − (R exp(−R²/2)) = −2R exp(−R²/2)`, which tends to zero as `R` grows. (An exponential outgrows every power, as in the exponential part above.)
5. The remaining integral tends to `√(2π)`. (The normalisation fact.)
6. So `∫ z² exp(−z²/2) dz = √(2π)`, and dividing by `√(2π)` gives `E[Z²] = 1`. `Var(Z) = 1`, and the standard deviation is 1. (Divide by the normalising constant.)

Now the general normal law. Define `X = μ + σZ` with `σ > 0`. This is an affine map with `c = σ` and `d = μ`, so Idea 1 gives everything:

1. Density: `p_X(x) = φ((x − μ)/σ)/σ = exp(−(x − μ)²/(2σ²)) / (σ√(2π))`. (Affine rule with `|c| = σ`.)
2. Mean: `E[X] = σ × 0 + μ = μ`. (Linearity.)
3. Variance: `Var(X) = σ² × 1 = σ²`; the standard deviation is `σ`. (Variance scales by the square.)
4. Peak height: at `x = μ` the density is `1/(σ√(2π)) ≈ 0.3989/σ`. For `σ = 0.1` that is about `3.989`. A normal density is above 1 at its peak whenever `σ < 0.3989`. (Substitute `x = μ`.)
5. Probability of lying within `k` standard deviations of the mean: `P(μ − kσ < X ≤ μ + kσ) = P(−k < Z ≤ k)`, the same for every `μ` and `σ`. (The event `μ − kσ < μ + σZ ≤ μ + kσ` is the event `−k < Z ≤ k`: subtract `μ`, divide by the positive `σ`.)

The three standard values are `0.6827` for `k = 1`, `0.9545` for `k = 2` and `0.9973` for `k = 3`. The run below computes them twice.

**In Python, line by line.** `math.erf` is the **error function** from Python's standard library. Python's documentation gives the formula that turns it into the standard normal CDF: `(1 + erf(z/√2))/2`. From that, `P(−k < Z ≤ k) = erf(k/√2)`, in four steps. Write `Φ(z) = (1 + erf(z/√2))/2` for the standard normal CDF. (1) `P(−k < Z ≤ k) = Φ(k) − Φ(−k)` (subtract CDF values). (2) `φ` is symmetric about 0, so the area to the left of `−k` equals the area to the right of `k`: `Φ(−k) = 1 − Φ(k)` (mirror the region; total area one). (3) So `P(−k < Z ≤ k) = Φ(k) − (1 − Φ(k)) = 2Φ(k) − 1`. (4) `2Φ(k) − 1 = (1 + erf(k/√2)) − 1 = erf(k/√2)`. Step 2, written with `erf`, says `erf(−u) = −erf(u)`: `erf` is an **odd** function. In Python, `math.erf(-0.7)` and `-math.erf(0.7)` both print `-0.6778011938374184`. The snippet treats `erf` as a black box and tests it against the rectangle sums.

<!-- run:057-09 -->
```python
import math

def normal_density(x, mean=0.0, std=1.0):
    z = (x - mean) / std
    return math.exp(-z * z / 2) / (std * math.sqrt(2 * math.pi))

def area(lo, hi, mean=0.0, std=1.0, pieces=20_000):
    width = (hi - lo) / pieces
    total = 0.0
    for k in range(pieces):
        total = total + normal_density(lo + (k + 0.5) * width, mean, std) * width
    return total

print("sqrt(2 * pi) =", round(math.sqrt(2 * math.pi), 6))
print("peak height of the standard normal, 1 / sqrt(2 * pi) =", round(normal_density(0.0), 6))
print("area on (-10, 10) by rectangles:", round(area(-10, 10), 9))
for k in [1, 2, 3]:
    by_rectangles = area(-k, k)
    by_erf = math.erf(k / math.sqrt(2))
    print(f"P(-{k} < Z <= {k}): rectangles {by_rectangles:.6f}   erf formula {by_erf:.6f}")
print("log of the peak height when std is 0.1:", round(math.log(normal_density(0.0, 0.0, 0.1)), 4))
print("P(Z > 1.96) =", round(0.5 * (1 - math.erf(1.96 / math.sqrt(2))), 6))

for std in [1.0, 0.5, 0.1, 0.02]:
    peak = normal_density(0.0, 0.0, std)
    whole = area(-10 * std, 10 * std, 0.0, std)
    middle = area(-std, std, 0.0, std)
    print(f"std {std:<5} peak height {peak:8.4f}  whole area {whole:.6f}  P(within one std of the mean) {middle:.4f}")
```
<!-- out:057-09 -->
```text
sqrt(2 * pi) = 2.506628
peak height of the standard normal, 1 / sqrt(2 * pi) = 0.398942
area on (-10, 10) by rectangles: 1.0
P(-1 < Z <= 1): rectangles 0.682689   erf formula 0.682689
P(-2 < Z <= 2): rectangles 0.954500   erf formula 0.954500
P(-3 < Z <= 3): rectangles 0.997300   erf formula 0.997300
log of the peak height when std is 0.1: 1.3836
P(Z > 1.96) = 0.024998
std 1.0   peak height   0.3989  whole area 1.000000  P(within one std of the mean) 0.6827
std 0.5   peak height   0.7979  whole area 1.000000  P(within one std of the mean) 0.6827
std 0.1   peak height   3.9894  whole area 1.000000  P(within one std of the mean) 0.6827
std 0.02  peak height  19.9471  whole area 1.000000  P(within one std of the mean) 0.6827
```

Line by line:

- `normal_density(x, mean=0.0, std=1.0)` computes the general normal density. `mean=0.0` and `std=1.0` are **default values**: a call that leaves those arguments out gets the standard normal. Inside, `z = (x - mean) / std` is the pre-image under the affine map, and the result divides by `std`, exactly as the affine rule says.
- `area(lo, hi, ...)` adds `pieces` rectangles of equal width between `lo` and `hi`, using the height at the middle of each strip.
- The first two prints show `√(2π) ≈ 2.506628` and the peak height `0.398942`.
- `area(-10, 10)` prints `1.0`: the rectangles confirm the normalisation to nine decimal places. (The area outside `(−10, 10)` is far below what nine decimals can show.)
- The loop prints `P(−k < Z ≤ k)` by rectangles and by `erf`. The two columns agree to six decimals: `0.682689`, `0.954500`, `0.997300`.
- `math.log(normal_density(0.0, 0.0, 0.1))` is the natural logarithm of the peak height for `σ = 0.1`. It is `1.3836`: positive, because the height `3.989` is above one. A log-density is not bounded above by zero the way a log-probability is.
- `P(Z > 1.96)` is `0.024998`: about 2.5 percent in the upper tail, and by symmetry 2.5 percent in the lower tail. This is where the multiplier `1.96` for "95 percent" in statistics comes from.
- The last loop keeps the mean at 0 and shrinks the standard deviation. The peak height rises (`0.3989`, `0.7979`, `3.9894`, `19.9471`), the whole area stays `1.000000`, and the probability of lying within one standard deviation of the mean stays `0.6827`.

**Picture.** Two figures. In the first, look at the three panels from left to right: a uniform, an exponential and the standard normal density. In each panel one interval is hatched and its probability is written beside it: `1/3`, `0.3679` and `0.6827`. The horizontal axes are values; the vertical axes are densities. Notice that the exponential starts at height 2, above one, and the normal peak is at `0.3989`. Conclude that the three laws differ in shape and support, and the reading rule is the same for all: area is probability.

![Three panels: a uniform density on minus 1 to 2 with the interval 0 to 1 hatched, an exponential density of rate 2 with the tail beyond 0.5 hatched, and the standard normal density with the interval minus 1 to 1 hatched](../../figures/057_three_laws.png)

In the second figure, three normal densities share the mean 0 and have standard deviations `1`, `0.5` and `0.2`, drawn with a solid, a dashed and a dash-dot line. Look at the dashed horizontal line at height 1: the narrowest curve rises to `1.995`, well above it. The short dotted bar on each curve spans one standard deviation each side of the mean, drawn at the curve's own height there. The area under each curve over the span of its bar, all the way down to the horizontal axis, is `0.6827` in all three. (The bar is not the bottom of that region: the part of the region above the bar, the cap between the bar and the peak, holds only `P(−1 < Z ≤ 1) − 2σ × φ(1)/σ = P(−1 < Z ≤ 1) − 2φ(1)`, because the bar sits at height `φ(1)/σ` and the rectangle under it has width `2σ`. To six decimals that is `0.682689 − 0.483941 = 0.198748`, the same for all three curves.) Conclude: a smaller standard deviation squeezes the curve toward the mean and raises it in proportion, and "how many standard deviations from the mean" is the unit in which normal probabilities are the same for every member of the family.

![Three normal densities with mean 0 and standard deviations 1, 0.5 and 0.2; the narrowest peaks near 2, above a dashed line at height 1](../../figures/057_normal_scale.png)

#### Idea 3: the normal law in machine learning, run

Two uses rest on the single fact `X = μ + σZ`.

**Gaussian initialisation.** Before training, a network's weights are set to random numbers. A common rule draws each weight from a normal law with mean 0 and a chosen small standard deviation. In this repository, [code/transformer.py](../../../code/transformer.py), line 296, initialises the embedding tables with `nn.init.normal_(p, mean=0.0, std=self.cfg.d_model ** -0.5)`: mean 0 and standard deviation `d_model` to the power minus one half. For `d_model = 512` that is `1/√512 ≈ 0.0442`.

**The reparameterisation `mean + std * noise`.** To draw from `N(μ, σ²)`, draw `noise` from the standard normal and compute `μ + σ × noise`. The randomness is in `noise` alone; `μ` and `σ` enter through ordinary arithmetic. That matters when `μ` and `σ` are outputs of a network that must be trained: for a fixed value of the noise, the sample is a differentiable function of `μ` and `σ`, with derivative `1` with respect to `μ` and derivative `noise` with respect to `σ`. Gradients can therefore pass through the sampling step. The main tutorial's [NN foundations 3, section 13](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#vae) uses this for variational autoencoders, and [code/nn/nn3.py](../../../code/nn/nn3.py), line 46, is the one-line implementation: `return mu + (.5 * logvar).exp() * eps`. There the network outputs the logarithm of the variance, `logvar`; `(.5 * logvar).exp()` is `exp(logvar/2)`, the standard deviation. The steps: `logvar = ln(σ²) = 2 ln σ` (the logarithm of a power, lesson 014, with `σ > 0`); so `logvar/2 = ln σ`; so `exp(logvar/2) = exp(ln σ) = σ` (the exponential undoes the logarithm). With numbers: `σ² = 4` gives `logvar = ln 4 ≈ 1.3863`, and `exp(1.3863/2) ≈ 2`.

**Say it aloud.** Read `z = mu + sigma * eps` as "z gets mu plus sigma times epsilon". By meaning: "take standard noise, stretch it by the standard deviation, shift it by the mean". Do not say "z is sampled from the network": the network supplies `mu` and `sigma`; the sample comes from the noise.

**How to think about it.**

1. *What is random and what is not?* `eps` is random. `mu` and `sigma` are numbers (or outputs of a function of the data).
2. *What law does the result have?* By Idea 2, normal with mean `mu` and standard deviation `sigma`.
3. *What happens at `sigma = 0`?* The result is `mu` every time: a point mass, not a density. The affine rule's `c = 0` case.
4. *How do I check an implementation?* Draw many values and compare the sample mean and sample standard deviation with `mu` and `sigma`; compare a histogram with the density formula.

**By hand, every step.** The tutorial's hand example: `μ = (1, 0)`, variances `(4, 1)`, noise `(0.5, −1)`.

1. Standard deviations are the square roots of the variances: `√4 = 2` and `√1 = 1`. (Definition of standard deviation.)
2. First coordinate: `1 + 2 × 0.5 = 1 + 1 = 2`. (`mean + std × noise`.)
3. Second coordinate: `0 + 1 × (−1) = −1`. (Same rule.)
4. The sample is `(2, −1)`. (Collect.)

Check: the tutorial's measured output for this example is `[[2.0, -1.0]]`, and the run below prints the same pair.

**In Python, line by line.** This snippet uses NumPy. An **array** holds many numbers; arithmetic on an array acts on every entry at once, so `std * noise` multiplies each of the 100,000 noise values by `std`.

<!-- run:057-10 -->
```python
import math
import numpy as np

rng = np.random.default_rng(57)
noise = rng.standard_normal(100_000)
print("first three noise values:", [round(float(v), 4) for v in noise[:3]])
print("noise: mean", round(float(noise.mean()), 4), " std", round(float(noise.std()), 4))

d_model = 512
std = d_model ** -0.5
weights = 0.0 + std * noise
print("std chosen: 512 ** -0.5 =", round(std, 6))
print("weights: mean", round(float(weights.mean()), 5), " std", round(float(weights.std()), 5))
print("share within one std:", round(float(np.mean(np.abs(weights) < std)), 4), " model: 0.6827")
print("share within two std:", round(float(np.mean(np.abs(weights) < 2 * std)), 4), " model: 0.9545")
print("peak density 1 / (std * sqrt(2 * pi)):", round(1 / (std * math.sqrt(2 * math.pi)), 3))

def normal_cdf(x, mean, std):
    return 0.5 * (1 + math.erf((x - mean) / (std * math.sqrt(2))))

edges = np.linspace(-4 * std, 4 * std, 9)
counts, _ = np.histogram(weights, bins=edges)
for k in range(8):
    left, right = float(edges[k]), float(edges[k + 1])
    height = counts[k] / len(weights) / (right - left)
    model = (normal_cdf(right, 0.0, std) - normal_cdf(left, 0.0, std)) / (right - left)
    bracket = "]" if k == len(edges) - 2 else ")"
    print(f"[{left:+.4f}, {right:+.4f}{bracket}  histogram height {height:6.3f}  model average height {model:6.3f}")

mean, spread = 1.0, 2.0
z = mean + spread * noise
print("mean + spread * noise: mean", round(float(z.mean()), 3), " std", round(float(z.std()), 3))
mu = np.array([1.0, 0.0])
sigma = np.array([2.0, 1.0])
eps = np.array([0.5, -1.0])
print("hand example mu + sigma * eps:", (mu + sigma * eps).tolist())
```
<!-- out:057-10 -->
```text
first three noise values: [0.3316, 0.4605, 1.5579]
noise: mean 0.0069  std 0.9991
std chosen: 512 ** -0.5 = 0.044194
weights: mean 0.0003  std 0.04415
share within one std: 0.6812  model: 0.6827
share within two std: 0.9547  model: 0.9545
peak density 1 / (std * sqrt(2 * pi)): 9.027
[-0.1768, -0.1326)  histogram height  0.029  model average height  0.030
[-0.1326, -0.0884)  histogram height  0.470  model average height  0.484
[-0.0884, -0.0442)  histogram height  3.090  model average height  3.075
[-0.0442, +0.0000)  histogram height  7.664  model average height  7.724
[+0.0000, +0.0442)  histogram height  7.749  model average height  7.724
[+0.0442, +0.0884)  histogram height  3.100  model average height  3.075
[+0.0884, +0.1326)  histogram height  0.499  model average height  0.484
[+0.1326, +0.1768]  histogram height  0.026  model average height  0.030
mean + spread * noise: mean 1.014  std 1.998
hand example mu + sigma * eps: [2.0, -1.0]
```

Line by line:

- `rng = np.random.default_rng(57)` creates a random generator with seed 57. `rng.standard_normal(100_000)` returns an array of 100,000 draws from the standard normal law. `noise[:3]` is a **slice**: the first three entries.
- `noise.mean()` and `noise.std()` are the sample mean and sample standard deviation: `0.0069` and `0.9991`, near the model values 0 and 1.
- `std = d_model ** -0.5` is `512` to the power minus one half, `0.044194`. `weights = 0.0 + std * noise` is `mean + std × noise` with mean 0: one line turns standard noise into initial weights.
- The weights have sample mean `0.0003` and sample standard deviation `0.04415`.
- `np.abs(weights) < std` is an array of `True`/`False` values, one per weight; `np.mean` of it is the share that are `True`. The shares within one and two standard deviations are `0.6812` and `0.9547`, against the model values `0.6827` and `0.9545`.
- The peak density is `9.027`. Nine, for a probability law: one more reminder that the height is a rate.
- `normal_cdf` is the normal CDF built from `math.erf`. `np.linspace(-4 * std, 4 * std, 9)` gives nine equally spaced bin edges, so eight bins, each one standard deviation wide. `np.histogram(weights, bins=edges)` returns the count of weights in each bin (and the edges again, which the `_` discards). Which endpoints does a bin include? NumPy's documentation says that every bin except the last is half-open, `[left, right)`: it includes its left edge and excludes its right edge. The last bin is `[left, right]` and includes both. So `np.histogram([0.0, 1.0, 2.0], bins=[0.0, 1.0, 2.0])` counts `[1, 2]`: the value `1.0` goes to the second bin, and `2.0` is kept by the last bin. The line `bracket = "]" if k == len(edges) - 2 else ")"` prints that convention: `)` for every bin but the last, `]` for the last (`len(edges) - 2` is the index of the last bin, because 9 edges make 8 bins numbered 0 to 7). For a variable with a density the endpoint convention changes no probability, because single points have probability zero; it matters as soon as the data have an atom at a bin edge, such as the exact zeros after a `relu` later in this lesson.
- In the loop, `height` is the share of weights in the bin divided by the bin's width: the histogram's estimate of the density. `model` is the exact probability of the bin, from the CDF, divided by the width. The two columns agree closely in the six central bins: `7.664` against `7.724`, `3.090` against `3.075`, and so on. Each of the two outermost bins is expected to hold only about 130 of the 100,000 weights, so their heights are noisier: `0.026` against `0.030`.
- `mean + spread * noise` with mean 1 and spread 2 has sample mean `1.014` and sample standard deviation `1.998`.
- The last three lines are the hand example with arrays of two entries: `[2.0, -1.0]`.

**Picture.** Left panel: the histogram of the 100,000 initial weights, with the normal density drawn over it as a dashed curve. Look at the vertical scale first: the peak is near 9, and the dotted line at height 1 is close to the bottom. The two dash-dot vertical lines are at one model standard deviation each side of zero. The model assigns about 68.27 percent probability to that interval; this sample has 68,115 of its 100,000 weights there, or 68.115 percent. The annotation labels the model and the observed share separately. Right panel: two histograms made from the same noise values. The hatched one is the noise itself; the plain one is `1 + 2 × noise`. Its centre has moved from 0 to 1, its width has doubled, and its height has halved. The solid and dashed curves are the two predicted normal densities. Conclude: one standard normal generator, followed by a shift and a stretch, produces every normal law; the affine rule predicts the new height.

![Left: histogram of Gaussian initial weights with standard deviation 0.0442 and the matching normal density, peak near 9. Right: histograms of standard normal noise and of 1 plus 2 times the noise, with their predicted densities](../../figures/057_init_and_reparam.png)

**Common mistake.** Confusing the variance with the standard deviation in a call. A paper may write `N(0, 0.02)` and mean a standard deviation of `0.02`, or a variance of `0.02`, which is a standard deviation of `√0.02 ≈ 0.141`: seven times larger. `nn.init.normal_` and NumPy's `normal` both take the standard deviation. Notice the mistake by measuring: draw the weights and print `weights.std()`. The repair: for a requested standard deviation `sigma`, use `nn.init.normal_(tensor, mean=0.0, std=sigma)` in PyTorch and `rng.normal(loc=0.0, scale=sigma, size=n)` for `n` NumPy draws. NumPy calls this parameter `scale`; passing `std=0.02` to its normal sampler raises `TypeError: normal() got an unexpected keyword argument 'std'`. If `0.02` is a variance, use `sigma = math.sqrt(0.02)`. When reading a paper, find the sentence that says which convention its `N(·, ·)` uses.

**Why a researcher cares.** The starting scale of the weights decides whether signals survive a deep network: the main tutorial's [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md) shows activations shrinking to `1.2 × 10⁻²⁴` after 30 layers with a standard deviation of `0.01` and growing to `9.7 × 10⁵` with `0.1`. The line-by-line reading of the initialiser is in [Transformer line by line 5, section 5.9](../../../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md). The same affine step drives diffusion models: [code/nn/nn3.py](../../../code/nn/nn3.py), line 55, computes a noised sample as `alpha_bar.sqrt()*x + (1-alpha_bar).sqrt()*eps`, a data point scaled down plus standard noise scaled up ([NN foundations 3, section 15](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#diffusion)). A researcher who cannot say what law `mean + std * noise` has, and why, cannot debug a sampler whose outputs have the wrong spread. The main tutorial's summary of the Gaussian law is [Math 4, item 18](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#gaussian).

## Transform monotone functions by their inverse

Suppose Y=g(X), with g strictly monotone and continuously differentiable on the relevant support interval's interior, and g′ nonzero there. The inverse-derivative theorem gives a differentiable inverse h on the image interior; h′=1/(g′∘h) is continuous. For increasing g, the event {Y≤y} is {X≤h(y)}, so F_Y(y)=F_X(h(y)). For decreasing g, the density model gives F_Y(y)=1−F_X(h(y)). Applying the chain and inverse-derivative rules yields

```text
p_Y(y)=p_X(h(y)) |h′(y)|
      =p_X(h(y))/|g′(h(y))|,
```

within the transformed support. This derivative calculation alone is not the interval-probability proof: the C¹ substitution theorem on compact interior subintervals gives the integral of p_X(h(y))|h′(y)| as the corresponding original interval integral, hence the CDF difference. Split at density discontinuities when necessary. Convergent improper endpoint limits then extend the identity to the full supported interval. Values outside the image have density zero. Endpoints and any zero derivative require separate treatment; the formula only claims validity where its hypotheses hold.

As an inverse-CDF construction, let U have the uniform law on (0,1) and put Y=−ln(1−U)/λ, λ>0. For y≥0, the event calculation gives

```text
P(Y≤y)=P(U≤1−exp(−λy))=1−exp(−λy).
```

Thus Y has the exponential law. This proves a transformation identity for an assumed uniform variable; it does not certify that a particular software random-number generator supplies exact independent continuous uniforms. A finite machine produces values from a finite representation and needs separate numerical and statistical checks.

### Step by step: the change-of-variables rule, derived slowly and checked by histogram

The affine rule divided the height by the constant stretch `|c|`. A curved map stretches the axis by different amounts at different places. The rule is the same, with the local stretch in place of the constant: divide the height by the derivative of the map, taken at the point that produced `y`.

#### Idea 1: the rule, and why a derivative appears

**Say it aloud.** Read `p_Y(y) = p_X(h(y)) |h′(y)|` as "p sub Y of y equals p sub X at h of y, times the absolute value of h prime of y". Here `h` is the inverse of `g`: `h(y)` is the `x` with `g(x) = y`. By meaning: "go back from y to the x that produced it; take the density of X there; multiply by the factor that converts a small width in y into the matching width in x". The second form, `p_X(h(y))/|g′(h(y))|`, reads "the density of X at the pre-image, divided by the absolute slope of g there". Do not say "the density of Y is the density of X at the inverse": that omits the factor.

**How to think about it.**

1. *What kind of objects?* `g` is a function applied to the random variable `X`; `Y = g(X)` is a new random variable. `h` is the inverse function of `g`. `p_X`, `p_Y` are densities. `h′(y)` is a number for each `y`: the slope of the inverse. Two pieces of notation in the original text: `h′ = 1/(g′∘h)` uses the composition circle of lesson 008, so `(g′∘h)(y) = g′(h(y))`, the slope of `g` at the pre-image of `y`; and **C¹** is short for "continuously differentiable", meaning the derivative exists and is continuous, the hypothesis of lesson 044's substitution theorem.
2. *What does "strictly monotone" give?* A strictly increasing `g` never takes the same value twice, so every `y` in its range comes from exactly one `x`: the inverse exists. The same holds for a strictly decreasing `g`. A map like `x²` on `(−1, 1)` is not monotone, and the next section handles it separately.
3. *Where does the derivative come from?* Take a short interval of `y`-values, from `y` to `y + dy`. The `x`-values that land in it form a short interval of width about `|h′(y)| dy`: the slope of the inverse converts a `y`-width into an `x`-width. The probability is the same event described two ways, so `p_Y(y) dy ≈ p_X(h(y)) × |h′(y)| dy`. Divide by `dy`.
4. *Why the absolute value?* A decreasing map reverses the order of the endpoints, and `h′` is negative. A width is positive, so the conversion factor is `|h′(y)|`.
5. *What would break it?* A point where `g′ = 0`: there the map is flat for an instant, a short `x`-interval is squeezed into a far shorter `y`-interval, and the formula's denominator is zero. The hypotheses exclude such points; they need separate treatment.
6. *What is it not saying?* It does not say expectations need the new density. `E[g(X)]` can be computed as `∫ g(x) p_X(x) dx` without ever finding `p_Y`.

**By hand, every step.** The derivation. What is to be shown: the formula, for `y` inside the range of `g`. What may be assumed: `X` has a density and CDF `F_X`; `g` is strictly monotone and continuously differentiable with `g′ ≠ 0`; lesson 041's inverse-derivative theorem, which says the inverse `h` is differentiable with `h′(y) = 1/g′(h(y))`.

Increasing `g`:

1. `F_Y(y) = P(Y ≤ y) = P(g(X) ≤ y)`. (Definitions.)
2. `g(X) ≤ y` holds exactly when `X ≤ h(y)`. (Apply the increasing function `h` to both sides; an increasing function keeps the direction of an inequality. Conversely apply `g`. This is where monotonicity is used.)
3. So `F_Y(y) = P(X ≤ h(y)) = F_X(h(y))`. (Definition of `F_X`.)
4. Differentiate with respect to `y`: `p_Y(y) = p_X(h(y)) × h′(y)`. (Chain rule; `F_X′ = p_X` where `p_X` is continuous.)
5. `h′(y) > 0` for an increasing map, so `h′(y) = |h′(y)|`. (Sign of the slope.)

Decreasing `g`:

1. `g(X) ≤ y` holds exactly when `X ≥ h(y)`. (A decreasing function reverses the direction.)
2. `F_Y(y) = P(X ≥ h(y)) = 1 − F_X(h(y))`. (Complement rule; single points have probability zero under a density.)
3. Differentiate: `p_Y(y) = −p_X(h(y)) × h′(y)`. (Chain rule.)
4. `h′(y) < 0`, so `−h′(y) = |h′(y)|`. (Sign of the slope.)

Both cases: `p_Y(y) = p_X(h(y)) |h′(y)|`. Replacing `h′(y)` by `1/g′(h(y))` gives the second form. The original text adds a caution that the layer keeps: differentiating a CDF shows what the density must be where it is continuous; the statement that this function really integrates to the right interval probabilities is the substitution theorem of lesson 044.

Now two small examples, one increasing and one decreasing, both starting from `X ~ Uniform(0, 1)`, so `p_X = 1` on `(0, 1)`.

Example A, increasing: `Y = exp(X)`.

1. Range: `exp(0) = 1` and `exp(1) = e ≈ 2.718`. `Y` lives on `(1, e)`. (Images of the endpoints; `exp` is increasing.)
2. Inverse: `y = exp(x)` gives `x = ln y`. So `h(y) = ln y`. (Logarithm undoes the exponential.)
3. Slope of the inverse: `h′(y) = 1/y`. (Derivative of the logarithm, lesson 041.)
4. `p_X(h(y)) = 1`, because `ln y` is in `(0, 1)` when `y` is in `(1, e)`. (Density of the uniform law.)
5. `p_Y(y) = 1 × |1/y| = 1/y` on `(1, e)`. (The rule.)

Check by a different route: the total area must be one. `∫ from 1 to e of 1/y dy = ln e − ln 1 = 1 − 0 = 1`. It is. Check the CDF too: `F_Y(y) = P(exp(X) ≤ y) = P(X ≤ ln y) = ln y`, whose derivative is `1/y`.

Example B, decreasing: `W = 1/(1 + X)`.

1. Range: at `x = 0`, `w = 1`; at `x = 1`, `w = 1/2`. The order flips. `W` lives on `(1/2, 1)`. (Images of the endpoints; the map is decreasing.)
2. Inverse: `w = 1/(1 + x)` gives `1 + x = 1/w`, so `x = 1/w − 1`. `h(w) = 1/w − 1`. (Take reciprocals; subtract 1.)
3. Slope of the inverse: `h′(w) = −1/w²`. (Derivative of `1/w`, lesson 041.) It is negative.
4. `p_W(w) = 1 × |−1/w²| = 1/w²` on `(1/2, 1)`. (The rule, with the absolute value.)

Check: `∫ from 1/2 to 1 of 1/w² dw = [−1/w] from 1/2 to 1 = −1 − (−2) = 1`. The area is one. Without the absolute value the "density" would be `−1/w²`, negative everywhere.

**In Python, line by line.** The check is a histogram. For each bin the snippet prints the histogram's height (share of draws in the bin, divided by the bin's width) beside the model's average height over the bin (the model's probability of the bin, from the CDF, divided by the width). If the derived density is right, the two columns agree up to sampling noise.

<!-- run:057-12 -->
```python
import math
import numpy as np

rng = np.random.default_rng(57)
x = rng.random(200_000)

y = np.exp(x)
print("Y = exp(X): min", round(float(y.min()), 4), " max", round(float(y.max()), 4), " e =", round(math.e, 4))
edges = np.linspace(1.0, math.e, 6)
counts, _ = np.histogram(y, bins=edges)
for k in range(5):
    left, right = float(edges[k]), float(edges[k + 1])
    height = counts[k] / len(y) / (right - left)
    model = (math.log(right) - math.log(left)) / (right - left)
    bracket = "]" if k == len(edges) - 2 else ")"
    print(f"  [{left:.3f}, {right:.3f}{bracket}  histogram height {height:.4f}  model average height {model:.4f}")

w = 1 / (1 + x)
print("W = 1 / (1 + X): min", round(float(w.min()), 4), " max", round(float(w.max()), 4))
edges = np.linspace(0.5, 1.0, 6)
counts, _ = np.histogram(w, bins=edges)
for k in range(5):
    left, right = float(edges[k]), float(edges[k + 1])
    height = counts[k] / len(w) / (right - left)
    model = ((2 - 1 / right) - (2 - 1 / left)) / (right - left)
    centre = (left + right) / 2
    bracket = "]" if k == len(edges) - 2 else ")"
    print(f"  [{left:.1f}, {right:.1f}{bracket}  histogram height {height:.4f}  model average height {model:.4f}  signed formula {-1 / centre ** 2:.4f}")
```
<!-- out:057-12 -->
```text
Y = exp(X): min 1.0  max 2.7183  e = 2.7183
  [1.000, 1.344)  histogram height 0.8582  model average height 0.8596
  [1.344, 1.687)  histogram height 0.6592  model average height 0.6627
  [1.687, 2.031)  histogram height 0.5397  model average height 0.5394
  [2.031, 2.375)  histogram height 0.4573  model average height 0.4549
  [2.375, 2.718]  histogram height 0.3954  model average height 0.3933
W = 1 / (1 + X): min 0.5  max 1.0
  [0.5, 0.6)  histogram height 3.3517  model average height 3.3333  signed formula -3.3058
  [0.6, 0.7)  histogram height 2.3770  model average height 2.3810  signed formula -2.3669
  [0.7, 0.8)  histogram height 1.7764  model average height 1.7857  signed formula -1.7778
  [0.8, 0.9)  histogram height 1.3887  model average height 1.3889  signed formula -1.3841
  [0.9, 1.0]  histogram height 1.1063  model average height 1.1111  signed formula -1.1080
```

Line by line:

- `x = rng.random(200_000)` draws 200,000 uniform values in `[0, 1)` into an array.
- `y = np.exp(x)` applies the exponential to every entry. The smallest and largest values are `1.0` and `2.7183`: the predicted support `(1, e)`.
- `edges = np.linspace(1.0, math.e, 6)` gives six equally spaced edges, so five bins. `np.histogram(y, bins=edges)` counts the draws in each bin.
- `height = counts[k] / len(y) / (right - left)` is the share in bin `k` divided by the bin's width. `model` is `(ln(right) − ln(left))/(right − left)`: the model CDF `ln y` at the two edges, subtracted, divided by the width.
- The bins are printed with NumPy's endpoint convention, `[left, right)` except the last, as explained after snippet 057-10. The two columns differ by at most `0.0035` in every row: `0.8582` against `0.8596`, down to `0.3954` against `0.3933`. The density falls like `1/y`.
- `w = 1 / (1 + x)` is Example B. Its values run from `0.5` to `1.0`. The model column uses the CDF `F_W(w) = 2 − 1/w`. (From the decreasing case: `F_W(w) = 1 − F_X(h(w)) = 1 − (1/w − 1) = 2 − 1/w`.)
- The rows agree again: `3.3517` against `3.3333`, down to `1.1063` against `1.1111`. The last column prints the formula without the absolute value at the bin centre: negative numbers, which no histogram height can be.

#### Idea 2: making exponential draws from uniform draws (the inverse-CDF method)

**Say it aloud.** Read `Y = −ln(1−U)/λ` as "Y equals minus the natural log of the quantity one minus U, divided by lambda". By meaning: "feed a uniform number through the inverse of the exponential CDF". Read `P(Y≤y) = P(U≤1−exp(−λy)) = 1−exp(−λy)` as "the probability that Y is at most y equals the probability that U is at most one minus e to the minus lambda y, which equals that same number".

**How to think about it.** For `U` uniform on `(0, 1)`, `P(U ≤ t) = t` for any `t` between 0 and 1: the CDF of the uniform law is the identity there. So if an event about `Y` can be rewritten as "`U ≤` something between 0 and 1", its probability is that something. The construction is designed so that the "something" is the CDF you want.

**By hand, every step.** Show `Y = −ln(1 − U)/λ` has CDF `1 − exp(−λy)` for `y ≥ 0`.

1. `Y ≤ y` means `−ln(1 − U)/λ ≤ y`. (Definition of `Y`.)
2. Multiply both sides by `λ`: `−ln(1 − U) ≤ λy`. (`λ > 0`, so the direction is kept.)
3. Multiply both sides by `−1`: `ln(1 − U) ≥ −λy`. (Multiplying by a negative number reverses the direction.)
4. Apply `exp` to both sides: `1 − U ≥ exp(−λy)`. (`exp` is increasing, so the direction is kept; `exp(ln(1 − U)) = 1 − U` because `1 − U > 0`.)
5. Subtract 1 from both sides: `−U ≥ exp(−λy) − 1`. (Direction kept.)
6. Multiply by `−1`: `U ≤ 1 − exp(−λy)`. (Direction reversed.)
7. For `y ≥ 0` the number `1 − exp(−λy)` lies in `[0, 1)`, so `P(U ≤ 1 − exp(−λy)) = 1 − exp(−λy)`. (CDF of the uniform law.)

That is the exponential CDF. Every step is reversible, so the two events are the same event. With numbers: `λ = 2` and `U = 3/4` give `Y = −ln(1/4)/2 = ln(4)/2 = ln 2 ≈ 0.6931`, the first answer to exercise 9. (`−ln(1/4) = ln 4` and `ln 4 = 2 ln 2`.)

Check by a different route: the change-of-variables rule. `g(u) = −ln(1 − u)/λ` is increasing; its inverse is `h(y) = 1 − exp(−λy)`, with `h′(y) = λ exp(−λy)`. With `p_U = 1`: `p_Y(y) = 1 × λ exp(−λy)`. The exponential density. The two routes agree.

**In Python, line by line.**

<!-- run:057-11 -->
```python
import math
import numpy as np

rate = 2.0
rng = np.random.default_rng(57)
u = rng.random(200_000)
y = -np.log(1 - u) / rate
print(f"u: smallest {u.min():.8f}   largest {u.max():.8f}")
print("y: mean", round(float(y.mean()), 4), " model 1 / rate =", 1 / rate)
print("y: variance", round(float(y.var()), 4), " model 1 / rate ** 2 =", 1 / rate ** 2)

edges = np.linspace(0.0, 2.0, 9)
counts, _ = np.histogram(y, bins=edges)
for k in range(8):
    left, right = float(edges[k]), float(edges[k + 1])
    height = counts[k] / len(y) / (right - left)
    cell = math.exp(-rate * left) - math.exp(-rate * right)
    centre = (left + right) / 2
    bracket = "]" if k == len(edges) - 2 else ")"
    print(f"[{left:.2f}, {right:.2f}{bracket}  histogram height {height:.4f}  model average height {cell / (right - left):.4f}  density at centre {rate * math.exp(-rate * centre):.4f}")
print("U = 3/4 maps to", round(-math.log(1 - 0.75) / rate, 6), " and ln 2 =", round(math.log(2), 6))
```
<!-- out:057-11 -->
```text
u: smallest 0.00000034   largest 0.99999799
y: mean 0.5017  model 1 / rate = 0.5
y: variance 0.2512  model 1 / rate ** 2 = 0.25
[0.00, 0.25)  histogram height 1.5683  model average height 1.5739  density at centre 1.5576
[0.25, 0.50)  histogram height 0.9533  model average height 0.9546  density at centre 0.9447
[0.50, 0.75)  histogram height 0.5785  model average height 0.5790  density at centre 0.5730
[0.75, 1.00)  histogram height 0.3556  model average height 0.3512  density at centre 0.3475
[1.00, 1.25)  histogram height 0.2137  model average height 0.2130  density at centre 0.2108
[1.25, 1.50)  histogram height 0.1304  model average height 0.1292  density at centre 0.1279
[1.50, 1.75)  histogram height 0.0781  model average height 0.0784  density at centre 0.0775
[1.75, 2.00]  histogram height 0.0479  model average height 0.0475  density at centre 0.0470
U = 3/4 maps to 0.693147  and ln 2 = 0.693147
```

Line by line:

- `u = rng.random(200_000)` are the uniform draws; the smallest is `0.00000034` and the largest `0.99999799`. None is exactly 1.
- `y = -np.log(1 - u) / rate` applies the map to every entry. `np.log` is the natural logarithm, entry by entry.
- The sample mean `0.5017` and sample variance `0.2512` are near the exponential values `1/2` and `1/4` for rate 2.
- The loop over eight bins of width `0.25` prints three columns. The histogram height and the model's average height differ by at most `0.0056` in every row (the largest gaps are `0.0056` in the first row and `0.0044` in the fourth): `1.5683` and `1.5739`, `0.9533` and `0.9546`, down to `0.0479` and `0.0475`. That is not "agreement to two decimals" in the rounding sense: the fourth row rounds to `0.36` and `0.35`. Gaps of this size are the sampling noise to expect from 200,000 draws (lesson 058 makes that statement precise).
- The third column is the density formula at the centre of the bin. It is slightly lower than the model's average over the bin (`1.5576` against `1.5739` in the first row), because the density curves upward and its average over a bin exceeds its value at the centre. A histogram estimates the average over each bin, not the value at a point. The right comparison for a histogram is the CDF difference divided by the width.
- The last line confirms `U = 3/4` maps to `ln 2`.

**Picture.** Read the three panels left to right. Panel 1: the histogram of the uniform draws is flat at height 1. Panel 2 is the map `y = −ln(1 − u)/2`. Two strips of `u` are marked, each of width `0.1`, so each has probability `0.1`. The strip from `0.1` to `0.2` (diagonal hatching) lands on a `y`-interval of width `0.059`. The strip from `0.8` to `0.9` (dots) lands on a `y`-interval of width `0.347`, six times wider, because the curve is steeper there. Panel 3: the histogram of `y`. Where the same probability is packed into a narrow `y`-interval the histogram is tall; where it is spread over a wide one the histogram is low. The dashed curve is the predicted density `2 exp(−2y)`. Check the two strips: `0.1/0.059 ≈ 1.7` and `0.1/0.347 ≈ 0.29`, the heights of the curve near `y = 0.08` and `y = 0.98`. Conclude: the derivative in the rule is the bookkeeping for how the map changes widths.

![Three panels: a flat histogram of uniform draws; the map from u to y with two equal-width strips of u landing on y-intervals of widths 0.059 and 0.347; and the histogram of y following the density 2 times e to the minus 2y](../../figures/057_change_of_variables.png)

**Common mistake.** Two of them. First, leaving out the derivative factor: writing `p_Y(y) = p_X(h(y))`. For Example A that gives height 1 on `(1, e)`, whose area is `e − 1 ≈ 1.718`, not 1. Notice it by integrating the result. Second, feeding the map an input outside its domain. The construction excludes `U = 1`; code must respect that:

<!-- run:057-17 -->
```python
import math

for u in [0.75, 1 - 2 ** -53, 1.0]:
    try:
        y = -math.log(1 - u) / 2
        print("u =", repr(u), " y =", round(y, 6))
    except ValueError as e:
        print("u =", repr(u), " ", type(e).__name__ + ":", e)
```
<!-- out:057-17 -->
```text
u = 0.75  y = 0.693147
u = 0.9999999999999999  y = 18.3684
u = 1.0   ValueError: math domain error
```

- `try:` starts a block whose errors are caught by the `except` clause below it. `ValueError` is the exception that `math.log` raises for an input that is not positive.
- For `u = 0.75` the result is `0.693147`, which is `ln 2`.
- `1 - 2 ** -53` is the largest float below 1. It gives `18.3684`: with this formula and rate 2 no draw can exceed about `18.37`, because the uniform generator cannot return a value closer to 1. The model allows every positive value; the program has a largest output.
- For `u = 1.0` the logarithm of zero is requested and Python raises `ValueError: math domain error`. Python's `random.random()` and NumPy's `rng.random()` return values in `[0.0, 1.0)`, so `1 − u` is never zero with them. Writing `−ln(u)` instead would have the same law and could be given `u = 0.0`. The original text's warning applies: the mathematical statement is about an ideal uniform variable, and an implementation needs its own input contract.

**Why a researcher cares.** A generative model that transforms simple noise into data is a change of variables. A normalising flow is an invertible, differentiable network `x = f(z)`; its training objective is the log-density of the data, computed as the log-density of the noise minus the logarithm of the absolute derivative (in several dimensions, of the absolute Jacobian determinant, the local area or volume scale factor). That is this section's rule in its second form with logarithms taken: `ln p_Y(y) = ln p_X(h(y)) − ln |g′(h(y))|`. The main tutorial's [NN foundations 3, section 16, "Normalizing flows: probability mass survives a coordinate change"](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#flows) is the multi-dimensional version. Its hand example is the affine map `x = 2z + 1`, with the remark that forgetting the division by 2 "produces a function integrating to two rather than one". The inverse-CDF method is how samplers are built from uniform numbers, including the token sampler in [Math 4, item 21](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#sampling). A researcher who drops the derivative term trains a model whose reported likelihood is not a likelihood: the "density" does not integrate to one, and comparisons with other models are meaningless.

**How to think about it.** The **Jacobian matrix** collects the derivatives of each output with respect to each input ([lesson 045](../05_calculus/045_multivariable_derivatives_and_jacobians.md)). For a map with the same number of inputs and outputs, that matrix is square. Its **determinant** is the signed volume factor of the local linear map ([lesson 026](../03_linear_algebra/026_determinants_and_eigenvalues.md)); its absolute value is the nonnegative factor. In one dimension the matrix has one entry, `g′(x)`, so this reduces to `|g′(x)|`. In two dimensions, `(x₁, x₂) ↦ (2x₁, 3x₂)` has Jacobian `[[2, 0], [0, 3]]`: widths double and triple, so areas multiply by `2 × 3 = 6`, its determinant. A density must divide by 6 at the corresponding point to preserve probability. The linked tutorial develops the full multivariable theorem; this lesson proves only the one-dimensional rule.

## Many-to-one maps require all contributing branches

Let X~Uniform(−1,1) and Y=X². Squaring is not one-to-one on the support, so choosing just the positive inverse root loses outcomes. Work from the event instead. For 0≤y≤1,

```text
F_Y(y)=P(−√y≤X≤√y)=2√y/2=√y.
```

The CDF is zero below zero and one above one. Differentiating on 0<y<1 gives p_Y(y)=1/(2√y). This density is unbounded as y approaches zero, but its improper integral from zero to one is one. There is no atom at zero because the CDF is continuous there.

One can recover the same density by adding the two branch contributions. Each inverse ±√y has absolute derivative 1/(2√y), and each original density value is 1/2. Adding both gives 1/(2√y). Keeping only one branch would yield a function integrating to 1/2 and therefore fail normalization.

The moments provide another consistency check:

```text
E[Y] = ∫₀¹ y/(2√y) dy = 1/3,
E[Y²] = ∫₀¹ y²/(2√y) dy = 1/5,
Var(Y)=1/5−1/9=4/45.
```

They also equal E[X²] and E[X⁴] computed from the original uniform density. A high density near zero means short intervals there carry relatively large probability per unit length. It still does not mean that zero itself has positive probability.

### Step by step: when two inputs give the same output

Squaring sends `x` and `−x` to the same value. The monotone rule assumed one pre-image for each `y`. Here there are two, and both carry probability.

**Say it aloud.** Read `F_Y(y) = P(−√y≤X≤√y) = 2√y/2 = √y` as "F sub Y of y equals the probability that X lies between minus root y and root y, which is two root y over two, which is root y". Read `p_Y(y) = 1/(2√y)` as "p sub Y of y equals one over two root y". By meaning: "the density of the square is large near zero, because squaring squeezes the numbers near zero together".

**How to think about it.**

1. *Is the map one-to-one on the support?* Ask this before using any formula. `x²` on `(−1, 1)` is not: `(−0.3)² = (0.3)² = 0.09`.
2. *If not, what is safe?* The event method. Write the event `{Y ≤ y}` as a set of `x`-values, whatever shape that set has, and take its probability under the law of `X`.
3. *What is a "branch"?* A piece of the domain on which the map is monotone. `x²` has two on `(−1, 1)`: the negative `x` (decreasing) and the positive `x` (increasing). Each branch has its own inverse, `−√y` and `+√y`.
4. *How do the branches combine?* A short interval of `y` is reached from one short interval of `x` on each branch. These `x`-intervals do not overlap, so their probabilities add. The density of `Y` is the sum of the monotone-rule terms, one for each branch.
5. *What check catches a lost branch?* Normalisation: the result must integrate to one.

**By hand, every step.** `X ~ Uniform(−1, 1)`, so `p_X = 1/2` on `(−1, 1)`; `Y = X²`.

Event route:

1. Range of `Y`: squares of numbers in `(−1, 1)` lie in `[0, 1)`. For `y < 0`, `F_Y(y) = 0`; for `y ≥ 1`, `F_Y(y) = 1`. (A square is never negative; it is below 1 when `|x| < 1`.)
2. For `0 ≤ y < 1`: `X² ≤ y` holds exactly when `|X| ≤ √y`, which is `−√y ≤ X ≤ √y`. (Take square roots of both sides; `√(x²) = |x|`.)
3. The interval from `−√y` to `√y` has length `√y − (−√y) = 2√y`, and it lies inside `(−1, 1)` because `√y < 1`. (Subtract the ends.)
4. Its probability is height times length: `(1/2) × 2√y = √y`. So `F_Y(y) = √y`. (Uniform density.)
5. Differentiate for `0 < y < 1`: write `√y = y^(1/2)`; its derivative is `(1/2) y^(−1/2) = 1/(2√y)`. So `p_Y(y) = 1/(2√y)`. (Power rule, lesson 041.)

Branch route, as a check:

1. Positive branch: `h₊(y) = √y`, `h₊′(y) = 1/(2√y)`, `p_X(h₊(y)) = 1/2`. Term: `(1/2) × 1/(2√y) = 1/(4√y)`. (Monotone rule on the branch `x > 0`.)
2. Negative branch: `h₋(y) = −√y`, `h₋′(y) = −1/(2√y)`, absolute value `1/(2√y)`, `p_X = 1/2`. Term: `1/(4√y)`. (Monotone rule on the branch `x < 0`.)
3. Sum: `1/(4√y) + 1/(4√y) = 2/(4√y) = 1/(2√y)`. (Add the branches.)

The two routes agree. Normalisation, as an improper integral because the density is unbounded at 0:

1. `∫ from ε to 1 of 1/(2√y) dy = [√y] from ε to 1 = 1 − √ε`. (An antiderivative of `1/(2√y)` is `√y`, by step 5 of the event route.)
2. As `ε` shrinks to zero, `√ε` shrinks to zero and the area tends to `1`. (Limit.)
3. One branch alone would give `(1 − √ε)/2`, tending to `1/2`. (Half of the integrand.)

Moments, as a further check:

1. `E[Y] = ∫ from 0 to 1 of y × 1/(2√y) dy = ∫ from 0 to 1 of (√y)/2 dy`. (`y/√y = √y`.)
2. An antiderivative of `y^(1/2)` is `(2/3) y^(3/2)`. So the integral is `(1/2)(2/3)(1 − 0) = 1/3`. (Power rule for antiderivatives.)
3. By the other route, with no density of `Y` at all: `E[X²] = ∫ from −1 to 1 of x² (1/2) dx = (1/2)[x³/3] from −1 to 1 = (1/2)(1/3 + 1/3) = 1/3`. (Expectation of a function of `X` under the density of `X`.)
4. `E[Y²] = ∫ from 0 to 1 of y²/(2√y) dy = (1/2) ∫ y^(3/2) dy = (1/2)(2/5) = 1/5`. `Var(Y) = 1/5 − (1/3)² = 1/5 − 1/9 = 9/45 − 5/45 = 4/45`. (Common denominator 45.)

`P(Y ≤ 1/4) = F_Y(1/4) = √(1/4) = 1/2`: half of the probability of `Y` lies in the first quarter of its range.

**In Python, line by line.**

<!-- run:057-13 -->
```python
import math
import numpy as np

rng = np.random.default_rng(57)
x = rng.uniform(-1.0, 1.0, 200_000)
y = x ** 2
print("share of x below zero:", round(float(np.mean(x < 0)), 4))
print("P(Y <= 1/4) simulated:", round(float(np.mean(y <= 0.25)), 4), " model sqrt(1/4) =", math.sqrt(0.25))

edges = np.array([0.0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.49, 1.0])
counts, _ = np.histogram(y, bins=edges)
for k in range(len(edges) - 1):
    left, right = float(edges[k]), float(edges[k + 1])
    height = counts[k] / len(y) / (right - left)
    both = (math.sqrt(right) - math.sqrt(left)) / (right - left)
    bracket = "]" if k == len(edges) - 2 else ")"
    print(f"[{left:.2f}, {right:.2f}{bracket}  histogram height {height:7.4f}  two branches {both:7.4f}  one branch {both / 2:7.4f}")

for cut in [0.01, 0.0001, 0.00000001]:
    print(f"area under 1 / (2 * sqrt(y)) from {cut} to 1: {1 - math.sqrt(cut):.4f}   one branch only: {(1 - math.sqrt(cut)) / 2:.4f}")
print("E[Y] simulated:", round(float(y.mean()), 4), " model 1/3;  Var(Y) simulated:", round(float(y.var()), 4), " model 4/45 =", round(4 / 45, 4))
print("share of y exactly 0:", float(np.mean(y == 0.0)))
```
<!-- out:057-13 -->
```text
share of x below zero: 0.4984
P(Y <= 1/4) simulated: 0.4989  model sqrt(1/4) = 0.5
[0.00, 0.01)  histogram height  9.9430  two branches 10.0000  one branch  5.0000
[0.01, 0.04)  histogram height  3.3580  two branches  3.3333  one branch  1.6667
[0.04, 0.09)  histogram height  1.9757  two branches  2.0000  one branch  1.0000
[0.09, 0.16)  histogram height  1.4287  two branches  1.4286  one branch  0.7143
[0.16, 0.25)  histogram height  1.1101  two branches  1.1111  one branch  0.5556
[0.25, 0.49)  histogram height  0.8351  two branches  0.8333  one branch  0.4167
[0.49, 1.00]  histogram height  0.5896  two branches  0.5882  one branch  0.2941
area under 1 / (2 * sqrt(y)) from 0.01 to 1: 0.9000   one branch only: 0.4500
area under 1 / (2 * sqrt(y)) from 0.0001 to 1: 0.9900   one branch only: 0.4950
area under 1 / (2 * sqrt(y)) from 1e-08 to 1: 0.9999   one branch only: 0.5000
E[Y] simulated: 0.3338  model 1/3;  Var(Y) simulated: 0.0887  model 4/45 = 0.0889
share of y exactly 0: 0.0
```

Line by line:

- `x = rng.uniform(-1.0, 1.0, 200_000)` draws from `Uniform(−1, 1)`; `y = x ** 2` squares every entry. About half of the `x`-values are negative (`0.4984`); their squares land on the same `y`-values as the positive half.
- `np.mean(y <= 0.25)` is the share of squares at or below `1/4`: `0.4989`, near the model's `0.5`.
- `edges` is an array of unequal bin edges, narrow near zero where the density is steep. `np.histogram` accepts unequal bins.
- In the loop, `both` is the two-branch model's average height over the bin, `(√right − √left)/(right − left)`, and `both / 2` is what one branch alone predicts.
- The histogram matches the two-branch column in every row (`9.9430` against `10.0000`, `3.3580` against `3.3333`, …, `0.5896` against `0.5882`) and is twice the one-branch column.
- The loop over `cut` prints the truncated area `1 − √ε`: `0.9000`, `0.9900`, `0.9999`. It approaches 1. The one-branch area approaches `0.5`.
- The simulated mean `0.3338` and variance `0.0887` are near `1/3` and `4/45 ≈ 0.0889`.
- The last line counts squares that are exactly zero: the share is `0.0`. A density of 10 and more near zero does not put any probability on zero itself.

**Picture.** Left panel: the parabola `y = x²`. The grey horizontal band is one strip of `y`-values, from `0.36` to `0.46`. Follow it to the curve: it meets the parabola twice. The two hatched columns below show the two intervals of `x` that land in the strip, one on the negative branch (dots) and one on the positive branch (diagonal lines). Right panel: the histogram of `Y`, with two curves. The dashed curve `1/(2√y)` counts both columns and runs along the tops of the bars. The dotted curve `1/(4√y)` counts one column and runs at half the height. Conclude: for a many-to-one map, find every interval of `x` that feeds the same interval of `y`, and add.

![Left: the parabola y equals x squared with one horizontal strip of y reached from two separate intervals of x. Right: the histogram of Y equals X squared following the two-branch curve, with the one-branch curve at half the height](../../figures/057_two_branches.png)

**Common mistake.** Applying the monotone formula with only the positive root: "`h(y) = √y`, so `p_Y(y) = (1/2) × 1/(2√y) = 1/(4√y)`". The run prints what that predicts (the one-branch column) and what the data do (twice as much). Its area is `1/2`. Notice the mistake by the normalisation check. The repair is not to multiply by 2 until the area is right: the original text insists, correctly, that you identify which outcomes were lost. Here they are the negative `x`. In another problem the two branches may carry different densities, and "double it" would be wrong.

**Why a researcher cares.** Squares are everywhere in machine learning: squared errors, squared gradient norms, variances. The distribution of a squared quantity is piled up near zero even when the quantity itself is spread evenly, as the histogram shows. A plot of per-example squared errors therefore looks heavily skewed without any outlier being present, and a mean of squares is dominated by the larger values. The same many-to-one reasoning applies to any activation that is not one-to-one: the absolute value, and the `relu` function of lesson 008, which sends every negative input to the single output 0 and so creates a point mass. The next section treats that case.

## Atoms and densities can coexist

A **point mass**, or atom at a real location, means P(Z=z)>0. For a mixed model, let Z equal zero with probability w, where 0<w<1, and otherwise have a uniform law on (0,1). This specifies a finite mixture: conditional laws are combined with their declared weights. Its CDF is

```text
F_Z(z)=0                         for z<0,
F_Z(z)=w+(1−w)z                 for 0≤z≤1,
F_Z(z)=1                         for z>1.
```

The jump at zero is w. Differentiating away from that point gives density height 1−w on (0,1), whose integral is only 1−w. The missing mass cannot be repaired by assigning a huge finite height at the single point zero: changing one value leaves the integral unchanged.

Describe this law by its atom plus its continuous part, or by its complete CDF. The ordinary density-only expectation formula omitting the atom would be incomplete for a general function g. The correct mixture expectation, when integrable, is w g(0)+(1−w)∫₀¹g(z)dz. For g(z)=z the atom contributes zero, giving E[Z]=(1−w)/2. That numerical coincidence does not make the point mass disappear.

### Step by step: a law with a point mass and a density together

Some variables are exactly equal to one value with positive probability and spread continuously otherwise. A density alone cannot describe them. The CDF can.

**Say it aloud.** Read `P(Z=z) > 0` as "the probability that Z equals z is positive": `Z` has a **point mass**, also called an **atom**, at `z`. Read `F_Z(z) = w + (1−w)z for 0≤z≤1` as "F sub Z of z equals w plus the quantity one minus w, times z, for z from zero to one". By meaning: "the CDF starts at height w at zero, because the atom is already counted there, and then climbs in a straight line to one". Read `w g(0) + (1−w)∫₀¹g(z)dz` as "w times g of zero, plus one minus w times the integral from zero to one of g of z, d z": the atom's contribution plus the continuous part's contribution.

**How to think about it.**

1. *What kind of object is this law?* A **mixture**: with probability `w` the variable is the constant 0; with probability `1 − w` it is drawn from `Uniform(0, 1)`. Lesson 052's law of total probability combines the two cases.
2. *How does the CDF show an atom?* As a jump. Lesson 053 proved `P(Z = z) = F(z) − F(z−)`: the mass at a point is the height of the CDF's jump there. A CDF that comes from a density has no jumps.
3. *What does differentiating the CDF find?* The slope between jumps: the density of the continuous part. It cannot see the jump, because a derivative at a point does not record how far the function leapt at another point.
4. *What is the area under that density?* Less than one. The shortfall is the total mass of the atoms.
5. *Why can a tall narrow spike not stand in for the atom?* Changing a density at one point changes no integral (lesson 043). A spike of finite height and zero width has area zero.
6. *What is the smallest example in machine learning?* The function `relu(x) = max(0, x)` from lesson 008, applied to a variable with a density that is symmetric about zero (its value at `−x` equals its value at `x`): every negative input becomes exactly 0, and the negative inputs carry probability one half.

**By hand, every step.** Exercise 8: `w = 1/3`.

1. `P(Z = 0) = w = 1/3`. (The atom's mass, by the definition of the mixture.)
2. For `0 ≤ z ≤ 1`: `F(z) = P(Z ≤ z) = P(atom) × 1 + P(continuous part) × P(Uniform ≤ z) = 1/3 + (2/3) z`. (Total probability: given the atom, `Z = 0 ≤ z` for certain; given the continuous part, the uniform CDF is `z`.)
3. Jump at zero: immediately below zero `F` is `0`; at zero `F(0) = 1/3 + 0 = 1/3`. The jump is `1/3 − 0 = 1/3`, equal to `P(Z = 0)`. (Jump formula, lesson 053.)
4. `F(1/2) = 1/3 + (2/3)(1/2) = 1/3 + 1/3 = 2/3`. (Substitute.)
5. `P(0 < Z ≤ 1/2) = F(1/2) − F(0) = 2/3 − 1/3 = 1/3`. (Subtract CDF values. The left end is excluded, so the atom is not counted.)
6. `P(0 ≤ Z ≤ 1/2) = P(Z = 0) + P(0 < Z ≤ 1/2) = 1/3 + 1/3 = 2/3`. (Including the endpoint adds the atom. Endpoints matter again.)
7. Density of the continuous part: the slope of `F` on `(0, 1)` is `2/3`. Its area is `(2/3) × 1 = 2/3`, not 1. (Differentiate between the jumps.)
8. `E[Z] = w × 0 + (1 − w) × ∫ from 0 to 1 of z dz = 0 + (2/3)(1/2) = 1/3`. (Mixture expectation; the mean of `Uniform(0, 1)` is `1/2`.)

Check by a different route, and see why the atom cannot be ignored: take `g(z) = z² + 1`. With the atom: `w × g(0) + (1 − w) × ∫ from 0 to 1 of (z² + 1) dz = (1/3)(1) + (2/3)(1/3 + 1) = 1/3 + (2/3)(4/3) = 3/9 + 8/9 = 11/9`. Using the density part alone: `8/9`. The two differ by `1/3`, the atom's mass times `g(0) = 1`. For `g(z) = z` the atom contributed `0` only because `g(0) = 0`; the original text calls that a numerical coincidence.

**In Python, line by line.**

<!-- run:057-14 -->
```python
import random
from fractions import Fraction

w = Fraction(1, 3)

def cdf(z):
    if z < 0:
        return Fraction(0)
    if z <= 1:
        return w + (1 - w) * z
    return Fraction(1)

tiny = Fraction(1, 1000000)
print("F slightly below 0:", cdf(-tiny), "  F at 0:", cdf(Fraction(0)), "  jump:", cdf(Fraction(0)) - cdf(-tiny))
print("F slightly below 1/2:", cdf(Fraction(1, 2) - tiny), "  F at 1/2:", cdf(Fraction(1, 2)))
print("P(0 < Z <= 1/2) = F(1/2) - F(0) =", cdf(Fraction(1, 2)) - cdf(Fraction(0)))
print("area under the density part alone:", (1 - w) * 1)
print("E[Z] = w * 0 + (1 - w) * 1/2 =", w * 0 + (1 - w) * Fraction(1, 2))
print("E[Z^2 + 1] with the atom:", w * 1 + (1 - w) * (Fraction(1, 3) + 1), "  density part only:", (1 - w) * (Fraction(1, 3) + 1))

random.seed(57)
draws = [0.0 if random.random() < 1 / 3 else random.random() for _ in range(300_000)]
print("share of draws exactly 0:", round(sum(1 for z in draws if z == 0.0) / len(draws), 4))
print("share of draws exactly 0.5:", sum(1 for z in draws if z == 0.5) / len(draws))
print("simulated E[Z]:", round(sum(draws) / len(draws), 4), "  simulated E[Z^2 + 1]:", round(sum(z * z + 1 for z in draws) / len(draws), 4))
```
<!-- out:057-14 -->
```text
F slightly below 0: 0   F at 0: 1/3   jump: 1/3
F slightly below 1/2: 333333/500000   F at 1/2: 2/3
P(0 < Z <= 1/2) = F(1/2) - F(0) = 1/3
area under the density part alone: 2/3
E[Z] = w * 0 + (1 - w) * 1/2 = 1/3
E[Z^2 + 1] with the atom: 11/9   density part only: 8/9
share of draws exactly 0: 0.3329
share of draws exactly 0.5: 0.0
simulated E[Z]: 0.3338   simulated E[Z^2 + 1]: 1.2226
```

Line by line:

- `cdf(z)` has three branches, as in the original text. With `w = 1/3` the middle branch is `1/3 + (2/3) z`.
- `tiny = Fraction(1, 1000000)` is a small positive number used to look slightly to the left of a point.
- The first `print`: slightly below 0 the CDF is `0`; at 0 it is `1/3`. The jump is `1/3`.
- The second `print` does the same at `1/2`: slightly below, `333333/500000 = 0.666666`; at the point, `2/3`. No jump: the two values differ by a tiny amount that shrinks with `tiny`.
- The next four lines print the hand results: `1/3`, the density part's area `2/3`, the mean `1/3`, and the two versions of `E[Z² + 1]`: `11/9` with the atom and `8/9` without.
- `draws = [0.0 if random.random() < 1 / 3 else random.random() for _ in range(300_000)]` simulates the mixture: a first uniform number decides which case applies; in the continuous case a second uniform number is the value.
- The share of draws exactly equal to `0.0` is `0.3329`, near `1/3`. The share exactly equal to `0.5` is `0.0`. This is the difference between an atom and a point inside a density, seen in data.
- The simulated `E[Z]` is `0.3338` and the simulated `E[Z² + 1]` is `1.2226`, near `11/9 ≈ 1.2222` and far from `8/9 ≈ 0.889`.

Now the machine-learning case. `relu(x) = max(0, x)` keeps positive inputs and replaces negative inputs by 0. Apply it to a standard normal input.

<!-- run:057-15 -->
```python
import math
import numpy as np

rng = np.random.default_rng(57)
z = rng.standard_normal(400_000)
relu = np.maximum(z, 0.0)
print("share of ReLU outputs exactly 0:", round(float(np.mean(relu == 0.0)), 4))
print("share of z exactly 0:", float(np.mean(z == 0.0)))
print("mean of ReLU outputs:", round(float(relu.mean()), 4), " model 1 / sqrt(2 * pi) =", round(1 / math.sqrt(2 * math.pi), 4))
positive = relu[relu > 0]
print("share in (0, 1] among all outputs:", round(float(np.mean((relu > 0) & (relu <= 1))), 4), " model:", round(0.5 * math.erf(1 / math.sqrt(2)), 4))
print("number of positive outputs:", len(positive), "of", len(relu))
```
<!-- out:057-15 -->
```text
share of ReLU outputs exactly 0: 0.4992
share of z exactly 0: 0.0
mean of ReLU outputs: 0.4002  model 1 / sqrt(2 * pi) = 0.3989
share in (0, 1] among all outputs: 0.3419  model: 0.3413
number of positive outputs: 200302 of 400000
```

- `np.maximum(z, 0.0)` takes the larger of each entry and 0: the `relu` function applied to the whole array.
- The share of outputs exactly equal to 0 is `0.4992`. The share of inputs exactly equal to 0 is `0.0`. The input has a density and no atom; the output has an atom of mass one half at 0, created by the many-to-one map.
- The mean of the outputs is `0.4002`; the model value is `1/√(2π) ≈ 0.3989`. (It is `0 × 1/2 + ∫ from 0 to ∞ of z φ(z) dz`, and the integral is `[−φ(z)] from 0 to ∞ = φ(0)`, because the derivative of `−φ(z)` is `z φ(z)`.)
- The share of outputs in `(0, 1]` is `0.3419`, near the model value `0.3413`, half of `0.6827`.
- `(relu > 0) & (relu <= 1)` combines two arrays of `True`/`False` values entry by entry: `&` is NumPy's elementwise "and", and `|` (used in the sigmoid investigation below) is its elementwise "or". Python's own `and` cannot be used here: it asks for one `True` or `False` for the whole array, and NumPy refuses with `ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()`. The parentheses are required because `&` binds more tightly than `>` and `<=`: without them Python reads `relu > 0 & relu <= 1` as `relu > (0 & relu) <= 1`, and NumPy raises `TypeError` because `&` is not defined for float arrays. Say the line: "the mean of: relu greater than zero, and, relu at most one".
- `relu[relu > 0]` selects the positive outputs with a **Boolean mask**: an array of `True`/`False` used as an index. There are 200,302 of them.

**Picture.** Left panel: the CDF of the mixture with `w = 1/3`. Look at `z = 0`: the open dot at height 0 is the limit from the left, the filled dot at height `0.3333` is the value, and the vertical arrow between them is the jump. To the right the CDF is a straight line of slope `0.6667`. Right panel: the same law drawn as two pieces. The hatched rectangle is the density part, with area `0.6667`. The thick vertical arrow at 0 stands for the atom. An arrow is used because the atom has mass and no width; it is not a height on the density axis. Conclude: when a CDF jumps, report the jump as an atom and the slope as a density, and expect the density's area to fall short of one by the jumps' total.

![Left: a CDF that is zero below 0, jumps to one third at 0, and rises linearly to 1 at z equals 1. Right: the same law as an arrow of mass one third at 0 plus a flat density of height two thirds on the interval from 0 to 1](../../figures/057_atom_cdf.png)

**Common mistake.** Computing an expectation from the density part alone. The run shows the size of the error for `g(z) = z² + 1`: `8/9` in place of `11/9`. Notice the mistake by integrating the density first: if the area is `2/3`, one third of the law is missing from the calculation. The repair is to add `P(Z = z₀) × g(z₀)` for each atom. A second mistake is to draw a histogram of such data and read the tall bar at zero as "high density near zero"; a changing bar height alone does not identify an atom. For the square variable above and `0 < w ≤ 1`, the probability in `[0, w]` is `√w`, so its average density is `1/√w`: height 10 for width `0.01`, and height 100 for width `0.0001`, although there is no atom. Look at the bin probability as the width shrinks, or at the model CDF's jump. In the mixture, `P(0 ≤ Z ≤ w) = 1/3 + (2/3)w` for `0 < w ≤ 1`, which tends to the atom's mass `1/3`. For the square variable, the probability tends to zero. A finite histogram can suggest this distinction; the limit or the CDF establishes it.

**Why a researcher cares.** After a `relu`, a large share of a layer's outputs are exactly zero; with an input whose density is symmetric about zero, such as the standard normal input of the run above, the share is one half (the run gives `0.4992`). Symmetry about some other point is not enough: an input uniform on `(1, 3)` is symmetric about 2, is never negative, and a `relu` zeroes none of it. Dropout sets each unit to exactly zero with a chosen probability ([Math 4, item 14, "Bernoulli variables and dropout"](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#bernoulli)). In both cases the distribution of activations is an atom at zero plus a continuous part, and a summary such as "mean activation" mixes the two. Counting the share of exact zeros separately is how "dead" units, which output zero for every input, are found. The main tutorial's [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md) uses the same decomposition when it notes that a `relu` zeroes half of a symmetric input, so that `E[relu(z)²]` is half of `Var(z)`, the reason Kaiming initialisation doubles the weight variance. Read "symmetric" there as "with a density symmetric about zero, and with finite variance". Then the mean is 0, so `Var(z) = E[z²]`; and `relu(z)² = z²` on the positive half and `0` on the negative half, which by the symmetry hold equal shares of `E[z²]`, so `E[relu(z)²] = E[z²]/2 = Var(z)/2`. Without the centring at zero the identity fails: for `z` uniform on `(1, 3)`, `E[relu(z)²] = E[z²] = (1 + 3 + 9)/3 = 13/3`, while `Var(z)/2 = (2²/12)/2 = 1/6`.

## Normalization does not guarantee finite moments

The function p(x)=1/(1+x)² for x≥0 and zero otherwise integrates to one. Its mean integral is ∫₀^∞x/(1+x)²dx. For x≥1, (1+x)²≤4x², so the integrand is at least 1/(4x). Since the logarithmic integral diverges, the mean is +∞.

This is a valid normalized density model with an infinite nonnegative expectation. A finite observed record still has a finite arithmetic average when all its values are finite. That observation does not establish a finite population mean or justify applying a finite-variance theorem. Always check the required moment assumptions before using a formula that depends on them.

### Step by step: area one, mean infinite

A density must have total area one. Nothing in that requirement makes `∫ x p(x) dx` finite. This part works through the original text's example and then watches what an infinite mean does to sample averages.

**Say it aloud.** Read `p(x) = 1/(1+x)²` as "p of x equals one over the quantity one plus x, squared". Read `∫₀^∞ x/(1+x)² dx` as "the integral from zero to infinity of x over the quantity one plus x, squared, d x". Read "the mean is `+∞`" as "the mean integral diverges to plus infinity". Do not say "the mean does not exist" without adding that, for a nonnegative variable, the original text's convention assigns the value `+∞`.

**How to think about it.**

1. *What decides whether an improper integral converges?* How fast the integrand falls for large `x`. Lesson 044 showed `∫ from 1 to ∞ of x^(−p) dx` converges when `p > 1` and diverges when `p ≤ 1`.
2. *How fast does the density fall?* Like `1/x²` (that is `p = 2`): the area converges.
3. *How fast does `x` times the density fall?* Like `x/x² = 1/x` (that is `p = 1`): the mean integral diverges. Multiplying by `x` slowed the decay by one power, and one power was all the margin there was.
4. *What does an infinite mean look like in data?* Every sample has a finite average. But the average does not settle as the sample grows: once in a while a single huge draw arrives and lifts it.
5. *What is it not saying?* It does not say the variable is often huge. The median is 1. Half of all draws are below 1.

**By hand, every step.**

Normalisation:

1. An antiderivative of `(1 + x)^(−2)` is `−(1 + x)^(−1)`. Check: the derivative of `−(1 + x)^(−1)` is `−(−1)(1 + x)^(−2) = (1 + x)^(−2)`. (Power rule and chain rule.)
2. `∫ from 0 to R of (1 + x)^(−2) dx = −1/(1 + R) − (−1/1) = 1 − 1/(1 + R)`. (Evaluate at the ends.)
3. As `R` grows, `1/(1 + R)` shrinks to 0 and the area tends to 1. (Limit.) So `p` is a density.
4. Step 2 is the CDF: `F(t) = 1 − 1/(1 + t)` for `t ≥ 0`, and the survival probability is `P(X > t) = 1/(1 + t)`. (Definitions.) For `t = 9`: `P(X > 9) = 1/10`. For `t = 999`: `1/1000`. One draw in a thousand exceeds 999.
5. Median: `1 − 1/(1 + m) = 1/2` gives `1/(1 + m) = 1/2`, so `1 + m = 2` and `m = 1`. (Solve the equation.)

The mean diverges:

1. For `x ≥ 1`: `1 + x ≤ x + x = 2x`. (Replace the 1 by the larger-or-equal `x`.)
2. Square both positive sides: `(1 + x)² ≤ 4x²`. (Squaring keeps the order of positive numbers.)
3. Take reciprocals, which reverses the order: `1/(1 + x)² ≥ 1/(4x²)`. (Reciprocal of positive numbers.)
4. Multiply by the positive `x`: `x/(1 + x)² ≥ x/(4x²) = 1/(4x)`. (Order kept.)
5. So `∫ from 1 to R of x/(1 + x)² dx ≥ ∫ from 1 to R of 1/(4x) dx = (ln R)/4`. (A larger integrand has a larger integral; an antiderivative of `1/x` is `ln x`, and `ln 1 = 0`.)
6. `(ln R)/4` grows without bound as `R` grows. The integrand is nonnegative, so the integral from 0 to `R` is at least the integral from 1 to `R`. The mean integral diverges: `E[X] = +∞`. (Lesson 044 showed that the integral of `1/x` from 1 to infinity diverges.)

Check by a different route: the exact truncated integral. Substitute `u = 1 + x`, so `x = u − 1` and `dx = du`: `∫ (u − 1)/u² du = ∫ (1/u − 1/u²) du = ln u + 1/u`. Between `u = 1` and `u = 1 + R`: `ln(1 + R) + 1/(1 + R) − 1`. For `R = 10` that is `ln 11 + 1/11 − 1 ≈ 2.3979 + 0.0909 − 1 = 1.4888`. It grows like `ln R`: each tenfold increase in `R` adds about `ln 10 ≈ 2.3`. The run prints `1.4888`, `5.9098`, `10.5129`, `15.1181`.

To simulate, use the inverse-CDF method of the earlier part. Solve `u = 1 − 1/(1 + x)` for `x`: `1/(1 + x) = 1 − u`, so `1 + x = 1/(1 − u)`, and `x = 1/(1 − u) − 1 = u/(1 − u)`.

**In Python, line by line.**

<!-- run:057-16 -->
```python
import numpy as np

def draw(rng, n):
    u = rng.random(n)
    return u / (1 - u)

rng = np.random.default_rng(57)
x = draw(rng, 1_000_000)
print("P(X > 9) simulated:", round(float(np.mean(x > 9)), 4), " model 1 / (1 + 9) =", 0.1)
print("median simulated:", round(float(np.median(x)), 3), " model: 1")
for n in [100, 10_000, 1_000_000]:
    print(f"mean of the first {n:>7} draws: {x[:n].mean():10.3f}   largest of them: {x[:n].max():12.1f}")

print("mean of 10000 draws, five seeds:")
for seed in range(5):
    heavy = draw(np.random.default_rng(seed), 10_000)
    light = np.random.default_rng(seed).exponential(1.0, 10_000)
    print(f"  seed {seed}: heavy tail {heavy.mean():9.3f}   exponential with mean 1: {light.mean():.3f}")

for R in [10, 1000, 100_000, 10_000_000]:
    truncated = np.log(1 + R) + 1 / (1 + R) - 1
    print(f"integral of x / (1 + x)^2 from 0 to {R:>8}: {truncated:.4f}")
```
<!-- out:057-16 -->
```text
P(X > 9) simulated: 0.0999  model 1 / (1 + 9) = 0.1
median simulated: 0.999  model: 1
mean of the first     100 draws:      3.031   largest of them:         42.4
mean of the first   10000 draws:      9.320   largest of them:      10668.3
mean of the first 1000000 draws:     14.499   largest of them:    1373994.5
mean of 10000 draws, five seeds:
  seed 0: heavy tail    41.066   exponential with mean 1: 0.993
  seed 1: heavy tail     8.044   exponential with mean 1: 1.001
  seed 2: heavy tail    14.908   exponential with mean 1: 0.976
  seed 3: heavy tail    10.921   exponential with mean 1: 0.992
  seed 4: heavy tail     6.414   exponential with mean 1: 0.999
integral of x / (1 + x)^2 from 0 to       10: 1.4888
integral of x / (1 + x)^2 from 0 to     1000: 5.9098
integral of x / (1 + x)^2 from 0 to   100000: 10.5129
integral of x / (1 + x)^2 from 0 to 10000000: 15.1181
```

Line by line:

- `draw(rng, n)` returns `n` draws from the density by the inverse-CDF formula `u / (1 - u)`.
- With a million draws, the share above 9 is `0.0999` (model `0.1`) and the sample median is `0.999` (model `1`). Tail probabilities and the median behave well.
- The next loop prints the mean of the first 100, the first 10,000 and all 1,000,000 draws: `3.031`, `9.320`, `14.499`. More data did not bring the mean to rest; it brought it higher. Beside each mean is the largest draw so far: `42.4`, `10668.3`, `1373994.5`. One draw of 1.37 million among a million draws contributes about `1.37` to the mean by itself.
- The loop over five seeds takes 10,000 draws from the heavy-tailed density and 10,000 from an exponential law with mean 1, with the same seed. The exponential means are `0.993`, `1.001`, `0.976`, `0.992`, `0.999`: all within three percent of 1. The heavy-tailed means are `41.066`, `8.044`, `14.908`, `10.921`, `6.414`: they differ from each other by a factor of six.
- The last loop prints the exact truncated mean integral for four cut-offs. It keeps growing.

**Picture.** Each line is the running mean of one seed's draws: the average of the first `n` draws, plotted against `n` on a logarithmic horizontal axis. Line styles differ so that the lines can be told apart without colour. Left panel, the exponential law: the eight lines start scattered and all close in on the dashed line at the model mean 1. Right panel, the density `1/(1 + x)²`, with a logarithmic vertical axis: each line drifts down between jumps, then leaps when a huge draw arrives, and the eight lines do not close in on any common value even after 100,000 draws. Conclude: a sample average is always a finite number, and that tells you nothing about whether the model mean is finite. Running means from several seeds reveal instability over the observed sample sizes; they do not establish whether the population mean is finite. Choose a finite `M` above every observed value and cap the model at `X_M = min(X, M)`. This leaves every observed value and running mean unchanged, yet `0 ≤ E[X_M] ≤ M < ∞`. The divergent tail integral above establishes `E[X] = +∞` for the uncapped model.

![Running means against the number of draws for eight seeds. Left: exponential draws, all lines settle at 1. Right: draws from the density 1 over the quantity 1 plus x squared, lines jump upward repeatedly and do not settle](../../figures/057_heavy_tail.png)

**Common mistake.** Reporting the average of one sample as an estimate of "the mean" without asking whether the mean is finite. The five seeds above would report `41`, `8`, `15`, `11` and `6` for the same law. Notice the problem by repeating with several seeds, by plotting the running mean, and by comparing the mean with the median: here the model median is 1, while the million-draw sample median prints as `0.999` and the sample means vary widely. The five-seed table prints means only; it does not assert that sample medians equal 1. The repair is to report quantiles, which exist for every law, and to check a tail before using a formula that needs a finite mean or variance. The original text's last sentence is the rule: check the required moment assumptions before using a formula that depends on them.

**Why a researcher cares.** Every statement in the next lesson about averages closing in on a mean (Chebyshev's inequality, the weak law of large numbers) assumes a finite variance. Quantities with heavy tails are common in practice: the loss on rare hard examples, per-example gradient norms, the lengths of documents. For such a quantity one unlucky batch can move an average a long way, which is one reason training code clips gradients and why a single spike in a loss curve is not, by itself, evidence that anything changed. A researcher who averages a heavy-tailed metric over three seeds and reports the mean to three decimals is reporting noise; the next lesson, [058](058_concentration_and_laws_of_large_numbers.md), computes how many observations a given precision needs when the variance is finite, and this section is the warning for when it is not.

## Mental model

A density is probability per unit coordinate length. Integration collects that amount over a region; changing coordinates changes both the height and the region's width. A CDF stores the total probability accumulated up to a threshold and can also represent atoms. The area picture is useful for density models, but does not imply that every distribution has an ordinary density or every moment is finite.

## Speaking the language

Read p_X(x) as “the density of X at x,” and P(X=x) as “the probability of the singleton event X equals x.” Read |h′(y)| as “the absolute inverse scale factor.” Say “an integrable endpoint singularity,” “a point mass,” and “an expectation defined by an absolutely convergent weighted integral.” Do not call a density height a percentage without first specifying an event interval.

## Translation practice

Translate the piecewise uniform CDF into branches, and inspect the square transformation at thresholds that have rational square roots. Predict the exact outputs before running.

```python
from fractions import Fraction as F

def uniform_cdf(t, lower, upper):
    if upper <= lower:
        raise ValueError("upper must exceed lower")
    if t <= lower:
        return F(0)
    if t >= upper:
        return F(1)
    return (t-lower)/(upper-lower)

for threshold in (-2, -1, 0, 1, 2, 3):
    print("uniform", threshold, uniform_cdf(F(threshold), F(-1), F(2)))
for root in (F(0), F(1, 4), F(1, 2), F(1)):
    print("square threshold and CDF", root**2, root)
print("square mean variance", F(1, 3), F(1, 5)-F(1, 3)**2)
```

Expected output:

```text
uniform -2 0
uniform -1 0
uniform 0 1/3
uniform 1 2/3
uniform 2 1
uniform 3 1
square threshold and CDF 0 0
square threshold and CDF 1/16 1/4
square threshold and CDF 1/4 1/2
square threshold and CDF 1 1
square mean variance 1/3 4/45
```

The second loop evaluates the derived relation F_Y(r²)=r for 0≤r≤1; it is not a general square-root algorithm. These are exact model calculations, not samples. Repair “a density of four means a 400 percent chance at that point”: density and singleton probability are different objects, and the units differ too.

## Exercises

1. Let p(x)=cx on 0<x<2 and zero elsewhere. Normalize it and find P(1<X≤2) and its CDF on (0,2).
2. For Uniform(0,1/4), find p(1/8), P(X=1/8), and P(0<X<1/8). Explain the different meanings of the three numbers.
3. For an exponential variable with λ=2, find P(X>1), P(1<X≤2), its mean and variance.
4. If X~Uniform(−1,2) and Y=3−2X, find the support, density, mean, and variance of Y. Why is an absolute value required in the density transformation?
5. For X~Uniform(−1,1) and Y=X², derive its CDF and density directly from events. Calculate P(Y≤1/4).
6. What total mass results if the previous calculation keeps only the positive inverse branch? What check detects the error?
7. Verify normalization of p(x)=1/(1+x)² on x≥0. Find its survival probability and prove its expectation is infinite.
8. In the atom/uniform mixture with w=1/3, find P(Z=0), P(0<Z≤1/2), F_Z(1/2), and E[Z]. Why does differentiating the CDF away from zero miss information?
9. With U uniform on (0,1), transform it into an exponential variable of rate two. What transformed value corresponds to U=3/4? What numerical/domain issue occurs if an implementation supplies U=1?
10. A waiting time is uniform on (0,0.1) seconds. Give its density in inverse seconds and then in inverse milliseconds after converting the coordinate. Confirm the probability of waiting at most 0.05 seconds is unchanged.
11. For the normalized density in exercise 1, find E[X], E[X²], and Var(X). State the integration bounds and weights.
12. A CDF is zero below zero, x² on 0≤x≤1, and one above one. Find a density on (0,1), a median, and P(X≤1/2 | X≤1/√2).

## Worked solutions

1. The integral is 2c, so c=1/2. The requested probability is ∫₁²x/2 dx=3/4. The interior CDF is x²/4, with zero below zero and one above two.
2. The density height is four, the singleton probability is zero, and the interval probability is 1/2. The first is probability per unit length; the latter two are dimensionless event probabilities.
3. The survival probability is exp(−2), and the interval probability is exp(−2)−exp(−4). The mean is 1/2 and variance 1/4 in the corresponding state and squared-state units.
4. The endpoints map to five and minus one, so Y is uniform on (−1,5), with density 1/6. E[X]=1/2 and Var(X)=3/4, hence E[Y]=3−2(1/2)=2 and Var(Y)=4(3/4)=3. A negative derivative reverses orientation but cannot produce negative probability density.
5. For 0≤y≤1 the event is −√y≤X≤√y, giving F_Y(y)=√y and interior density 1/(2√y). Therefore P(Y≤1/4)=1/2.
6. It gives density 1/(4√y) on (0,1), integrating to 1/2. Normalization detects the omitted negative-X outcomes. One cannot repair the derivation by renormalizing without identifying which event contributions were lost.
7. The antiderivative of (1+x)^{−2} is −(1+x)^{−1}, so the total integral is one and P(X>t)=1/(1+t) for t≥0. For x≥1, x/(1+x)²≥1/(4x); its divergent integral proves E[X]=+∞.
8. The atom has mass 1/3. The positive interval contributes (2/3)(1/2)=1/3, so F_Z(1/2)=2/3. The mean is (2/3)(1/2)=1/3. The jump is not encoded by the derivative on the surrounding open intervals, so the continuous part alone has total mass 2/3.
9. Use Y=−ln(1−U)/2. At U=3/4 this is ln 4/2=ln 2. If U=1, ln(1−U)=ln 0 is not a finite real value; the mathematical construction excluded that endpoint, and an implementation must handle its input contract rather than report a finite exact draw there.
10. The density is ten per second on (0,0.1). With M=1000X it is 10/1000=1/100 per millisecond on (0,100). The relevant interval has width 0.05 seconds or 50 milliseconds, giving 10·0.05=(1/100)·50=1/2.
11. Use density x/2 over (0,2). E[X]=∫₀²x²/2 dx=4/3 and E[X²]=∫₀²x³/2 dx=2. The variance is 2−16/9=2/9. The mean is not the unweighted midpoint because the density increases with x.
12. The interior density is 2x. A median m satisfies F(m)=1/2, so m=1/√2. The numerator event {X≤1/2} is contained in the conditioning event, giving conditional probability F(1/2)/F(1/√2)=(1/4)/(1/2)=1/2.

## Checkpoint

Normalize a density, derive its CDF, and calculate an interval probability without confusing density height with mass. Prove a change-of-variable formula under explicit invertibility assumptions, then solve a many-to-one case by events. Separate density-only and mixed laws, and check moment convergence before using mean or variance formulas. General measure construction, arbitrary measurable transformations, and general interchange results remain later work.

[Previous lesson](056_bernoulli_binomial_geometric_poisson_and_hypergeometric.md) · [Next lesson](058_concentration_and_laws_of_large_numbers.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a density, a CDF, a histogram or a transformed random quantity appears in a paper, a log or your own code.

1. **Is this number a density height or a probability?** A height has the unit "per unit of x" and may exceed one. A probability has no unit and lies between 0 and 1. For an interval probability, integrate the density. Height times width is exact for a constant or interval-average density, and only approximate when using a point height on a short interval.
2. **What is the support?** On which values can the variable land? After a transformation, find the image of the whole input range. For a continuous monotone map on an interval, endpoint images or limits give the output bounds. For a nonmonotone map, also inspect interior extrema and all branches. Squaring on `(−1, 1)` sends both endpoint limits to 1 but sends 0 to 0, giving the range `[0, 1)`.
3. **Does the density integrate to one?** Check by rectangles if no formula is at hand. A total of `1/2` or `2` names the error: a lost branch, or a lost derivative factor.
4. **Are there atoms?** Does any single value occur with positive probability (exact zeros after a `relu`, clipped values, a default)? If so, the density is only part of the law; use the CDF, or atom plus density.
5. **For a transformation: is the map one-to-one on the support?** If yes, divide by the absolute slope. If no, work from the event, or add all branches.
6. **Which moments does the formula I am about to use require?** A mean? A variance? Are they finite for this law? Look at the tail.
7. **For a histogram: what is on the vertical axis, and how wide are the bins?** Counts, shares, or shares per unit width? Compare bar heights with CDF differences divided by bin width, not with the density at one point.
8. **What are the units, and has anything been rescaled?** For `Y = kX` with `k > 0`, `p_Y(kx) = p_X(x)/k`: multiply the coordinate by `k` and divide the corresponding density height by `k`. Wherever the density is positive, its logarithm changes by `−ln k`. Seconds to milliseconds uses `k = 1000`, so a height of 10 per second becomes `10/1000 = 0.01` per millisecond.
9. **Does the simulation agree with the derivation, on several seeds?** Agreement on one seed can be luck; disagreement is information.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **Gaussian initialisation by `mean + std * noise`.** [code/transformer.py](../../../code/transformer.py), line 296: `nn.init.normal_(p, mean=0.0, std=self.cfg.d_model ** -0.5)`. Explained line by line in [Transformer line by line 5, section 5.9](../../../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md).
- **Uniform initialisation and the `(b − a)²/12` variance.** [code/transformer.py](../../../code/transformer.py), line 298: `nn.init.xavier_uniform_(p)`. The variance argument is in [Chapter 18, section 18.8](../../../tutorial/18_optimization_deep_dive.md).
- **Reparameterisation.** [code/nn/nn3.py](../../../code/nn/nn3.py), lines 45 and 46: `def reparameterize(mu, logvar, eps): return mu + (.5 * logvar).exp() * eps`. Derived in [NN foundations 3, section 13](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#vae).
- **Noising in a diffusion model.** [code/nn/nn3.py](../../../code/nn/nn3.py), lines 54 and 55: `q_sample` returns `alpha_bar.sqrt()*x + (1-alpha_bar).sqrt()*eps`. Derived in [NN foundations 3, section 15](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#diffusion).
- **Change of variables as a model.** [NN foundations 3, section 16](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#flows): the log-density of a flow is the base log-density minus the log of the absolute Jacobian determinant.
- **Densities, the uniform law and the Gaussian law in the main tutorial's own words.** [Math 4, item 7](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#density), [item 17](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#uniform) and [item 18](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#gaussian).
- **Sampling a token by cumulative sums.** [Math 4, item 21](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#sampling): the discrete form of the inverse-CDF method.

### A small investigation

**Question.** A unit computes `y = sigmoid(s·z)`, where `z` is standard normal noise, `s > 0` is the scale of its input, and `sigmoid(x) = 1/(1 + exp(−x))` is the function that squashes the real line into `(0, 1)`. What does the distribution of `y` look like, and how does it depend on `s`?

**Prediction, written before running.** Use the monotone rule. The inverse of `y = sigmoid(x)` is `x = ln(y/(1 − y))`, with derivative `1/(y(1 − y))` (differentiate `ln y − ln(1 − y)`: `1/y + 1/(1 − y) = 1/(y(1 − y))`). The input `x = s·z` is normal with mean 0 and standard deviation `s`. So

```text
p_Y(y) = φ( ln(y/(1−y)) / s ) / ( s · y(1−y) ),    0 < y < 1.
```

Near `y = 1/2`, write `y = 1/2 + t` with `t` small, and keep every term up to `t²`. The tools are lesson 042's Taylor approximations for small `u`, `ln(1 + u) ≈ u − u²/2` and `exp(u) ≈ 1 + u`, and the exact identity `1/(1 − u) = 1 + u + u²/(1 − u)` (multiply both sides by `1 − u` to check it).

1. `1 − y = 1/2 − t`, so `y/(1 − y) = (1/2 + t)/(1/2 − t) = (1 + 2t)/(1 − 2t)`. (Multiply top and bottom by 2.)
2. `ln(y/(1 − y)) = ln(1 + 2t) − ln(1 − 2t) ≈ (2t − 2t²) − (−2t − 2t²) = 4t`. (Logarithm of a quotient, lesson 014; the Taylor approximation with `u = 2t` and with `u = −2t`. The `t²` terms cancel, so what is left out is of order `t³`.)
3. `y(1 − y) = (1/2 + t)(1/2 − t) = 1/4 − t²`, so `1/(y(1 − y)) = 4/(1 − 4t²) = 4(1 + 4t² + 16t⁴/(1 − 4t²)) ≈ 4(1 + 4t²)`. (Difference of squares; the identity with `u = 4t²`; drop the `t⁴` term.)
4. The normal factor at `x/s ≈ 4t/s`: `φ(4t/s) = exp(−(4t)²/(2s²))/√(2π) = exp(−8t²/s²)/√(2π) ≈ (1 − 8t²/s²)/√(2π)`. (Step 2; `16/2 = 8`; `exp(u) ≈ 1 + u` with `u = −8t²/s²`, leaving out terms of order `t⁴`.)
5. Put the pieces into the formula: `p_Y ≈ (1 − 8t²/s²)/(s√(2π)) × 4(1 + 4t²) = (4/(s√(2π))) (1 + 4t² − 8t²/s² − 32t⁴/s²)`. (Expand the product of the two brackets.)
6. For small `t` the `t⁴` term is far smaller than the `t²` terms; drop it and collect: `p_Y ≈ (4/(s√(2π))) (1 + (4 − 8/s²) t²)`. (Collect the `t²` terms.)

Check with numbers: for `s = 1` and `t = 0.02`, the exact formula gives `1.593215` and step 6 gives `1.593216` (six decimals). The coefficient `4 − 8/s²` is negative when `s² < 2` and positive when `s² > 2`. Prediction: for `s < √2 ≈ 1.414` the density has a peak at `1/2`; for `s > √2` it has a dip at `1/2`, with the probability pushed toward 0 and 1. Also, the density at `1/2` is `4/(s√(2π)) ≈ 1.596/s`.

**Method.** Draw 400,000 standard normal values, form `y` for `s = 0.5, 1, 2, 4`, and build a histogram with nine bins of width `0.1` from `0.05` to `0.95`. Compare each bin's height with the model's average height from the CDF `P(Y ≤ y) = Φ(ln(y/(1 − y))/s)`, where `Φ` is the standard normal CDF.

**Criterion, decided before running.** This run passes the consistency check if (a) the largest gap between histogram and model over the nine bins is below `0.03` for every `s`, (b) the centre bin is higher than both neighbours for `s = 0.5` and `s = 1`, and (c) the centre bin is lower than both neighbours for `s = 2` and `s = 4`. A failure triggers checks of the derivation, implementation and sampling uncertainty; it does not by itself refute the density formula. Each bin count is random. For independent draws, a bin with probability `p` has count variance `Np(1 − p)` (the binomial law of lesson 056). Dividing the count by `Nw` gives its histogram height, with standard deviation `√(p(1 − p)/N)/w`, where `w` is the bin width. The tolerance `0.03` is a diagnostic choice, not a guarantee for every sample.

<!-- run:057-18 -->
```python
import math
import numpy as np

def model_cdf(y, s):
    x = math.log(y / (1 - y))
    return 0.5 * (1 + math.erf(x / (s * math.sqrt(2))))

def model_density(y, s):
    x = math.log(y / (1 - y))
    return math.exp(-(x / s) ** 2 / 2) / (s * math.sqrt(2 * math.pi)) / (y * (1 - y))

rng = np.random.default_rng(57)
noise = rng.standard_normal(400_000)
edges = np.linspace(0.05, 0.95, 10)
print("threshold sqrt(2) =", round(math.sqrt(2), 4))
for s in [0.5, 1.0, 2.0, 4.0]:
    y = 1 / (1 + np.exp(-s * noise))
    counts, _ = np.histogram(y, bins=edges)
    heights = counts / len(y) / 0.1
    model = [(model_cdf(float(edges[k + 1]), s) - model_cdf(float(edges[k]), s)) / 0.1 for k in range(9)]
    worst = max(abs(float(heights[k]) - model[k]) for k in range(9))
    if heights[4] > heights[3] and heights[4] > heights[5]:
        shape = "peak"
    elif heights[4] < heights[3] and heights[4] < heights[5]:
        shape = "dip"
    else:
        shape = "neither"
    saturated = float(np.mean((y < 0.05) | (y > 0.95)))
    print(f"s = {s:<4} centre bin {heights[4]:.3f}  next bins {heights[3]:.3f} {heights[5]:.3f}  -> {shape}   density formula at 0.5: {model_density(0.5, s):.3f}   worst gap {worst:.4f}   share beyond 0.05 or 0.95: {saturated:.3f}")
```
<!-- out:057-18 -->
```text
threshold sqrt(2) = 1.4142
s = 0.5  centre bin 3.115  next bins 2.349 2.369  -> peak   density formula at 0.5: 3.192   worst gap 0.0133   share beyond 0.05 or 0.95: 0.000
s = 1.0  centre bin 1.591  next bins 1.522 1.524  -> peak   density formula at 0.5: 1.596   worst gap 0.0098   share beyond 0.05 or 0.95: 0.003
s = 2.0  centre bin 0.799  next bins 0.812 0.819  -> dip   density formula at 0.5: 0.798   worst gap 0.0097   share beyond 0.05 or 0.95: 0.142
s = 4.0  centre bin 0.402  next bins 0.417 0.410  -> dip   density formula at 0.5: 0.399   worst gap 0.0049   share beyond 0.05 or 0.95: 0.463
```

**Result.** This run passes all three conditions. That supports consistency between the simulation and the derived density over the checked bins; it is not a proof of the density formula. The largest gaps are `0.0133`, `0.0098`, `0.0097` and `0.0049`, below `0.03`. The centre bin is a peak for `s = 0.5` and `s = 1` and a dip for `s = 2` and `s = 4`. The density at `1/2` matches `1.596/s`: `3.192`, `1.596`, `0.798`, `0.399`. The last column is the practical consequence: at `s = 4`, 46 percent of the outputs lie within `0.05` of 0 or 1. In that region the slope of the sigmoid, `y(1 − y)`, is below `0.05`, so almost no gradient passes through the unit. The slope comes from the prediction above: the inverse `h(y) = ln(y/(1 − y))` has derivative `h′(y) = 1/(y(1 − y))`, and lesson 041's inverse-derivative rule gives the sigmoid's slope at the point with output `y` as `1/h′(y) = y(1 − y)`. The product `y(1 − y)` grows on `(0, 1/2)` and is the same at `y` and `1 − y`, so for `y < 0.05` or `y > 0.95` it is below `0.05 × 0.95 = 0.0475`. This is "saturation", and it is a statement about the input's scale, read off a change of variables.

**What would have changed my mind.** A failed criterion would prompt me to check the derivation and code, repeat with independent seeds and more draws, and compare the gaps with sampling uncertainty. For `s = 2`, a gap that persists beyond that uncertainty would be evidence against the implementation or derivation. One random histogram can fail even when the formula is right: for any bin with `0 < p < 1`, all `N` draws can land in it with positive probability `p^N`. Smaller gaps with more draws support a sampling-noise explanation, but no finite set of successful runs proves the formula.

![Four panels for input scales 0.5, 1, 2 and 4: histograms of sigmoid of scaled Gaussian noise with the predicted density; one peak at one half for the two small scales, a dip at one half and peaks near the ends for the two large scales](../../figures/057_sigmoid_of_gaussian.png)

### Say it in one minute

"For the density models in this lesson, interval probabilities are areas under a density. A continuous CDF alone does not guarantee such a density. The density is a height, in probability per unit of the variable; a probability is an area under it, so a density can be above one and a single point always has probability zero. The CDF is the area to the left of a threshold: subtract two CDF values for an interval, differentiate it at a point where the density is continuous to recover that density. The uniform law is flat, the exponential law decays and has no memory, and the normal law is one standard bell curve shifted by a mean and stretched by a standard deviation. When I transform a variable, probability is kept and widths change, so the density at an output is the density at the input that produced it, divided by the absolute slope on each differentiable monotone branch where that slope is nonzero; if several branches reach the same output I add their contributions. Flat pieces and zero slopes need separate treatment. I check every result by confirming that it integrates to one and by comparing a histogram of simulated values with it. Two warnings: a law can have atoms that no density shows, and a normalised density can still have an infinite mean, as the tail integral proves in our example. Finite sample averages alone cannot establish that divergence."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

`X` has density `p(x) = 3x²` on `0 < x < 1` and zero elsewhere. (a) Confirm it is a density. (b) Find the CDF. (c) Find `P(1/2 < X ≤ 1)`. (d) Find the median. (e) What is the density at `x = 0.9`, and is that a problem?

**Solution.**

1. (a) `3x² ≥ 0` for every `x`. An antiderivative of `3x²` is `x³`. Total area: `1³ − 0³ = 1`. Both conditions hold.
2. (b) For `t ≤ 0`, `F(t) = 0`. For `0 < t < 1`, `F(t) = ∫ from 0 to t of 3x² dx = t³`. For `t ≥ 1`, `F(t) = 1`.
3. (c) `F(1) − F(1/2) = 1 − (1/2)³ = 1 − 1/8 = 7/8`.
4. (d) Solve `m³ = 1/2`: `m = (1/2)^(1/3) ≈ 0.7937`. The CDF is strictly increasing on `(0, 1)`, so this is the only median.
5. (e) `p(0.9) = 3 × 0.81 = 2.43`. It is above one and that is not a problem: it is a height. For instance the interval from `0.9` to `0.91` has probability `0.91³ − 0.9³ = 0.753571 − 0.729 = 0.024571`, close to `2.43 × 0.01 = 0.0243`.

Check of (c) by a different route: `P(X ≤ 1/2) = 1/8`, so the complement is `7/8`.

### Problem 2 (by hand, the exponential law)

A wait `X` is exponential with rate `λ = 3` per minute. Find (a) the mean wait and its unit, (b) `P(X > 1/3)`, (c) the median, (d) `P(X > 1 | X > 2/3)`.

**Solution.**

1. (a) `E[X] = 1/λ = 1/3` minute, which is 20 seconds. The unit of `1/λ` is the inverse of "per minute".
2. (b) `P(X > 1/3) = exp(−3 × 1/3) = exp(−1) ≈ 0.3679`. The probability of waiting longer than the mean is about 37 percent for every exponential law.
3. (c) Solve `1 − exp(−3m) = 1/2`: `exp(−3m) = 1/2`, so `−3m = ln(1/2) = −ln 2`, and `m = (ln 2)/3 ≈ 0.2310` minute. The median is below the mean `0.3333`: the long right tail pulls the mean up.
4. (d) By the memoryless property with `s = 2/3` and `t = 1/3`: `P(X > 1 | X > 2/3) = P(X > 1/3) = exp(−1) ≈ 0.3679`. Directly: `exp(−3)/exp(−2) = exp(−1)`.

### Problem 3 (find and repair the error)

A student writes: "`X` is uniform on `(0, 1)` and `Y = 2X`. The inverse is `x = y/2`, so `p_Y(y) = p_X(y/2) = 1` for `0 < y < 2`."

**Solution.** The claimed density has height 1 on an interval of length 2: total area 2. No density has area 2, so there is an error. The slip is the missing factor `|h′(y)|`. With `h(y) = y/2`, `h′(y) = 1/2`, and the rule gives `p_Y(y) = p_X(y/2) × 1/2 = 1/2` on `(0, 2)`. Area: `2 × 1/2 = 1`. In words: the map stretched the axis to twice its length, so the height had to halve. The check that exposes the error, integrate the answer, takes one line and should follow every transformation.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and with no formula on a board, why a density can be larger than one although a probability cannot.

**Model answer.** "A density is not a probability; it is a probability per unit of length, like a speed is a distance per unit of time. A car can travel at 200 kilometres per hour without having travelled 200 kilometres: for that it would have to keep the speed for a whole hour. In the same way a density of 4 would give a probability of 4 only over an interval of length one, and the density is not 4 for that long. If all the probability is packed into an interval of length one quarter, the height has to be 4 so that the area, height times width, is one. Change the unit of measurement and the height changes, a thousand times larger per second than per millisecond, while every probability stays the same. So the height tells you how concentrated the probability is, and only an area tells you how much there is."

### Problem 5 (coding)

Write a sampler for the density `p(x) = 2x` on `(0, 1)` using only uniform random numbers, and check it with a histogram.

**Solution.** The CDF is `F(x) = x²` on `(0, 1)`. Set `u = x²` and solve for the positive root: `x = √u`. So `X = √U` has the required law. Check by the monotone rule: `h(x) = x²` is the inverse of the map `u ↦ √u` (read "u maps to root u": the function that takes `u` and returns `√u`; lesson 039 introduced the arrow `↦`), `h′(x) = 2x`, and `p_X(x) = p_U(x²) × 2x = 2x`. For the histogram, the model probability of a bin `(left, right]` is `right² − left²`, and the model's average height is that divided by the width, which is `right + left`.

<!-- run:057-19 -->
```python
import math
import random

def sample(u):
    return math.sqrt(u)

random.seed(57)
draws = [sample(random.random()) for _ in range(200_000)]
print("mean:", round(sum(draws) / len(draws), 4), " model 2/3 =", round(2 / 3, 4))
edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
for k in range(5):
    left, right = edges[k], edges[k + 1]
    count = sum(1 for x in draws if left < x <= right)
    height = count / len(draws) / (right - left)
    model = (right ** 2 - left ** 2) / (right - left)
    print(f"({left:.1f}, {right:.1f}]  histogram height {height:.4f}  model average height {model:.4f}")
```
<!-- out:057-19 -->
```text
mean: 0.6669  model 2/3 = 0.6667
(0.0, 0.2]  histogram height 0.1995  model average height 0.2000
(0.2, 0.4]  histogram height 0.5989  model average height 0.6000
(0.4, 0.6]  histogram height 0.9927  model average height 1.0000
(0.6, 0.8]  histogram height 1.4027  model average height 1.4000
(0.8, 1.0]  histogram height 1.8062  model average height 1.8000
```

The five histogram heights, `0.1995`, `0.5989`, `0.9927`, `1.4027`, `1.8062`, follow the model's `0.2`, `0.6`, `1.0`, `1.4`, `1.8`: a straight line, as `2x` should be. The sample mean `0.6669` is near `E[X] = ∫ from 0 to 1 of x × 2x dx = 2/3`.

### Problem 6 (connects to machine learning)

`nn.init.xavier_uniform_` fills a weight matrix with draws from `Uniform(−a, a)`, where `a = √(6/(fan_in + fan_out))`. Here `fan_in` and `fan_out` are the input and output counts defined in the uniform section. For a `512 × 512` matrix, both are 512 and the denominator is `512 + 512 = 1024`: (a) find `a` and the density height; (b) find the standard deviation of a weight; (c) a colleague proposes a normal initialisation with the same standard deviation. What is its peak density, and what share of its weights fall outside `(−a, a)`?

**Solution.**

1. (a) `a = √(6/1024) = √0.005859375 ≈ 0.07655`. (`6/1024 = 3/512 = 0.005859375` exactly; the square root is `0.0765465…`, rounded to five decimals.) The density height is `1/(2a) ≈ 6.53`.
2. (b) Variance of `Uniform(−a, a)`: `(2a)²/12 = a²/3 = (6/1024)/3 = 2/1024`. Standard deviation: `√(2/1024) ≈ 0.04419`. This equals `1/√512`, the standard deviation of the embedding initialisation on line 296 of `code/transformer.py`, because here `fan_in = fan_out = 512`.
3. (c) Peak density of the normal law: `1/(σ√(2π)) ≈ 0.3989/0.04419 ≈ 9.03`. The bound `a` is `a/σ = √3 ≈ 1.732` standard deviations from zero. The share outside is `P(|Z| > √3) = 1 − erf(√3/√2) ≈ 0.0833`: about one weight in twelve. The uniform law puts none outside.

<!-- run:057-20 -->
```python
import math
import numpy as np

fan_in, fan_out = 512, 512
a = math.sqrt(6 / (fan_in + fan_out))
std = a / math.sqrt(3)
print("bound a =", round(a, 6), "  uniform density height 1 / (2a) =", round(1 / (2 * a), 4))
print("std of Uniform(-a, a) = a / sqrt(3) =", round(std, 6), "  sqrt(2 / (fan_in + fan_out)) =", round(math.sqrt(2 / (fan_in + fan_out)), 6))
print("normal with the same std: peak height", round(1 / (std * math.sqrt(2 * math.pi)), 4))
tail = 1 - math.erf(math.sqrt(3) / math.sqrt(2))
print("P(|W| > a): uniform 0, normal", round(tail, 4))

rng = np.random.default_rng(57)
uniform_w = rng.uniform(-a, a, 200_000)
normal_w = rng.normal(0.0, std, 200_000)
print("simulated std: uniform", round(float(uniform_w.std()), 5), " normal", round(float(normal_w.std()), 5))
print("simulated share beyond a: uniform", float(np.mean(np.abs(uniform_w) > a)), " normal", round(float(np.mean(np.abs(normal_w) > a)), 4))
print("largest |weight|: uniform", round(float(np.abs(uniform_w).max()), 4), " normal", round(float(np.abs(normal_w).max()), 4))
```
<!-- out:057-20 -->
```text
bound a = 0.076547   uniform density height 1 / (2a) = 6.532
std of Uniform(-a, a) = a / sqrt(3) = 0.044194   sqrt(2 / (fan_in + fan_out)) = 0.044194
normal with the same std: peak height 9.027
P(|W| > a): uniform 0, normal 0.0833
simulated std: uniform 0.04422  normal 0.04421
simulated share beyond a: uniform 0.0  normal 0.0835
largest |weight|: uniform 0.0765  normal 0.2055
```

The run confirms each number: `a ≈ 0.076547`, height `6.532`, standard deviation `0.044194` by both formulas, normal peak `9.027`, tail share `0.0833` (simulated `0.0835`). The largest uniform weight is `0.0765`, at the bound; the largest of 200,000 normal weights is `0.2055`, between four and five standard deviations. Same mean, same variance, different shape: two initialisations that agree in their first two moments still differ in how large their largest weights are.

### Problem 7 (hard: two branches and the normal law)

`Z` is standard normal and `Y = Z²`. Find the density of `Y`, check that `P(Y ≤ 1) ≈ 0.6827`, and find `E[Y]`.

**Solution.**

1. The map `z ↦ z²` is two-to-one on the real line, so use the event route. For `y > 0`: `F_Y(y) = P(Z² ≤ y) = P(−√y ≤ Z ≤ √y) = Φ(√y) − Φ(−√y)`, where `Φ` is the standard normal CDF.
2. Differentiate with the chain rule. The derivative of `√y` is `1/(2√y)`, and `Φ′ = φ`. So `p_Y(y) = φ(√y) × 1/(2√y) − φ(−√y) × (−1/(2√y)) = (φ(√y) + φ(−√y))/(2√y)`.
3. `φ` is symmetric: `φ(−√y) = φ(√y)`. So `p_Y(y) = φ(√y)/√y = exp(−y/2)/√(2πy)` for `y > 0`. The two branches contributed equal amounts.
4. `P(Y ≤ 1) = P(−1 ≤ Z ≤ 1) ≈ 0.6827` (four decimals), from the normal part of the lesson.
5. `E[Y] = E[Z²] = Var(Z) + (E[Z])² = 1 + 0 = 1`. No integral against `p_Y` is needed.

The density is unbounded near `y = 0`, like `1/√y`, and still has area one, as in the uniform case of the lesson. It also shows why the centre of a bin is the wrong comparison for a histogram: in the first row of the run below the density at the bin's centre is `1.0600`, while the average height over the bin is `1.5317`, because the curve rises steeply toward zero inside the bin.

<!-- run:057-21 -->
```python
import math
import numpy as np

def density_y(y):
    return math.exp(-y / 2) / math.sqrt(2 * math.pi * y)

def cdf_y(y):
    return math.erf(math.sqrt(y) / math.sqrt(2))

rng = np.random.default_rng(57)
z = rng.standard_normal(400_000)
y = z ** 2
print("P(Y <= 1) simulated:", round(float(np.mean(y <= 1)), 4), " model P(-1 <= Z <= 1) =", round(cdf_y(1.0), 4))
print("E[Y] simulated:", round(float(y.mean()), 4), " model: 1")
edges = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
for k in range(5):
    left, right = edges[k], edges[k + 1]
    height = float(np.mean((y > left) & (y <= right))) / (right - left)
    model = (cdf_y(right) - cdf_y(left)) / (right - left)
    centre = (left + right) / 2
    print(f"({left:.2f}, {right:.2f}]  histogram height {height:.4f}  model average height {model:.4f}  formula at centre {density_y(centre):.4f}")
```
<!-- out:057-21 -->
```text
P(Y <= 1) simulated: 0.6816  model P(-1 <= Z <= 1) = 0.6827
E[Y] simulated: 1.0018  model: 1
(0.00, 0.25]  histogram height 1.5300  model average height 1.5317  formula at centre 1.0600
(0.25, 0.50]  histogram height 0.5485  model average height 0.5503  formula at centre 0.5401
(0.50, 1.00]  histogram height 0.3241  model average height 0.3244  formula at centre 0.3166
(1.00, 2.00]  histogram height 0.1597  model average height 0.1600  formula at centre 0.1539
(2.00, 4.00]  histogram height 0.0565  model average height 0.0559  formula at centre 0.0514
```

The histogram column and the model's average-height column agree to two decimals in every row, and the simulated `P(Y ≤ 1)` and `E[Y]` are `0.6816` and `1.0018`. This is the **chi-square law with one degree of freedom**. Here "one degree of freedom" counts the one standard normal variable being squared: `Y = Z²`. For a positive integer `k`, the sum of the squares of `k` independent standard normal variables has a chi-square law with `k` degrees of freedom (source 14). Statistics courses meet the one-variable case as the law of a squared standardised error.

## Notebook

The companion notebook is [pq057_continuous_laws_densities_and_transformations.ipynb](../../../notebooks/prereq_steps/pq057_continuous_laws_densities_and_transformations.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the support of the flat density, the number of rectangles, the threshold of the CDF, the rate of the exponential law, the constants of the affine map, the standard deviations of the normal curves, the mean and spread of the reparameterisation, the weight of the atom, and the scales of the sigmoid experiment. The notebook draws this lesson's figures live from your numbers and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq057_continuous_laws_densities_and_transformations.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. NIST/SEMATECH, *e-Handbook of Statistical Methods*, section 1.3.6.6.1 "Normal Distribution", <https://www.itl.nist.gov/div898/handbook/eda/section3/eda3661.htm>, accessed 2026-12-08. Gives the density `exp(−(x − μ)²/(2σ²))/(σ√(2π))`, the standard form `exp(−x²/2)/√(2π)`, and names the mean as the location parameter `μ` and the standard deviation as the scale parameter `σ`. Used in "Step by step: shifting and scaling a variable, and the normal law".
2. NIST/SEMATECH, *e-Handbook of Statistical Methods*, section 1.3.6.6.7 "Exponential Distribution", <https://www.itl.nist.gov/div898/handbook/eda/section3/eda3667.htm>, accessed 2026-12-08. Gives the density `(1/β) exp(−x/β)`, the CDF `1 − exp(−x/β)`, the mean `β`, the median `β ln 2` and the standard deviation `β` (with location 0 and `β = 1/λ`). Used in the exponential part and in Problem 2.
3. NIST/SEMATECH, *e-Handbook of Statistical Methods*, section 1.3.6.6.2 "Uniform Distribution", <https://www.itl.nist.gov/div898/handbook/eda/section3/eda3662.htm>, accessed 2026-12-08. Gives the density `1/(B − A)`, the mean `(A + B)/2` and the standard deviation `√((B − A)²/12)`. Used in the uniform part.
4. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. States that `erf` "can be used to compute traditional statistical functions such as the cumulative standard normal distribution" with the formula `(1.0 + erf(x / sqrt(2.0))) / 2.0`, and that the current implementation raises `ValueError` for invalid operations like `log(0.0)`. Used in snippets 057-09, 057-10, 057-17, 057-18, 057-20 and 057-21.
5. Python Software Foundation, "`random` — Generate pseudo-random numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/random.html>, accessed 2026-12-08. States that `random()` returns a float in the range `0.0 <= X < 1.0`, that `expovariate(lambd)` takes "1.0 divided by the desired mean", that `uniform(a, b)` returns `N` with `a <= N <= b`, and that reusing a seed reproduces the sequence. Used in snippets 057-03, 057-06, 057-07, 057-08, 057-14, 057-19.
6. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that `Fraction(numerator, denominator)` returns a value equal to numerator/denominator. Used in every snippet that builds a `Fraction`.
7. NumPy Developers, "Random Generator", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generator.html>, accessed 2026-12-08. States that `default_rng` constructs a Generator with the default BitGenerator (PCG64) and that Generator gives no version compatibility guarantee for its bit stream. Used for every `np.random.default_rng(seed)` call; the printed numbers are those of NumPy 2.5.4 installed here.
8. NumPy Developers, "`numpy.random.Generator.standard_normal`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.standard_normal.html>, accessed 2026-12-08. States "Draw samples from a standard Normal distribution (mean=0, stdev=1)" and that samples with mean `mu` and standard deviation `sigma` are obtained as `mu + sigma * rng.standard_normal(size=...)`. Used in snippets 057-10, 057-15, 057-18, 057-21.
9. NumPy Developers, "`numpy.random.Generator.normal`", "`…Generator.random`", "`…Generator.uniform`" and "`…Generator.exponential`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html>, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.random.html>, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.uniform.html>, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.exponential.html>, accessed 2026-12-08. State that `scale` of `normal` is the standard deviation; that `random` returns floats in the half-open interval `[0.0, 1.0)`; that `uniform` samples over `[low, high)`; and that `scale` of `exponential` is `β = 1/λ`, the inverse of the rate. Used in snippets 057-07, 057-11, 057-12, 057-13, 057-16, 057-20.
10. NumPy Developers, "`numpy.histogram`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.histogram.html>, accessed 2026-12-08. States that a sequence of `bins` defines the bin edges, including the rightmost edge, allowing non-uniform widths, and that with `density=True` the result is normalised so that the integral over the range is 1 and "is not a probability mass function". Used in every histogram check.
11. PyTorch Contributors, "`torch.nn.init`", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/nn.init.html>, accessed 2026-12-08. Gives `normal_(tensor, mean=0.0, std=1.0, generator=None)` and `xavier_uniform_(tensor, gain=1.0, generator=None)` with values from `U(−a, a)`, `a = gain × √(6/(fan_in + fan_out))`. Used for the two initialisers on lines 296 and 298 of `code/transformer.py` and in Problem 6.
12. D. P. Kingma and M. Welling, "Auto-Encoding Variational Bayes", arXiv:1312.6114, submitted 20 December 2013, <https://arxiv.org/abs/1312.6114>, accessed 2026-12-08. The abstract states that "a reparameterization of the variational lower bound yields a lower bound estimator" that can be optimised with standard stochastic gradient methods. The source of the reparameterisation in Idea 3 of the affine part.
13. X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks", *Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics*, PMLR 9:249–256, 2010, <https://proceedings.mlr.press/v9/glorot10a.html>, accessed 2026-12-08. The abstract proposes "a new initialization scheme"; the PyTorch page above cites this paper for `xavier_uniform_`. Used in Problem 6.

14. NIST/SEMATECH, *e-Handbook of Statistical Methods*, section 1.3.6.6.6 "Chi-Square Distribution", <https://www.itl.nist.gov/div898/handbook/eda/section3/eda3666.htm>, accessed 2026-12-08. States that "ν independent variables with standard normal distributions are squared and summed". NumPy's [`Generator.chisquare` documentation](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.chisquare.html), also accessed 2026-12-08, gives the same construction and calls the count `df` the "Number of degrees of freedom". Used to explain the one-variable case in Problem 7.

**Secondary sources to expand with**

- H. Pishro-Nik, *Introduction to Probability, Statistics, and Random Processes*, section 4.1.1 "Probability Density Function", <https://www.probabilitycourse.com/chapter4/4_1_1_pdf.php>: a free textbook chapter with many solved problems; it states that the density "must be larger than or equal to zero, but it can be larger than 1".
- H. Pishro-Nik, same book, section 4.1.3 "Functions of Continuous Random Variables", <https://www.probabilitycourse.com/chapter4/4_1_3_functions_continuous_var.php>: the "method of transformations" for a strictly monotone map (its Theorem 4.1) and the sum over all real solutions of `g(x) = y` for a non-monotone map (its Theorem 4.2), with worked examples.
- Wikipedia, "Gaussian integral", <https://en.wikipedia.org/wiki/Gaussian_integral>: the proof, by polar coordinates, that the integral of `exp(−x²)` over the real line is `√π`, from which `∫ exp(−z²/2) dz = √(2π)` follows by the substitution `x = z/√2`. This is the proof this lesson defers.
- G. Sanderson (3Blue1Brown), "Why π is in the normal distribution (beyond integral tricks)", <https://www.3blue1brown.com/lessons/gaussian-integral>: a visual account of the same proof and of where the bell shape comes from.
- G. Papamakarios, E. Nalisnick, D. J. Rezende, S. Mohamed and B. Lakshminarayanan, "Normalizing Flows for Probabilistic Modeling and Inference", arXiv:1912.02762, <https://arxiv.org/abs/1912.02762>: the change-of-variables rule in many dimensions, used as a model class.

**Unverified**

- The Stat 110 page of Blitzstein and Hwang's *Introduction to Probability* returned HTTP 403 to the fetch tool, so the book is not cited above.
- The remark that training code clips gradients because of heavy-tailed gradient norms is offered as motivation, not as a measured result of this repository.

[Previous lesson](056_bernoulli_binomial_geometric_poisson_and_hypergeometric.md) · [Next lesson](058_concentration_and_laws_of_large_numbers.md) · [Course map](../../COURSE_MAP.md)
