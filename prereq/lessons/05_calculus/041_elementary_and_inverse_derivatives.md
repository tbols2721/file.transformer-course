# 041 Elementary and inverse derivatives

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the algebra and arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The last section's step-by-step part is the longest: it derives the derivatives of sigmoid, tanh and softplus, treats ReLU and its corner, and calculates the GELU derivative using the stated fact `Φ′=φ`. It checks these formulas against finite differences and SymPy, and plots each function with its derivative.

## Prerequisites

Complete lesson 040 and the earlier work on real completeness, continuous inverses, radians, and angle addition. We will justify exponential differentiation without assuming a theorem permitting termwise differentiation of infinite series. A **series** is a limit of finite partial sums; its convergence will be proved where used. Python examples require only the standard-library and function syntax already taught.

**A correction to the text above.** The standard-library requirement describes the original examples. The added activation checks also import SymPy (symbolic algebra) and NumPy (arrays); the notebook also imports Matplotlib (plots). These are separate packages, not standard-library modules. Use this repository's `.venv/bin/python`, where all three imports were checked, and its notebook kernel. A plain Python installation alone is not enough for the added checks. The activation section explains the library operations before using them.

## Learning goals

Derive sine and cosine derivatives from a geometric radian limit. Construct and differentiate the exponential, then obtain logarithmic and real-power derivatives. Prove the inverse-function derivative rule without assuming that the inverse is already differentiable. Apply these results to sigmoid, tanh, and softplus, distinguishing exact functions from their floating-point evaluations.

## Radian geometry supplies the trigonometric limit

Coordinates of points on the unit circle vary continuously with angle. Indeed, changing an angle by h moves along an arc of length |h|; the straight chord is no longer than that arc. Each coordinate change is no larger than the chord length. Thus sine and cosine are continuous, and in particular cos h→1 as h→0. This geometric argument needs no derivative formula.

For `0<h<π/2`, compare an inscribed triangle, its circular sector, and the triangle formed by the tangent at (1,0). Their respective areas are `(sin h)/2`, h/2, and `(tan h)/2`. The sector area follows by polygon approximation: divide the sector into narrow triangles, whose base lengths sum toward arc length h and whose altitudes approach the unit radius. The limiting half-base-times-height sum is h/2. This uses the geometric definitions of arc length and area through inscribed approximations.

Containment gives `sin h≤h≤tan h`. Divide and use positive cos h to obtain

```text
cos h ≤ (sin h)/h ≤ 1.
```

The squeeze theorem gives `sin h/h→1` for positive h. Oddness of sine makes this ratio even, supplying the negative side too. Radians matter: the sector area expression used h as a radian angle, not a degree count.

Also, `cos h−1=−sin²h/(1+cos h)` near zero. Consequently

```text
(cos h−1)/h = −(sin h/h) sin h/(1+cos h) → 0.
```

Using angle addition, the difference quotient for sin x is

```text
sin x (cos h−1)/h + cos x sin h/h.
```

Its limit is cos x. The corresponding cosine quotient has limit −sin x. Therefore `(sin x)′=cos x` and `(cos x)′=−sin x` for real radian x. The quotient rule now gives `(tan x)′=1/cos²x` wherever cos x≠0. A degree-valued input needs its conversion factor: differentiating `sin(πd/180)` with respect to degree count d gives `(π/180)cos(πd/180)`.

### Step by step: radian geometry and the derivatives of sine and cosine

The section above does four things in a few lines. It shows that sine and cosine are continuous. It traps the ratio `sin h/h` between two quantities that both go to one. It shows `(cos h−1)/h` goes to zero. It then puts those two limits into the difference quotient of sine. This part takes them one at a time.

Three words from earlier lessons are used all the time here. A **radian** measure of an angle is the length of the arc that the angle cuts from a circle of radius one ([lesson 017](../02_algebra/017_trigonometry_and_radians.md)). The **unit circle** is the circle of radius one centred at the origin; the point reached after turning by the angle h from the point (1,0) has coordinates `(cos h, sin h)`. The **difference quotient** of f at a with increment h is `[f(a+h)−f(a)]/h`, and the derivative is its limit as h→0 ([lesson 039](039_derivatives_as_local_linear_maps.md)).

#### First: why sine and cosine are continuous

**How to think about it.** The first paragraph of the section compares three lengths for a turn from the angle x to the angle x+h: the change in one coordinate, the straight chord between the two points, and the arc between them. *To show:* `|sin(x+h)−sin x|≤|h|` and `|cos(x+h)−cos x|≤|h|`. Once that holds, making |h| small makes both changes small, which is continuity.

**By hand, every step.**

1. The two points are `P=(cos x, sin x)` and `Q=(cos(x+h), sin(x+h))`. Call the coordinate changes `a=cos(x+h)−cos x` and `b=sin(x+h)−sin x`. (Names.)
2. The chord from P to Q has length `√(a²+b²)`. (Distance formula, which is Pythagoras' theorem: a is the horizontal leg, b the vertical leg, the chord the hypotenuse.)
3. `|b|=√(b²)≤√(a²+b²)`, because adding the nonnegative number a² under the root cannot make the root smaller. The same with the roles swapped gives `|a|≤√(a²+b²)`. (The square root is increasing.) So each coordinate change is at most the chord: a leg is never longer than the hypotenuse.
4. The arc from P to Q has length |h|. (Definition of a radian measure: the arc length on the unit circle.)
5. The chord is at most the arc. (Arc length is defined as the limit of the lengths of inscribed broken lines from P to Q. Each broken line is at least as long as the straight segment PQ, by the triangle inequality used once per corner, so their limit is at least the chord as well.)
6. Join steps 3 and 5: `|sin(x+h)−sin x|≤chord≤|h|`, and the same for cosine.
7. Given a tolerance ε>0, choose δ=ε. If `|h|<δ`, then `|sin(x+h)−sin x|≤|h|<ε`. That is the ε–δ definition of continuity at x (lesson 038), and the same choice works for cosine. With x=0 and `cos 0=1` it gives `cos h→1`, the fact used in step 8 of Idea 1 below.

Check with numbers, x=1 and h=0.5: `|sin 1.5−sin 1|≈0.156024` and `|cos 1.5−cos 1|≈0.469565`; the chord is `√(0.156024²+0.469565²)≈0.494808`; the arc is 0.5. Each length is at most the next.

#### Idea 1: three nested regions give `sin h ≤ h ≤ tan h`

**Say it aloud.** Read `sin h ≤ h ≤ tan h` symbol by symbol as "sine of h is less than or equal to h, which is less than or equal to tangent of h". Read it by meaning as "for a small positive angle measured in radians, the height of the point on the circle is at most the arc length, and the arc length is at most the height reached on the tangent line". Read `cos h ≤ (sin h)/h ≤ 1` as "cosine of h is at most sine of h over h, which is at most one"; by meaning, "the ratio of the height to the arc is trapped between the cosine and one". Do not read `sin h/h` as "sine of h over h equals sine": the letter h cannot be cancelled out of `sin h`, because `sin h` is one symbol for the output of a function, not a product of "sin" and "h".

**How to think about it.** Ask these questions in order.

1. *What kind of object is `sin h/h`?* For each nonzero h it is one number: an output of sine divided by its own input. As h varies it is a function of h with a hole at h=0.
2. *What are its units?* A radian angle is a length divided by a length, so it has no unit. Sine of it has no unit. The ratio has no unit. That is only true in radians: with degrees the ratio would carry the unit "per degree" and a different value, shown below.
3. *What is fixed and what varies?* The circle is fixed. The angle h varies and is made small.
4. *What would break it?* Putting h=0 into the ratio gives `0/0`, which is not a number. The limit never does that. Measuring h in degrees breaks the area formula for the sector.
5. *What is the smallest example?* The angle `h=π/6` (30 degrees), where `sin h=1/2` is known exactly.
6. *What is it not saying?* It does not say `sin h=h`. It says the ratio approaches one; for every nonzero h the ratio is strictly below one.

**Picture.** Look first at the left panel. It shows the quarter of the unit circle in the first quadrant and the angle h=1 radian at the origin. Three regions are drawn on top of each other. The cross-hatched green triangle has corners (0,0), (1,0) and the point `(cos h, sin h)` on the circle. The blue region with diagonal lines is the sector: the "pizza slice" between the two radii and the arc. The dotted orange triangle has corners (0,0), (1,0) and the point `(1, tan h)` where the sloping radius, extended, meets the vertical line that touches the circle at (1,0). Each region contains the one before it, so the areas are ordered. The legend gives the three areas for h=1. Now look at the right panel: the horizontal axis is the angle h in radians and the vertical axis is a value with no unit. The solid blue curve `sin h/h` lies between the dash-dot green curve `cos h` and the dashed orange line at height one, and all three meet at the open circle above h=0. Conclude that the ratio has nowhere to go but one.

![Left: a unit circle with an inner triangle, a sector and a tangent triangle nested inside each other for an angle of one radian. Right: the curve sine of h over h lying between cosine of h and the constant one](../../figures/041_sector_squeeze.png)

**By hand, every step.** First with the concrete angle `h=π/6`, then with a general h in `0<h<π/2`.

Concrete numbers. Use `π≈3.14159`, so `h=π/6≈0.52360`.

1. The inner triangle has base 1 (from (0,0) to (1,0)) and height `sin h=1/2`. Its area is `(1/2)·base·height=(1/2)(1)(1/2)=0.25`. (Area of a triangle, lesson 016.)
2. The sector is the fraction `h/(2π)` of the whole disc, because the whole turn is 2π radians. The disc of radius one has area π. So the sector's area is `π·h/(2π)=h/2≈0.26180`. (Proportion of a whole turn.)
3. The tangent triangle has base 1 and height `tan h=1/√3≈0.57735`. Why is its height `tan h`? Its sloping side is the radius through `(cos h, sin h)`, extended. That line passes through the origin, so its height is proportional to its horizontal distance: at horizontal distance `cos h` the height is `sin h`, so at horizontal distance 1 the height is `sin h/cos h`, which is `tan h` by definition. (Similar triangles: the small triangle with legs `cos h`, `sin h` and the large one with legs 1 and the unknown height have the same angle h at the origin, so the ratio height/base is the same in both.) Its area is `(1/2)(1)(0.57735)≈0.28868`. (Area of a triangle.)
4. Compare: `0.25 ≤ 0.26180 ≤ 0.28868`. The order matches the containment.
5. Multiply all three areas by 2: `sin h=0.5 ≤ h≈0.52360 ≤ tan h≈0.57735`. (Multiplying an inequality by the positive number 2 keeps its direction.)
6. Form the ratio: `sin h/h=0.5/0.52360≈0.95493`. Compare with `cos h=√3/2≈0.86603` and with 1: `0.86603 ≤ 0.95493 ≤ 1`.

General symbols, for `0<h<π/2`.

1. Containment of regions gives `(sin h)/2 ≤ h/2 ≤ (tan h)/2`. (A region inside another has no larger area.)
2. Multiply by 2: `sin h ≤ h ≤ tan h`. (Multiply by a positive number.)
3. Take the left inequality `sin h ≤ h` and divide both sides by h: `sin h/h ≤ 1`. (h is positive, so the direction is kept.)
4. Take the right inequality `h ≤ tan h` and write `tan h=sin h/cos h`: `h ≤ sin h/cos h`. (Definition of tangent.)
5. Multiply both sides by `cos h`: `h cos h ≤ sin h`. (For `0<h<π/2` the cosine is positive, so the direction is kept. This is where "use positive cos h" in the original text is needed.)
6. Divide both sides by h: `cos h ≤ sin h/h`. (h is positive.)
7. Join steps 3 and 6: `cos h ≤ sin h/h ≤ 1`.
8. As h→0 from above, `cos h→1` (continuity of cosine, first paragraph of the section) and the constant 1 stays 1. The ratio is trapped between two quantities with the same limit, so `sin h/h→1`. (Squeeze theorem, [lesson 038](038_limits_and_continuity.md).)
9. For negative h, write h=−k with k>0. Then `sin(−k)/(−k)=(−sin k)/(−k)=sin k/k`. (Sine is odd: `sin(−k)=−sin k`.) The ratio at −k equals the ratio at k, so the limit from the left is also 1.

Check by a different route: the ratio at `h=0.01` should be within `1−cos(0.01)` of one. The snippet below prints `0.9999833` for the ratio and `0.9999500` for the cosine.

One step in the original text deserves its own sentence. The sector area was obtained there by cutting the sector into many thin triangles, not by quoting "a fraction of π". The reason is logical order: the area of a disc is itself proved by that kind of cutting, so the proof does not lean on a formula it has not earned. Step 2 above uses the disc area as a check, not as the proof.

**In Python, line by line.** Plain Python with the `math` module. `math.sin`, `math.cos` and `math.tan` take their input in radians.

<!-- run:041-01 -->
```python
import math

print("    h      sin(h)/2      h/2     tan(h)/2")
for h in [1.0, 0.5, 0.1, 0.01]:
    triangle = math.sin(h) / 2
    sector = h / 2
    big_triangle = math.tan(h) / 2
    print(f"{h:5.2f}  {triangle:10.7f}  {sector:8.5f}  {big_triangle:10.7f}")

print()
print("    h      cos(h)      sin(h)/h    1")
for h in [1.0, 0.5, 0.1, 0.01, -0.01]:
    ratio = math.sin(h) / h
    print(f"{h:5.2f}  {math.cos(h):10.7f}  {ratio:10.7f}  1  squeezed: {math.cos(h) <= ratio <= 1}")
```
<!-- out:041-01 -->
```text
    h      sin(h)/2      h/2     tan(h)/2
 1.00   0.4207355   0.50000   0.7787039
 0.50   0.2397128   0.25000   0.2731512
 0.10   0.0499167   0.05000   0.0501673
 0.01   0.0049999   0.00500   0.0050002

    h      cos(h)      sin(h)/h    1
 1.00   0.5403023   0.8414710  1  squeezed: True
 0.50   0.8775826   0.9588511  1  squeezed: True
 0.10   0.9950042   0.9983342  1  squeezed: True
 0.01   0.9999500   0.9999833  1  squeezed: True
-0.01   0.9999500   0.9999833  1  squeezed: True
```

Line by line:

- `import math` makes the standard-library module `math` available. Say: "import math".
- The first `print` writes a heading. The spaces inside the text line the columns up.
- `for h in [1.0, 0.5, 0.1, 0.01]:` runs the indented block four times, with `h` holding each value in turn. Say: "for h in the list one, one half, one tenth, one hundredth".
- `triangle = math.sin(h) / 2` computes the inner triangle's area and binds it to the name `triangle`. Say: "triangle gets sine of h divided by two". On the first pass it holds `0.4207355`.
- `sector = h / 2` and `big_triangle = math.tan(h) / 2` are the other two areas. On the first pass they hold `0.5` and `0.7787039`.
- `print(f"{h:5.2f}  {triangle:10.7f} ...")` prints one row. Inside an f-string, `{h:5.2f}` means "the value of h, in a field 5 characters wide, with 2 digits after the point".
- The second loop also includes `-0.01`. `ratio = math.sin(h) / h` is the quantity of interest. `math.cos(h) <= ratio <= 1` is a chained comparison: both comparisons must hold, and the result is `True` or `False`.

Read the first table downward: the three areas are always in increasing order across a row, and at h=0.01 they agree to six decimal places (0.0049999, 0.00500, 0.0050002). Read the second table: the ratio climbs toward one, and the row for −0.01 repeats the row for 0.01, which is the evenness argued in step 9.

**Common mistake.** Using degrees. If d is an angle in degrees, the ratio `sin(d degrees)/d` does not go to one.

<!-- run:041-02 -->
```python
import math

print("d in degrees   sin(d degrees)/d")
for d in [10.0, 1.0, 0.1, 0.01]:
    ratio = math.sin(math.radians(d)) / d
    print(f"{d:10.2f}     {ratio:.10f}")
print("pi/180 =", f"{math.pi / 180:.10f}")

print()
try:
    print(math.sin(0.0) / 0.0)
except ZeroDivisionError as e:
    print(type(e).__name__, "-", e)
```
<!-- out:041-02 -->
```text
d in degrees   sin(d degrees)/d
     10.00     0.0173648178
      1.00     0.0174524064
      0.10     0.0174532837
      0.01     0.0174532924
pi/180 = 0.0174532925

ZeroDivisionError - float division by zero
```

The ratio settles at `0.0174532925`, which is `π/180`, not 1. The reason: d degrees is `πd/180` radians, so `sin(d degrees)/d = [sin(πd/180)/(πd/180)]·(π/180)`, and the bracket goes to one. Notice the mistake by its size: a "slope of sine at zero" near 0.017 instead of 1 means degrees were used. The repair is to convert to radians before any calculus, or to carry the factor `π/180` as the original text does: the derivative of `sin(πd/180)` with respect to d is `(π/180)cos(πd/180)`. The last four lines of the snippet (the `try`/`except` block) show the second mistake: evaluating the ratio at h=0 itself. Python raises `ZeroDivisionError`. The limit is about nonzero h near zero, never h equal to zero.

#### Idea 2: the companion limit `(cos h−1)/h → 0`

**Say it aloud.** Read `(cos h−1)/h → 0` as "cosine of h minus one, all over h, tends to zero as h tends to zero". By meaning: "near angle zero the horizontal coordinate changes much more slowly than the angle does; its rate of change at zero is zero". On the unit circle this is visible: at the point (1,0) the circle is vertical, so a small turn moves the point up, not sideways.

**How to think about it.** The numerator and the denominator both go to zero, so the ratio could be anything; the work is to rewrite the numerator so that a known limit appears. The standard move is to multiply by the **conjugate** `cos h+1`, which turns `cos h−1` into `cos²h−1`, and the squared identity `sin²h+cos²h=1` from lesson 017 turns that into `−sin²h`. Ask "which factor is small?": one factor of `sin h` is paired with the h below it and gives a limit of one, and the other `sin h` is left over and goes to zero.

**By hand, every step.**

1. Start with `cos h−1`. Multiply and divide by `cos h+1`: `cos h−1=(cos h−1)(cos h+1)/(cos h+1)`. (Multiplying by `(cos h+1)/(cos h+1)`, which equals one. This is allowed because `cos h+1` is not zero for h near zero: it is near 2.)
2. Expand the top: `(cos h−1)(cos h+1)=cos²h−1`. (Difference of squares: `(a−b)(a+b)=a²−b²` with a=cos h and b=1.)
3. Replace `cos²h−1` by `−sin²h`. (From `sin²h+cos²h=1`, subtract 1 and subtract `sin²h` on both sides.)
4. So `cos h−1=−sin²h/(1+cos h)`. This is the identity the original text states.
5. Divide by h, for h≠0: `(cos h−1)/h=−sin²h/[h(1+cos h)]`. (Divide both sides by the nonzero number h.)
6. Split the right side into three factors: `−(sin h/h)·sin h·[1/(1+cos h)]`. (Write `sin²h` as `sin h·sin h` and group.)
7. Take the limit of each factor as h→0: `sin h/h→1` (Idea 1), `sin h→0` (continuity of sine, and sin 0=0), `1/(1+cos h)→1/2` (continuity of cosine and the quotient limit law).
8. Multiply the limits: `−(1)(0)(1/2)=0`. (Product limit law, lesson 038.)

How large is `(cos h−1)/h` for a small h that is not yet zero? Steps 7 and 8 give only the limit, so one more step is needed. Go back to the three factors of step 6. For small h the first factor `sin h/h` is near 1 and the third factor `1/(1+cos h)` is near 1/2. The middle factor `sin h` is near h, because `sin h/h` is near 1 (Idea 1), so `sin h=(sin h/h)·h` is near `1·h`. Put the three together: `(cos h−1)/h≈−(1)(h)(1/2)=−h/2`. This is an approximation for small h, not an equality.

Check with numbers: at h=0.1 the value should be near `−(1)(0.1)(1/2)=−0.05`. The snippet below prints `−0.04995835`.

#### Idea 3: the difference quotient of sine

**Say it aloud.** Read `(sin x)′=cos x` as "the derivative of sine of x is cosine of x". By meaning: "at the angle x, the height of the point on the unit circle changes at a rate equal to the horizontal coordinate there". Read `(cos x)′=−sin x` as "the derivative of cosine of x is minus sine of x"; the minus sign says that when the height is positive, the horizontal coordinate is decreasing. Read `(tan x)′=1/cos²x` as "the derivative of tangent of x is one over cosine squared of x", and `cos²x` means `(cos x)²`, the square of the output, not cosine applied twice.

**How to think about it.** The difference quotient of sine contains `sin(x+h)`. The only tool that opens `sin(x+h)` is the angle addition formula from lesson 017: `sin(x+h)=sin x cos h+cos x sin h`. After that, x is fixed (so `sin x` and `cos x` are constants as far as the limit in h is concerned) and h varies. Collect the terms so that each one carries one of the two limits already proved.

**By hand, every step.** The base point x is any real number; h≠0.

1. Write the difference quotient: `[sin(x+h)−sin x]/h`. (Definition, lesson 039.)
2. Replace `sin(x+h)` by `sin x cos h+cos x sin h`. (Angle addition.) The numerator is now `sin x cos h+cos x sin h−sin x`.
3. Group the two terms that contain `sin x`: `sin x(cos h−1)+cos x sin h`. (Distributive law, used backward to factor out `sin x`.)
4. Divide each term by h: `sin x·(cos h−1)/h+cos x·(sin h)/h`. (Division distributes over a sum.) This is the expression in the original text.
5. Take the limit as h→0. The first term tends to `sin x·0=0` (Idea 2). The second tends to `cos x·1=cos x` (Idea 1). (Sum and product limit laws; `sin x` and `cos x` do not depend on h.)
6. So `(sin x)′=cos x`.

For cosine the same three moves apply with `cos(x+h)=cos x cos h−sin x sin h`; that derivation is Exercise 1, so do it before reading its solution.

Tangent, by the quotient rule of [lesson 040](040_product_quotient_and_chain_rules.md), `(f/g)′=(f′g−fg′)/g²` with f=sin and g=cos, wherever cos x≠0:

1. `f′=cos x` and `g′=−sin x`. (The two derivatives above.)
2. Numerator: `f′g−fg′=cos x·cos x−sin x·(−sin x)`. (Substitute.)
3. Simplify the signs: `cos²x+sin²x`. (Minus times minus is plus.)
4. Replace by 1. (Squared identity.)
5. So `(tan x)′=1/cos²x`.

Check by a different route: at x=0, `tan h/h=(sin h/h)/cos h→1/1=1`, and the formula gives `1/cos²0=1`.

**In Python, line by line.** The snippet computes the two terms of step 4 separately at x=1 and adds them.

<!-- run:041-03 -->
```python
import math

x = 1.0
print("target cos(1) =", f"{math.cos(x):.8f}")
print("      h   (cos h - 1)/h   sin(h)/h    first term  second term   quotient")
for h in [0.5, 0.1, 0.01, 0.001]:
    a = (math.cos(h) - 1) / h
    b = math.sin(h) / h
    first = math.sin(x) * a
    second = math.cos(x) * b
    direct = (math.sin(x + h) - math.sin(x)) / h
    print(f"{h:7.3f}  {a:12.8f}  {b:10.8f}  {first:11.8f}  {second:11.8f}  {direct:10.8f}")
    assert abs(first + second - direct) < 1e-12
```
<!-- out:041-03 -->
```text
target cos(1) = 0.54030231
      h   (cos h - 1)/h   sin(h)/h    first term  second term   quotient
  0.500   -0.24483488  0.95885108  -0.20602144   0.51806945  0.31204800
  0.100   -0.04995835  0.99833417  -0.04203850   0.53940225  0.49736375
  0.010   -0.00499996  0.99998333  -0.00420732   0.54029330  0.53608598
  0.001   -0.00050000  0.99999983  -0.00042074   0.54030222  0.53988148
```

Line by line:

- `x = 1.0` fixes the base point: one radian.
- `a = (math.cos(h) - 1) / h` is the first limit; the column shows it going to zero: `−0.2448`, `−0.0500`, `−0.0050`, `−0.0005`. Each value is close to `−h/2`, as the approximation after step 8 of Idea 2 predicts.
- `b = math.sin(h) / h` is the second limit, going to one.
- `first = math.sin(x) * a` and `second = math.cos(x) * b` are the two terms of step 4.
- `direct = (math.sin(x + h) - math.sin(x)) / h` is the difference quotient computed with no algebra.
- `assert abs(first + second - direct) < 1e-12` stops the program with an error if the two routes disagree by more than `10⁻¹²`. Say: "assert that the absolute difference is below ten to the minus twelve". It passes silently, so the regrouping in steps 2 to 4 is confirmed on these numbers.

Read the last column: `0.3120`, `0.4974`, `0.5361`, `0.5399`, approaching the target `cos(1)≈0.54030231`. Write Q for the quotient. Its error splits exactly as `Q−cos(1)=first+[second−cos(1)]`. The first term contributes most of the error at these steps; the second term contributes too. At h=0.5 the contributions are approximately `−0.206021444408` and `−0.022232857868`, adding to `−0.228254302276` (rounded to twelve decimal places). Even at h=0.001 the printed second term `0.54030222` differs from the printed target `0.54030231`.

**Why a researcher cares.** The original Transformer marks the position of each token with sines and cosines of the position. In this repository that is [code/transformer.py](../../../code/transformer.py), lines 237 and 238: `pe[:, 0::2] = torch.sin(pos * div)` and `pe[:, 1::2] = torch.cos(pos * div)`; the main tutorial explains it in [Chapter 7, section 7.4](../../../tutorial/07_transformer_architecture.md). The angle addition formula used in step 2 above is the reason the paper gives for that choice: the encoding of position `pos+k` is a fixed linear combination of the sine and cosine at position `pos`. The derivative pair `(sin)′=cos`, `(cos)′=−sin` says the same thing for a small shift: moving the position slightly changes each sine coordinate at a rate given by its cosine partner. The practical failure to avoid is the degrees mistake above. Every library function (`math.sin`, `np.sin`, `torch.sin`) expects radians, and a degree-valued input produces numbers that look plausible and slopes that are wrong by the factor 0.01745.

## Construct an exponential from convergent sums

Define factorial by `0!=1` and `n!=1·2·...·n` for positive integers. Consider

```text
E(x) = Σ_(n=0)^∞ x^n/n!.
```

The n=0 term means the constant one, including at x=0. The infinity above the sum means a limit of partial sums, not an instruction to finish infinitely many additions.

First establish existence. At x=0 the series is the constant one followed by zeros, so E(0)=1 directly. For x≠0, in the absolute-value series the ratio of successive terms is `|x|/(n+1)`, at most 1/2 once n is sufficiently large. Its remaining tail is bounded by a convergent geometric series. Nonnegative partial sums are therefore bounded and converge by real completeness. The signed series is Cauchy because the absolute values of its tails tend to zero, so it also converges. This is **absolute convergence**: the series of absolute values has a finite sum.

The addition law follows from binomial grouping:

```text
E(x)E(y)
= Σ_(k=0)^∞ Σ_(j=0)^k x^j y^(k−j)/[j!(k−j)!]
= Σ_(k=0)^∞ (x+y)^k/k! = E(x+y).
```

Why is the infinite grouping legitimate? The absolute double sum is bounded by `E(|x|)E(|y|)`. Terms outside a large diagonal `j+m≤N` have either j>N/2 or m>N/2. Their total absolute contribution is bounded by one series' vanishing tail times the other's complete absolute sum, plus the reverse contribution. It tends to zero. Thus rectangular partial products and diagonal grouping have the same limit; the regrouping does not silently assume arbitrary rearrangements preserve a conditionally convergent sum.

At zero E(0)=1, so the addition law gives `E(x)E(−x)=1`. In particular E never vanishes. Also `E(x)=E(x/2)²>0`. For h>0 the defining positive series gives E(h)>1, hence `E(x+h)=E(x)E(h)>E(x)`: E is strictly increasing without using the mean value theorem.

### Step by step: building the exponential from sums

The section above defines a function E by an infinite sum, proves the sum makes sense for every real x, and proves the **addition law** `E(x)E(y)=E(x+y)`. Nothing about the number e or about powers is assumed; those are connected in the next section. This part goes through the definition, the convergence proof and the addition law one at a time.

#### Idea 1: what the formula `E(x)=Σ x^n/n!` says

**Say it aloud.** Read `n!` as "n factorial". Read `E(x)=Σ_(n=0)^∞ x^n/n!` symbol by symbol as "E of x equals the sum, for n from zero to infinity, of x to the n over n factorial". Read it by meaning as "E of x is the number that the running totals `1`, `1+x`, `1+x+x²/2`, `1+x+x²/2+x³/6`, and so on, approach". Do not say "add up infinitely many terms": no one can finish infinitely many additions, and the symbol does not ask for that. It asks for a limit of finite sums.

**How to think about it.**

1. *What kind of object is E?* A function: one real input x, one real output E(x). The letter n is not an input. It is the **index** of the sum, a counter that is used up inside the sum.
2. *What kind of object is one term?* For fixed x and n, `x^n/n!` is one number.
3. *What is a partial sum?* The **partial sum** `S_N` is the finite sum of the terms with n=0,1,...,N. It is an ordinary number obtained by N additions. The **series** is the sequence of partial sums `S_0, S_1, S_2, ...`, and its **sum** is the limit of that sequence when the limit exists (limits of sequences: [lesson 037](037_real_numbers_sequences_and_completeness.md)).
4. *What is fixed and what varies?* Inside one evaluation, x is fixed and N grows. Across evaluations, x varies.
5. *What would break it?* A sum whose partial sums do not settle. For example `1+1+1+...` has partial sums 1, 2, 3, ... with no limit. So convergence must be proved, and Idea 2 does it.
6. *What is the smallest example?* x=0: every term after the first is zero, so every partial sum is 1 and E(0)=1.
7. *What is it not saying?* It does not yet say that E(x) is "e to the power x". That takes an argument, given in the next section.

**By hand, every step.** First the factorials, then the partial sums of E(2).

1. `0!=1` by definition. `1!=1`. `2!=1·2=2`. `3!=1·2·3=6`. `4!=1·2·3·4=24`. Each factorial is the previous one times the next integer: `n!=(n−1)!·n`. (Definition of factorial.)
2. The n=0 term at x=2: `2⁰/0!=1/1=1`. (The original text says to read the n=0 term as the constant one.)
3. The n=1 term: `2¹/1!=2/1=2`.
4. The n=2 term: `2²/2!=4/2=2`.
5. The n=3 term: `2³/3!=8/6=4/3`. (Divide numerator and denominator by 2.)
6. The n=4 term: `2⁴/4!=16/24=2/3`. (Divide numerator and denominator by 8.)
7. Partial sums: `S_0=1`. `S_1=1+2=3`. `S_2=3+2=5`. `S_3=5+4/3=15/3+4/3=19/3`. `S_4=19/3+2/3=21/3=7`.

A faster route to each term: divide consecutive terms. `[x^(n+1)/(n+1)!]/[x^n/n!]=x/(n+1)`. So each term is the previous term times `x/(n+1)`. At x=2: the n=3 term is the n=2 term times `2/3`, that is `2·(2/3)=4/3`. The n=4 term is `(4/3)·(2/4)=2/3`. Both agree with steps 5 and 6. The snippet below prints these ratios.

#### Idea 2: why the partial sums converge (absolute convergence)

**Say it aloud.** Read "the series converges absolutely" as "the series made from the absolute values of the terms has a finite sum". Read `|x|/(n+1)` as "the absolute value of x, over n plus one"; by meaning, "the factor by which the size of a term changes from one term to the next".

**How to think about it.** The terms can grow at first: at x=2 the terms go 1, 2, 2 before they shrink. What matters is the far end. The ratio `|x|/(n+1)` has a fixed top and a growing bottom, so it eventually drops below 1/2 and stays there. From that point on, each term is at most half the one before, and a sum of repeated halvings is finite: `1/2+1/4+1/8+...=1` (the geometric sum of [lesson 015](../02_algebra/015_sequences_sums_and_recurrences.md), with its limit). So the question to ask is "from which n onward is the ratio at most 1/2?" and then "how large can everything after that be?"

**By hand, every step.** Bound the tail of E(2) after the n=4 term.

1. The ratio from term n to term n+1 is `2/(n+1)`. It is at most 1/2 when `n+1≥4`, that is when n≥3. (Solve `2/(n+1)≤1/2`: multiply both sides by the positive number `2(n+1)` to get `4≤n+1`.)
2. So the n=5 term is at most half the n=4 term, the n=6 term at most a quarter of it, and so on. (Apply step 1 repeatedly.)
3. The n=4 term is `2/3`. The tail `term_5+term_6+term_7+...` is therefore at most `(2/3)(1/2+1/4+1/8+...)`. (Factor out the n=4 term.)
4. The bracket equals 1. (Geometric sum with first term 1/2 and ratio 1/2: `(1/2)/(1−1/2)=1`.)
5. So the tail is at most `2/3`, and every partial sum from `S_4` on lies between `S_4=7` and `7+2/3≈7.667`. (All terms are positive, so the partial sums increase; they can never pass `S_4` plus the tail bound.)
6. An increasing sequence that is bounded above converges. (Real completeness, lesson 037.) So E(2) exists, and `7≤E(2)≤7.667`.

Check: the snippet prints `math.exp(2) = 7.389056`, inside the interval.

For a negative x the terms change sign and the partial sums go up and down, so "increasing and bounded" is not available. The argument is run on the absolute values `|x|^n/n!` (which are the terms of `E(|x|)`), and then the signed series is shown to be **Cauchy**: its partial sums eventually stay within any chosen distance of each other, because the distance between two partial sums is at most a tail of the absolute series. Lesson 037 proved that a Cauchy sequence of real numbers converges. That is the meaning of the sentence "the signed series is Cauchy because the absolute values of its tails tend to zero".

**In Python, line by line.** Exact arithmetic with `fractions.Fraction`, so that the partial sums are the same fractions as in the hand work.

<!-- run:041-04 -->
```python
from fractions import Fraction
import math

def factorial(n):
    result = 1
    for k in range(1, n + 1):
        result = result * k
    return result

print([factorial(n) for n in range(7)])

x = Fraction(2)
partial = Fraction(0)
print(" n   term x^n/n!   ratio to previous   partial sum      as a float")
previous = None
for n in range(9):
    term = x**n / factorial(n)
    partial = partial + term
    ratio = "-" if previous is None else str(term / previous)
    print(f"{n:2d}   {str(term):>10}   {ratio:>10}          {str(partial):>10}   {float(partial):.6f}")
    previous = term
print("math.exp(2) =", f"{math.exp(2):.6f}")
```
<!-- out:041-04 -->
```text
[1, 1, 2, 6, 24, 120, 720]
 n   term x^n/n!   ratio to previous   partial sum      as a float
 0            1            -                   1   1.000000
 1            2            2                   3   3.000000
 2            2            1                   5   5.000000
 3          4/3          2/3                19/3   6.333333
 4          2/3          1/2                   7   7.000000
 5         4/15          2/5              109/15   7.266667
 6         4/45          1/3              331/45   7.355556
 7        8/315          2/7              155/21   7.380952
 8        2/315          1/4            2327/315   7.387302
math.exp(2) = 7.389056
```

Line by line:

- `def factorial(n):` defines a function. The loop multiplies `result` by 1, then 2, up to n. For n=0 the loop body never runs (`range(1, 1)` is empty), and the function returns 1, which matches the definition `0!=1`.
- `print([factorial(n) for n in range(7)])` builds a list with a **list comprehension**: "factorial of n, for n in the range zero to six". The output is `[1, 1, 2, 6, 24, 120, 720]`.
- `x = Fraction(2)` makes the exact number two. Arithmetic with it stays exact.
- `partial = Fraction(0)` starts the running total at zero. `previous = None` records that there is no earlier term yet; `None` is Python's value for "nothing here".
- `term = x**n / factorial(n)` is the n-th term. `partial = partial + term` rebinds `partial` to the new running total. Say: "partial gets partial plus term".
- `ratio = "-" if previous is None else str(term / previous)` is a **conditional expression**: it produces the text `"-"` on the first pass and the text of the exact ratio afterward.
- The f-string format `{str(term):>10}` right-aligns the text in a field of 10 characters.

Read the ratio column: `2, 1, 2/3, 1/2, 2/5, 1/3, 2/7, 1/4`. These are `2/(n)` for the term with index n, as the faster route predicted, and from the n=4 term on they are at most 1/2. Read the partial sums: `19/3` at n=3 and `7` at n=4 match the hand work, and the float column climbs to 7.387302 against the true 7.389056.

**Picture.** Look at the left panel first. The horizontal axis is the index n of the term. The hatched blue bars are the terms `2^n/n!`: they rise to 2, stay at 2, then fall quickly. The red line with round markers is the running partial sum. The dashed black line is the value `exp(2)`. Conclude that the bars become negligible after n=6 and the partial sums level off against the dashed line: that levelling off is what "the series converges" means. The right panel belongs to the next section.

![Left: bars for the terms two to the n over n factorial and a rising line of partial sums levelling off at exp of two. Right: the slope of E from zero to h lying between the lines one plus two times absolute h and one minus two times absolute h](../../figures/041_exp_partial_sums.png)

#### Idea 3: the addition law `E(x)E(y)=E(x+y)`

**Say it aloud.** Read `E(x)E(y)=E(x+y)` as "E of x times E of y equals E of x plus y". By meaning: "adding inputs multiplies outputs". Do not read it as "E of x plus E of y": the sum is inside the function on the right, and the product is outside on the left.

**How to think about it.** Multiplying two sums gives every product of one term from the first with one term from the second. Arrange those products in a grid: row j holds the term `x^j/j!`, column m holds `y^m/m!`. The product of the partial sums up to N is the sum over the square of cells with j≤N and m≤N (a "rectangle"). The proof collects the cells along **diagonals** j+m=k instead, because every cell on diagonal k has total degree k and the cells on one diagonal add up to `(x+y)^k/k!` by the binomial theorem ([lesson 019](../02_algebra/019_counting_and_combinatorics.md)). The care is in the last step: a rectangle and a triangle of diagonals do not contain the same cells, so one must show that the cells in one but not the other add up to something that goes to zero.

**By hand, every step.** The diagonal k=2, first with symbols, then with x=1/2 and y=1/3.

1. The cells with j+m=2 are (j,m)=(0,2), (1,1), (2,0). (List them.)
2. Their terms are `x⁰y²/(0!2!)`, `x¹y¹/(1!1!)`, `x²y⁰/(2!0!)`, that is `y²/2`, `xy`, `x²/2`. (Substitute the factorials 1, 1, 2.)
3. Add: `x²/2+xy+y²/2`. Factor out 1/2: `(x²+2xy+y²)/2`. (Distributive law.)
4. Recognise the square: `x²+2xy+y²=(x+y)²`. (Expansion of a square, lesson 011.)
5. So diagonal 2 contributes `(x+y)²/2!`, which is the k=2 term of `E(x+y)`.
6. With x=1/2 and y=1/3: `x+y=3/6+2/6=5/6`. `(5/6)²=25/36`. Divide by 2: `25/72`.

For a general diagonal k the same thing happens: `1/[j!(k−j)!]` equals `(1/k!)·k!/[j!(k−j)!]`, and `k!/[j!(k−j)!]` is the binomial coefficient "k choose j", so the diagonal sums to `(1/k!)Σ_j (k choose j) x^j y^(k−j)=(x+y)^k/k!`.

Now the cells outside the diagonals. Fix N. A cell (j,m) of the N-by-N rectangle that is not on any diagonal k≤N has j+m>N, so at least one of j, m exceeds N/2. Its absolute value is a product of a term of `E(|x|)` and a term of `E(|y|)`. Adding all such cells gives at most (tail of `E(|x|)` beyond N/2) times (all of `E(|y|)`) plus (all of `E(|x|)`) times (tail of `E(|y|)` beyond N/2). Both tails go to zero as N grows (Idea 2), and the "all of" factors are fixed numbers. So the difference between the rectangle and the diagonals goes to zero, and both have the same limit. This is where absolute convergence is used: the bound is on absolute values, so no cancellation between positive and negative cells is being relied on.

Three consequences, each one line.

1. `E(x)E(−x)=E(x+(−x))=E(0)=1`. (Addition law with y=−x.) A product equal to 1 has no zero factor, so `E(x)≠0` for every x, and `E(−x)=1/E(x)`.
2. `E(x)=E(x/2+x/2)=E(x/2)·E(x/2)=E(x/2)²`. A square of a nonzero real number is positive, so `E(x)>0`.
3. For h>0, `E(h)=1+h+h²/2+...>1` because every term after the first is positive. So `E(x+h)=E(x)E(h)>E(x)`. (Multiply `E(h)>1` by the positive number E(x).) E is strictly increasing.

**In Python, line by line.**

<!-- run:041-05 -->
```python
from fractions import Fraction
from math import comb, factorial

def partial_E(x, N):
    return sum(x**n / factorial(n) for n in range(N + 1))

x, y = Fraction(1, 2), Fraction(1, 3)

k = 2
grouped = sum(x**j * y**(k - j) / (factorial(j) * factorial(k - j)) for j in range(k + 1))
print("k = 2 diagonal:", grouped, "  (x+y)^2/2! =", (x + y)**2 / factorial(2))
print("binomial coefficients for k = 2:", [comb(2, j) for j in range(3)])

print(" N   rectangle product - diagonal sum")
for N in [2, 4, 8, 12]:
    rectangle = partial_E(x, N) * partial_E(y, N)
    diagonal = partial_E(x + y, N)
    print(f"{N:2d}   {float(rectangle - diagonal):.3e}")
```
<!-- out:041-05 -->
```text
k = 2 diagonal: 25/72   (x+y)^2/2! = 25/72
binomial coefficients for k = 2: [1, 2, 1]
 N   rectangle product - diagonal sum
 2   7.639e-02
 4   3.420e-03
 8   5.741e-07
12   1.593e-11
```

Line by line:

- `from math import comb, factorial` takes two functions from the standard library: `comb(k, j)` is the binomial coefficient and `factorial` is the factorial.
- `partial_E(x, N)` returns the partial sum `S_N` as an exact fraction. `sum(... for n in range(N + 1))` adds the terms produced by the **generator expression** inside it.
- `grouped = sum(...)` adds the three cells of diagonal k=2. The output `25/72` equals `(x+y)²/2!`, which the same line prints.
- `[comb(2, j) for j in range(3)]` prints `[1, 2, 1]`, the coefficients in `x²+2xy+y²`.
- In the loop, `rectangle` is the product of two partial sums and `diagonal` is the partial sum of `E(x+y)`; their difference is the total of the cells in the rectangle that lie beyond diagonal N.

Read the last table: the difference is `0.076` at N=2, `0.0034` at N=4, `5.7e-07` at N=8 and `1.6e-11` at N=12. For these positive x and y it is strictly positive at every N≥1, and it goes to zero. The reason for "strictly positive": the difference is the sum of the cells with j≤N, m≤N and j+m>N; for positive x and y every such cell is a positive number, and there is at least one of them, the cell (N,N), because 2N>N when N≥1. At N=0 the rectangle and the triangle are the same single cell (0,0), so the difference is exactly 0. When x or y is 0, or when they have opposite signs, the leftover cells can add to zero: with x=1 and y=−2/3 the difference at N=2 is exactly 0 (exact arithmetic with `Fraction`). That is the precise sense in which "the product of the sums equals the sum over diagonals".

**Common mistake.** Trusting the series as a way to compute E(x) in floating point for a large negative x. The mathematics converges for every x. The arithmetic does not survive.

<!-- run:041-24 -->
```python
import math

def E_series(x, terms):
    total = 0.0
    term = 1.0
    largest = 0.0
    for n in range(terms):
        total = total + term
        largest = max(largest, abs(term))
        term = term * x / (n + 1)
    return total, largest

for x in [10.0, -20.0]:
    total, largest = E_series(x, 200)
    print(f"x = {x:6.1f}   series in floats {total:.6e}   math.exp {math.exp(x):.6e}   largest term {largest:.3e}")

positive, _ = E_series(20.0, 200)
print(f"1 / E(20) = {1 / positive:.6e}")
```
<!-- out:041-24 -->
```text
x =   10.0   series in floats 2.202647e+04   math.exp 2.202647e+04   largest term 2.756e+03
x =  -20.0   series in floats 5.621884e-09   math.exp 2.061154e-09   largest term 4.310e+07
1 / E(20) = 2.061154e-09
```

For x=10 the float series matches `math.exp`. For x=−20 it prints `5.621884e-09`, while the true value is `2.061154e-09`: wrong in the first digit. The cause is printed in the last column: the largest term has size `4.3e+07`. Terms that large, with alternating signs, must cancel down to a result near `2e-09`. A float carries about 16 significant digits, so each large term has a rounding error near `4e+07 × 1e-16 = 4e-09`, as large as the answer. Notice the mistake by comparing two routes, here the series and `math.exp`. The repair uses the addition law: `E(−20)=1/E(20)`, and the series for E(20) has only positive terms, so nothing cancels. The last line shows it: `2.061154e-09`. A true identity can be a bad algorithm; the original text makes the same point about softplus later.

**Why a researcher cares.** The addition law is the reason softmax can be computed safely. Softmax turns a list of scores `z_1,...,z_K` (a network's raw output scores, called **logits**) into `E(z_i)/Σ_j E(z_j)`. Subtracting the same number c from every score multiplies the numerator and every term of the denominator by `E(−c)`, which cancels, so the output is unchanged. Implementations choose c as the largest score, so the largest exponent is 0 and nothing overflows. The main tutorial introduces softmax in [Chapter 3, section 3.5](../../../tutorial/03_neural_networks_from_zero.md) and treats overflow in [Chapter 40, section 40.3](../../../tutorial/40_numerics_and_mixed_precision.md). The positivity fact `E(x)>0` is why softmax outputs are positive and can be read as probabilities. A researcher who does not know the shift property will see `inf` or `nan` in a loss when logits grow, and will not know that one subtraction fixes it without changing the mathematics.

## Differentiate the exponential without differentiating its series term by term

For |h|≤1/2, the series tail obeys

```text
|E(h)−1−h| ≤ Σ_(n=2)^∞ |h|^n ≤ 2h².
```

Therefore `(E(h)−1)/h→1`. The addition law then gives

```text
[E(x+h)−E(x)]/h = E(x)[E(h)−1]/h → E(x).
```

We have proved E′=E. Differentiability supplies continuity. Set e=E(1). The addition law and positivity identify `E(p/q)` with the positive q-th root of `e^p` for integer p and positive integer q. Thus E agrees with earlier e-based powers on rational inputs. Continuity and the density of rationals identify it with their continuous real extension, so E(x)=e^x.

This e also matches the earlier limit description. The binomial expansion gives

```text
(1+1/n)^n = Σ_(k=0)^n [1/k!] Π_(j=0)^(k−1)(1−j/n).
```

Π means multiply the listed factors, with an empty product equal to one. Each product lies between zero and one and approaches one for fixed k as n grows. The tail beyond any fixed K is bounded by the tail of `Σ 1/k!`; the first K terms approach their corresponding exponential terms. Choosing K to control the tail and then n to control the finite prefix proves `(1+1/n)^n→E(1)`. No additional identification of e is being assumed.

### Step by step: the derivative of E, and why E(x) is e to the x

The section above proves `E′=E` in two moves: the slope of E at zero is 1, and the addition law carries that slope to every other point. It then shows that E agrees with the powers of the number `e=E(1)` and with the limit `(1+1/n)^n`. This part slows each move down.

#### Idea 1: the slope of E at zero is one

**Say it aloud.** Read `|E(h)−1−h| ≤ 2h²` as "the absolute value of E of h, minus one, minus h, is at most two h squared". By meaning: "near zero, E(h) differs from the straight line 1+h by an error that shrinks like the square of h". Read `(E(h)−1)/h → 1` as "E of h minus one, over h, tends to one as h tends to zero"; by meaning, "the slope of E at the input zero is one".

**How to think about it.** `E(h)−1−h` is the series with its first two terms removed: `h²/2!+h³/3!+...`. Every term has at least two factors of h. The plan is to bound the whole tail by a geometric sum that starts at `h²`. Then divide by h once: one factor of h is still left, and it goes to zero. In the language of lesson 039, the tail is a remainder that is `o(h)`. Ask where the restriction `|h|≤1/2` comes from: it is what makes the geometric sum at most twice its first term.

**By hand, every step.** Assume `0<|h|≤1/2`.

1. `E(h)−1−h=Σ_(n=2)^∞ h^n/n!`. (Remove the n=0 term, which is 1, and the n=1 term, which is h.)
2. `|E(h)−1−h| ≤ Σ_(n=2)^∞ |h|^n/n!`. (The absolute value of a sum is at most the sum of the absolute values: the triangle inequality, applied to partial sums and kept in the limit.)
3. `|h|^n/n! ≤ |h|^n`. (Dividing by `n!≥1` does not increase a nonnegative number.) So the sum is at most `Σ_(n=2)^∞ |h|^n=|h|²+|h|³+|h|⁴+...`.
4. That is a geometric sum with first term `|h|²` and ratio `|h|`. Its value is `|h|²/(1−|h|)`. (Geometric sum, valid because `|h|<1`.)
5. Since `|h|≤1/2`, `1−|h|≥1/2`, so `1/(1−|h|)≤2`. (Taking the reciprocal of positive numbers reverses the inequality.)
6. So `|E(h)−1−h| ≤ 2|h|²=2h²`.
7. Divide by `|h|`: `|(E(h)−1)/h−1| ≤ 2|h|`. (Left side: `(E(h)−1−h)/h=(E(h)−1)/h−1`. Dividing by the positive number `|h|` keeps the direction.)
8. As h→0, `2|h|→0`, so `(E(h)−1)/h→1`. (Squeeze theorem: the distance from 1 is trapped between 0 and `2|h|`.)

With numbers, at h=0.1: `E(0.1)=1+0.1+0.005+0.000167+...≈1.105171`. Subtract 1 and 0.1: `0.005171`. The bound is `2(0.1)²=0.02`. And `(E(0.1)−1)/0.1≈0.105171/0.1=1.05171`, which is within `2(0.1)=0.2` of 1.

**Picture.** Look at the right panel of the picture in the previous part. The horizontal axis is the increment h and the vertical axis is the slope `(E(h)−1)/h` of the line from the point (0, E(0)) to the point (h, E(h)). The solid blue curve is that slope. The dashed orange line `1+2|h|` and the dash-dot green line `1−2|h|` are the bounds from step 7. They form a wedge that closes at the open circle (0, 1). Conclude that the slope has to pass through 1 in the limit, although the slope is not defined at h=0 itself.

#### Idea 2: the addition law moves the slope to every point

**Say it aloud.** Read `[E(x+h)−E(x)]/h = E(x)[E(h)−1]/h → E(x)` as "the difference quotient of E at x equals E of x times the difference quotient of E at zero, which tends to E of x". Read `E′=E` as "E prime equals E"; by meaning, "at every input, the rate of change of E equals the current value of E". A quantity that grows at a rate equal to its own size: that is the defining property of exponential growth.

**How to think about it.** x is fixed; h varies. The addition law splits `E(x+h)` into `E(x)E(h)`, and then `E(x)` is a common factor that does not depend on h. So the whole h-dependence is the quotient already handled in Idea 1. Ask "what was not done?" No infinite sum was differentiated term by term. Swapping "differentiate" with "sum infinitely many terms" is a separate theorem with its own hypotheses, and this proof does not need it.

**By hand, every step.**

1. `[E(x+h)−E(x)]/h`. (Difference quotient of E at x.)
2. Replace `E(x+h)` by `E(x)E(h)`. (Addition law.) The numerator is `E(x)E(h)−E(x)`.
3. Factor: `E(x)[E(h)−1]`. (Distributive law.)
4. So the quotient is `E(x)·[E(h)−1]/h`.
5. As h→0 the second factor tends to 1 (Idea 1) and the first factor does not change. So the limit is `E(x)·1=E(x)`. (Constant multiple limit law.)

Check with numbers at x=1.5 and h=0.01: `E(1.5)≈4.48168907` and `[E(0.01)−1]/0.01≈1.00501671`, product `≈4.50417240` (eight decimals kept at each step). The snippet prints the same number for the direct quotient. Keep enough digits in the factors: with only six decimals, `4.481689×1.005017=4.504173633713`, which rounds to 4.504174 and is already wrong in the sixth decimal.

#### Idea 3: E(x) is the power e^x, and e is also the limit of (1+1/n)^n

**Say it aloud.** Read `e=E(1)` as "e is defined as E of one". Read `E(p/q)` as "E of p over q" and "the positive q-th root of e to the p" as it is written. Read `(1+1/n)^n → E(1)` as "one plus one over n, all to the power n, tends to E of one as n grows". Read `Π` as "the product of", in the same way that Σ is "the sum of".

**How to think about it.** The addition law is the law of exponents `b^(s+t)=b^s b^t` in disguise. Any function that turns sums into products and equals e at the input 1 must agree with powers of e on whole numbers, then on fractions. Real exponents are then settled by continuity, because every real number is a limit of fractions. Ask at each stage "which inputs have I covered so far?"

**By hand, every step.**

1. `E(2)=E(1+1)=E(1)E(1)=e·e=e²`. (Addition law.) Repeating, `E(p)=e^p` for every positive integer p.
2. `E(1/2)·E(1/2)=E(1/2+1/2)=E(1)=e`. So `E(1/2)` is a number whose square is e. (Addition law.)
3. `E(1/2)>0`. (Consequence 2 of the previous part.) The only positive number whose square is e is `√e`. So `E(1/2)=√e=e^(1/2)`.
4. The same argument with q equal factors gives `E(1/q)=` the positive q-th root of e, and then `E(p/q)=E(1/q)^p=e^(p/q)`. Negative fractions follow from `E(−x)=1/E(x)`.
5. E is differentiable (Idea 2), so E is continuous (lesson 039). The function `e^x` on real x was defined in lesson 014 as the continuous extension of the rational powers. Two continuous functions that agree on every fraction agree everywhere, because fractions come arbitrarily close to every real number. So `E(x)=e^x`.

The limit `(1+1/n)^n`, with n=2 as the small case.

1. `(1+1/2)²=(3/2)²=9/4=2.25`. (Direct.)
2. By the binomial formula in the original text, the k=0 term is 1, the k=1 term is `(1/1!)(1−0/2)=1`, and the k=2 term is `(1/2!)(1−0/2)(1−1/2)=(1/2)(1)(1/2)=1/4`. (For k=1 the product has the single factor with j=0; for k=2 it has the factors with j=0 and j=1.)
3. Sum: `1+1+1/4=2.25`. It matches step 1.
4. Compare with the first three terms of E(1): `1+1+1/2`. The k=2 term is smaller (1/4 against 1/2) because of the factor `(1−1/2)`. As n grows that factor becomes `(1−1/n)`, which goes to 1, so each fixed term approaches the matching term of E(1).

Where the factors `(1−j/n)` come from, for a general n and a fixed k between 0 and n.

1. The binomial theorem (lesson 019) gives `(1+1/n)^n=Σ_(k=0)^n (n choose k)(1/n)^k`. (Expand `(a+b)^n` with a=1 and b=1/n; every power of a is 1.)
2. `(n choose k)=n!/[k!(n−k)!]`. Cancel the factors `1·2·…·(n−k)` that `n!` and `(n−k)!` share: `(n choose k)=n(n−1)…(n−k+1)/k!`. The top now has exactly k factors. (Definition of the binomial coefficient; cancel common factors.)
3. Multiply by `(1/n)^k=1/n^k`: `(n choose k)(1/n)^k=(1/k!)·n(n−1)…(n−k+1)/n^k`. (Multiply fractions.)
4. The k factors on top and the k factors n below can be paired one to one: `n(n−1)…(n−k+1)/n^k=(n/n)·((n−1)/n)·…·((n−k+1)/n)`. (Split one fraction into a product of k fractions.)
5. Each paired fraction is `(n−j)/n=1−j/n` for j=0, 1, …, k−1. (Divide each term of the top by n.)
6. So the k-th term is `(1/k!)Π_(j=0)^(k−1)(1−j/n)`, the formula in the original text. For k=0 there are no factors, the empty product is 1, and the term is `1/0!=1`.

Check with n=3: the binomial terms are `1, 3·(1/3)=1, 3·(1/9)=1/3, 1·(1/27)=1/27`, and the product formula gives `1`, `1`, `(1/2)(1)(2/3)=1/3` and `(1/6)(1)(2/3)(1/3)=1/27`. Both add to `64/27=(4/3)³`. (Checked with `fractions.Fraction`.)

**A correction to the text above.** The original text says "the first K terms approach their corresponding exponential terms". The tail it has just bounded is the terms with k>K, so the part left over is k=0, 1, …, K, which is K+1 terms, not K. The argument is unchanged: any fixed finite number of terms approaches the matching terms of E(1), so read "the first K terms" as "the terms with k≤K".

**In Python, line by line.** Plain Python floats. The function `E` adds the first 30 terms of the series.

<!-- run:041-06 -->
```python
import math

def E(x, terms=30):
    total = 0.0
    term = 1.0
    for n in range(terms):
        total = total + term
        term = term * x / (n + 1)
    return total

print("     h    (E(h)-1)/h    |E(h)-1-h|     2h^2     inside bound")
for h in [0.5, 0.1, 0.01, -0.01, -0.5]:
    slope = (E(h) - 1) / h
    gap = abs(E(h) - 1 - h)
    print(f"{h:6.2f}   {slope:.8f}   {gap:.3e}   {2 * h * h:.3e}   {gap <= 2 * h * h}")

x = 1.5
print()
print("E(1.5) =", f"{E(x):.8f}", "  math.exp(1.5) =", f"{math.exp(x):.8f}")
for h in [0.1, 0.01, 0.001]:
    quotient = (E(x + h) - E(x)) / h
    factored = E(x) * (E(h) - 1) / h
    print(f"h = {h:5.3f}   quotient {quotient:.8f}   E(x)(E(h)-1)/h {factored:.8f}")

print()
for n in [1, 10, 100, 10000]:
    print(f"(1 + 1/{n})^{n} = {(1 + 1 / n) ** n:.8f}")
print("E(1) =", f"{E(1.0):.8f}")
```
<!-- out:041-06 -->
```text
     h    (E(h)-1)/h    |E(h)-1-h|     2h^2     inside bound
  0.50   1.29744254   1.487e-01   5.000e-01   True
  0.10   1.05170918   5.171e-03   2.000e-02   True
  0.01   1.00501671   5.017e-05   2.000e-04   True
 -0.01   0.99501663   4.983e-05   2.000e-04   True
 -0.50   0.78693868   1.065e-01   5.000e-01   True

E(1.5) = 4.48168907   math.exp(1.5) = 4.48168907
h = 0.100   quotient 4.71343354   E(x)(E(h)-1)/h 4.71343354
h = 0.010   quotient 4.50417240   E(x)(E(h)-1)/h 4.50417240
h = 0.001   quotient 4.48393066   E(x)(E(h)-1)/h 4.48393066

(1 + 1/1)^1 = 2.00000000
(1 + 1/10)^10 = 2.59374246
(1 + 1/100)^100 = 2.70481383
(1 + 1/10000)^10000 = 2.71814593
E(1) = 2.71828183
```

Line by line:

- `def E(x, terms=30):` has a **default value**: calling `E(0.5)` uses 30 terms.
- Inside, `term` starts at 1.0, the n=0 term. `total = total + term` adds it. `term = term * x / (n + 1)` turns the n-th term into the next one with the ratio `x/(n+1)` from the previous part. No factorial is computed directly.
- `slope = (E(h) - 1) / h` is the slope at zero. `gap = abs(E(h) - 1 - h)` is the left side of the bound, and `2 * h * h` the right side. `gap <= 2 * h * h` prints `True` in every row, including the rows with negative h.
- In the second block, `quotient` is the difference quotient at x=1.5 with no algebra, and `factored` is step 4 of Idea 2. The two columns agree to all printed digits.
- The last loop prints `(1 + 1/n)^n` for growing n. `**` is the power operator.

Read the first table: the slope is `1.2974`, `1.0517`, `1.0050` for positive h and `0.9950` for h=−0.01. The slope minus 1 is about `h/2` (negative when h is negative: `0.99501663−1≈−0.00498` at h=−0.01), so the distance from 1 is about `|h|/2`, well inside the proved bound `2|h|`. Read the last block: `(1+1/n)^n` reaches only `2.71814593` at n=10000, while 30 terms of the series give `2.71828183`. Both converge to e. The series converges far faster.

**Common mistake.** Pushing n very high in `(1+1/n)^n` to "get more digits of e".

<!-- run:041-26 -->
```python
import math

for k in [4, 8, 12, 15, 16, 17]:
    n = 10.0**k
    inside = 1 + 1 / n
    print(f"n = 1e{k:02d}   1 + 1/n = {inside!r:22s}  (1 + 1/n)^n = {inside**n:.10f}")
print(f"math.e =  {math.e:.10f}")
```
<!-- out:041-26 -->
```text
n = 1e04   1 + 1/n = 1.0001                  (1 + 1/n)^n = 2.7181459268
n = 1e08   1 + 1/n = 1.00000001              (1 + 1/n)^n = 2.7182817983
n = 1e12   1 + 1/n = 1.000000000001          (1 + 1/n)^n = 2.7185234960
n = 1e15   1 + 1/n = 1.000000000000001       (1 + 1/n)^n = 3.0350352065
n = 1e16   1 + 1/n = 1.0                     (1 + 1/n)^n = 1.0000000000
n = 1e17   1 + 1/n = 1.0                     (1 + 1/n)^n = 1.0000000000
math.e =  2.7182818285
```

At `n=1e08` the result is good to seven decimal places. At `n=1e12` it is worse (`2.71852`). At `n=1e15` it is `3.035`. At `n=1e16` it is exactly `1.0`. The second column shows why: a float has about 16 significant digits, so `1+1/n` is rounded to the nearest float, and at `n=1e16` the nearest float to `1.0000000000000001` is `1.0`. One raised to any power is one. Notice the mistake by watching the trend reverse: a quantity that should improve as n grows starts getting worse. The repair is to use a formula that does not add a tiny number to 1 (the series, or `math.exp(1)`, or `math.log1p` when a logarithm of `1+t` is needed). The same rounding is behind the stable sigmoid and softplus formulas at the end of this lesson.

**Why a researcher cares.** For one example with one correct class, **cross-entropy** is minus the natural logarithm of the probability assigned to that class. A **one-hot target** is a list with 1 at the correct class and 0 at every other class. The **gradient with respect to the logits** is a list of slopes: change each logit in turn while holding the others fixed. `E′=E` helps make that gradient for softmax with cross-entropy the short expression "probabilities minus one-hot target": differentiating an exponential gives the exponential back, so the probability reappears in its own derivative. For probabilities `(0.2,0.7,0.1)` with the second class correct, subtract the target `(0,1,0)` entry by entry: `(0.2−0,0.7−1,0.1−0)=(0.2,−0.3,0.1)`. These are slopes with respect to logits, not with respect to probabilities or weights. The main tutorial derives and uses that gradient in [Chapter 15, section 15.9](../../../tutorial/15_backprop_by_hand.md). The same property explains instability: a quantity whose rate of growth equals its size doubles over every fixed input interval of length `ln 2≈0.693`, so a logit that drifts upward by 7 multiplies its exponential by about 1097. In research, "the loss became `nan`" is very often an exponential that was given an input a little too large.

## Inverting a function also requires hypotheses

Suppose f is continuous and strictly monotone on an interval, with inverse g on its range. Let c be an interior point and d=f(c). Assume f is differentiable at c and f′(c)≠0. Lesson 038 established continuity of this inverse. For an output change h, set `u=g(d+h)−g(d)`. Then u→0, and u≠0 whenever h≠0 because the inverse is one-to-one.

Since `h=f(c+u)−f(c)`,

```text
[g(d+h)−g(d)]/h
= 1 / ([f(c+u)−f(c)]/u) → 1/f′(c).
```

This proves inverse differentiability rather than presupposing it in a chain-rule calculation. The rule is `g′(d)=1/f′(g(d))`. A zero original derivative prevents this argument: the cube function has derivative zero at zero, while its inverse cube root has no finite derivative there.

For the positive square root, invert u² on u>0 to obtain `d√x/dx=1/(2√x)` for x>0. At zero, its right-hand quotient `√h/h=1/√h` grows without bound. The real square root's domain includes zero, but its finite derivative domain does not.

### Step by step: the derivative of an inverse function

An **inverse function** undoes another function: if f sends c to d, the inverse g sends d back to c. The section above proves that when f has a nonzero derivative at c, the inverse has a derivative at d, and the two derivatives are reciprocals. This part separates the statement, the proof, and the two worked cases (cube root and square root).

#### Idea 1: what the rule `g′(d)=1/f′(g(d))` says

**Say it aloud.** Read `g′(d)=1/f′(g(d))` symbol by symbol as "g prime of d equals one over f prime of g of d". Read it by meaning as "the rate of the inverse at an output d of f is one over the rate of f at the input that produced d". Two readings are wrong and common. "One over f prime of d" evaluates the original derivative at the wrong place: f′ takes inputs of f, and d is an output of f. And "g is one over f" confuses the inverse function with the **reciprocal** `1/f`; the inverse reverses the mapping, the reciprocal divides one by the output.

**How to think about it.**

1. *What kind of objects are these?* f and g are functions. c is an input of f. d=f(c) is an output of f and an input of g. `f′(c)` and `g′(d)` are numbers.
2. *What are the units?* If f takes seconds to metres, `f′` has units metres per second. Then g takes metres to seconds and `g′` has units seconds per metre. Seconds per metre is the reciprocal of metres per second, so the units already suggest the rule.
3. *What is fixed and what varies?* The matched pair (c, d) is fixed. The output change h varies and tends to zero, and with it the input change u.
4. *What would break it?* `f′(c)=0`: the reciprocal does not exist. A function that is not one-to-one: then there is no inverse to differentiate. A function that is not continuous and strictly monotone on an interval: lesson 038's theorem that the inverse is continuous would not apply.
5. *What is the smallest example?* `f(u)=2u`, with inverse `g(v)=v/2`. `f′=2` everywhere and `g′=1/2` everywhere.
6. *What is it not saying?* The rule itself says nothing about a point where `f′(c)=0`, because there is no `1/0`. But the same hypotheses settle that case too: **when `f′(c)=0`, the inverse has no finite derivative at d.** First route: steps 1 to 9 of the proof below still work, and in step 8 the denominator `[f(c+u)−f(c)]/u` is never zero (f is strictly monotone, so `f(c+u)≠f(c)`) and tends to 0, so the size of the inverse's quotient grows without bound. Second route: if `g′(d)` were a finite number L, the chain rule of lesson 040 (g differentiable at `d=f(c)`, f differentiable at c) applied to `g(f(x))=x` at c would give `L·f′(c)=1`, that is `L·0=1`, which is impossible. What a direct look at the quotient still adds is the kind of failure, for example whether it grows through positive values only, as for the cube root at 0 in Idea 3.

**Picture.** Look first at the dotted grey line `y=x`: it is a mirror. The solid blue curve is `f(x)=exp(x)` and the dashed red curve is its inverse `g(x)=ln(x)`; each is the mirror image of the other, because swapping the two coordinates of a point (c, d) gives the point (d, c). The round blue marker is the point (1, 2.718) on f, with a short tangent line of slope 2.718. The square red marker is its mirror point (2.718, 1) on g, with a tangent of slope 0.368. Conclude: mirroring swaps "rise" and "run", so a slope of rise over run becomes run over rise. `1/2.718≈0.368`.

![The graphs of exp and ln as mirror images in the line y equals x, with a tangent of slope 2.718 at the point one, e on exp and a tangent of slope 0.368 at the mirror point e, one on ln](../../figures/041_inverse_reflection.png)

#### Idea 2: the proof, one move at a time

**Say it aloud.** Read `u=g(d+h)−g(d)` as "u is the change in the inverse's output when its input changes from d to d plus h". Read `h=f(c+u)−f(c)` as "h is the change in f's output when its input changes from c to c plus u". These two sentences describe the same pair of changes from the two sides.

**How to think about it.** State the proof's task before reading it. *To show:* the difference quotient `[g(d+h)−g(d)]/h` has a limit as h→0, and the limit is `1/f′(c)`. *May assume:* f is continuous and strictly monotone on an interval; c is an interior point; f is differentiable at c; `f′(c)≠0`; the inverse g is continuous (lesson 038). *Not allowed to assume:* that g is differentiable. That is the conclusion. A shorter "proof" differentiates `f(g(v))=v` with the chain rule to get `f′(g(v))g′(v)=1`; it is circular, because the chain rule needs `g′` to exist first.

**By hand, every step.**

1. Let h≠0 be small enough that d+h is still an output of f. Define `u=g(d+h)−g(d)`. (A name for the change in g.) Why such h exist on both sides of 0: c is an interior point, so some inputs `c−δ` and `c+δ` with δ>0 also lie in the interval. Because f is strictly monotone, `f(c−δ)` and `f(c+δ)` lie on opposite sides of d. Because f is continuous, the intermediate value theorem (lesson 038) makes every number between them an output of f. So every d+h with |h| smaller than the distance from d to the nearer of those two outputs is an output. (*Hypotheses used:* c interior, f continuous, f strictly monotone. At an endpoint c, only one side would be available.)
2. Since `g(d)=c`, this says `g(d+h)=c+u`. (Add c to both sides.)
3. Apply f to both sides: `d+h=f(c+u)`. (f undoes g: `f(g(v))=v`.)
4. Subtract `d=f(c)`: `h=f(c+u)−f(c)`. (Subtract the same number from both sides.)
5. u≠0. (If u were 0, step 4 would give `h=f(c)−f(c)=0`, but h≠0. *Hypothesis used:* nothing beyond f being a function.) In the original text this is phrased as "the inverse is one-to-one".
6. u→0 as h→0. (*Hypothesis used:* g is continuous at d, so `g(d+h)→g(d)`. This is where "continuous and strictly monotone on an interval" enters, through lesson 038.)
7. Write the quotient for g: `[g(d+h)−g(d)]/h=u/h`. (Steps 1 and 4 name the top and the bottom.)
8. Replace h using step 4: `u/[f(c+u)−f(c)]`. Since u≠0, this equals `1/([f(c+u)−f(c)]/u)`. (Divide top and bottom by the nonzero number u.)
9. The denominator `[f(c+u)−f(c)]/u` is the difference quotient of f at c with increment u. As h→0, u→0 through nonzero values (steps 5 and 6), so this denominator tends to `f′(c)`. (*Hypothesis used:* f is differentiable at c.)
10. The reciprocal of a quantity that tends to a nonzero limit tends to the reciprocal of the limit. So the quotient tends to `1/f′(c)`. (*Hypothesis used:* `f′(c)≠0`. Quotient limit law.)
11. Since `c=g(d)`, the result is `g′(d)=1/f′(g(d))`.

#### Idea 3: cube root and square root

**By hand, every step.** The cube: `f(u)=u³`, inverse `g(v)=` the cube root of v. Take d=8.

1. Find the matching input: `g(8)=2`, because `2³=8`. So c=2. (Definition of the inverse.)
2. `f′(u)=3u²`, so `f′(2)=3·4=12`. (Power rule, lesson 039.)
3. `g′(8)=1/f′(2)=1/12≈0.08333`. (Inverse rule.)

Check by a different route, straight from the definition with no rule. Put `u=g(8+h)−2`. Then `8+h=(2+u)³=8+12u+6u²+u³` (expand the cube), so `h=12u+6u²+u³=u(12+6u+u²)`. The inverse's quotient is `u/h=1/(12+6u+u²)`. As h→0, u→0 and this tends to `1/12`. The check agrees.

At d=0 the matching input is c=0 and `f′(0)=0`, so the rule cannot be applied, and item 6 of Idea 1 already says there is no finite derivative. Examine the quotient directly to see how it fails: `[g(h)−g(0)]/h=h^(1/3)/h=1/h^(2/3)`. At h=0.001, `h^(2/3)=0.01`, so the quotient is 100; it grows without bound as h→0. The cube root has a value at zero and no finite derivative there.

The square root: `f(u)=u²` on u>0, inverse `g(x)=√x` on x>0.

1. `f′(u)=2u`. (Power rule.)
2. The matching input for x is `g(x)=√x`. (Definition.)
3. `g′(x)=1/f′(√x)=1/(2√x)`. (Inverse rule; allowed because `2√x≠0` for x>0.)
4. At x=4: `1/(2·2)=1/4`.

Check: `√4.01≈2.002498`, so the quotient with h=0.01 is `0.002498/0.01=0.2498`, close to 0.25.

**In Python, line by line.**

<!-- run:041-08 -->
```python
def f(u):
    return u**3

def g(v):
    return v ** (1 / 3)

c = 2.0
d = f(c)
print("c =", c, " d = f(c) =", d, " f'(c) = 3c^2 =", 3 * c**2, " 1/f'(c) =", 1 / (3 * c**2))
print("       h        u = g(d+h)-g(d)    [f(c+u)-f(c)]/u    inverse quotient u/h")
for h in [1.0, 0.1, 0.001, 0.00001]:
    u = g(d + h) - g(d)
    forward = (f(c + u) - f(c)) / u
    print(f"{h:10.5f}   {u:.10f}       {forward:.8f}        {u / h:.8f}")

print()
print("at d = 0, where f'(0) = 0:")
for h in [0.1, 0.001, 0.00001]:
    print(f"h = {h:8.5f}   [g(h)-g(0)]/h = {(g(h) - g(0.0)) / h:12.3f}")
```
<!-- out:041-08 -->
```text
c = 2.0  d = f(c) = 8.0  f'(c) = 3c^2 = 12.0  1/f'(c) = 0.08123456789005333
       h        u = g(d+h)-g(d)    [f(c+u)-f(c)]/u    inverse quotient u/h
   1.00000   0.0800838231       12.48691636        0.08008382
   0.10000   0.0082988502       12.04986197        0.08298850
   0.00100   0.0000833299       12.00049999        0.08332986
   0.00001   0.0000008333       12.00000500        0.08333330

at d = 0, where f'(0) = 0:
h =  0.10000   [g(h)-g(0)]/h =        4.642
h =  0.00100   [g(h)-g(0)]/h =      100.000
h =  0.00001   [g(h)-g(0)]/h =     2154.435
```

Line by line:

- `def f(u): return u**3` and `def g(v): return v ** (1 / 3)` define the pair. `v ** (1 / 3)` raises to the power one third; for a positive float this is the cube root up to rounding.
- `c = 2.0` and `d = f(c)` set the matched pair. The first `print` shows `f'(c)=12.0` and `1/f'(c)=0.0833...`.
- Inside the loop, `u = g(d + h) - g(d)` is step 1 of the proof. `forward = (f(c + u) - f(c)) / u` is the quotient of f in step 9. `u / h` is the quotient of g in step 7.
- The second loop looks at d=0, where the rule does not apply.

Read the table. As h shrinks, `u` shrinks too (step 6). The forward quotient goes `12.487`, `12.050`, `12.0005`, `12.000005`, toward 12. The inverse quotient goes `0.08008`, `0.08299`, `0.08333`, toward 1/12. In every row the last two columns are reciprocals of each other, which is step 8. At d=0 the quotient is `4.6`, `100`, `2154`: no limit.

**Common mistake.** Evaluating `f′` at d instead of at `g(d)`, or using the reciprocal function in place of the inverse.

<!-- run:041-25 -->
```python
def f_slope(u):
    return 3 * u**2

def g(v):
    return v ** (1 / 3)

d = 8.0
h = 1e-6
measured = (g(d + h) - g(d - h)) / (2 * h)
print(f"measured slope of the cube root at 8:      {measured:.6f}")
print(f"wrong: 1 / f'(8)    = 1 / {f_slope(d):.0f}  = {1 / f_slope(d):.6f}")
print(f"right: 1 / f'(g(8)) = 1 / f'({g(d):.0f}) = 1 / {f_slope(g(d)):.0f} = {1 / f_slope(g(d)):.6f}")
print(f"reciprocal function 1/f at 8, not an inverse: {1 / d**3:.6f}")
```
<!-- out:041-25 -->
```text
measured slope of the cube root at 8:      0.083333
wrong: 1 / f'(8)    = 1 / 192  = 0.005208
right: 1 / f'(g(8)) = 1 / f'(2) = 1 / 12 = 0.083333
reciprocal function 1/f at 8, not an inverse: 0.001953
```

The measured slope of the cube root at 8 is `0.083333`. The wrong evaluation point gives `1/192≈0.005208`, sixteen times too small. The reciprocal function `1/f` at 8 is `1/512≈0.001953`, a different object altogether. Notice the mistake with units: `f′(8)` treats 8 as an input of f, but 8 is an output of f. The repair is to write the matched pair first, "c=2 goes to d=8", and then evaluate `f′` at the c.

**Why a researcher cares.** Machine learning code inverts functions whenever a parameter must stay in a range. This paragraph looks ahead: it uses two functions defined in the last section of this lesson, **softplus** `s(x)=ln(1+e^x)`, whose outputs are all positive, and the **sigmoid** `σ(x)=1/(1+e^(−x))`, whose outputs lie strictly between 0 and 1, together with the sigmoid's slope formula `σ′=σ(1−σ)`, which is derived there. A positive quantity is stored as an unconstrained number and passed through softplus; to start it at a chosen positive value, the code needs the inverse of softplus. [code/17_efficient_attention.py](../../../code/17_efficient_attention.py), line 505, does that: `self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))   # softplus^-1`. The inverse of the sigmoid is the **logit** function `ln(p/(1−p))`, and the rule of this section gives its derivative with no further work: sigmoid has slope `p(1−p)` at the input whose output is p, so the logit has slope `1/[p(1−p)]` at p. That slope is unbounded as p→0 or p→1. A researcher who maps probabilities back to scores near 0 or 1 is dividing by a number near zero, and small errors in p become large errors in the score.

## Logarithms and real powers

For x≥0, E(x)≥1+x, so E grows without bound; `E(−x)=1/E(x)` approaches zero. Continuity and the intermediate value theorem show that E takes every positive value, and strict increase makes each preimage unique. Define ln as its inverse from positive reals to all reals. The inverse derivative rule gives

```text
(ln x)′ = 1/E(ln x) = 1/x, for x>0.
```

For b>0, the same rational-power and continuity argument establishes `b^x=E(x ln b)`, yielding `(b^x)′=(ln b)b^x`. This includes b=1, giving zero. For a logarithm base b, require additionally b≠1, and change of base gives `(log_b x)′=1/(x ln b)` for x>0.

For a fixed real r, define `x^r=E(r ln x)` on x>0. Its derivative is `r E(r ln x)/x=r x^(r−1)`. This proves the real-power rule on the positive domain. Some rational powers have additional negative-input branches, but the positive-base proof does not automatically establish those branches' domains or endpoint derivatives.

For example, `(ln(3x²+1))′=6x/(3x²+1)` for all real x, because the logarithm's argument is always positive. In contrast, `(ln(x−2))′=1/(x−2)` only for x>2. The derivative expression alone being evaluable for x<2 does not enlarge the original logarithm's domain.

### Step by step: logarithms and real powers

The section above defines the natural logarithm ln as the inverse of E and reads off four derivatives: `ln x`, `b^x`, `log_b x` and `x^r`. Each one is one application of the inverse rule or of the chain rule from lesson 040. This part does each application slowly and keeps the domain beside each formula.

#### Idea 1: ln is the inverse of E, and `(ln x)′=1/x`

**Say it aloud.** Read `ln x` as "the natural log of x" or "L N of x". By meaning: "the input that E needs in order to output x", or "the power to which e must be raised to give x". Read `(ln x)′=1/x, for x>0` as "the derivative of the natural log of x is one over x, for positive x". Always say the domain. Do not read `ln x` as "l times n times x".

**How to think about it.**

1. *What kind of object is ln?* A function from the positive reals to all reals.
2. *Why does it exist?* An inverse needs each output of E to come from exactly one input. E is strictly increasing (one input per output), continuous, grows without bound, and approaches zero for very negative inputs, so by the intermediate value theorem it takes every positive value. Those four facts are the first two sentences of the section.
3. *What is the domain?* The outputs of E, which are the positive reals. `ln 0` and `ln(−1)` do not exist as real numbers, because E never outputs 0 or a negative number.
4. *What is the smallest example?* `ln 1=0` because `E(0)=1`. `ln e=1` because `E(1)=e`.
5. *What is it not saying?* `1/x` is defined for negative x too, but that does not extend ln to negative x. A derivative formula never enlarges the domain of the function it came from.

**By hand, every step.** Apply the inverse rule `g′(d)=1/f′(g(d))` with f=E and g=ln.

1. The role of d is played by x>0. The matching input is `c=ln x`. (Definition of ln.)
2. `f′=E′=E`. (Previous section.) So `f′(c)=E(ln x)`.
3. `E(ln x)=x`. (E undoes ln.)
4. `x≠0` because x>0, so the rule applies: `(ln x)′=1/x`.

At x=2 the slope is `1/2`. At x=0.1 the slope is `1/0.1=10`: the logarithm is steep near zero.

Check by a different route, with a quotient: `ln 2≈0.693147` and `ln 2.001≈0.693647`, so the quotient is `0.000500/0.001=0.500`.

#### Idea 2: `b^x`, `log_b x` and `x^r` by the chain rule

**Say it aloud.** Read `b^x=E(x ln b)` as "b to the x equals E of x times the natural log of b". Read `(b^x)′=(ln b)b^x` as "the derivative of b to the x is the natural log of b, times b to the x". Read `(x^r)′=r x^(r−1)` as "the derivative of x to the r is r times x to the r minus one". The two look alike and are different functions: in `b^x` the variable is the exponent (an **exponential function**); in `x^r` the variable is the base (a **power function**).

**How to think about it.** Before differentiating, ask "where is the variable: in the base or in the exponent?" Then rewrite the expression through E and ln, so that only functions with known derivatives remain: E (derivative E), ln (derivative 1/x) and a constant multiple. The chain rule of lesson 040 says: derivative of the outer function, evaluated at the inner value, times the derivative of the inner function.

**By hand, every step.** `b^x` with b>0.

1. `b^x=E(x ln b)`. (For a whole number x this is the addition law applied x times to `E(ln b)=b`; fractions and real x follow as in the previous section.)
2. Inner function: `u(x)=x ln b`, a constant times x, so `u′(x)=ln b`. Outer function: E, with `E′=E`. (Identify the two layers.)
3. Chain rule: `(b^x)′=E(u(x))·u′(x)=E(x ln b)·ln b`. (Outer derivative at the inner value, times inner derivative.)
4. Replace `E(x ln b)` by `b^x`: `(b^x)′=(ln b)b^x`. (Step 1 read backward.)

With numbers, b=2 and x=3: `(ln 2)(2³)=8 ln 2≈8×0.69314718≈5.545177` (eight decimals of `ln 2` kept; with only six, `0.693147×8=5.545176`, already off by one in the sixth decimal).

`log_b x` with b>0, b≠1, x>0.

1. `log_b x=ln x/ln b`. (Change of base, lesson 014.) The condition b≠1 is needed because `ln 1=0` and division by zero is not allowed.
2. `1/ln b` is a constant. So `(log_b x)′=(1/ln b)(ln x)′=1/(x ln b)`. (Constant multiple rule and Idea 1.)

`x^r` with x>0 and any real r.

1. `x^r=E(r ln x)`. (Definition in the section.)
2. Inner function: `u(x)=r ln x`, so `u′(x)=r/x`. Outer function: E. (Constant multiple rule and Idea 1.)
3. Chain rule: `(x^r)′=E(r ln x)·(r/x)`.
4. Replace `E(r ln x)` by `x^r`: `r x^r/x`.
5. `x^r/x=x^r·x^(−1)=x^(r−1)`. (Exponent law.) So `(x^r)′=r x^(r−1)`.

With numbers, r=1/2 and x=4: `(1/2)·4^(−1/2)=(1/2)(1/2)=1/4`, the square-root slope found in the previous part by a different route. The two routes agree.

The worked example `ln(3x²+1)`.

1. Inner: `u(x)=3x²+1`, with `u′(x)=6x`. Outer: ln, with derivative `1/u`. (Layers.)
2. Is the inner value in the domain of ln? `3x²≥0`, so `3x²+1≥1>0` for every real x. Yes. (Check the domain before differentiating.)
3. Chain rule: `(1/u)·u′=6x/(3x²+1)`, valid for all real x.
4. At x=−1: `6(−1)/(3+1)=−6/4=−1.5`.

**In Python, line by line.** One helper measures a slope with a central difference `[f(x+h)−f(x−h)]/(2h)`, the symmetric quotient that lesson 040 used for its Python check. It is an observation at one point, not a proof.

<!-- run:041-09 -->
```python
import math

def slope(function, x, h=1e-6):
    return (function(x + h) - function(x - h)) / (2 * h)

checks = [
    ("ln x at 2", math.log, 2.0, 1 / 2.0),
    ("ln x at 0.1", math.log, 0.1, 1 / 0.1),
    ("2^x at 3", lambda t: 2.0**t, 3.0, math.log(2) * 2.0**3),
    ("log_2 x at 8", math.log2, 8.0, 1 / (8.0 * math.log(2))),
    ("x^0.5 at 4", lambda t: t**0.5, 4.0, 0.5 * 4.0**-0.5),
    ("x^pi at 2", lambda t: t**math.pi, 2.0, math.pi * 2.0 ** (math.pi - 1)),
    ("ln(3x^2+1) at -1", lambda t: math.log(3 * t * t + 1), -1.0, 6 * -1.0 / (3 * 1.0 + 1)),
]
print("function            measured     formula")
for name, function, x, formula in checks:
    print(f"{name:18s} {slope(function, x):10.6f}  {formula:10.6f}")

print()
print("exp(ln 5) =", math.exp(math.log(5.0)), "  ln(exp(-3)) =", math.log(math.exp(-3.0)))
print("2^10 by E(x ln b):", math.exp(10 * math.log(2)))
```
<!-- out:041-09 -->
```text
function            measured     formula
ln x at 2            0.500000    0.500000
ln x at 0.1         10.000000   10.000000
2^x at 3             5.545177    5.545177
log_2 x at 8         0.180337    0.180337
x^0.5 at 4           0.250000    0.250000
x^pi at 2           13.862243   13.862243
ln(3x^2+1) at -1    -1.500000   -1.500000

exp(ln 5) = 4.999999999999999   ln(exp(-3)) = -3.0
2^10 by E(x ln b): 1024.0
```

Line by line:

- `def slope(function, x, h=1e-6):` takes a function as its first argument. In Python a function is a value and can be passed to another function. `1e-6` is the float `0.000001`.
- `checks = [...]` is a list of **tuples**. Each tuple holds a label, a function, a point and the value of the hand formula at that point.
- `lambda t: 2.0**t` is a small unnamed function: "the function that sends t to two to the t".
- `for name, function, x, formula in checks:` unpacks each tuple into four names.
- The last two prints test the inverse pair and the definition of a power.

Read the table: the measured and formula columns agree to six decimal places in all seven rows, including `−1.5` for the worked example. Then read the last lines: `exp(ln 5)` prints `4.999999999999999`, not 5. The functions are exact inverses in mathematics; in floating point each one rounds, and the round trip is off in the last digit. `2^10` through `E(x ln b)` prints `1024.0`.

**Common mistake.** Two of them.

First, applying the power rule to an exponential: "the derivative of `e^x` is `x e^(x−1)`".

<!-- run:041-07 -->
```python
import math

x = 2.0
h = 1e-6
measured = (math.exp(x + h) - math.exp(x - h)) / (2 * h)
wrong_rule = x * math.e ** (x - 1)
right_rule = math.exp(x)
print(f"measured slope of e^x at 2:      {measured:.6f}")
print(f"wrong (power rule) x e^(x-1):    {wrong_rule:.6f}")
print(f"right rule e^x:                  {right_rule:.6f}")

measured_power = ((x + h) ** math.e - (x - h) ** math.e) / (2 * h)
print(f"measured slope of x^e at 2:      {measured_power:.6f}")
print(f"power rule e x^(e-1):            {math.e * x ** (math.e - 1):.6f}")
```
<!-- out:041-07 -->
```text
measured slope of e^x at 2:      7.389056
wrong (power rule) x e^(x-1):    5.436564
right rule e^x:                  7.389056
measured slope of x^e at 2:      8.944351
power rule e x^(e-1):            8.944351
```

At x=2 the measured slope of `e^x` is `7.389056`. The power-rule answer `2e≈5.436564` is wrong; the correct `e²≈7.389056` matches. The last two lines show the mirror case: for the power function `x^e` the power rule is right (`8.944351` both ways). Notice the mistake by asking where the variable is. In the exponent: exponential rule. In the base: power rule.

Second, reading a domain off the derivative formula.

<!-- run:041-10 -->
```python
import math

def derivative_formula(x):
    return 1 / (x - 2)

x = 1.0
print("formula 1/(x-2) at x = 1 gives", derivative_formula(x))
try:
    print(math.log(x - 2))
except ValueError as e:
    print("but ln(x-2) at x = 1 raises", type(e).__name__, "-", e)

try:
    print(math.log(0.0))
except ValueError as e:
    print("ln(0) raises", type(e).__name__, "-", e)

for x in [3.0, 2.5, 2.1]:
    print(f"x = {x}: ln(x-2) = {math.log(x - 2):9.6f}   derivative 1/(x-2) = {derivative_formula(x):7.4f}")
```
<!-- out:041-10 -->
```text
formula 1/(x-2) at x = 1 gives -1.0
but ln(x-2) at x = 1 raises ValueError - math domain error
ln(0) raises ValueError - math domain error
x = 3.0: ln(x-2) =  0.000000   derivative 1/(x-2) =  1.0000
x = 2.5: ln(x-2) = -0.693147   derivative 1/(x-2) =  2.0000
x = 2.1: ln(x-2) = -2.302585   derivative 1/(x-2) = 10.0000
```

The formula `1/(x−2)` returns `−1.0` at x=1 without complaint. The function `ln(x−2)` does not exist there: Python raises `ValueError` with the message `math domain error`, and it does the same for `ln(0)`. Notice the mistake by evaluating the original function first, every time. The repair is to write the domain next to the function before differentiating: `ln(x−2)` requires x>2, so its derivative `1/(x−2)` is a statement about x>2 only. The last three rows show the slope growing (1, 2, 10) as x approaches 2 from above: the function plunges toward minus infinity there.

**Why a researcher cares.** Three places.

- *Constants written through E and ln.* [code/transformer.py](../../../code/transformer.py), lines 233 to 235, computes the positional-encoding frequencies `1/10000^(2i/D)` as `torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))`. That is the identity `b^x=E(x ln b)` of this section, used because one `exp` of a product is cheaper and steadier than many separate powers.
- *The loss.* Cross-entropy is `−ln p` of the probability given to the correct answer. Its slope with respect to p is `−1/p`, whose magnitude grows without bound as p approaches zero. A slope with respect to a logit or a weight also includes the derivative of p by the chain rule. For softmax logits, the earlier "probabilities minus one-hot target" formula stays between −1 and 1 in each entry for one example. The domain is p>0. For 0<p≤1, `ln p≤0`, so the loss `−ln p` is at least 0, and it grows without bound as p→0. A probability that has underflowed to exactly 0 therefore gives a loss of `+inf` in NumPy (`np.log(0.0)` returns `-inf` with a "divide by zero" warning, and the minus sign makes it `inf`), while `math.log(0.0)` raises `ValueError`, as snippet 041-10 shows; see [Chapter 40, section 40.3](../../../tutorial/40_numerics_and_mixed_precision.md).
- *The log-derivative trick.* The rule "derivative of `ln u` is `u′/u`" read backward says `u′=u·(ln u)′`. Reinforcement learning uses exactly this to differentiate a probability through its logarithm; the main tutorial writes it as `∇π=π∇log π` in [Chapter 43, section 43.2](../../../tutorial/43_rl_for_post_training.md). It needs u>0, the same domain condition as here.

## Inverse trigonometric derivatives

Unit-circle geometry supplies the monotonicity on the chosen inverse intervals: the vertical coordinate increases along the right semicircle, and the horizontal coordinate decreases along the upper semicircle. Thus sine increases on `[−π/2,π/2]` and cosine decreases on `[0,π]`. Tangent is the height where a ray meets the vertical line x=1; that height increases as its angle increases within `(−π/2,π/2)`. Applying the inverse rule gives:

| Function | Derivative | Finite derivative domain |
| --- | --- | --- |
| arcsin x | `1/√(1−x²)` | `−1<x<1` |
| arccos x | `−1/√(1−x²)` | `−1<x<1` |
| arctan x | `1/(1+x²)` | All real x |

For arcsine, the selected angle has nonnegative cosine, so `cos(arcsin x)=√(1−x²)`; on the interior it is positive. For arccosine, the derivative of the original cosine is negative sine, giving the minus sign. For arctangent, `1/cos²u=1+tan²u`, producing its denominator.

The inverse theorem does not apply at the arcsine/arccosine endpoints, but failure of a hypothesis alone does not prove a derivative fails. Check the quotient directly. As t→0 from above, x=cos t→1 from below, and the arccosine endpoint quotient is `t/(cos t−1)`. Its reciprocal tends to zero through negative values by the earlier cosine limit, so the quotient has unbounded negative magnitude. For arcsine, the numerator at the same x is −t because `arcsin(cos t)=π/2−t`; its quotient is unbounded positive. The identities `arcsin(−x)=−arcsin x` and `arccos(−x)=π−arccos x` give the corresponding failures at −1. Thus no finite endpoint derivative is being inferred solely from a missing theorem hypothesis.

### Step by step: inverse trigonometric derivatives

The section above applies the inverse rule three more times, to sine, cosine and tangent, each restricted to an interval where it is strictly monotone. This part does arcsine and arctangent in full, explains the sign for arccosine, and then looks at the endpoints, where the rule is silent and the quotient must be examined directly.

**Say it aloud.** Read `arcsin x` as "arc sine of x"; by meaning, "the angle between minus pi over two and pi over two whose sine is x" (lesson 017). Read `(arcsin x)′=1/√(1−x²)` as "the derivative of arc sine of x is one over the square root of one minus x squared". Read `(arctan x)′=1/(1+x²)` as "the derivative of arc tangent of x is one over the quantity one plus x squared". Say the domain with each: "for x strictly between minus one and one" for arcsine and arccosine, "for every real x" for arctangent. Do not read `sin⁻¹ x` as "sine to the minus one": on a function name the raised −1 means "inverse function", not "reciprocal".

**How to think about it.**

1. *What kind of object is `arcsin x`?* An angle in radians. The input x is a height on the unit circle, a number in [−1, 1] with no unit.
2. *Why restrict the interval?* Sine takes each value many times over all angles, so it has no inverse there. On `[−π/2, π/2]` it is strictly increasing and takes each value in [−1, 1] once. The inverse rule's hypothesis "strictly monotone on an interval" is met only after the restriction.
3. *What is the plan?* The same four moves each time: name the angle `u=arcsin x`; write the rule `1/f′(u)`; express `f′(u)` in terms of x using an identity; state where the result is finite.
4. *What would break it?* A point where `f′(u)=0`. For sine that is `cos u=0`, at `u=±π/2`, which are the endpoints `x=±1`.
5. *What is it not saying?* It does not say arcsine is undefined at ±1. `arcsin 1=π/2` exists. Only the finite derivative is missing there.

**By hand, every step.** Arcsine, with −1<x<1.

1. Let `u=arcsin x`. Then `sin u=x` and `−π/2<u<π/2`. (Definition; the endpoints are excluded because x≠±1.)
2. Inverse rule with f=sin: `(arcsin x)′=1/f′(u)=1/cos u`. (`(sin)′=cos`, first section.)
3. `cos²u=1−sin²u=1−x²`. (Squared identity, then step 1.)
4. So `cos u=√(1−x²)` or `cos u=−√(1−x²)`. (A number whose square is known is the positive or the negative root.)
5. For `−π/2<u<π/2` the point on the unit circle is in the right half, where the horizontal coordinate is positive. So `cos u>0` and the positive root is the correct one. (Sign of cosine on the chosen interval. This is the sentence "the selected angle has nonnegative cosine" in the section.)
6. `(arcsin x)′=1/√(1−x²)`.

With numbers at x=1/2: `u=π/6`. `cos(π/6)=√3/2≈0.866025`. `√(1−1/4)=√(3/4)=√3/2`. The same. The slope is `1/0.866025≈1.154701`.

Arccosine: f=cos on [0, π], where cosine decreases. `f′(u)=−sin u`, and on (0, π) the sine is positive, so `sin u=√(1−x²)`. The rule gives `1/(−sin u)=−1/√(1−x²)`. The minus sign is the minus sign of `(cos)′=−sin`. It makes sense: arccosine is a decreasing function, so every one of its difference quotients is negative, and their limit cannot be positive.

Arctangent, for every real x.

1. Let `u=arctan x`. Then `tan u=x` and `−π/2<u<π/2`. (Definition.)
2. Inverse rule with f=tan: `(arctan x)′=1/f′(u)=1/(1/cos²u)=cos²u`. (`(tan)′=1/cos²`, first section.)
3. Express `cos²u` through `tan u`. Start from `sin²u+cos²u=1` and divide every term by `cos²u`: `tan²u+1=1/cos²u`. (Division by `cos²u`, which is positive on the interval.)
4. So `1/cos²u=1+x²`, and `cos²u=1/(1+x²)`. (Step 1, then take reciprocals.)
5. `(arctan x)′=1/(1+x²)`. No value of x makes `1+x²` zero, so the formula holds for every real x.

With numbers at x=1/2: `1/(1+1/4)=1/(5/4)=4/5=0.8`.

The endpoint x=1 of arcsine, examined directly. The inverse rule does not apply, because `cos(π/2)=0`. A missing hypothesis proves nothing by itself, so look at the quotient.

1. Take a point slightly inside: `x=cos t` with t>0 small. Then x is slightly below 1. (As t→0 from above, `cos t→1` from below.)
2. `arcsin(cos t)=π/2−t`. (Because `sin(π/2−t)=cos t`, and `π/2−t` lies in the allowed interval.)
3. The quotient from the endpoint is `[arcsin(cos t)−arcsin 1]/(cos t−1)=[(π/2−t)−π/2]/(cos t−1)=−t/(cos t−1)`. (Substitute and subtract.)
4. Its reciprocal is `−(cos t−1)/t`, which tends to 0 through positive values. (The companion limit of the first section; `cos t−1` is negative.)
5. A positive quantity whose reciprocal tends to zero grows without bound. So the quotient has no finite limit: no finite derivative at x=1.

**In Python, line by line.**

<!-- run:041-11 -->
```python
import math

def slope(function, x, h=1e-6):
    return (function(x + h) - function(x - h)) / (2 * h)

x = 0.5
print("at x = 0.5        measured     formula")
print(f"arcsin          {slope(math.asin, x):10.6f}  {1 / math.sqrt(1 - x * x):10.6f}")
print(f"arccos          {slope(math.acos, x):10.6f}  {-1 / math.sqrt(1 - x * x):10.6f}")
print(f"arctan          {slope(math.atan, x):10.6f}  {1 / (1 + x * x):10.6f}")

u = math.asin(x)
print()
print("u = arcsin(0.5) =", f"{u:.6f}", " pi/6 =", f"{math.pi / 6:.6f}")
print("cos(u) =", f"{math.cos(u):.6f}", " sqrt(1 - x^2) =", f"{math.sqrt(1 - x * x):.6f}")

print()
print("one-sided quotients of arcsin at the endpoint x = 1 (h negative):")
for h in [-0.1, -0.001, -0.00001, -0.0000001]:
    quotient = (math.asin(1 + h) - math.asin(1)) / h
    print(f"h = {h:11.7f}   quotient = {quotient:10.2f}   sqrt(2/|h|) = {math.sqrt(2 / abs(h)):10.2f}")

try:
    print(math.asin(1.000001))
except ValueError as e:
    print("arcsin(1.000001) raises", type(e).__name__, "-", e)
```
<!-- out:041-11 -->
```text
at x = 0.5        measured     formula
arcsin            1.154701    1.154701
arccos           -1.154701   -1.154701
arctan            0.800000    0.800000

u = arcsin(0.5) = 0.523599  pi/6 = 0.523599
cos(u) = 0.866025  sqrt(1 - x^2) = 0.866025

one-sided quotients of arcsin at the endpoint x = 1 (h negative):
h =  -0.1000000   quotient =       4.51   sqrt(2/|h|) =       4.47
h =  -0.0010000   quotient =      44.73   sqrt(2/|h|) =      44.72
h =  -0.0000100   quotient =     447.21   sqrt(2/|h|) =     447.21
h =  -0.0000001   quotient =    4472.14   sqrt(2/|h|) =    4472.14
arcsin(1.000001) raises ValueError - math domain error
```

Line by line:

- `math.asin`, `math.acos` and `math.atan` are the standard library's arcsine, arccosine and arctangent. They return radians.
- The first block compares the central-difference slope at x=0.5 with each formula. The arcsine and arccosine rows are `1.154701` and `−1.154701`: equal size, opposite sign. The arctangent row is `0.800000`.
- `u = math.asin(x)` is step 1 of the hand work; the two prints confirm `u=π/6` and step 5, `cos u=√(1−x²)`.
- The loop uses negative h, so `1 + h` is inside the domain. `quotient` is the one-sided difference quotient at the endpoint.
- The `try` block shows what happens outside the domain. The `except ValueError as e:` line catches the error so the program can print it and finish normally.

Read the endpoint table: the quotient is `4.51`, `44.73`, `447.21`, `4472.14`. Each time `|h|` shrinks by a factor of 100, the quotient grows by a factor of 10. That is growth like `1/√|h|`, and the last column `√(2/|h|)` matches it to the printed digits for small h. (The reason: near t=0, `1−cos t` is close to `t²/2`, from the identity `1−cos t=sin²t/(1+cos t)`, so `|h|≈t²/2` and the quotient `t/|h|≈√(2/|h|)`.) The slope has no finite limit. And one step outside, at 1.000001, the function itself does not exist: `ValueError - math domain error`.

**Picture.** Look at the left panel first. The horizontal axis is x from −1 to 1. The solid blue curve is `arcsin x`; the round markers show that it has values at both endpoints, `−π/2` and `π/2`. The dashed red curve is its derivative `1/√(1−x²)`: it equals 1 at x=0 and shoots upward at both dotted vertical lines. Conclude that the function stays finite while its slope does not: at the endpoints the blue curve becomes vertical. In the right panel the solid blue curve is `arctan x`, levelling off toward the dotted lines at `±π/2`, and the dashed red curve is `1/(1+x²)`, a bump of height 1 at zero that decays on both sides. Conclude that arctangent **saturates**: for large inputs its output barely changes and its slope is near zero. The sigmoid and tanh in the next section have the same shape and the same weakness.

![Left: arcsine on the interval minus one to one with its derivative rising without bound at both endpoints. Right: arctangent levelling off at plus and minus pi over two with its derivative, a bump of height one at zero](../../figures/041_inverse_trig.png)

**Common mistake.** Reading `sin⁻¹` as a reciprocal.

<!-- run:041-27 -->
```python
import math

x = 0.5
print("arcsin(0.5), the angle whose sine is 0.5:", f"{math.asin(x):.6f}")
print("1 / sin(0.5), the reciprocal of a sine:  ", f"{1 / math.sin(x):.6f}")
print("sin(arcsin(0.5)) =", f"{math.sin(math.asin(x)):.6f}")
print("arcsin(sin(2.0)) =", f"{math.asin(math.sin(2.0)):.6f}", " and pi - 2 =", f"{math.pi - 2.0:.6f}")
```
<!-- out:041-27 -->
```text
arcsin(0.5), the angle whose sine is 0.5: 0.523599
1 / sin(0.5), the reciprocal of a sine:   2.085830
sin(arcsin(0.5)) = 0.500000
arcsin(sin(2.0)) = 1.141593  and pi - 2 = 1.141593
```

`arcsin(0.5)` is the angle `0.523599` (that is `π/6`). `1/sin(0.5)` is `2.085830`, a different number with a different meaning. The third line confirms that sine undoes arcsine. The fourth line shows that arcsine does not always undo sine: `arcsin(sin 2.0)` is `1.141593=π−2`, not 2, because 2 radians is outside `[−π/2, π/2]` and arcsine returns the angle inside that interval with the same sine. Notice the mistake by checking the output's range: an arcsine can never exceed `π/2≈1.5708`. The repair is to write `arcsin` (or `asin` in code) and to state the interval.

**Why a researcher cares.** The angle between two nonzero vectors is `arccos` of their **cosine similarity**: their dot product divided by the product of their lengths. An embedding is a vector used to represent an item. The derivative `−1/√(1−x²)` with respect to the similarity x is unbounded as x approaches ±1, where the vectors point in nearly the same or opposite directions. A gradient with respect to an embedding also includes the derivative of the similarity. The large factor can cancel, so it does not by itself imply a large embedding gradient.

For a concrete chain-rule check, take unit vectors `a(t)=(cos t,sin t)` and `b=(1,0)`, with `0<t<π`. Their similarity is `cos t`. Their angle is `L(t)=arccos(cos t)=t`, because t lies in arccosine's output interval. Its derivative is 1. The chain rule agrees: `L′(t)=[−1/√(1−cos²t)](−sin t)=sin t/|sin t|=1`, since sin t is positive on this interval. The vectors approach each other as t→0 from above, but this derivative stays 1. This does not establish a derivative at the endpoint t=0.

Floating-point evaluation near the endpoints can still fail. Rounding can push x past 1, outside the real domain: `math.acos` raises `ValueError`, while `np.arccos` returns `nan` with a warning. Using cosine directly defines a different loss; clamping the similarity inside (−1,1) also changes the loss and its gradients near the clamp. Either choice needs to match the intended objective. Arctangent's slope `1/(1+x²)` is bounded by 1 and decays for large inputs. The next part explains how a small activation slope scales the incoming gradient.

## Neural-network functions and stable evaluation

The sigmoid is `σ(x)=1/(1+e^(−x))`. The chain and reciprocal rules yield `σ′=σ(1−σ)`. Hyperbolic tangent is `tanh x=(e^(2x)−1)/(e^(2x)+1)`; the quotient rule gives `4e^(2x)/(e^(2x)+1)²`, which equals `1−tanh²x`. These identities now have the exponential and quotient prerequisites that their earlier introductory derivations used.

Define **softplus** by `s(x)=ln(1+e^x)`. Then `s′(x)=e^x/(1+e^x)=σ(x)`. The original expression is smooth for all real x, but directly computing e^x can overflow for large positive x. Algebraically,

```text
s(x)=max(x,0)+ln(1+e^(−|x|)).
```

Derive it by factoring e^x from `1+e^x` when x≥0; for negative x it is already the original expression. Individual max and absolute-value pieces have kinks, yet their combination equals the smooth original function. Inspecting isolated pieces cannot establish a kink in the whole expression.

Predict the following stable floating-point evaluations. `math.log1p(t)` computes ln(1+t) with attention to small t; the branches avoid exponentiating large positive inputs.

```python
import math

def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1 + exponential)

def softplus(value):
    return max(value, 0) + math.log1p(math.exp(-abs(value)))

for value in (-1000, 0, 1000):
    print(value, round(sigmoid(value), 6), round(softplus(value), 6))
```

Expect `-1000 0.0 0.0`, `0 0.5 0.693147`, and `1000 1.0 1000.0`. Exact sigmoid values lie strictly between zero and one, while floating-point underflow and rounding can produce endpoints. Exact softplus is positive; the stored zero at −1000 does not change that theorem. Stable evaluation avoids particular overflow failures, not every loss of small numerical information.

### Step by step: the activation functions of deep learning, derived, checked and drawn

**Why a researcher cares.** This whole part is the answer. Neural networks apply **activation functions**: fixed functions of one real variable applied to each number separately. Training computes the derivative of the loss by the chain rule. For `y=a(x)`, it gives `dL/dx=(dL/dy)a′(x)`. Here `dL/dy` is the **incoming gradient**, the loss's slope with respect to the activation's output. A small activation slope reduces its magnitude by that factor; the product need not be zero or even small. **Saturation** describes a region where the activation's output changes little as its input changes. It can contribute to vanishing gradients, but does not alone prove that learning stops. At x=10 the sigmoid slope is approximately `0.000045395807736`; an incoming gradient of one million gives `dL/dx≈45.395807736`. Problem 7 shows another case where a large incoming factor cancels a small sigmoid factor. If the derivative is coded wrongly, the model can use wrong gradients without reporting an error. Five functions cover nearly all practice: the sigmoid, tanh, softplus, ReLU and GELU. The main tutorial lists them with their derivatives in a table in [Neural-network foundations 1, section 1.2](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md) and introduces them in [Chapter 3, section 3.2](../../../tutorial/03_neural_networks_from_zero.md). Here the elementary derivatives are derived by hand, then checked against finite differences and SymPy. The GELU calculation uses the stated fact `Φ′=φ`, whose proof comes later. All five functions are drawn with their derivatives.

Two tools are used for every check.

- A **finite difference** is a difference quotient with a small, nonzero h, computed in floating point. The **central difference** `[f(x+h)−f(x−h)]/(2h)` is used here; lesson 040 used it for its Python check. It gives a number at one point. It is evidence, not proof.
- **SymPy** is a Python library that manipulates formulas as symbols, the way algebra is done on paper. `sp.symbols("t")` creates a symbol, `sp.diff(expression, t)` differentiates with the rules of lesson 040 and of this lesson, and `sp.simplify(a - b)` returning `0` means SymPy could reduce the difference of two formulas to zero. SymPy is a second, independent route; it can only confirm rules that are already proved.

#### Idea 1: the sigmoid, `σ′=σ(1−σ)`

**Say it aloud.** σ is the Greek letter sigma. Read `σ(x)=1/(1+e^(−x))` as "sigma of x equals one over the quantity one plus e to the minus x" ("the quantity" says that the whole sum is the denominator). By meaning: "squash any real number into a value strictly between zero and one". Read `σ′=σ(1−σ)` as "sigma prime equals sigma times one minus sigma"; by meaning, "the slope of the sigmoid at any input can be computed from its output alone". Do not read `σ(1−σ)` as "sigma of one minus sigma": here the parentheses mean multiplication of two numbers, not function application.

**How to think about it.**

1. *What kind of object?* A function from all reals to the open interval (0, 1).
2. *What are its layers?* From the inside out: negate x; apply E; add 1; take the reciprocal. Four layers, so the chain rule will have several factors.
3. *What are the landmark values?* `σ(0)=1/(1+1)=1/2`. For large positive x, `e^(−x)` is near 0 and σ is near 1. For large negative x, `e^(−x)` is huge and σ is near 0.
4. *What would break it?* Nothing in the mathematics: `1+e^(−x)>1`, so the denominator is never zero. In floating point, `e^(−x)` overflows for very negative x; the stable form at the end of the original section avoids that.
5. *What is it not saying?* σ never equals 0 or 1 exactly. A printed `1.0` is a rounded float.

**By hand, every step.** Write `u(x)=1+e^(−x)`, so `σ=1/u`.

1. Differentiate `e^(−x)`. Inner function `−x` has derivative −1; outer function E has derivative E. Chain rule: `(e^(−x))′=e^(−x)·(−1)=−e^(−x)`.
2. So `u′(x)=0+(−e^(−x))=−e^(−x)`. (Sum rule; the constant 1 has derivative 0.)
3. Reciprocal rule of lesson 040: `(1/u)′=−u′/u²`. Substitute: `σ′(x)=−(−e^(−x))/(1+e^(−x))²=e^(−x)/(1+e^(−x))²`. (Minus times minus is plus. The rule applies because u≠0.)
4. Split the fraction into two factors: `[1/(1+e^(−x))]·[e^(−x)/(1+e^(−x))]`. (The denominator squared is the denominator times itself.)
5. The first factor is σ(x). (Definition.)
6. The second factor is `1−σ(x)`. To see it, compute `1−σ=1−1/(1+e^(−x))=[(1+e^(−x))−1]/(1+e^(−x))=e^(−x)/(1+e^(−x))`. (Common denominator, then subtract.)
7. So `σ′(x)=σ(x)(1−σ(x))`.

With numbers. At x=0: `σ=1/2`, so `σ′=(1/2)(1/2)=1/4`. At x=2: `e^(−2)≈0.135335`, `σ=1/1.135335≈0.880797`, `1−σ≈0.119203`, product `≈0.104994`.

The largest possible slope. Write p for the output σ(x), a number between 0 and 1. Then `p(1−p)=p−p²=1/4−(p−1/2)²`. (Complete the square, lesson 013: expand `(p−1/2)²=p²−p+1/4` and subtract it from 1/4.) A square is never negative, so `p(1−p)≤1/4`, with equality only at p=1/2, which is x=0. The sigmoid's slope is at most 1/4 everywhere.

Check by a different route: the symmetry `σ(−x)=1−σ(x)` (multiply the top and bottom of `1/(1+e^x)` by `e^(−x)`). It predicts equal slopes at x and −x. To see why, differentiate both sides of `σ(−x)=1−σ(x)` with respect to x. Left side: by the chain rule with inner function −x (derivative −1), the derivative is `σ′(−x)·(−1)=−σ′(−x)`. Right side: `0−σ′(x)=−σ′(x)`. Equal functions have equal derivatives, so `−σ′(−x)=−σ′(x)`, and multiplying by −1 gives `σ′(−x)=σ′(x)`. The table below shows `0.10499359` at both −2 and 2.

**In Python, line by line.**

<!-- run:041-12 -->
```python
import math
import sympy as sp

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def sigmoid_slope(x):
    s = sigmoid(x)
    return s * (1 - s)

h = 1e-5
print("    x    sigmoid     s(1-s)    finite difference   difference")
for x in [-10.0, -2.0, 0.0, 2.0, 10.0]:
    measured = (sigmoid(x + h) - sigmoid(x - h)) / (2 * h)
    formula = sigmoid_slope(x)
    print(f"{x:6.1f}  {sigmoid(x):.6f}  {formula:.8f}  {measured:.8f}         {abs(measured - formula):.1e}")

t = sp.symbols("t", real=True)
s = 1 / (1 + sp.exp(-t))
derivative = sp.diff(s, t)
print()
print("SymPy derivative:", derivative)
print("derivative - s(1-s) simplifies to:", sp.simplify(derivative - s * (1 - s)))
print("exact value at 0:", derivative.subs(t, 0))
```
<!-- out:041-12 -->
```text
    x    sigmoid     s(1-s)    finite difference   difference
 -10.0  0.000045  0.00004540  0.00004540         9.9e-16
  -2.0  0.119203  0.10499359  0.10499359         8.0e-13
   0.0  0.500000  0.25000000  0.25000000         6.7e-12
   2.0  0.880797  0.10499359  0.10499359         1.1e-13
  10.0  0.999955  0.00004540  0.00004540         4.0e-12

SymPy derivative: exp(-t)/(1 + exp(-t))**2
derivative - s(1-s) simplifies to: 0
exact value at 0: 1/4
```

Line by line:

- `import sympy as sp` loads SymPy under the short name `sp`.
- `sigmoid(x)` is the definition. `sigmoid_slope(x)` is the hand result: it computes the output `s` once and returns `s * (1 - s)`.
- `h = 1e-5` is the step of the finite difference.
- `measured = (sigmoid(x + h) - sigmoid(x - h)) / (2 * h)` is the central difference. `formula` is the hand result. The last column is the absolute difference between them, printed in scientific notation: `6.7e-12` means `6.7×10⁻¹²`.
- `t = sp.symbols("t", real=True)` creates a symbol named t that stands for a real number. It has no value.
- `s = 1 / (1 + sp.exp(-t))` builds the formula for the sigmoid. `sp.exp` is SymPy's exponential, which stays symbolic; `math.exp` would need a number.
- `derivative = sp.diff(s, t)` differentiates. SymPy prints `exp(-t)/(1 + exp(-t))**2`, which is step 3 of the hand work.
- `sp.simplify(derivative - s * (1 - s))` prints `0`: steps 4 to 7 are confirmed as an identity, not only at five points.
- `derivative.subs(t, 0)` substitutes 0 for t and prints the exact fraction `1/4`.

Read the table: formula and finite difference agree to the 8 digits shown, with differences from `1e-15` to `7e-12`. The slope is `0.25` at 0, `0.105` at ±2 and `0.0000454` at ±10. At x=10 the output is `0.999955`: the function has flattened, and the slope is 5500 times smaller than at zero.

#### Idea 2: tanh, `(tanh x)′=1−tanh²x`

**Say it aloud.** Read `tanh x` as "tanch of x" or "hyperbolic tangent of x". Read `tanh x=(e^(2x)−1)/(e^(2x)+1)` as "tanch of x equals the quantity e to the two x minus one, all over the quantity e to the two x plus one". The words "the quantity" and "all over" mark the brackets; without them, "e to the two x minus one over e to the two x plus one" sounds like `e^(2x)−1/e^(2x)+1`, a different expression. By meaning: "squash any real number into a value strictly between minus one and one, with zero going to zero". Read `1−tanh²x` as "one minus tanch squared of x", and `tanh²x` means `(tanh x)²`.

**How to think about it.** It is a quotient of two expressions that both contain `e^(2x)`, so name that quantity once: `a=e^(2x)`, with `a′=2e^(2x)=2a` by the chain rule. Then the quotient rule is ordinary algebra in a. The landmark values: at x=0, a=1 and `tanh 0=0/2=0`. For large positive x, a is huge and the ratio is near 1; for large negative x, a is near 0 and the ratio is near −1. Tanh is a stretched and shifted sigmoid: `tanh x=2σ(2x)−1`, which the SymPy check below confirms.

**By hand, every step.** Quotient rule `(f/g)′=(f′g−fg′)/g²` with `f=a−1` and `g=a+1`.

1. `f′=a′=2a` and `g′=a′=2a`. (The constants −1 and +1 have derivative 0.)
2. Numerator: `f′g−fg′=2a(a+1)−(a−1)(2a)`. (Substitute.)
3. Factor out 2a: `2a[(a+1)−(a−1)]`. (Distributive law.)
4. Simplify the bracket: `a+1−a+1=2`. So the numerator is `2a·2=4a`.
5. `(tanh x)′=4a/(a+1)²=4e^(2x)/(e^(2x)+1)²`. This is the expression in the section. The denominator is never zero because a>0.
6. Now compute `1−tanh²x=1−(a−1)²/(a+1)²=[(a+1)²−(a−1)²]/(a+1)²`. (Common denominator.)
7. Expand: `(a+1)²=a²+2a+1` and `(a−1)²=a²−2a+1`. Subtract: `4a`. (The `a²` and the 1 cancel.)
8. So `1−tanh²x=4a/(a+1)²`, the same as step 5. Therefore `(tanh x)′=1−tanh²x`.

With numbers at x=0: a=1, so the slope is `4·1/(2)²=1`, and `1−0²=1`. Tanh has slope 1 at zero, four times the sigmoid's largest slope.

Check by a different route, through the sigmoid: `tanh x=2σ(2x)−1`, so by the chain rule `(tanh x)′=2·σ′(2x)·2=4σ(2x)(1−σ(2x))`. At x=0 that is `4·(1/2)(1/2)=1`. The check agrees.

**In Python, line by line.**

<!-- run:041-13 -->
```python
import math
import sympy as sp

def tanh_from_definition(x):
    a = math.exp(2 * x)
    return (a - 1) / (a + 1)

h = 1e-5
print("    x      tanh      1 - tanh^2   4e^(2x)/(e^(2x)+1)^2   finite difference")
for x in [-3.0, -1.0, 0.0, 1.0, 3.0]:
    y = tanh_from_definition(x)
    a = math.exp(2 * x)
    quotient_rule = 4 * a / (a + 1) ** 2
    measured = (tanh_from_definition(x + h) - tanh_from_definition(x - h)) / (2 * h)
    print(f"{x:6.1f}  {y:9.6f}  {1 - y * y:.8f}   {quotient_rule:.8f}             {measured:.8f}")
print("math.tanh(1.0) =", f"{math.tanh(1.0):.6f}")

t = sp.symbols("t", real=True)
expr = (sp.exp(2 * t) - 1) / (sp.exp(2 * t) + 1)
print()
print("SymPy: derivative - (1 - tanh^2) simplifies to:", sp.simplify(sp.diff(expr, t) - (1 - expr**2)))
sigma = 1 / (1 + sp.exp(-t))
print("SymPy: tanh(t) - (2 sigmoid(2t) - 1) simplifies to:", sp.simplify(expr - (2 * sigma.subs(t, 2 * t) - 1)))
```
<!-- out:041-13 -->
```text
    x      tanh      1 - tanh^2   4e^(2x)/(e^(2x)+1)^2   finite difference
  -3.0  -0.995055  0.00986604   0.00986604             0.00986604
  -1.0  -0.761594  0.41997434   0.41997434             0.41997434
   0.0   0.000000  1.00000000   1.00000000             1.00000000
   1.0   0.761594  0.41997434   0.41997434             0.41997434
   3.0   0.995055  0.00986604   0.00986604             0.00986604
math.tanh(1.0) = 0.761594

SymPy: derivative - (1 - tanh^2) simplifies to: 0
SymPy: tanh(t) - (2 sigmoid(2t) - 1) simplifies to: 0
```

Line by line:

- `tanh_from_definition(x)` computes `a` once and returns `(a - 1) / (a + 1)`: the formula of the section, not a library call.
- Inside the loop, `1 - y * y` is the identity form, `quotient_rule` is step 5, and `measured` is the central difference. Three routes, three columns.
- `math.tanh(1.0)` is the standard library's tanh; it prints `0.761594`, the same as the definition's value in the x=1 row.
- The two SymPy lines print `0`: the derivative equals `1−tanh²`, and tanh equals `2σ(2t)−1`, as identities.

Read the table: all three slope columns agree in every row. The slope is 1 at zero, `0.42` at ±1 and `0.0099` at ±3. Tanh saturates faster than the sigmoid: by |x|=3 its slope is already below one percent.

#### Idea 3: softplus, its derivative, and stable evaluation

**Say it aloud.** Read `s(x)=ln(1+e^x)` as "s of x equals the natural log of one plus e to the x". By meaning: "a smooth version of 'x if x is positive, otherwise zero'". Read `s′(x)=σ(x)` as "the derivative of softplus is the sigmoid". Read `s(x)=max(x,0)+ln(1+e^(−|x|))` as "s of x equals the larger of x and zero, plus the natural log of one plus e to the minus absolute value of x".

**How to think about it.** Two separate questions are in this section and the original text keeps them apart. *The mathematics:* what is the function and its derivative? *The arithmetic:* which of several equal formulas should a computer evaluate? For the first, softplus is ln of a positive quantity, so the rule `(ln u)′=u′/u` applies for every real x. For the second, ask "which intermediate value can become too large for a float?" In `ln(1+e^x)` it is `e^x`. The stable form only ever exponentiates `−|x|`, which is zero or negative, so the exponential is at most 1.

**By hand, every step.** The derivative.

1. Inner: `u(x)=1+e^x`, with `u′(x)=e^x`. Outer: ln. `u>1>0` for every x, so the domain condition holds. (Layers and domain.)
2. Chain rule: `s′(x)=u′/u=e^x/(1+e^x)`.
3. Multiply top and bottom by `e^(−x)`: top becomes `e^x·e^(−x)=e⁰=1`; bottom becomes `e^(−x)+e^x·e^(−x)=e^(−x)+1`. (Multiplying by `e^(−x)/e^(−x)=1`; exponent law.)
4. `s′(x)=1/(1+e^(−x))=σ(x)`.

The stable identity, in two cases.

1. Case x≥0. Factor `e^x` out of `1+e^x`: `1+e^x=e^x(e^(−x)+1)`. (Check by multiplying out: `e^x·e^(−x)+e^x·1=1+e^x`.)
2. Take ln of a product: `ln[e^x(1+e^(−x))]=ln(e^x)+ln(1+e^(−x))=x+ln(1+e^(−x))`. (Log of a product is the sum of the logs, lesson 014; ln undoes E.)
3. For x≥0, `max(x,0)=x` and `|x|=x`. So the result is `max(x,0)+ln(1+e^(−|x|))`.
4. Case x<0. Then `max(x,0)=0` and `|x|=−x`, so `e^(−|x|)=e^x`. The stable form reads `0+ln(1+e^x)`, which is the original expression.

At x=0 both forms give `ln 2≈0.693147`, and the slope is `σ(0)=1/2`. The pieces `max(x,0)` and `|x|` each have a corner at 0, and their combination does not: it equals the smooth function `ln(1+e^x)` everywhere, so its derivative at 0 is 1/2. A corner in a piece does not prove a corner in the whole.

**In Python, line by line.**

<!-- run:041-14 -->
```python
import math
import sympy as sp

def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)

def softplus(x):
    return max(x, 0) + math.log1p(math.exp(-abs(x)))

def softplus_naive(x):
    return math.log(1 + math.exp(x))

h = 1e-5
print("     x     softplus    naive form    slope measured   sigmoid(x)")
for x in [-30.0, -2.0, 0.0, 2.0, 30.0]:
    measured = (softplus(x + h) - softplus(x - h)) / (2 * h)
    print(f"{x:7.1f}  {softplus(x):.6e}  {softplus_naive(x):.6e}  {measured:.8f}      {sigmoid(x):.8f}")

t = sp.symbols("t", real=True)
print()
print("SymPy:", sp.simplify(sp.diff(sp.log(1 + sp.exp(t)), t) - 1 / (1 + sp.exp(-t))))
print("softplus(0) =", softplus(0.0), "  ln 2 =", math.log(2))
print("softplus(-40) stable:", softplus(-40.0), "  naive:", softplus_naive(-40.0))
```
<!-- out:041-14 -->
```text
     x     softplus    naive form    slope measured   sigmoid(x)
  -30.0  9.357623e-14  9.348078e-14  0.00000000      0.00000000
   -2.0  1.269280e-01  1.269280e-01  0.11920292      0.11920292
    0.0  6.931472e-01  6.931472e-01  0.50000000      0.50000000
    2.0  2.126928e+00  2.126928e+00  0.88079708      0.88079708
   30.0  3.000000e+01  3.000000e+01  1.00000000      1.00000000

SymPy: 0
softplus(0) = 0.6931471805599453   ln 2 = 0.6931471805599453
softplus(-40) stable: 4.248354255291589e-18   naive: 0.0
```

Line by line:

- `sigmoid(x)` is the stable version from the section: for x≥0 it uses `1/(1+e^(−x))`; for x<0 it uses the equal form `e^x/(1+e^x)`. In both branches the exponential has a nonpositive input.
- `softplus(x)` is the stable form. `math.log1p(t)` computes `ln(1+t)` accurately when t is tiny.
- `softplus_naive(x)` is the defining formula typed directly.
- The loop prints both forms, the measured slope of the stable form, and the sigmoid. `{...:.6e}` prints in scientific notation with one digit before the decimal point and 6 digits after it, 7 significant digits in all: `9.357623e-14` is `9.357623×10⁻¹⁴`.
- The SymPy line prints `0`: the derivative of `ln(1+e^t)` minus the sigmoid simplifies to zero.

Read the table. The measured slope equals the sigmoid in every row: `0.1192`, `0.5`, `0.8808`, and it is 0 and 1 to eight digits at −30 and 30. The two forms agree except in the first row: at x=−30 the stable form gives `9.357623e-14` and the naive form `9.348078e-14`. The naive form is wrong in the third digit, because `1+e^(−30)` was rounded to the nearest float before the logarithm was taken. At x=−40 the naive form returns exactly `0.0`, while the true value `4.248e-18` is positive. `log1p` exists for this reason.

**Common mistake.** Typing the defining formula for a large positive input.

<!-- run:041-15 -->
```python
import math

def softplus_naive(x):
    return math.log(1 + math.exp(x))

def softplus(x):
    return max(x, 0) + math.log1p(math.exp(-abs(x)))

for x in [700.0, 710.0, 1000.0]:
    try:
        print(x, softplus_naive(x))
    except OverflowError as e:
        print(x, type(e).__name__, "-", e)

print("largest float:", f"{1.7976931348623157e308:.4e}", "  ln of it:", f"{math.log(1.7976931348623157e308):.4f}")
for x in [700.0, 710.0, 1000.0]:
    print(x, softplus(x))
```
<!-- out:041-15 -->
```text
700.0 700.0
710.0 OverflowError - math range error
1000.0 OverflowError - math range error
largest float: 1.7977e+308   ln of it: 709.7827
700.0 700.0
710.0 710.0
1000.0 1000.0
```

At x=700 the naive form works. At x=710 and x=1000, Python raises `OverflowError` with the message `math range error`. The next line explains the threshold: the largest float is about `1.7977e+308`, and its logarithm is `709.78`, so `math.exp` cannot return a value for any input above that. The stable form returns `710.0` and `1000.0`. Notice the mistake by asking, before running anything, how large each intermediate value can become. The repair is the stable identity derived above. With NumPy arrays the same overflow gives `inf` and a warning instead of an exception, which is easier to miss.

#### Idea 4: ReLU and its corner

**Say it aloud.** ReLU is pronounced "rel-you"; it stands for rectified linear unit. Read `ReLU(x)=max(0,x)` as "ReLU of x is the larger of zero and x". By meaning: "pass positive inputs unchanged; replace negative inputs by zero". For the derivative say: "one for positive x, zero for negative x, and not defined at zero". Do not say "the derivative of ReLU at zero is zero" as if it were a theorem; it is a convention that deep-learning software adopts (SymPy uses a different value, one half, as the snippet below shows).

**How to think about it.**

1. *What kind of object?* A function made of two straight pieces: the line of slope 0 on the left and the line of slope 1 on the right, joined at the origin.
2. *What does the definition of the derivative need?* One limit of the difference quotient as h→0 from both sides. Away from zero, a small enough h keeps `x+h` on the same piece, so the quotient is constant. At zero, positive h lands on one piece and negative h on the other.
3. *What is the smallest related example?* `|x|` at zero, from lesson 039: continuous, with one-sided slopes −1 and 1, so not differentiable. ReLU is the same corner with slopes 0 and 1; in fact `ReLU(x)=(x+|x|)/2`.
4. *What is it not saying?* A missing derivative at one point does not make the function useless. It means that at that one input a choice must be made and stated.

**By hand, every step.**

1. Case x>0. Choose h with `|h|<x`. Then `x+h>0`, so `ReLU(x+h)=x+h` and `ReLU(x)=x`. The quotient is `[(x+h)−x]/h=h/h=1`. Its limit is 1. (Definition of the derivative; h≠0.)
2. Case x<0. Choose h with `|h|<|x|`. Then `x+h<0`, so both values are 0. The quotient is `(0−0)/h=0`. Its limit is 0.
3. Case x=0, h>0. `ReLU(h)=h` and `ReLU(0)=0`. The quotient is `(h−0)/h=1`. The limit from the right is 1.
4. Case x=0, h<0. `ReLU(h)=0`. The quotient is `(0−0)/h=0`. The limit from the left is 0.
5. The one-sided limits 1 and 0 differ. So the two-sided limit does not exist, and ReLU has no derivative at 0. (A limit exists only when both one-sided limits exist and agree, lesson 038.)

**In Python, line by line.**

<!-- run:041-16 -->
```python
import sympy as sp

def relu(x):
    return max(x, 0.0)

print("away from the corner (h = 0.001):")
for x in [-2.0, 3.0]:
    h = 0.001
    print(f"  x = {x:4.1f}   quotient = {(relu(x + h) - relu(x)) / h:.6f}")

print("at the corner x = 0:")
print("        h     right quotient   left quotient   symmetric quotient")
for h in [0.1, 0.001, 0.00001]:
    right = (relu(0 + h) - relu(0)) / h
    left = (relu(0) - relu(0 - h)) / h
    symmetric = (relu(0 + h) - relu(0 - h)) / (2 * h)
    print(f"  {h:8.5f}       {right:.1f}             {left:.1f}              {symmetric:.1f}")

t = sp.symbols("t", real=True)
d = sp.diff(sp.Max(t, 0), t)
print()
print("SymPy derivative of Max(t, 0):", d)
print("its value at -2, 0, 3:", d.subs(t, -2), d.subs(t, 0), d.subs(t, 3))
```
<!-- out:041-16 -->
```text
away from the corner (h = 0.001):
  x = -2.0   quotient = 0.000000
  x =  3.0   quotient = 1.000000
at the corner x = 0:
        h     right quotient   left quotient   symmetric quotient
   0.10000       1.0             0.0              0.5
   0.00100       1.0             0.0              0.5
   0.00001       1.0             0.0              0.5

SymPy derivative of Max(t, 0): Heaviside(t)
its value at -2, 0, 3: 0 1/2 1
```

Line by line:

- `relu(x)` returns `max(x, 0.0)`.
- The first loop measures a one-sided quotient at −2 and at 3: `0.000000` and `1.000000`, cases 2 and 1 of the hand work.
- In the second loop, `right = (relu(0 + h) - relu(0)) / h` uses a positive increment. `left = (relu(0) - relu(0 - h)) / h` is the quotient with the negative increment −h, written with both signs flipped: `[relu(−h)−relu(0)]/(−h)` equals `[relu(0)−relu(−h)]/h`.
- `symmetric = (relu(0 + h) - relu(0 - h)) / (2 * h)` is the central difference.
- `sp.Max(t, 0)` is SymPy's symbolic maximum. Its derivative prints as `Heaviside(t)`: the step function that is 0 for negative t and 1 for positive t.

Read the corner table: the right quotient is 1.0 and the left quotient 0.0 for every h. They never approach each other. The central difference prints 0.5 for every h. It is the average of the two one-sided slopes, and it is not a derivative. Lesson 039 gave the warning in general: a symmetric quotient can have a limit where no derivative exists. SymPy's step function has the value `1/2` at zero in this SymPy version, as the last line shows.

So three different numbers are on offer at the corner: 0, 1/2 and 1. Mathematics says none of them is "the derivative". Software must still return something. The main tutorial's hand-written backward pass uses 0: [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 165 and 169, stores `self.mask = x > 0` and returns `dy * self.mask`, and [Chapter 15, section 15.4](../../../tutorial/15_backprop_by_hand.md) says so in words. PyTorch also returns 0 at input 0 (checked on the PyTorch installed here: the gradient of `torch.relu` at `[-1, 0, 2]` is `[0, 0, 1]`). The Transformer's feed-forward layer applies ReLU in [code/transformer.py](../../../code/transformer.py), line 123: `return self.w_2(self.dropout(F.relu(self.w_1(x))))`.

**Common mistake.** Testing a hand-written ReLU gradient with a central difference at an input that is exactly 0, or within h of 0. At zero the central difference is 0.5 and the backward convention is 0. At nearby negative inputs the mask is 0; at nearby positive inputs it is 1. A central difference that crosses the corner can disagree with either value. For h=0.001 and x=h/2=0.0005, the quotient is `(0.0015−0)/0.002=0.75`, while the mask gives 1. At x=−h/2 it is `(0.0005−0)/0.002=0.25`, while the mask gives 0. A correct implementation can therefore appear to fail its test. Notice it by printing the input at which the check failed. Keep test inputs at least a few h away from every corner; random sampling alone does not guarantee that separation. A passing test at other inputs does not establish differentiability at the corner.

#### Idea 5: GELU, checked numerically

**Say it aloud.** GELU is pronounced "gel-you"; it stands for Gaussian error linear unit. Read `GELU(x)=xΦ(x)` as "GELU of x equals x times capital phi of x". Φ is the Greek capital letter phi and φ is the small letter phi; they are two different functions here. Read `GELU′(x)=Φ(x)+xφ(x)` as "the derivative of GELU is capital phi of x, plus x times small phi of x".

**How to think about it.** GELU needs one function this course has not built yet, so it is stated in place.

- `Φ(x)` is the **standard normal cumulative distribution function**. For now, treat it as a given smooth function with these properties: it increases from 0 (far left) to 1 (far right), `Φ(0)=1/2`, and `Φ(−x)=1−Φ(x)`. It has the same S-shape as the sigmoid. Python computes it from the error function `erf` in the `math` module: `Φ(x)=[1+erf(x/√2)]/2`.
- `φ(x)=e^(−x²/2)/√(2π)` is the bell curve. The fact that connects them is `Φ′=φ`. Its proof needs the fundamental theorem of calculus, which is lesson 044. So this part does not claim a full derivation. It applies the product rule, which is proved, to the stated fact, and then tests the result numerically at several points and against SymPy. That is what "checked numerically" means here.

Compare with ReLU: `ReLU(x)=x·(1 if x>0, else 0)` multiplies x by a hard step. GELU multiplies x by the smooth step Φ(x). So GELU is a ReLU whose corner has been rounded.

**By hand, every step.** Product rule `(fg)′=f′g+fg′` with f(x)=x and g(x)=Φ(x).

1. `f′(x)=1`. (Derivative of the identity.)
2. `g′(x)=φ(x)`. (The stated fact, to be tested below.)
3. `GELU′(x)=1·Φ(x)+x·φ(x)=Φ(x)+xφ(x)`.
4. At x=0: `Φ(0)+0·φ(0)=1/2`. The slope at zero is 1/2.
5. For negative x the second term `xφ(x)` is negative, and far enough left it can outweigh `Φ(x)`. So the slope can be negative: GELU is not monotone. It dips below zero and comes back.

**In Python, line by line.**

<!-- run:041-17 -->
```python
import math
import sympy as sp

def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def phi(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)

def gelu(x):
    return x * Phi(x)

def gelu_slope(x):
    return Phi(x) + x * phi(x)

h = 1e-5
print("    x      Phi(x)     GELU(x)    finite difference   Phi + x phi")
for x in [-4.0, -2.0, -0.75, 0.0, 1.0, 4.0]:
    measured = (gelu(x + h) - gelu(x - h)) / (2 * h)
    print(f"{x:6.2f}  {Phi(x):.6f}  {gelu(x):9.6f}     {measured:10.7f}       {gelu_slope(x):10.7f}")

low, high = -1.0, -0.5
for _ in range(50):
    middle = (low + high) / 2
    if gelu_slope(middle) < 0:
        low = middle
    else:
        high = middle
print()
print(f"slope crosses zero at x = {middle:.6f}; GELU there = {gelu(middle):.6f}")

t = sp.symbols("t", real=True)
expr = t * (1 + sp.erf(t / sp.sqrt(2))) / 2
print("SymPy derivative:", sp.simplify(sp.diff(expr, t)))
```
<!-- out:041-17 -->
```text
    x      Phi(x)     GELU(x)    finite difference   Phi + x phi
 -4.00  0.000032  -0.000127     -0.0005036       -0.0005036
 -2.00  0.022750  -0.045500     -0.0852318       -0.0852318
 -0.75  0.226627  -0.169971      0.0007743        0.0007743
  0.00  0.500000   0.000000      0.5000000        0.5000000
  1.00  0.841345   0.841345      1.0833155        1.0833155
  4.00  0.999968   3.999873      1.0005036        1.0005036

slope crosses zero at x = -0.751792; GELU there = -0.169971
SymPy derivative: sqrt(2)*t*exp(-t**2/2)/(2*sqrt(pi)) + erf(sqrt(2)*t/2)/2 + 1/2
```

Line by line:

- `Phi(x)` computes Φ from `math.erf`. `phi(x)` is the bell curve.
- `gelu(x)` is the definition. `gelu_slope(x)` is step 3.
- The loop prints the central difference of `gelu` beside the formula. The central difference knows nothing about φ; it only evaluates `gelu` at two nearby points.
- The second block is a **bisection**. It keeps an interval `[low, high]` on which the slope changes sign (negative at −1, positive at −0.5), and halves it 50 times: if the slope at the middle is negative, the crossing is to the right, so `low` moves to the middle; otherwise `high` moves.
- The SymPy line differentiates `t(1+erf(t/√2))/2` symbolically.

Read the table: the finite difference and the formula agree to all seven printed digits in every row. That agreement, at six points on both sides of zero, is the numerical evidence for `Φ′=φ` and for step 3. The slope is `0.5` at 0, `1.083` at 1 (above 1: steeper than ReLU there) and `−0.085` at −2 (negative). The bisection locates a zero of the slope inside `[−1,−0.5]`, near `x≈−0.751792`; GELU there is approximately `−0.169971` (six decimal places). This check does not establish a lowest value over all real inputs. That claim would need an argument about the derivative's sign over the whole line and the monotonicity result proved in [lesson 042](042_mean_value_and_taylor_theorems.md). The main tutorial's table records the same crossing "near z≈−0.75". SymPy's derivative, `sqrt(2)*t*exp(-t**2/2)/(2*sqrt(pi)) + erf(sqrt(2)*t/2)/2 + 1/2`, is `xφ(x)+Φ(x)` written out: the first term is `t·e^(−t²/2)/√(2π)` because `√2/(2√π)=1/√(2π)`.

#### Idea 6: all five together, with NumPy, and what saturation looks like

**How to think about it.** Until now every function took one number. Networks apply an activation to millions of numbers at once, so the code uses **NumPy**, the array library. A NumPy **array** holds many numbers of one type, and arithmetic on it acts on every element. `np.exp(-x)` exponentiates each element; `x > 0` gives an array of `True` and `False`. The question for this idea: for the same inputs, how much gradient does each activation let through?

**In Python, line by line.**

<!-- run:041-18 -->
```python
import numpy as np
from math import erf

x = np.array([-6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0])

sigmoid = 1 / (1 + np.exp(-x))
tanh = np.tanh(x)
Phi = 0.5 * (1 + np.array([erf(v / np.sqrt(2)) for v in x]))
phi = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)

slopes = {
    "sigmoid": sigmoid * (1 - sigmoid),
    "tanh": 1 - tanh**2,
    "softplus": sigmoid,
    "relu": (x > 0).astype(float),
    "gelu": Phi + x * phi,
}

np.set_printoptions(precision=4, suppress=True, floatmode="fixed")
print("x        ", x)
for name, values in slopes.items():
    print(f"{name:9s}", values)

print()
print("share of these 7 inputs where |slope| is below 0.01:")
for name, values in slopes.items():
    print(f"  {name:9s} {int((np.abs(values) < 0.01).sum())} of {x.size}")
```
<!-- out:041-18 -->
```text
x         [-6.0000 -3.0000 -1.0000  0.0000  1.0000  3.0000  6.0000]
sigmoid   [0.0025 0.0452 0.1966 0.2500 0.1966 0.0452 0.0025]
tanh      [0.0000 0.0099 0.4200 1.0000 0.4200 0.0099 0.0000]
softplus  [0.0025 0.0474 0.2689 0.5000 0.7311 0.9526 0.9975]
relu      [0.0000 0.0000 0.0000 0.0000 1.0000 1.0000 1.0000]
gelu      [-0.0000 -0.0119 -0.0833  0.5000  1.0833  1.0119  1.0000]

share of these 7 inputs where |slope| is below 0.01:
  sigmoid   2 of 7
  tanh      4 of 7
  softplus  1 of 7
  relu      4 of 7
  gelu      1 of 7
```

Line by line:

- `import numpy as np` loads NumPy under its usual short name.
- `x = np.array([...])` makes an array of seven inputs from −6 to 6.
- `sigmoid = 1 / (1 + np.exp(-x))` computes seven sigmoids in one line. No loop is written; NumPy runs it inside.
- `Phi = 0.5 * (1 + np.array([erf(v / np.sqrt(2)) for v in x]))` uses a plain-Python list comprehension, because `math.erf` accepts one number at a time. This is the one place where the element-by-element loop is visible.
- `slopes = {...}` is a **dictionary**: it maps each name to the array of that function's derivative at the seven inputs, using the formulas derived above. `(x > 0).astype(float)` turns `True`/`False` into `1.0`/`0.0`: the ReLU slope, with the convention 0 at the corner.
- `np.set_printoptions(precision=4, suppress=True, floatmode="fixed")` makes arrays print with four fixed decimals and no scientific notation.
- `(np.abs(values) < 0.01).sum()` counts how many slopes have size below 0.01: comparing gives an array of booleans, and summing counts the `True` values.

Read the table by columns. At x=0: sigmoid `0.25`, tanh `1.0`, softplus `0.5`, ReLU `0.0` (the convention), GELU `0.5`. At x=6: sigmoid `0.0025` and tanh `0.0000` have small positive slopes; tanh's displayed zero is rounding, not an exact zero. Softplus, ReLU and GELU are at or near 1. At x=−6 every slope is near zero; ReLU's is exactly zero. (GELU shows `-0.0000`: a tiny negative number rounded to four decimals.) The count at the end is of sizes, `|slope|`: tanh and ReLU have 4 of 7 slopes with size below 0.01, the sigmoid 2, softplus and GELU 1. Counting signed slopes would give a different answer for GELU: its slopes `-0.0119` and `-0.0833` are below 0.01 as signed numbers, but a negative slope of size 0.08 multiplies the incoming gradient by −0.08, so the size is what measures the local reduction in magnitude.

**Picture.** Look at one panel first, the sigmoid at top left. The horizontal axis is the input x and the vertical axis is a value. The solid blue line is the function; the dashed orange line is its derivative on the same axes. The band shaded with red dots marks the inputs where the size of the derivative is below 0.05. For the sigmoid the bands cover both sides beyond about |x|=3: the blue curve is flat there and the orange curve lies on the axis. Now compare panels. Tanh has the same two-sided bands, starting nearer to zero, and a taller derivative bump (height 1 against 1/4). Softplus has a band only on the left; on the right its derivative rises to 1. ReLU's derivative is two flat dashed pieces at heights 0 and 1 with open circles at the corner, where no value is defined. GELU looks like a rounded ReLU; its derivative overshoots 1 slightly on the right and dips below 0 on the left, and a second narrow band appears near x=−0.75 where the slope crosses zero. Conclude: at a differentiable point in a shaded band, the activation multiplies the incoming gradient by a factor whose magnitude is below 0.05. This does not alone determine the resulting gradient or whether the unit will keep receiving such inputs. Sigmoid and tanh have bands on both sides; the other three have them only on the negative side at this threshold.

![Five panels showing sigmoid, tanh, softplus, ReLU and GELU as solid lines with their derivatives as dashed lines, and shaded bands where the size of the derivative is smaller than 0.05](../../figures/041_activations.png)

**Moving picture.** [Activations and their slopes](../../viz/pages/041_activations_and_their_slopes.html) Move along each of the lesson’s five activations and compare its tangent with its derivative below. At x = 0 the sigmoid slope is 1/4; ReLU instead has unequal one-sided slopes 0 and 1. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, an activation choice and an input slider, 2 questions to answer before you look, and a Python program that prints the same numbers. First derive the sigmoid slope at zero and the two one-sided ReLU slopes there.

**What goes wrong in research when this is misunderstood.** Three concrete failures.

1. *Vanishing gradients.* Along a chain of ten sigmoid units, the product of activation slopes is at most `(1/4)¹⁰≈9.5×10⁻⁷`. The full gradient also includes the incoming loss derivative, weight factors and contributions from other paths. Those can counteract or compound this reduction. Problem 6 isolates the activation factors in a chain with no weights. This explains why activation choice matters for gradient flow.
2. *Dead units.* While a ReLU's inputs remain negative for every training example, the data loss contributes zero gradient through that unit to its incoming weights. The weights stay fixed only if their update has no other contributions. A penalty in the loss or stored optimizer updates can still change them; changes in earlier layers can also make the unit's input positive later. For a concrete example, give the unit input `w·1`, take w=−1, and add the penalty `R(w)=w²/2`. The ReLU contribution is zero, but `R′(w)=w=−1`. A gradient step of size 0.1 gives `w_new=−1−0.1(−1)=−0.9`: the weight changes.
3. *Silent wrong derivatives.* A hand-written backward pass with the wrong formula (for example `1−tanh x` for `1−tanh²x`) may run without an exception and may still lower the loss. Finite differences, symbolic comparison and exact-value checks can expose it. For an exact check, choose `x=−(ln 3)/2`, so `e^(2x)=1/3` and `tanh x=(1/3−1)/(1/3+1)=−1/2`. The correct slope is `1−(−1/2)²=3/4`; the buggy formula gives `1−(−1/2)=3/2`. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) makes gradient checking a routine; its checker is `numerical_gradient` in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 457, which uses the same central difference with step `1e-5` as the snippets above.

In this repository, tanh is the activation of the recurrent cell in [code/sequence_memory.py](../../../code/sequence_memory.py), line 25 (`return z, np.tanh(z)`); softplus keeps a step size positive in [code/17_efficient_attention.py](../../../code/17_efficient_attention.py), line 515 (`delta = F.softplus(self.dt_proj(dt))`); GELU is the activation in [code/18_vision_transformer.py](../../../code/18_vision_transformer.py), lines 450 and 451 (`x = F.gelu(self.conv1(mel))`); and the logarithm of a sigmoid is a loss in [code/16_post_training.py](../../../code/16_post_training.py), line 338 (`return -F.logsigmoid(r_chosen - r_rejected).mean()`), which Problem 7 below differentiates.

## Mental model

Differentiate elementary functions by connecting their definitions to local change: geometry for sine, convergent sums and an addition law for exp, and reversal of a nonzero local rate for inverses. A familiar calculator button does not supply these proofs. Conversely, a correct exact identity does not guarantee that every algebraically equivalent floating-point implementation behaves equally well.

## Speaking the language

Read `g′(d)=1/f′(g(d))` as “the inverse rate is the reciprocal of the original rate at the corresponding input.” Say “radian input,” “absolute convergence,” “finite derivative domain,” and “floating-point saturation.” Distinguish the reciprocal function 1/f from the inverse function that reverses f's mapping.

## Translation practice

“Differentiate the log of a positive changing quantity u” becomes `u′/u`, after establishing u>0 on the intended domain. Python evaluates `inner_derivative / inner_value` at a supplied point. Repair “the derivative formula tells us the original domain”: the function's definition supplies its domain first. Repair “sigmoid is exactly one at 1000”: that is a rounded numerical observation, while the mathematical output is less than one.

## Exercises

1. Use angle addition and the two radian limits to derive the cosine derivative explicitly.
2. Differentiate `sin(3x²)` and `cos x/(1+x²)`, stating domains.
3. Explain why the tail bound for E(h) justifies its derivative without differentiating an infinite series term by term.
4. Differentiate `2^x` and `log_2 x`; state every base or input restriction used.
5. Differentiate `ln(x²−4)` on its complete real domain.
6. For the inverse of f(u)=u³ at output eight, calculate the derivative and identify the corresponding original input.
7. Differentiate `arctan(2x)` and `arcsin(x/2)`, including their finite derivative domains.
8. Derive sigmoid's derivative from its defining formula and compute its value at zero.
9. Explain why the stable softplus expression is differentiable at zero despite containing max and absolute value.

## Worked solutions

1. The quotient is `cos x(cos h−1)/h−sin x sin h/h`, tending to `0−sin x`. Both limits use radian h.
2. `6x cos(3x²)`; and `[-sin x(1+x²)−2x cos x]/(1+x²)²`. Both are defined and differentiable on all real x.
3. Dividing `|E(h)−1−h|≤2h²` by |h| proves the slope limit at zero. The addition law transfers that limit to every x. No interchange of an infinite summation with differentiation occurs.
4. `(ln 2)2^x` for all real x; `1/(x ln 2)` for x>0. Base two is positive and different from one, making the logarithm and its nonzero base factor valid.
5. The argument must be positive: x<−2 or x>2. The derivative is `2x/(x²−4)` on those intervals, not on the gap where the original real log is undefined.
6. The original input is two, where f′(2)=12. The inverse derivative at eight is 1/12. The same rule cannot be applied at output zero because f′(0)=0.
7. `2/(1+4x²)` for all real x; `(1/2)/√(1−x²/4)=1/√(4−x²)` for −2<x<2. The inverse-sine function has endpoint values at ±2 but no finite derivative there.
8. Reciprocal and chain rules give `e^(−x)/(1+e^(−x))²=σ(x)(1−σ(x))`. At zero σ=1/2, so the derivative is 1/4.
9. The entire expression equals `ln(1+e^x)`, whose argument is positive and whose component functions are differentiable. Equality of the full functions supplies the derivative 1/2 at zero; isolated nonsmooth pieces do not settle the composite expression.

## Checkpoint

Derive `d[ln(1+e^(3x−2))]/dx=3σ(3x−2)` with its domain and each chain-rule factor. Explain how to evaluate the function stably for a large positive inner value. Then distinguish the proof of the derivative, the floating-point algorithm, and evidence from a numerical test at one input.

[Previous lesson](040_product_quotient_and_chain_rules.md) · [Next lesson](042_mean_value_and_taylor_theorems.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever you must differentiate a formula that contains an exponential, a logarithm, a trigonometric function, an inverse function or an activation function.

1. **What is the function's domain, before any differentiation?** Write it beside the function. A logarithm needs a positive argument. Arcsine and arccosine need an argument in [−1, 1]. A derivative formula never enlarges this domain.
2. **Where is the variable: base or exponent?** `x^r` uses the power rule. `b^x` uses the exponential rule with its factor `ln b`.
3. **What are the layers, from the outside in?** Name the inner quantity with a letter. Differentiate the outer function at the inner value, then multiply by the inner derivative.
4. **Is the angle in radians?** If not, a factor `π/180` is missing.
5. **If an inverse is involved, what is the matched pair?** Write "c goes to d". The inverse's slope at d is one over the original slope at c. When that slope is zero the rule cannot be applied, and the inverse has no finite slope at d (item 6 of the inverse-rule part).
6. **Where is the derivative not finite or not defined?** Corners (ReLU at 0), vertical tangents (square root at 0, arcsine at ±1), points outside the domain.
7. **Where is the derivative near zero?** The activation reduces the incoming gradient by that small factor. Check the incoming gradient too; the product need not be zero or small.
8. **Which formula should the computer evaluate?** Ask how large each intermediate value can get, and whether a tiny number is being added to 1. Choose the form that avoids both.
9. **Does a second route agree?** A central difference at a few points away from corners, and a symbolic check. Agreement at chosen points is evidence, not proof.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **Sine and cosine of a position.** [code/transformer.py](../../../code/transformer.py), lines 237 and 238: `pe[:, 0::2] = torch.sin(pos * div)` and `pe[:, 1::2] = torch.cos(pos * div)`. Explained in [Chapter 7, section 7.4](../../../tutorial/07_transformer_architecture.md).
- **A power computed as E of a product.** [code/transformer.py](../../../code/transformer.py), lines 233 to 235: the comment reads `1/10000^(2i/D) computed as exp(-2i * ln(10000)/D) for stability`.
- **ReLU in the Transformer's feed-forward layer.** [code/transformer.py](../../../code/transformer.py), line 123: `return self.w_2(self.dropout(F.relu(self.w_1(x))))`.
- **ReLU's derivative written by hand, with slope 0 at the corner.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 165 and 169: `self.mask = x > 0` and `return dy * self.mask`. Explained in [Chapter 15, section 15.4](../../../tutorial/15_backprop_by_hand.md).
- **The central-difference gradient check.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 457: `def numerical_gradient(loss_fn, x, eps=1e-5)`. The discipline is [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md), which also explains why the step is `1e-5` and why the arithmetic is float64.
- **Tanh in a recurrent cell.** [code/sequence_memory.py](../../../code/sequence_memory.py), line 25: `return z, np.tanh(z)`.
- **Softplus and its inverse.** [code/17_efficient_attention.py](../../../code/17_efficient_attention.py), line 515 (`delta = F.softplus(self.dt_proj(dt))`) and line 505 (the comment `softplus^-1`).
- **GELU.** [code/18_vision_transformer.py](../../../code/18_vision_transformer.py), lines 450 and 451: `x = F.gelu(self.conv1(mel))`. [Chapter 3, section 3.2](../../../tutorial/03_neural_networks_from_zero.md) lists GELU as the activation of BERT and GPT-2/3.
- **The logarithm of a sigmoid as a loss.** [code/16_post_training.py](../../../code/16_post_training.py), line 338: `return -F.logsigmoid(r_chosen - r_rejected).mean()`.
- **The table of activations and derivatives.** [Neural-network foundations 1, section 1.2](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md).

### A small investigation

**Question.** Every check in this lesson used a central difference with a step near `1e-5` or `1e-6`. Would a much smaller step be more accurate? The definition of the derivative says h→0, which suggests "smaller is better".

**Prediction, written before running.** Smaller is better only down to a point. Two errors compete. The **truncation error** comes from h not being zero: the secant is not the tangent. For a central difference it should shrink like `h²`, so a step ten times smaller should give an error about one hundred times smaller. Where `h²` comes from can be seen exactly on the cube `f(x)=x³`. Expand: `(x+h)³=x³+3x²h+3xh²+h³` and `(x−h)³=x³−3x²h+3xh²−h³`. Subtract: the terms with an even power of h cancel, leaving `6x²h+2h³`. Divide by 2h: the central difference is `3x²+h²`, so its error is exactly `h²`. The one-sided difference `[(x+h)³−x³]/h=3x²+3xh+h²` keeps the term `3xh`, so its error is of size h. That cancellation of the even-power terms is the reason; for a general smooth function the same cancellation is proved with Taylor's theorem in lesson 042. For the sigmoid it is a prediction, which this investigation tests. The **rounding error** comes from subtracting two nearly equal floats: the difference `f(x+h)−f(x−h)` carries an absolute error near `1e-16`, and dividing by `2h` magnifies it, so it should grow like `1e-16/h`. The total should fall, reach a minimum somewhere between `h=1e-7` and `h=1e-4`, and then rise again.

**Method.** Compute the central difference of the sigmoid at x=1 for `h=1e-1, 1e-2, ..., 1e-13`. Compare each with the exact slope `σ(1)(1−σ(1))` from the hand formula. Print the error and the ratio of consecutive errors.

**Criterion, decided before running.** The prediction is confirmed if (a) the error ratios for the steps `1e-1→1e-2` and `1e-2→1e-3` are both between 80 and 120, the signature of `h²`; (b) the smallest error occurs at a step between `1e-7` and `1e-4`; (c) the error at `h=1e-12` is at least 1000 times the error at `h=1e-5`. Any one failure refutes it.

<!-- run:041-19 -->
```python
import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

x = 1.0
s = sigmoid(x)
exact = s * (1 - s)
print(f"exact slope s(1-s) at x = 1: {exact:.15f}")
print("     h        central difference     error      error ratio to previous row")
previous = None
errors = {}
for k in range(1, 14):
    h = 10.0 ** (-k)
    estimate = (sigmoid(x + h) - sigmoid(x - h)) / (2 * h)
    error = abs(estimate - exact)
    errors[k] = error
    ratio = "" if previous is None or error == 0 else f"{previous / error:10.2f}"
    print(f"  1e-{k:02d}   {estimate:.15f}   {error:.2e}   {ratio}")
    previous = error

best = min(errors, key=errors.get)
print()
print(f"smallest error at h = 1e-{best:02d}")
print("(a) ratios for 1e-1 -> 1e-2 -> 1e-3 between 80 and 120:",
      80 < errors[1] / errors[2] < 120 and 80 < errors[2] / errors[3] < 120)
print("(b) best h between 1e-7 and 1e-4:", 4 <= best <= 7)
print("(c) error at 1e-12 at least 1000 times the error at 1e-5:", errors[12] >= 1000 * errors[5])
```
<!-- out:041-19 -->
```text
exact slope s(1-s) at x = 1: 0.196611933241482
     h        central difference     error      error ratio to previous row
  1e-01   0.196553014850569   5.89e-05   
  1e-02   0.196611344477549   5.89e-07       100.07
  1e-03   0.196611927353874   5.89e-09       100.00
  1e-04   0.196611933182544   5.89e-11        99.90
  1e-05   0.196611933239721   1.76e-12        33.47
  1e-06   0.196611933178659   6.28e-11         0.03
  1e-07   0.196611932845592   3.96e-10         0.16
  1e-08   0.196611932290480   9.51e-10         0.42
  1e-09   0.196611948943826   1.57e-08         0.06
  1e-10   0.196611615876918   3.17e-07         0.05
  1e-11   0.196614946545992   3.01e-06         0.11
  1e-12   0.196620497661115   8.56e-06         0.35
  1e-13   0.197064586870965   4.53e-04         0.02

smallest error at h = 1e-05
(a) ratios for 1e-1 -> 1e-2 -> 1e-3 between 80 and 120: True
(b) best h between 1e-7 and 1e-4: True
(c) error at 1e-12 at least 1000 times the error at 1e-5: True
```

**Result.** All three parts hold. The ratios are `100.07` and `100.00`: each tenfold cut in h cuts the error a hundredfold, down to `5.89e-11` at `h=1e-04`. The smallest error, `1.76e-12`, is at `h=1e-05`. Below that the error grows again and becomes irregular: `6.28e-11` at `1e-06`, `3.17e-07` at `1e-10`, `4.53e-04` at `1e-13`. At `h=1e-13` the estimate `0.19706` is wrong in the third digit.

**Picture.** The horizontal axis is the step h on a logarithmic scale, with smaller steps to the left. The vertical axis is the absolute error of the slope estimate, also logarithmic. The solid blue line with round markers is the central difference; the dashed orange line with square markers is the one-sided difference `[f(x+h)−f(x)]/h`. Read from right to left. Both fall as straight lines: the blue one twice as steeply (slope 2 on these axes, error like `h²`) as the orange one (slope 1, error like `h`). Then both turn and climb along the dotted grey guide `1e-16/h`, with scatter, because rounding has taken over. Conclude that each method has a best step, that the best step is nowhere near the smallest one, and that the central difference reaches an error more than a thousand times smaller than the one-sided difference does. (The figure samples two steps per factor of ten, so its marked best step is `3e-06`; the table samples one per factor of ten and reports `1e-05`.)

![Log-log plot of finite-difference error against step size for the sigmoid slope at one: both curves fall as the step shrinks, reach a minimum, then rise along a rounding-error guide line](../../figures/041_fd_error.png)

**What would have changed my mind.** Ratios near 10 in part (a) would have meant the central difference is only first-order accurate, and the cancellation argument behind `h²` would be wrong. An error that kept shrinking all the way to `1e-13` would have meant rounding does not matter at these sizes. What this investigation does not show: the best step for other functions, other points, or 32-bit floats. The best step depends on the size of the function's higher derivatives and on the precision. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) states the same trade-off for a whole model and notes that in 32-bit floats the check would be useless.

### Say it in one minute

"The elementary derivatives all come from three ideas. First, geometry on the unit circle gives the limit of sine h over h equals one, in radians, and with angle addition that makes the derivative of sine equal to cosine and the derivative of cosine equal to minus sine. Second, the exponential is defined as a convergent sum; its addition law turns the slope one at zero into the rule that E prime equals E everywhere. Third, an inverse function's slope is the reciprocal of the original slope at the matched input, provided that slope is not zero. That gives one over x for the natural log, and from there the rules for b to the x and x to the r, and the arcsine and arctangent formulas. For deep learning I use these on activations. Sigmoid prime is sigma times one minus sigma, never above one quarter. Tanh prime is one minus tanh squared. Softplus prime is the sigmoid. ReLU has slope zero or one and no derivative at its corner, where deep-learning software such as PyTorch picks zero by convention, while SymPy returns one half. GELU prime is capital phi plus x times small phi. A derivative near zero multiplies the incoming gradient by a small factor; the product need not be zero or small. I check every formula with a central difference at step about ten to the minus five, away from corners, because a smaller step makes rounding error worse, and I evaluate with stable forms so that no exponential overflows."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Differentiate `f(x)=x²e^(−x)` for all real x. Evaluate the derivative at x=1. Find every x where the derivative is zero.

**Worked solution.**

1. f is a product of `p(x)=x²` and `q(x)=e^(−x)`. Both are defined and differentiable for all real x. (Domain first.)
2. `p′(x)=2x`. (Power rule.)
3. `q′(x)=e^(−x)·(−1)=−e^(−x)`. (Chain rule: inner −x has derivative −1; outer E has derivative E.)
4. Product rule: `f′(x)=p′q+pq′=2x·e^(−x)+x²·(−e^(−x))`.
5. Factor `x e^(−x)`: `f′(x)=x e^(−x)(2−x)`. (Distributive law, backward.)
6. At x=1: `1·e^(−1)·(2−1)=e^(−1)≈0.367879`.
7. `f′(x)=0` needs one factor to be zero. `e^(−x)` is never zero (E is positive). So x=0 or 2−x=0, that is x=0 or x=2.

Check by a different route: a central difference at x=1 with h=`1e-6` gives `0.367879`, and at x=2 it gives a value below `1e-10` in size.

### Problem 2 (by hand: an inverse with no formula)

Let `f(u)=u+e^u` for all real u, and let g be its inverse. Find `g′(1)`. You cannot write a formula for g, and you do not need one.

**Worked solution.**

1. Does an inverse exist? f is strictly increasing: take `u_1<u_2`; then `e^(u_1)<e^(u_2)` because E is strictly increasing (proved in the section on constructing the exponential, with no mean value theorem); adding the two inequalities `u_1<u_2` and `e^(u_1)<e^(u_2)` gives `f(u_1)<f(u_2)`. (Do not argue "f′>0, so f is increasing" here: that step needs the mean value theorem, which is lesson 042; lesson 039 makes the same warning.) f is continuous, as a sum of continuous functions. It takes arbitrarily large positive and negative values: `f(u)>u` for every u, and `f(u)<u+1` for u<0 (there `e^u<1`). By the intermediate value theorem every real number is an output, and by strict increase exactly once. (Hypotheses of the inverse rule.)
2. Find the matched pair for d=1: solve `u+e^u=1`. Try u=0: `0+e⁰=0+1=1`. So c=0 and `g(1)=0`. (Because f is strictly increasing, this is the only solution.)
3. `f′(0)=1+e⁰=2`. It is not zero, so the rule applies.
4. `g′(1)=1/f′(g(1))=1/f′(0)=1/2`.

Check by a different route: compute g numerically by bisection and take a central difference.

<!-- run:041-22 -->
```python
import math

def f(u):
    return u + math.exp(u)

def inverse(v):
    low, high = -50.0, 50.0
    for _ in range(200):
        middle = (low + high) / 2
        if f(middle) < v:
            low = middle
        else:
            high = middle
    return (low + high) / 2

print("|g(1)| is below 1e-12:", abs(inverse(1.0)) < 1e-12)
for h in [0.1, 0.001, 0.00001]:
    quotient = (inverse(1.0 + h) - inverse(1.0 - h)) / (2 * h)
    print(f"h = {h:7.5f}   [g(1+h) - g(1-h)] / (2h) = {quotient:.8f}")
print("1 / f'(0) = 1 / (1 + e^0) =", 1 / (1 + math.exp(0.0)))
```
<!-- out:041-22 -->
```text
|g(1)| is below 1e-12: True
h = 0.10000   [g(1+h) - g(1-h)] / (2h) = 0.50005206
h = 0.00100   [g(1+h) - g(1-h)] / (2h) = 0.50000001
h = 0.00001   [g(1+h) - g(1-h)] / (2h) = 0.50000000
1 / f'(0) = 1 / (1 + e^0) = 0.5
```

The function `inverse(v)` keeps an interval `[low, high]` with `f(low) < v ≤ f(high)` and halves it 200 times. The first line confirms `g(1)=0` to within `1e-12`. The quotients are `0.50005206`, `0.50000001`, `0.50000000`, approaching the hand result `0.5` in the last line.

### Problem 3 (find and repair the error)

A solution reads: "For `h(x)=2^x+ln(x−5)`, the power rule gives `h′(x)=x·2^(x−1)+1/(x−5)`. At x=3: `h′(3)=3·2²+1/(3−5)=12−0.5=11.5`." Find every error and write a correct solution.

**Worked solution.**

1. *First error: the wrong rule.* In `2^x` the variable is in the exponent, so it is an exponential function, not a power function. The correct derivative is `(ln 2)·2^x`.
2. *Second error: the point is outside the domain.* `ln(x−5)` requires `x−5>0`, that is x>5. At x=3 the function h does not exist, so `h′(3)` does not exist. The expression `1/(3−5)=−0.5` is a number, and it is not a derivative of anything here.
3. *Correct solution.* Domain: x>5. `h′(x)=(ln 2)2^x+1/(x−5)` for x>5.
4. At an allowed point, x=6: `(ln 2)·2⁶+1/(6−5)≈0.693147×64+1=44.361408+1≈45.3614` (six decimals of `ln 2` kept, result rounded to four).

Check: a central difference of h at x=6 with h=`1e-6` gives `45.36142`. How to catch such errors in general: evaluate the original function at the point first (Python raises `ValueError` for `math.log(3 - 5)`), and ask "base or exponent?" before choosing a rule.

### Problem 4 (explain aloud)

Without writing, explain to a colleague why the slope of the sigmoid is never more than one quarter, and why that matters for a deep network. Speak for about thirty seconds. Then compare with the model answer.

**Model answer.** "The sigmoid's derivative can be written using its own output: sigma prime equals sigma times one minus sigma. Call the output p; it is between zero and one. So the slope is p times one minus p. That product is largest when the two factors are equal, at p equals one half, where it is one quarter; completing the square shows it: p times one minus p equals one quarter minus the square of p minus one half. So the slope is at most one quarter, reached only at input zero, and it falls toward zero on both sides. In a deep network the chain rule multiplies one such slope for every sigmoid layer. For ten sigmoid units in a chain, the product of these activation factors is at most one quarter to the tenth, about one in a million. The incoming loss derivative, weights and other paths also affect the full gradient. If their contributions do not offset the small activation factors, early layers can receive small gradients and learn slowly. ReLU and GELU have slopes near one for large positive inputs, so they avoid that particular reduction there."

Check your spoken answer against four points: it stated `σ′=σ(1−σ)`; it gave a reason for the maximum 1/4, not only the number; it connected the bound to a product over layers through the chain rule; it named a consequence for training.

### Problem 5 (coding)

Write a function `check_derivative(function, claimed_slope, points)` that compares a claimed derivative with a central difference at each point and reports whether the worst relative error is within a tolerance. Use it on tanh with the correct derivative and with the bug `1−tanh x` (the square forgotten). Then show an input set on which the bug escapes.

**Worked solution.**

<!-- run:041-20 -->
```python
import math

def check_derivative(function, claimed_slope, points, h=1e-5, tolerance=1e-6):
    worst = 0.0
    worst_point = None
    for x in points:
        measured = (function(x + h) - function(x - h)) / (2 * h)
        claimed = claimed_slope(x)
        scale = max(abs(measured), abs(claimed), 1e-12)
        relative = abs(measured - claimed) / scale
        if relative > worst:
            worst, worst_point = relative, x
    return worst <= tolerance, worst, worst_point

points = [-2.0, -0.5, 0.3, 1.7]

good = lambda x: 1 - math.tanh(x) ** 2
buggy = lambda x: 1 - math.tanh(x)

for name, claimed in [("1 - tanh(x)^2", good), ("1 - tanh(x)  (bug)", buggy)]:
    passed, worst, where = check_derivative(math.tanh, claimed, points)
    print(f"{name:20s} passed: {passed}   worst relative error {worst:.2e} at x = {where}")

passed, worst, where = check_derivative(math.tanh, buggy, [0.0])
print(f"the bug tested only at x = 0: passed: {passed}   worst relative error {worst:.2e}")
```
<!-- out:041-20 -->
```text
1 - tanh(x)^2        passed: True   worst relative error 8.45e-11 at x = 1.7
1 - tanh(x)  (bug)   passed: False   worst relative error 9.64e-01 at x = -2.0
the bug tested only at x = 0: passed: True   worst relative error 3.33e-11
```

How it works, line by line:

- `measured` is the central difference and `claimed` is the formula under test.
- `scale = max(abs(measured), abs(claimed), 1e-12)` is the size to compare against; the `1e-12` prevents division by zero when both are zero. `relative = abs(measured - claimed) / scale` is the **relative error**: the difference as a fraction of the size.
- The function tracks the worst relative error and the point where it occurred, and returns three values as a tuple.

The correct formula passes with worst relative error `8.45e-11`. The bug fails with relative error `0.964` at x=−2. The last line is the lesson: tested only at x=0, the bug passes, because `tanh 0=0` and both `1−0` and `1−0²` equal 1. A check at one convenient point can hide an error. Test at several points, with both signs, away from zero and away from corners.

### Problem 6 (connects to machine learning)

A toy network applies the same activation ten times in a row to one number, with no weights: `x_1=a(x_0)`, `x_2=a(x_1)`, and so on to `x_10`. Start from `x_0=0.5`. Compute `dx_10/dx_0` by the chain rule for the sigmoid and for ReLU. Check each against a finite difference. Compare the sigmoid result with the bound `(1/4)¹⁰`.

**Worked solution.**

1. By the chain rule applied nine times, `dx_10/dx_0=a′(x_9)·a′(x_8)·...·a′(x_0)`: the product of the local slopes, each evaluated at that layer's own input. (Chain rule, lesson 040, repeated.)
2. For the sigmoid, the first local slope is `σ′(0.5)`. `σ(0.5)≈0.622459`, so `σ′(0.5)≈0.622459×0.377541≈0.235004`.
3. The next input is `0.622459`, and the next local slope is `σ′(0.622459)≈0.227266`. The product so far is `0.235004×0.227266≈0.05341`.
4. Every local slope is at most 1/4, so the product of ten is at most `(1/4)¹⁰=1/1048576≈9.54×10⁻⁷`.
5. For ReLU with a positive start, every input stays `0.5` and every local slope is 1, so the product is 1.

<!-- run:041-21 -->
```python
import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def relu(x):
    return max(x, 0.0)

def chain(activation, x, depth):
    for _ in range(depth):
        x = activation(x)
    return x

def chain_slope(activation, slope, x, depth):
    product = 1.0
    for layer in range(1, depth + 1):
        local = slope(x)
        product = product * local
        if layer <= 3 or layer == depth:
            print(f"    layer {layer:2d}: input {x:.6f}  local slope {local:.6f}  product so far {product:.3e}")
        x = activation(x)
    return product

depth = 10
x0 = 0.5
h = 1e-5

print("ten sigmoids in a row:")
by_chain_rule = chain_slope(sigmoid, lambda v: sigmoid(v) * (1 - sigmoid(v)), x0, depth)
measured = (chain(sigmoid, x0 + h, depth) - chain(sigmoid, x0 - h, depth)) / (2 * h)
print(f"  chain rule {by_chain_rule:.6e}   finite difference {measured:.6e}   bound (1/4)^10 = {0.25 ** depth:.6e}")

print("ten ReLUs in a row:")
by_chain_rule = chain_slope(relu, lambda v: 1.0 if v > 0 else 0.0, x0, depth)
measured = (chain(relu, x0 + h, depth) - chain(relu, x0 - h, depth)) / (2 * h)
print(f"  chain rule {by_chain_rule:.6e}   finite difference {measured:.6e}")
```
<!-- out:041-21 -->
```text
ten sigmoids in a row:
    layer  1: input 0.500000  local slope 0.235004  product so far 2.350e-01
    layer  2: input 0.622459  local slope 0.227266  product so far 5.341e-02
    layer  3: input 0.650778  local slope 0.225293  product so far 1.203e-02
    layer 10: input 0.659046  local slope 0.224704  product so far 3.483e-07
  chain rule 3.483116e-07   finite difference 3.483047e-07   bound (1/4)^10 = 9.536743e-07
ten ReLUs in a row:
    layer  1: input 0.500000  local slope 1.000000  product so far 1.000e+00
    layer  2: input 0.500000  local slope 1.000000  product so far 1.000e+00
    layer  3: input 0.500000  local slope 1.000000  product so far 1.000e+00
    layer 10: input 0.500000  local slope 1.000000  product so far 1.000e+00
  chain rule 1.000000e+00   finite difference 1.000000e+00
```

The sigmoid chain's derivative is `3.483116e-07` by the chain rule and `3.483047e-07` by finite difference: they agree to four digits, and both are below the bound `9.536743e-07`. The inputs settle near `0.659` and the local slopes near `0.2247`, a little under 1/4. One unit of change at the input becomes one third of a millionth at the output. The ReLU chain's derivative is exactly 1. This is the vanishing gradient in its smallest form. A real network also multiplies by weights at each layer, which can shrink or grow the product further; [Chapter 15, section 15.13](../../../tutorial/15_backprop_by_hand.md) discusses where gradients vanish or explode in a Transformer.

### Problem 7 (hard: the log-sigmoid loss)

A ranking loss is `L(d)=−ln σ(d)`, where d is the difference between two scores (this is the function at [code/16_post_training.py](../../../code/16_post_training.py), line 338). (a) Show that `[ln σ(x)]′=σ(−x)`. (b) What is the slope of the loss when d is very negative, and when d is very positive? (c) Typing `math.log(1 / (1 + math.exp(-x)))` fails for some inputs. Derive a stable formula.

**Worked solution.**

(a)

1. Domain: σ(x) is in (0, 1), so it is positive and `ln σ(x)` exists for every real x.
2. Chain rule with outer ln and inner σ: `[ln σ(x)]′=σ′(x)/σ(x)`. (The rule `(ln u)′=u′/u`.)
3. Substitute `σ′=σ(1−σ)`: `σ(x)(1−σ(x))/σ(x)=1−σ(x)`. (Cancel the nonzero factor σ(x).)
4. `1−σ(x)=σ(−x)`. (The symmetry from Idea 1 of the activation part.)
5. So `[ln σ(x)]′=σ(−x)`.

(b) `L′(d)=−σ(−d)`. For very negative d, `σ(−d)` is near 1, so the slope is near −1: the loss decreases at a steady rate as d increases. A badly ordered pair keeps a full-size gradient; the logarithm has undone the saturation of the sigmoid on that side. For very positive d, `σ(−d)` is near 0, so its slope with respect to d is small but nonzero at every finite d: a correctly ordered pair with a large margin contributes a small factor through this loss.

(c)

1. `ln σ(x)=ln[1/(1+e^(−x))]=−ln(1+e^(−x))`. (Log of a reciprocal is minus the log.)
2. `ln(1+e^(−x))` is softplus evaluated at −x. So `ln σ(x)=−s(−x)`.
3. Use the stable softplus with −x in place of x: `s(−x)=max(−x,0)+ln(1+e^(−|x|))`. (`|−x|=|x|`.)
4. So `ln σ(x)=−[max(−x,0)+ln(1+e^(−|x|))]`, in which the exponential's input is never positive.

<!-- run:041-23 -->
```python
import math

def log_sigmoid_naive(x):
    return math.log(1 / (1 + math.exp(-x)))

def log_sigmoid(x):
    return -(max(-x, 0) + math.log1p(math.exp(-abs(x))))

def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)

h = 1e-5
print("     x    ln sigmoid(x)   slope measured   sigmoid(-x)")
for x in [-5.0, 0.0, 5.0]:
    measured = (log_sigmoid(x + h) - log_sigmoid(x - h)) / (2 * h)
    print(f"{x:6.1f}   {log_sigmoid(x):12.8f}   {measured:.8f}       {sigmoid(-x):.8f}")

for x in [-800.0, 40.0]:
    try:
        naive = log_sigmoid_naive(x)
    except (OverflowError, ValueError) as e:
        naive = type(e).__name__
    print(f"x = {x:7.1f}   stable {log_sigmoid(x):.6e}   naive {naive}")
```
<!-- out:041-23 -->
```text
     x    ln sigmoid(x)   slope measured   sigmoid(-x)
  -5.0    -5.00671535   0.99330715       0.99330715
   0.0    -0.69314718   0.50000000       0.50000000
   5.0    -0.00671535   0.00669285       0.00669285
x =  -800.0   stable -8.000000e+02   naive OverflowError
x =    40.0   stable -4.248354e-18   naive 0.0
```

The measured slope equals `σ(−x)` in all three rows: `0.9933` at −5, `0.5` at 0, `0.0067` at 5. For x=−800 the naive form raises `OverflowError`, because `e^800` is too large for a float; the stable form returns `−800`. For x=40 the naive form returns exactly `0.0`, because `1+e^(−40)` rounded to 1; the stable form returns the true small negative value `−4.248354e-18`. Library functions such as `F.logsigmoid` exist so that nobody types the naive form.

## Notebook

The companion notebook is [pq041_elementary_and_inverse_derivatives.ipynb](../../../notebooks/prereq_steps/pq041_elementary_and_inverse_derivatives.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the angle in the sector picture, the input and the number of terms of the exponential series, the base point of the inverse rule, the point where an activation's derivative is checked, the range and the threshold of the saturation plot, and the point and function of the step-size experiment. The notebook draws this lesson's figures live from your numbers, adds a plot of the saturated share for a spread of inputs that you choose, and ends with five "Try it" exercises with worked answers that run. It needs only the standard library, NumPy, Matplotlib and SymPy, and runs in a few seconds.

## Sources

The source entries record checks made on 2026-12-08. The elementary limits, series construction, inverse rule and elementary derivative rules are proved in this lesson. The GELU calculation additionally assumes `Φ′=φ`; its proof is deferred to lesson 044. The sources below cover software, the definition of GELU and further reading.

**Primary sources**

1. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. States that `math.sin(x)` returns "the sine of x radians"; that `math.asin` returns a result "between -pi/2 and pi/2"; that `math.log1p` is "accurate for x near zero"; that `math.erf` can compute the cumulative standard normal distribution as `(1.0 + erf(x / sqrt(2.0))) / 2.0`; and that the implementation raises `ValueError` for invalid operations such as `log(0.0)` and `OverflowError` "for results that overflow (for example, exp(1000.0))". Used in snippets 041-01, 041-02, 041-10, 041-11, 041-14, 041-15, 041-17 and 041-23.
2. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. States that Python floats are IEEE 754 binary64 values with "53 bits of precision" and that errors are "on the order of no more than 1 part in 2**53 per operation". One part in `2⁵³≈9×10¹⁵` is the "about 16 significant digits" used in the common mistakes of the exponential sections and in the investigation.
3. Dan Hendrycks and Kevin Gimpel, "Gaussian Error Linear Units (GELUs)", arXiv:1606.08415, first submitted 27 June 2016, <https://arxiv.org/abs/1606.08415>, accessed 2026-12-08. The abstract defines the activation: "The GELU activation function is xΦ(x), where Φ(x) the standard Gaussian cumulative distribution function." Used in Idea 5 of the activation part.
4. SymPy Development Team, "Calculus", SymPy 1.14.0 introductory tutorial, <https://docs.sympy.org/latest/tutorials/intro-tutorial/calculus.html>, accessed 2026-12-08. States "To take derivatives, use the diff() function." Used in snippets 041-12, 041-13, 041-14, 041-16 and 041-17.
5. SymPy Development Team, "Special" functions reference, SymPy 1.14.0 documentation, entry `Heaviside`, <https://docs.sympy.org/latest/modules/functions/special.html>, accessed 2026-12-08. States "The value at 0 is set differently in different fields. SymPy uses 1/2". Used for the value `1/2` printed by snippet 041-16.
6. PyTorch, "Autograd mechanics", section "Gradients for non-differentiable functions", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/notes/autograd.html>, accessed 2026-12-08. Names "relu or sqrt at 0" as examples of non-differentiable points and lists the rules PyTorch follows, including "If the function is convex (at least locally), use a subgradient of minimum norm." The page does not state the value for ReLU in words; the value 0 was observed by running `torch.relu` on the PyTorch installed here. Used in Idea 4 of the activation part.
7. NumPy Developers, "`numpy.exp`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.exp.html>, accessed 2026-12-08. States "Calculate the exponential of all elements in the input array." Used in snippet 041-18 for element-by-element array arithmetic.
8. Python Software Foundation, "Format Specification Mini-Language", section on the `'e'` presentation type, Python 3.13.18 documentation, <https://docs.python.org/3.13/library/string.html#format-specification-mini-language>, accessed 2026-12-08 (reopened for the source-list correction). States "The coefficient has one digit before and p digits after the decimal point, for a total of p + 1 significant digits." Used in the explanation of snippet 041-14: `:.6e` prints seven significant digits.
9. NumPy Developers, "`numpy.arccos`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.arccos.html>, accessed 2026-12-08. States the real-input domain [−1,1] and the `nan` result with the invalid floating-point flag outside it. Used in the angle-loss discussion; the default warning and the contrasting `math.acos` exception were also checked locally.

**Secondary sources to expand with**

- OpenStax, *Calculus Volume 1*, section 3.5 "Derivatives of Trigonometric Functions", <https://openstax.org/books/calculus-volume-1/pages/3-5-derivatives-of-trigonometric-functions>: the same proof of `(sin x)′=cos x` from the two limits, with more drill problems.
- OpenStax, *Calculus Volume 1*, section 3.7 "Derivatives of Inverse Functions", <https://openstax.org/books/calculus-volume-1/pages/3-7-derivatives-of-inverse-functions>: the inverse function theorem and the three inverse trigonometric derivatives, with graphs and exercises. It assumes the inverse is differentiable; this lesson proves it.
- OpenStax, *Calculus Volume 1*, section 3.9 "Derivatives of Exponential and Logarithmic Functions", <https://openstax.org/books/calculus-volume-1/pages/3-9-derivatives-of-exponential-and-logarithmic-functions>: the rules for `e^x`, `ln x`, `b^x` and `log_b x` with many worked examples.
- The main tutorial of this repository, [Neural-network foundations 1, section 1.2](../../../tutorial/00_nn_foundations_1_from_neuron_to_deep_mlp.md): leaky ReLU, PReLU, SiLU and SwiGLU, which this lesson does not cover, with the same derivative table and a figure of small-gradient regions.

**Unverified**

- The statement that the original Transformer paper chose sines and cosines so that a shifted position is a linear function of the unshifted one is taken from the main tutorial's quotation in Chapter 7, section 7.4; the paper itself was not reopened for this lesson.
- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning*, chapter 6, is the usual textbook reference for hidden units and saturation. Its web page could not be read with the fetch tool on 2026-12-08, so nothing in this lesson rests on it.
- The fact `Φ′=φ` is used in Idea 5 as a stated fact and tested numerically there (snippet 041-17); its proof belongs to lesson 044 and was not given here.

[Previous lesson](040_product_quotient_and_chain_rules.md) · [Next lesson](042_mean_value_and_taylor_theorems.md) · [Course map](../../COURSE_MAP.md)
