# 017 Trigonometry and radians

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself and compare your output with the output printed here.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lesson 016. You need right triangles, similarity, the Pythagorean theorem, coordinate circles, ratios, and functions. This lesson turns an angle into coordinate information and introduces periodic functions used later for waves, positional features, and Fourier analysis.

## Learning goals

Define radians through arc length. Use sine, cosine, and tangent with their domains and signs. Derive the basic squared identity and angle addition formulas. Solve simple trigonometric equations without losing solutions, and distinguish an inverse function from a reciprocal.

## Measure an angle by an arc

A circle of radius r>0 has circumference `2πr`; π is the ratio of circumference to diameter, approximately 3.14159. An **arc** is a portion of the circle. Define the radian measure θ of a nonnegative turn as `θ=s/r`, where s is distance traveled along the circle, counting complete revolutions as well as partial arcs. Two full turns give s=4πr and θ=4π. For signed angles, counterclockwise is positive and clockwise negative. One **radian** subtends an arc with length equal to the radius.

Arc and radius must use the same units. Their ratio is dimensionless, but label it “radians” to identify an angle convention. A full turn is `2π` radians, a half turn π, and a quarter turn π/2. Convert degrees to radians by multiplying by `π/180`. Thus 60 degrees is π/3 radians. Radians to degrees uses `180/π`.

For θ≥0 radians on a circle of radius three meters, arc length is `s=3θ` meters. At θ=π/2 it is `3π/2` meters. Substituting 90 into `s=rθ` for a 90-degree angle would be wrong: the formula expects radians. Calculus formulas for trigonometric derivatives will also assume radians.

### Step by step: an angle is a length along the circle divided by the radius

This part slows down three things: what the number π is, what `θ=s/r` measures for a nonnegative turn, and how to change between degrees and radians without a memorized rule. For a turn in either direction, the distance travelled is `s = r|θ|`. The sign of θ gives the direction; the absolute value gives the size of the turn.

**Say it aloud.** Read `θ=s/r` symbol by symbol: "theta equals s over r". θ is the Greek letter theta; it is the usual name for an angle. Read it by meaning: "for a nonnegative turn, the angle in radians is the distance travelled along the circle divided by the radius". Read `s=rθ` as "s equals r theta" and by meaning as "for a nonnegative turn, arc length equals radius times angle in radians". For either direction, read `s=r|θ|` as "s equals r times the absolute value of theta". Read `2π` as "two pi". Read `π/3` as "pi over three" and by meaning as "one sixth of a full turn". Do not say "pi over three degrees": a value written with π is in radians unless the text says otherwise. Do not say "sixty radians" for sixty degrees.

**How to think about it.** Ask these questions in this order.

1. *What kind of object is θ?* A real number. It can be positive (counterclockwise), negative (clockwise) or zero, and it can be larger than a full turn.
2. *What are its inputs and units?* The arc length s and radius r are lengths in the same unit. Their ratio gives `|θ|`; the direction supplies the sign of θ. A length divided by a length has no unit, so θ is a pure number. The word "radians" is a label that tells the reader which convention produced the number.
3. *What is fixed and what varies?* For one circle, r is fixed. The point moves, so s varies, and θ varies with it.
4. *Why does the definition not depend on the size of the circle?* All circles are similar (lesson 016: similar figures have the same shape, and all their lengths are multiplied by one scale factor). If the radius is multiplied by 5, the arc for the same turn is multiplied by 5 too, and the ratio s/r does not change.
5. *What would break it?* A radius of zero (division by zero), or an arc measured in centimetres with a radius measured in metres.
6. *What is the smallest example?* A circle of radius 1. Then `|θ|=s/1=s`: the size of the angle is the arc length itself. For θ = −π/2, walk π/2 units clockwise; the distance is positive.
7. *What is it not saying?* It does not say that radians are "more correct" than degrees. Degrees are another convention: a full turn is cut into 360 equal parts. The formulas `s=rθ`, `math.sin` and all of calculus are written for radians, so radians are the convention that you must use in them.

A word from the text above: "One radian **subtends** an arc with length equal to the radius." An angle placed at the center of a circle **subtends** an arc when the arc is the piece of the circle that lies between the angle's two sides (the two radii). Say "the angle subtends the arc" as "the angle cuts off, or spans, that arc". So the sentence means: put the corner of the angle at the center; if the piece of circle between its two radii is exactly as long as one radius, the angle is one radian. The left panel of the picture below shows this.

Now the number π. Take any circle. Measure the distance around it (the **circumference**) and the distance across it through the center (the **diameter**, which is twice the radius). Divide the first by the second. The result is the same for every circle, again because all circles are similar. That one number is named π. Its decimal expansion starts 3.14159 and never ends or repeats, so the symbol π is the exact value and every decimal is an approximation. From "circumference divided by diameter equals π" and "diameter equals 2r" you get the circumference: `2πr`.

**By hand, every step.** First: how many radians is one full turn?

1. One full turn travels the whole circumference. So `s = 2πr`. (Definition of circumference.)
2. `θ = s/r`. (Definition of radian measure.)
3. `θ = (2πr)/r`. (Substitute step 1 into step 2.)
4. `θ = 2π`. (Divide numerator and denominator by the nonzero number r.)

So a full turn is 2π radians, about 6.283185. A full turn is also 360 degrees by the definition of a degree. The two names describe the same turn: `360 degrees = 2π radians`.

Second: convert 60 degrees to radians.

1. `360 degrees = 2π radians`. (Shown above.)
2. `1 degree = 2π/360 radians`. (Divide both sides by 360.)
3. `1 degree = π/180 radians`. (Reduce the fraction 2/360 to 1/180: divide top and bottom by 2.)
4. `60 degrees = 60 × π/180 radians`. (Multiply both sides by 60.)
5. `60/180 = 1/3`. (Divide top and bottom by 60.)
6. `60 degrees = π/3 radians`. (Substitute step 5 into step 4.)
7. As a decimal: `π/3 ≈ 3.141593/3 ≈ 1.047198`.

Check by a different route. 60 degrees is `60/360 = 1/6` of a full turn. One sixth of 2π is `2π/6 = π/3`. The two routes agree.

Third: convert `3π/4` radians to degrees.

1. `π radians = 180 degrees`. (Halve both sides of `2π radians = 360 degrees`.)
2. `1 radian = 180/π degrees`. (Divide both sides by π.)
3. `3π/4 radians = (3π/4) × (180/π) degrees`. (Multiply both sides by 3π/4.)
4. `(3π/4) × (180/π) = (3 × 180)/4`. (The factor π in the numerator cancels the factor π in the denominator.)
5. `3 × 180 = 540`, and `540/4 = 135`. (Multiply, then divide.)
6. `3π/4 radians = 135 degrees`.

Check: 135 degrees is 90 + 45, a quarter turn plus half of a quarter turn. In radians that is `π/2 + π/4 = 2π/4 + π/4 = 3π/4`. The routes agree.

Fourth: the arc length on a circle of radius 3 metres for a quarter turn.

1. A quarter turn is `2π/4 = π/2` radians. (One quarter of a full turn.)
2. `s = rθ`. (Multiply both sides of `θ=s/r` by r.)
3. `s = 3 × π/2 = 3π/2` metres. (Substitute r = 3 metres and θ = π/2.)
4. As a decimal, with π ≈ 3.14159265 (eight decimal places): `3 × 3.14159265/2 = 9.42477795/2 = 4.712388975 ≈ 4.712389` metres (rounded to six decimal places).

Check by a different route. The whole circumference is `2π × 3 = 6π` metres. A quarter of it is `6π/4 = 3π/2` metres. The routes agree.

Fifth: how many degrees is one radian? By step 2 of the third calculation, `180/π ≈ 180/3.141593 ≈ 57.2958` degrees. One radian is a little less than 60 degrees. This is worth remembering as a size check: an angle of 1 is a large turn, not a small one.

**In Python, line by line.** The first part uses only plain Python and the standard library: `fractions.Fraction` keeps the multiple of π exact, and `math` supplies π as a float (a **float** is Python's type for numbers with a fractional part; it stores most values approximately, lesson 002).

<!-- run:017-01 -->
```python
from fractions import Fraction
import math

# Part 1: plain Python with exact fractions. An angle is stored as "how many times pi".
for degrees in [0, 30, 45, 60, 90, 150, 180, 270, 360]:
    multiple_of_pi = Fraction(degrees, 180)
    radians_float = float(multiple_of_pi) * math.pi
    print(f"{degrees:>3} degrees = {str(multiple_of_pi):>4} * pi radians = {radians_float:.6f} radians")

# Part 2: the same conversion with the math module, both directions.
print(math.radians(60), math.pi / 3)
print(math.degrees(math.pi / 3))

# Part 3: arc length s = r * theta on a circle of radius 3 metres.
r = 3
theta = math.pi / 2
s = r * theta
print(f"arc length = {s:.6f} metres; exact value 3*pi/2 = {3 * math.pi / 2:.6f}")
print(f"check theta = s / r = {s / r:.6f}; pi/2 = {math.pi / 2:.6f}")
```
<!-- out:017-01 -->
```text
  0 degrees =    0 * pi radians = 0.000000 radians
 30 degrees =  1/6 * pi radians = 0.523599 radians
 45 degrees =  1/4 * pi radians = 0.785398 radians
 60 degrees =  1/3 * pi radians = 1.047198 radians
 90 degrees =  1/2 * pi radians = 1.570796 radians
150 degrees =  5/6 * pi radians = 2.617994 radians
180 degrees =    1 * pi radians = 3.141593 radians
270 degrees =  3/2 * pi radians = 4.712389 radians
360 degrees =    2 * pi radians = 6.283185 radians
1.0471975511965976 1.0471975511965976
59.99999999999999
arc length = 4.712389 metres; exact value 3*pi/2 = 4.712389
check theta = s / r = 1.570796; pi/2 = 1.570796
```

- `from fractions import Fraction` makes the exact-fraction type available. Say: "from fractions import Fraction".
- `import math` makes `math.pi`, `math.radians` and `math.degrees` available.
- `for degrees in [...]:` runs the indented lines once for each number in the list. On each pass the name `degrees` holds the next number. Say: "for degrees in the list zero, thirty, ...".
- `multiple_of_pi = Fraction(degrees, 180)` builds the exact fraction degrees/180 and reduces it. For 60 it holds `Fraction(1, 3)`. This is steps 4 and 5 of the hand calculation. Say: "multiple of pi is assigned the fraction degrees over one hundred eighty".
- `radians_float = float(multiple_of_pi) * math.pi` changes the exact fraction into a float and multiplies by the float π. For 60 it holds about 1.047198. From here on the value is approximate.
- The `print(f"...")` line prints one row. An **f-string** is text with a leading `f`; each `{...}` inside it is replaced by a value. `{degrees:>3}` means "right-aligned in 3 characters". `{radians_float:.6f}` means "6 digits after the decimal point".
- `print(math.radians(60), math.pi / 3)` prints the same number twice: the library's conversion and the hand formula. Both print `1.0471975511965976`.
- `print(math.degrees(math.pi / 3))` goes back. It prints `59.99999999999999`, not 60. The float π is not exactly π, and each float operation rounds, so the last digit is off. This is a property of floats, not an error in the mathematics.
- `r = 3`, `theta = math.pi / 2`, `s = r * theta` are the fourth hand calculation. `s` holds about 4.712389.
- The last line divides back: `s / r` returns the angle 1.570796, which is π/2.

**Picture.**

![Left: a circle of radius r with an arc of length r marked; the angle between the two radii is one radian. Right: a unit circle with eleven turns labelled in degrees and in radians.](../../figures/017_radian_arc.png)

Look at the left panel first. The thick solid segment on the horizontal axis is one radius. The thick curved piece is an arc with the same length as that radius, bent along the circle. The angle between the solid radius and the dashed radius is one radian, about 57.3 degrees. Both axes are positions in the unit of length used for r. In the right panel each dot is a turn from the point at the right, with two names: degrees on top, radians below. Conclude two things: one radian is a fixed, fairly large turn, and the radian names are fractions of the full turn 2π.

**Common mistake.** Putting degrees into `s=rθ` or into `math.sin`.

<!-- run:017-02 -->
```python
import math

r = 3                      # metres
angle_in_degrees = 90

wrong = r * angle_in_degrees                  # degrees put into s = r * theta
right = r * math.radians(angle_in_degrees)    # convert first
quarter_of_circumference = (2 * math.pi * r) / 4

print("wrong arc length:", wrong, "metres")
print("right arc length:", round(right, 6), "metres")
print("a quarter of the circumference:", round(quarter_of_circumference, 6), "metres")
print("whole circumference:", round(2 * math.pi * r, 6), "metres")

print("math.sin(90)               =", round(math.sin(90), 6))
print("math.sin(math.radians(90)) =", round(math.sin(math.radians(90)), 6))
print("90 radians is", round(90 / (2 * math.pi), 4), "full turns")
```
<!-- out:017-02 -->
```text
wrong arc length: 270 metres
right arc length: 4.712389 metres
a quarter of the circumference: 4.712389 metres
whole circumference: 18.849556 metres
math.sin(90)               = 0.893997
math.sin(math.radians(90)) = 1.0
90 radians is 14.3239 full turns
```

The wrong line gives 270 metres for a quarter of a circle whose whole circumference is 18.849556 metres. No error message appears: Python cannot know which unit you meant. How to notice it: compare with a bound you know. An arc of a quarter turn cannot be longer than the whole circumference. The same mistake inside `math.sin` gives 0.893997 where 1 was expected, because 90 radians is 14.3239 full turns, not a quarter turn. The repair is the same in both cases: convert with `math.radians` (or multiply by π/180) before the formula, and put the unit in the variable name, as `angle_in_degrees` does here.

**Why a researcher cares.** Every sine and cosine in a deep-learning library takes radians. The positional table of the Transformer is built in [`code/transformer.py`](../../../code/transformer.py) on lines 232 to 238: line 237 is `pe[:, 0::2] = torch.sin(pos * div)`. The product `pos * div` is the angle, and it is in radians. The tutorial states this where it reads that line: "[The Transformer, line by line 1](../../../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md)", section L1.9, says the angle is "measured in **radians** (a full turn is 2π ≈ 6.2832 radians)". The practical effect: in the first pair of columns the angle grows by exactly 1 radian per position, so it takes 2π ≈ 6.28 positions, not 360 positions, to complete a turn. A person who reads that 1 as "one degree" predicts a wave 57 times too slow and misreads every plot of the table.

## A unit circle defines sine and cosine

Start at `(1,0)` on the circle of radius one centered at the origin. Turn by θ from the positive horizontal axis. Define the endpoint coordinates to be `(cos θ,sin θ)`. **Cosine** is the horizontal coordinate and **sine** the vertical coordinate. Because the point is on the unit circle,

```text
cos² θ + sin² θ = 1.
```

Here `sin² θ` means `(sin θ)²`, not `sin(θ²)`. Both coordinates lie in [−1,1]. A full additional turn reaches the same point, so `sin(θ+2π)=sin θ` and `cos(θ+2π)=cos θ`. These functions are **periodic**: repeating the input by their period 2π repeats every output.

Reflection across the horizontal axis gives `cos(−θ)=cos θ` and `sin(−θ)=−sin θ`. Cosine is **even**, meaning f(−x)=f(x); sine is **odd**, meaning f(−x)=−f(x). A half-turn negates both coordinates. The axes divide the plane into four quadrants, numbered counterclockwise: I has signs (+,+), II (−,+), III (−,−), IV (+,−); axis points are in no quadrant. The sine and cosine signs follow the quadrant: in the first both are positive; in the second cosine is negative; in the third both are negative; in the fourth sine is negative.

### Step by step: cosine and sine are the two coordinates of a point on the unit circle

This part slows down the definition, the squared identity, the period, the even and odd rules, and the signs by quadrant.

**Say it aloud.** Read `(cos θ, sin θ)` as "the point cosine theta, sine theta". Short spoken forms are "cos theta" (rhymes with "dose") and "sine theta". By meaning: "the horizontal and vertical coordinates of the point reached by turning theta radians from the point one, zero". Read `cos² θ + sin² θ = 1` as "cosine squared theta plus sine squared theta equals one". By meaning: "the point is at distance one from the origin". Read `sin(θ+2π)=sin θ` as "sine of theta plus two pi equals sine of theta"; by meaning: "one more full turn ends at the same height". Do not read `sin θ` as "sine times theta". The letters s, i, n are the name of a function, and θ is its input: `sin θ` is the function notation `sin(θ)` of lesson 008 with the parentheses left out.

**How to think about it.**

1. *What kind of objects are cosine and sine?* Each is a function. Its input is one real number (an angle in radians). Its output is one real number between −1 and 1 (a coordinate).
2. *What is the definition, as an instruction?* Stand at the point (1,0) on the circle of radius 1 centered at the origin. Walk along the circle a distance |θ|, counterclockwise if θ is positive and clockwise if θ is negative. For θ = 0, stay still. Because the radius is 1, the distance walked equals the absolute value of the angle in radians. Stop. Read your horizontal coordinate: that number is cos θ. Read your vertical coordinate: that number is sin θ.
3. *What is fixed and what varies?* The circle and the start point are fixed. θ varies, and the point moves.
4. *Which facts need no calculation?* Three facts come directly from the picture. The point is on the unit circle, so its coordinates satisfy the circle equation of lesson 016 with center (0,0) and radius 1. A full turn returns to the same point. A reflection across the horizontal axis keeps the horizontal coordinate and negates the vertical one.
5. *What is the smallest example?* θ = 0: you do not move. The point is (1,0). So cos 0 = 1 and sin 0 = 0.
6. *What is it not saying?* It does not say that sine is "opposite over hypotenuse". That is true only for angles strictly between 0 and π/2 (the acute angles), and the next section recovers it. The circle definition works for every real θ.

A term to learn: a function f is **periodic** with **period** P when P is positive and `f(x+P)=f(x)` for every input x. The period usually named is the smallest such P. For sine and cosine it is 2π.

Why is no smaller positive period possible? Suppose P is a period of sine.

1. Test the period rule at θ = π/2: `sin(π/2 + P) = sin(π/2) = 1`.
2. Height 1 on the unit circle forces `x² + 1² = 1`, so x = 0. The only point at that height is the top, (0,1).
3. Starting at the top, a positive turn returns to the top only after a positive whole number of full turns. Thus `P = 2kπ` for a positive integer k, and `P ≥ 2π`.
4. A full turn does repeat every height, so 2π is a period and is the smallest one. For cosine, test at θ = 0: `cos P = cos 0 = 1` forces the rightmost point (1,0), and the same full-turn argument applies.

**By hand, every step.** First, the squared identity. To show: `cos² θ + sin² θ = 1` for every real θ. May be assumed: the definition above, and the circle equation of lesson 016.

1. The point `(x,y) = (cos θ, sin θ)` is on the circle with center (0,0) and radius 1. (Definition of cosine and sine.)
2. Every point (x,y) on that circle satisfies `(x−0)² + (y−0)² = 1²`. (Circle equation, lesson 016, with h = 0, k = 0, r = 1.)
3. `x² + y² = 1`. (Subtracting zero changes nothing; `1² = 1`.)
4. `(cos θ)² + (sin θ)² = 1`. (Substitute x = cos θ and y = sin θ from step 1.)
5. `cos² θ + sin² θ = 1`. (The notation `cos² θ` is a short way to write `(cos θ)²`.)

The hypothesis "radius one" is used in step 2. On a circle of radius r the same steps give `x² + y² = r²`.

Second, the four axis points. A quarter turn is π/2.

1. θ = 0: no movement. Point (1,0). So cos 0 = 1, sin 0 = 0.
2. θ = π/2: a quarter turn counterclockwise from (1,0) ends at the top of the circle, (0,1). So cos(π/2) = 0, sin(π/2) = 1.
3. θ = π: a half turn ends at the left, (−1,0). So cos π = −1, sin π = 0.
4. θ = 3π/2: three quarter turns end at the bottom, (0,−1). So cos(3π/2) = 0, sin(3π/2) = −1.
5. θ = 2π: a full turn ends at (1,0) again. So cos 2π = 1, sin 2π = 0.

Check each row with the identity: `1²+0² = 1`, `0²+1² = 1`, `(−1)²+0² = 1`, `0²+(−1)² = 1`.

Third, the quadrant and the signs for θ = 2 radians, with no calculator.

1. `π/2 ≈ 1.5708` and `π ≈ 3.1416`. (Decimal values of π/2 and π.)
2. `1.5708 < 2 < 3.1416`. (Compare.)
3. So the turn is more than a quarter turn and less than a half turn. The point is in quadrant II. (Quadrants are numbered counterclockwise; the second one lies between the quarter turn and the half turn.)
4. In quadrant II the horizontal coordinate is negative and the vertical coordinate is positive. So cos 2 < 0 and sin 2 > 0.

The snippet below prints cos 2 ≈ −0.416147 and sin 2 ≈ 0.909297 (rounded to six decimal places), which agrees with the signs.

Fourth, reduce a large angle: find `sin(13π/2)`.

1. `13π/2 = 12π/2 + π/2`. (Split 13 as 12 + 1.)
2. `12π/2 = 6π`. (Divide 12 by 2.)
3. `6π = 3 × 2π`. (Factor.) That is three full turns.
4. `sin(13π/2) = sin(π/2 + 3 × 2π) = sin(π/2)`. (Periodicity, used three times: each full turn removed leaves the sine unchanged.)
5. `sin(π/2) = 1`. (Axis point, second calculation above.)

Fifth, the even and odd rules for one angle. The turns θ and −θ have the same size |θ| and opposite directions; when θ = 0 both stay still. Their end points are mirror images across the horizontal axis. A mirror across the horizontal axis sends (x,y) to (x,−y). So `cos(−θ) = cos θ` and `sin(−θ) = −sin θ`. Example with the axis points: `sin(−π/2)` is the bottom point's height, −1, and `−sin(π/2) = −1`.

Sixth, a half turn. Adding π to the angle moves the point to the opposite end of a diameter. The opposite end of the diameter from (x,y) is (−x,−y). So `cos(θ+π) = −cos θ` and `sin(θ+π) = −sin θ`.

**In Python, line by line.** Plain Python and the `math` module only.

<!-- run:017-03 -->
```python
import math

names = ["0", "pi/2", "pi", "3*pi/2", "2*pi"]
angles = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2, 2 * math.pi]

print("angle      cos        sin        cos^2 + sin^2")
for name, theta in zip(names, angles):
    c = math.cos(theta)
    s = math.sin(theta)
    print(f"{name:<8} {c:>9.6f}  {s:>9.6f}  {c * c + s * s:.6f}")

theta = 2.0
c, s = math.cos(theta), math.sin(theta)
print("theta = 2 radians:", round(c, 6), round(s, 6))
print("squares:", round(c * c, 6), "+", round(s * s, 6), "=", round(c * c + s * s, 6))

print("one more full turn:", round(math.cos(theta + 2 * math.pi), 6), round(math.sin(theta + 2 * math.pi), 6))
print("negated angle:     ", round(math.cos(-theta), 6), round(math.sin(-theta), 6))
print("half turn added:   ", round(math.cos(theta + math.pi), 6), round(math.sin(theta + math.pi), 6))

print("unrounded cos(pi/2):", math.cos(math.pi / 2))
print("unrounded sin(pi):  ", math.sin(math.pi))
```
<!-- out:017-03 -->
```text
angle      cos        sin        cos^2 + sin^2
0         1.000000   0.000000  1.000000
pi/2      0.000000   1.000000  1.000000
pi       -1.000000   0.000000  1.000000
3*pi/2   -0.000000  -1.000000  1.000000
2*pi      1.000000  -0.000000  1.000000
theta = 2 radians: -0.416147 0.909297
squares: 0.173178 + 0.826822 = 1.0
one more full turn: -0.416147 0.909297
negated angle:      -0.416147 -0.909297
half turn added:    0.416147 -0.909297
unrounded cos(pi/2): 6.123233995736766e-17
unrounded sin(pi):   1.2246467991473532e-16
```

- `names` is a list of five pieces of text and `angles` a list of the five matching floats.
- `for name, theta in zip(names, angles):` walks through both lists together. `zip` pairs the first items, then the second items, and so on. On the second pass `name` holds `"pi/2"` and `theta` holds 1.5707963267948966. Say: "for name and theta in zip of names and angles".
- `c = math.cos(theta)` holds the horizontal coordinate; `s = math.sin(theta)` holds the vertical coordinate. Say: "c is assigned the cosine of theta".
- The `print` line shows both and the sum of their squares. `c * c` is the square of c.
- Two rows print `-0.000000`. The exact values are 0. The float results are tiny negative numbers, and rounding them to six places leaves the minus sign. The last two lines show such leftovers unrounded: `6.123233995736766e-17` means 6.123233995736766 × 10⁻¹⁷, about 6.12 × 10⁻¹⁷, which is about 0.0000000000000000612. They are not zero because the float `math.pi` is not exactly π.
- `c, s = math.cos(theta), math.sin(theta)` assigns two names in one line: `c` gets the first value, `s` the second.
- The "squares" line prints 0.173178 + 0.826822 = 1.0: the identity for θ = 2.
- The next three lines test the period, the even and odd rules, and the half turn. Compare each with the line for θ = 2: the full turn gives the same pair; the negated angle keeps the cosine and negates the sine; the half turn negates both.

**Picture.**

![A unit circle with the point for theta equal to two radians marked in quadrant II. A solid horizontal segment shows cosine theta, a dashed vertical segment shows sine theta, and the four quadrants are labelled with the signs of cosine and sine.](../../figures/017_unit_circle.png)

**Moving picture.** [A unit circle traces the sine curve](../../viz/pages/017_unit_circle_to_sine.html) Follow the point at θ = 2 radians, then carry its height onto the sine graph as θ runs from 0 to 2π. The yellow mark at θ = 1 shows an arc as long as the radius. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, an angle slider and a Play button, 2 questions to answer before you look, and a Python program that prints the same numbers. First draw the quarter-turn points by hand and predict the signs of cos 2 and sin 2.

Look first at the orange arc near the origin, labelled θ = 2 radians. It starts on the positive horizontal axis and runs counterclockwise to the black radius: it marks the turn of 2 radians, the turn that carries the square start point (1,0) along the circle to the black dot. The solid horizontal segment from the origin to below the dot is cos θ ≈ −0.4161; it points left, so the value is negative. The dashed vertical segment up to the dot is sin θ ≈ 0.9093. (The legend gives both to four decimal places.) The black line of length 1 is the radius, and with the two segments it forms a right triangle: that triangle is the squared identity. The four boxes give the signs in each quadrant. Conclude: cosine and sine are coordinates, and their signs are read from the quadrant.

**Common mistake.** Reading `sin² θ` as `sin(θ²)`, or typing the exponent where the mathematical notation puts it.

<!-- run:017-04 -->
```python
import math

theta = 3.0
print("(sin theta)^2 :", round(math.sin(theta) ** 2, 6))
print("sin(theta^2)  :", round(math.sin(theta ** 2), 6))
print("with cos^2    :", round(math.sin(theta) ** 2 + math.cos(theta) ** 2, 6))
print("wrong reading :", round(math.sin(theta ** 2) + math.cos(theta ** 2), 6))

try:
    squared_function = math.sin ** 2      # an attempt to type "sin squared" as it is written
except TypeError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:017-04 -->
```text
(sin theta)^2 : 0.019915
sin(theta^2)  : 0.412118
with cos^2    : 1.0
wrong reading : -0.499012
TypeError: unsupported operand type(s) for ** or pow(): 'builtin_function_or_method' and 'int'
```

For θ = 3 the square of the sine is 0.019915, and the sine of the square is 0.412118: two different numbers. With the correct reading the identity gives 1.0. With the wrong reading the "identity" gives −0.499012. How to notice the mistake: a sum of two squares can never be negative, and the identity must give 1 for every θ. The last three lines show what Python does with the mathematical spelling. `try:` runs the indented line; if that line raises an error of the kind named after `except`, Python runs the `except` lines instead of stopping. `math.sin ** 2` asks Python to square the function itself, not one of its outputs, and Python answers with a `TypeError`. The repair: in Python, call the function first and square the result, `math.sin(theta) ** 2`.

**Why a researcher cares.** Each pair of columns in the Transformer's positional table holds the sine and the cosine of one angle (lines 237 and 238 of [`code/transformer.py`](../../../code/transformer.py)). In exact arithmetic, each pair is a point on the unit circle and its squares add to 1. Stored floats approximate those coordinates. The number of entries in a row, D, must be even, so that the columns split into whole pairs; the code calls it `d_model` and fails for an odd value: with D = 3, `div` has 2 entries but there is only 1 odd-numbered column, so line 238 cannot store its 2 columns of cosines and PyTorch raises a `RuntimeError`. The exact formula for a row with an even number D of entries has D/2 pairs, so its sum of squares is D/2. The **length** of a list of D numbers is the square root of the sum of their squares: the distance formula of lesson 016, with one squared term per coordinate. So the length of a row is √(D/2), for every position. The tutorial uses this fact in [section L1.7](../../../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md#l17-why-multiply-by-the-square-root-of-d_model) when it studies why the token vectors are multiplied by √d_model (that is, √D) before the table is added. It measures, for D = 512, a positional row of length 16.000 (which is √256) against an unscaled token row of length 0.998, and it marks the usual explanation of the multiplication as an interpretation, because the paper gives no reason. A researcher who does not see the unit circle in each pair has to measure the length 16; one who sees it knows the length before running anything.

## Recover right triangle ratios

For an acute angle in a right triangle, similarity to a unit-hypotenuse triangle gives:

```text
sin θ = opposite leg / hypotenuse
cos θ = adjacent leg / hypotenuse
tan θ = sin θ / cos θ = opposite leg / adjacent leg.
```

The **opposite** and **adjacent** labels depend on which acute angle you choose. In a 3–4–5 triangle, choosing the angle opposite the length-three leg gives sine 3/5, cosine 4/5, tangent 3/4. Choosing the other acute angle swaps the leg roles.

The circle definitions work for all real θ. **Tangent** requires `cos θ≠0`, excluding `π/2+kπ` for integers k. It has period π: a half-turn changes the signs of both sine and cosine, preserving their ratio. “Undefined tangent” is not an infinite real number you can substitute into ordinary arithmetic.

Two special triangles supply exact values. Bisect an equilateral triangle of side two: the right triangle has hypotenuse two, shorter leg one, and remaining leg √3. An equilateral triangle has all three equal angles, each 60 degrees; the bisected angle is 30 degrees. A right triangle with legs one and one has hypotenuse √2 and equal acute angles 45 degrees.

| θ | sin θ | cos θ | tan θ |
| --- | --- | --- | --- |
| 0 | 0 | 1 | 0 |
| π/6 | 1/2 | √3/2 | 1/√3 |
| π/4 | √2/2 | √2/2 | 1 |
| π/3 | √3/2 | 1/2 | √3 |
| π/2 | 1 | 0 | undefined |

The table follows from the triangles and axis points, not numerical memorization. For other quadrants use signs and the related acute angle: `sin(5π/6)=1/2`, `cos(5π/6)=−√3/2`.

### Step by step: the triangle ratios, the tangent, and the table of exact values

This part slows down four things: why the circle definition gives "opposite over hypotenuse", what the tangent is and where it does not exist, where each entry of the table comes from, and how to move a first-quadrant value to another quadrant.

**Say it aloud.** Read `sin θ = opposite/hypotenuse` as "sine theta equals opposite over hypotenuse"; by meaning: "the fraction of the longest side that lies across from the angle". Read `tan θ = sin θ / cos θ` as "tan theta equals sine theta over cosine theta"; by meaning: "the vertical coordinate divided by the nonzero horizontal coordinate, which is the slope of the line from the origin through the point". Read `√3/2` as "root three over two" and `1/√3` as "one over root three". Do not say "tangent of π/2 is infinity": the tangent has no value at π/2.

**How to think about it.**

1. *What kind of object is each ratio?* A real number without units: a length divided by a length.
2. *Which sides are meant?* The **hypotenuse** is the side across from the right angle; it is the longest side. Choose one of the two acute angles (an **acute** angle is strictly between 0 and a quarter turn) and call it θ. The **opposite** leg does not touch θ. The **adjacent** leg touches θ and is not the hypotenuse. The labels depend on the chosen angle: change the angle and the two legs swap names.
3. *Why do the ratios depend only on the angle and not on the size of the triangle?* Two right triangles with the same acute angle θ have the same three angles, so they are similar (lesson 016), and similar triangles have equal ratios of corresponding sides.
4. *What is the tangent's domain?* All real θ with cos θ ≠ 0. The cosine is zero at the top and the bottom of the circle: θ = π/2, 3π/2, −π/2, and in general π/2 + kπ for every integer k.
5. *What would break it?* Applying "opposite over hypotenuse" to an angle that is not acute. A triangle has no angle of 5π/6 next to a right angle. For such angles use the circle.
6. *What is it not saying?* The table is not a list to memorize. Each entry is one application of the Pythagorean theorem to one of two triangles.

**By hand, every step.** First, why the circle definition gives the triangle ratios. To show: for an acute angle θ in a right triangle with hypotenuse of length H, opposite leg O and adjacent leg A, `sin θ = O/H` and `cos θ = A/H`.

1. Put the angle θ at the origin with the adjacent leg along the positive horizontal axis. Then the far end of the hypotenuse is the point (A, O): A units to the right and O units up. (Choice of position; it does not change the triangle.)
2. Scale the whole picture by the factor 1/H. (H > 0, so the division is allowed.) Scaling keeps the angles and multiplies every length by 1/H. (Similarity, lesson 016.)
3. The hypotenuse now has length H × 1/H = 1, so its far end is on the unit circle, at the point (A/H, O/H).
4. That point is reached by turning θ from (1,0), because the hypotenuse makes the angle θ with the positive horizontal axis.
5. By the definition of cosine and sine, the point reached by turning θ is (cos θ, sin θ).
6. Two descriptions of one point have equal coordinates: `cos θ = A/H` and `sin θ = O/H`.
7. `tan θ = sin θ / cos θ = (O/H)/(A/H) = (O/H) × (H/A) = O/A`. (Divide by a fraction by multiplying by its reciprocal; H cancels.)

The hypothesis "acute" is used in step 1: only then does the triangle fit in quadrant I with positive A and O.

Second, the 3–4–5 triangle with θ opposite the leg of length 3.

1. O = 3, A = 4, H = 5. (Read from the triangle.)
2. `sin θ = 3/5 = 0.6`.
3. `cos θ = 4/5 = 0.8`.
4. `tan θ = 3/4 = 0.75`.
5. Check with the squared identity: `(3/5)² + (4/5)² = 9/25 + 16/25 = 25/25 = 1`.
6. Check the tangent by the other formula: `(3/5)/(4/5) = (3/5) × (5/4) = 15/20 = 3/4`.

For the other acute angle the legs swap: its sine is 4/5, its cosine 3/5 and its tangent 4/3.

Third, the 30 and 60 degree values. Start with an equilateral triangle of side 2. Its three angles are equal and add to 180 degrees, so each is 60 degrees (π/3).

1. Draw the line from the top corner straight down to the middle of the base. It cuts the base into two pieces of length 1 and cuts the top angle into two angles of 30 degrees (π/6). (The triangle is symmetric about that line.)
2. One half is a right triangle with hypotenuse 2 and one leg 1. Call the other leg L.
3. `1² + L² = 2²`. (Pythagorean theorem, lesson 016.)
4. `L² = 4 − 1 = 3`. (Subtract 1 from both sides.)
5. `L = √3`. (L is a length, so take the nonnegative square root.) √3 ≈ 1.732051.
6. For the 30 degree angle: the opposite leg is 1, the adjacent leg is √3, the hypotenuse is 2. So `sin(π/6) = 1/2`, `cos(π/6) = √3/2`, `tan(π/6) = 1/√3`.
7. For the 60 degree angle the legs swap: `sin(π/3) = √3/2`, `cos(π/3) = 1/2`, `tan(π/3) = √3/1 = √3`.
8. Check: `(1/2)² + (√3/2)² = 1/4 + 3/4 = 1`.

Fourth, the 45 degree values. Take a right triangle with both legs equal to 1. Its two acute angles are equal and add to 90 degrees, so each is 45 degrees (π/4).

1. `H² = 1² + 1² = 2`. (Pythagorean theorem.)
2. `H = √2`. (Nonnegative root.) √2 ≈ 1.414214.
3. `sin(π/4) = 1/√2` and `cos(π/4) = 1/√2`. (Opposite over hypotenuse; adjacent over hypotenuse.)
4. `1/√2 = (1 × √2)/(√2 × √2) = √2/2`. (Multiply top and bottom by √2; `√2 × √2 = 2`.) This is why the table writes √2/2. Both forms are the same number, about 0.707107.
5. `tan(π/4) = 1/1 = 1`.
6. Check: `(√2/2)² + (√2/2)² = 2/4 + 2/4 = 1`.

Fifth, an angle outside quadrant I: 5π/6.

1. `5π/6 = π − π/6`. (Because π = 6π/6.) The turn stops π/6 short of a half turn.
2. The point is in quadrant II. Its mirror image across the vertical axis is the point for π/6. (Stopping π/6 before the half turn mirrors stopping π/6 after the start.) π/6 is called the **related acute angle** (many books say "reference angle").
3. A mirror across the vertical axis sends (x,y) to (−x,y). (It negates the horizontal coordinate and keeps the height.)
4. The point for π/6 is (√3/2, 1/2). So the point for 5π/6 is (−√3/2, 1/2).
5. `cos(5π/6) = −√3/2 ≈ −0.866025` and `sin(5π/6) = 1/2`.
6. Check the signs: quadrant II has negative cosine and positive sine. Check the identity: `3/4 + 1/4 = 1`.

Sixth, why the tangent has period π. By the half-turn rule of the previous part, `sin(θ+π) = −sin θ` and `cos(θ+π) = −cos θ`. Then `tan(θ+π) = (−sin θ)/(−cos θ) = sin θ / cos θ = tan θ`: the two minus signs cancel, because `(−a)/(−b) = ((−1) × a)/((−1) × b) = a/b` for every a and every nonzero b. Do not read `−sin θ` as "a negative number": it is the opposite of sin θ, and it is positive when sin θ is negative. At θ = 3π/4, for example, `−sin θ = −√2/2` and `−cos θ = +√2/2`, and `tan(3π/4 + π) = −1 = tan(3π/4)`. The hypothesis cos θ ≠ 0 is needed for both sides to exist.

**In Python, line by line.** Plain Python and `math`. The exact values are entered with `math.sqrt`, so they become floats; `math.isclose` compares them with a tolerance.

<!-- run:017-05 -->
```python
import math

# The 3-4-5 triangle, angle opposite the leg of length 3.
opposite, adjacent, hypotenuse = 3, 4, 5
sin_t = opposite / hypotenuse
cos_t = adjacent / hypotenuse
tan_t = opposite / adjacent
print("3-4-5:", sin_t, cos_t, tan_t)
print("tan equals sin / cos:", math.isclose(tan_t, sin_t / cos_t))
print("sin^2 + cos^2:", sin_t ** 2 + cos_t ** 2)
theta = math.atan2(opposite, adjacent)
print("the angle:", round(theta, 6), "radians =", round(math.degrees(theta), 4), "degrees")

# The table of exact values, each compared with math.sin and math.cos.
root2, root3 = math.sqrt(2), math.sqrt(3)
table = [
    ("0",    0.0,         0.0,       1.0),
    ("pi/6", math.pi / 6, 1 / 2,     root3 / 2),
    ("pi/4", math.pi / 4, root2 / 2, root2 / 2),
    ("pi/3", math.pi / 3, root3 / 2, 1 / 2),
    ("pi/2", math.pi / 2, 1.0,       0.0),
]
print("angle  sin (table)  sin (math)  cos (table)  cos (math)  agree")
for name, theta, sin_exact, cos_exact in table:
    ok = (math.isclose(math.sin(theta), sin_exact, rel_tol=0.0, abs_tol=1e-12)
          and math.isclose(math.cos(theta), cos_exact, rel_tol=0.0, abs_tol=1e-12))
    print(f"{name:<6} {sin_exact:<12.6f} {math.sin(theta):<11.6f} {cos_exact:<12.6f} {math.cos(theta):<11.6f} {ok}")

print("1/sqrt(3) =", round(1 / root3, 6), " tan(pi/6) =", round(math.tan(math.pi / 6), 6))
print("sqrt(3)   =", round(root3, 6), " tan(pi/3) =", round(math.tan(math.pi / 3), 6))
print("5*pi/6:", round(math.sin(5 * math.pi / 6), 6), round(math.cos(5 * math.pi / 6), 6))
```
<!-- out:017-05 -->
```text
3-4-5: 0.6 0.8 0.75
tan equals sin / cos: True
sin^2 + cos^2: 1.0
the angle: 0.643501 radians = 36.8699 degrees
angle  sin (table)  sin (math)  cos (table)  cos (math)  agree
0      0.000000     0.000000    1.000000     1.000000    True
pi/6   0.500000     0.500000    0.866025     0.866025    True
pi/4   0.707107     0.707107    0.707107     0.707107    True
pi/3   0.866025     0.866025    0.500000     0.500000    True
pi/2   1.000000     1.000000    0.000000     0.000000    True
1/sqrt(3) = 0.57735  tan(pi/6) = 0.57735
sqrt(3)   = 1.732051  tan(pi/3) = 1.732051
5*pi/6: 0.5 -0.866025
```

- `opposite, adjacent, hypotenuse = 3, 4, 5` assigns three names in one line.
- `sin_t`, `cos_t`, `tan_t` hold 0.6, 0.8 and 0.75: the three ratios of the second hand calculation.
- `math.isclose(tan_t, sin_t / cos_t)` asks whether the two floats agree to within a small relative tolerance. It prints `True`. Use `isclose` and not `==` for floats that come from different calculations.
- `theta = math.atan2(opposite, adjacent)` finds the angle whose point is 4 to the right and 3 up. It is about 0.643501 radians, about 36.8699 degrees (as printed, rounded). This angle is not a simple fraction of π: most triangles do not have "nice" angles. (`atan2` is explained in the Python section below.)
- `table` is a list of five rows. Each row is a **tuple**, a fixed group of values in parentheses: the name, the angle, the exact sine and the exact cosine.
- `for name, theta, sin_exact, cos_exact in table:` unpacks one row into four names on each pass.
- `ok = (... and ...)` is `True` only when both the sine and the cosine agree with the table to within 10⁻¹². `abs_tol=1e-12` is an absolute tolerance, needed here because some exact values are 0. `rel_tol=0.0` switches off the relative tolerance. Without it the default relative tolerance 10⁻⁹ also applies, `isclose` accepts any difference up to the larger of the two allowances, and for a table value of 1 that is 10⁻⁹, a thousand times looser than 10⁻¹². For example `math.isclose(1.0 + 5e-10, 1.0, abs_tol=1e-12)` is `True`, and the same call with `rel_tol=0.0` is `False`.
- The last three lines check the two tangents and the quadrant II example. The output `0.5 -0.866025` matches the fifth hand calculation.

**Picture.**

![Left: an equilateral triangle of side 2 cut in half, giving a right triangle with sides 1, root 3 and 2 and angles 30, 60 and 90 degrees. Right: a square of side 1 cut along its diagonal, giving a right triangle with sides 1, 1 and root 2 and two angles of 45 degrees.](../../figures/017_special_triangles.png)

Look at the left panel first. The dotted outline is the equilateral triangle of side 2. The dashed vertical line cuts it in half. The solid triangle on the right half has base 1, height √3 and slanted side 2; its angles are 60 degrees at the bottom right and 30 degrees at the top. The right panel is half of a square of side 1: legs 1 and 1, diagonal √2, and two angles of 45 degrees. The axes are lengths. Conclude: every entry of the table is a ratio of two of the labelled sides.

**Common mistake.** Treating the float result of `math.tan(math.pi/2)` as the value of the tangent at π/2.

<!-- run:017-06 -->
```python
import math

half_pi = math.pi / 2
print("math.pi / 2       =", repr(half_pi))
print("math.cos(pi / 2)  =", math.cos(half_pi))
print("math.tan(pi / 2)  =", math.tan(half_pi))
print("sin / cos         =", math.sin(half_pi) / math.cos(half_pi))

for theta in [1.5, 1.57, 1.5707, 1.570796]:
    print(f"tan({theta}) = {math.tan(theta):.3f}")
for theta in [1.58, 1.5709, 1.570797]:
    print(f"tan({theta}) = {math.tan(theta):.3f}")

print("tan has period pi:", round(math.tan(0.4), 6), round(math.tan(0.4 + math.pi), 6))
```
<!-- out:017-06 -->
```text
math.pi / 2       = 1.5707963267948966
math.cos(pi / 2)  = 6.123233995736766e-17
math.tan(pi / 2)  = 1.633123935319537e+16
sin / cos         = 1.633123935319537e+16
tan(1.5) = 14.101
tan(1.57) = 1255.766
tan(1.5707) = 10381.327
tan(1.570796) = 3060023.307
tan(1.58) = -108.649
tan(1.5709) = -9645.694
tan(1.570797) = -1485431.401
tan has period pi: 0.422793 0.422793
```

The first line uses `repr(half_pi)`. For this float, `repr` gives a short decimal representation that converts back to the same stored float: `float(repr(half_pi)) == half_pi` is `True`. `print(half_pi)` shows the same text, `1.5707963267948966`. That is not the float's exact decimal expansion. Its exact value is the fraction `884279719003555/562949953421312`; `Decimal.from_float(half_pi)` from Python's `decimal` module gives `1.5707963267948965579989817342720925807952880859375`. Recovering the same float from text and displaying its exact value are different things (source 12). Read the line aloud as "print the label, then the repr of half pi". Elsewhere these snippets label a print "unrounded" to mean that no explicit `round` or decimal-place format was applied; Python still chooses a short decimal display.

Python prints `1.633123935319537e+16` for the tangent, a number near 16 million billion, and raises no error. The reason: the float `math.pi / 2` is not exactly π/2. It is a nearby number whose cosine is about 6.12 × 10⁻¹⁷, not 0, so the division succeeds. The two loops show what happens near π/2: from below the tangent grows through 14.101, 1255.766, 10381.327 and 3060023.307; from above it is large and negative. There is no single number that both sides approach, and that is why the exact tangent at π/2 is left undefined. How to notice the mistake in real work: a value of the order of 10¹⁶ in an output that should be a modest number is a sign of a division by a float that should have been zero. The repair: test the denominator, `abs(math.cos(theta)) < tolerance`, before you divide, and decide what the program should do in that case.

## Rotations explain angle addition

Rotating the horizontal unit direction by α gives `(cos α,sin α)`. Rotating the vertical unit direction gives `(−sin α,cos α)`, perpendicular to the first with the same length. A point with coordinates (x,y) can be formed by x horizontal units and y vertical units. Rotation preserves these scaled directed displacements and their addition, so its new coordinates are:

```text
(x cos α − y sin α, x sin α + y cos α).
```

Apply this to `(x,y)=(cos β,sin β)`. Turning by β and then α is a turn by α+β. Comparing coordinates yields:

```text
cos(α+β) = cos α cos β − sin α sin β
sin(α+β) = sin α cos β + cos α sin β.
```

This geometric argument uses that a rotation preserves directed addition; later linear algebra will express that property as linearity. Setting β=α gives `sin(2α)=2sin α cos α` and `cos(2α)=cos² α−sin² α`. Sine of a sum is generally not a sum of sines: at α=β=π/2, `sin π=0`, while `sin(π/2)+sin(π/2)=2`.

### Step by step: the rotation formula and the two angle addition formulas

This is the section that later lessons and the Transformer use most. It has one argument in two stages. Stage one finds where a rotation sends any point. Stage two applies that result to a point that is already on the unit circle.

**Say it aloud.** α is the Greek letter alpha and β is beta. Read `cos(α+β) = cos α cos β − sin α sin β` as "cosine of alpha plus beta equals cos alpha cos beta minus sine alpha sine beta". Read `sin(α+β) = sin α cos β + cos α sin β` as "sine of alpha plus beta equals sine alpha cos beta plus cos alpha sine beta". By meaning: "the coordinates of the point reached by two turns, written with the coordinates of the two separate turns". A memory aid that follows the formulas: the cosine formula keeps like with like (cos·cos, sin·sin) and has a minus; the sine formula mixes (sin·cos, cos·sin) and has a plus. Do not say "sine of alpha plus sine of beta" for `sin(α+β)`: that names a different quantity.

**How to think about it.**

1. *What kind of object is a rotation?* A function whose input is a point of the plane and whose output is a point of the plane. "Rotate by α" turns every point about the origin by the same angle α, counterclockwise for positive α.
2. *What is fixed and what varies?* The angle α is fixed for one rotation. The point (x,y) varies.
3. *Which properties of a rotation does the argument use?* Three. A rotation keeps every length. It keeps every angle between two directions, including right angles, and keeps the counterclockwise order. It turns a path made of two straight pieces into the path made of the two turned pieces. This lesson takes these three properties from the picture of a rigid turn; lesson 023 will name the third one **linearity**.
4. *What is the smallest example?* α = π/2 and the point (1,0): the result is (0,1).
5. *What would break it?* A turn about a point that is not the origin, or a "turn" that also stretches. The formula below is for rigid turns about the origin.
6. *What is it not saying?* It does not say that sine or cosine distributes over addition. The formulas show what happens instead: products of sines and cosines appear.

**By hand, every step.** Stage one. To show: the rotation by α sends the point (x,y) to `(x cos α − y sin α, x sin α + y cos α)`.

1. The rotation sends the horizontal unit point (1,0) to `(cos α, sin α)`. (Definition of cosine and sine: this is the point reached from (1,0) by a turn of α.)
2. A quarter turn counterclockwise sends any point (p,q) to (−q,p). (Reason: the path "p to the right, then q up" tips over into "p up, then q to the left". Test: (1,0) goes to (0,1), and (0,1) goes to (−1,0).)
3. The vertical unit point (0,1) is the horizontal unit point turned by a quarter turn. A rotation keeps the right angle between the two and their counterclockwise order. So the image of (0,1) is the image of (1,0) turned by a further quarter turn.
4. Apply step 2 to the point `(p,q) = (cos α, sin α)` of step 1: the rotation sends (0,1) to `(−sin α, cos α)`.
5. The point (x,y) is reached from the origin by the path "x units along the horizontal unit direction, then y units along the vertical unit direction". (Meaning of coordinates.)
6. The rotation turns that path into "x units along `(cos α, sin α)`, then y units along `(−sin α, cos α)`". (Third property in the list above.)
7. The first piece ends at `(x cos α, x sin α)`. (Scale both coordinates of the direction by x.)
8. The second piece adds the displacement `(−y sin α, y cos α)`. (Scale both coordinates of the second direction by y.)
9. Add the horizontal parts and the vertical parts: the end point is `(x cos α − y sin α, x sin α + y cos α)`.

Numbers first. Rotate (3,4) by a quarter turn, α = π/2, where cos α = 0 and sin α = 1.

1. New horizontal coordinate: `3 × 0 − 4 × 1 = −4`.
2. New vertical coordinate: `3 × 1 + 4 × 0 = 3`.
3. Result: (−4,3). Check by the quarter-turn rule of step 2: (p,q) = (3,4) goes to (−4,3). Check the length: before, `√(9+16) = 5`; after, `√(16+9) = 5`.

Stage two. To show: the two angle addition formulas, for all real α and β.

1. The point `(cos β, sin β)` is reached from (1,0) by a turn of β. (Definition.)
2. Rotate that point by α. The total turn from (1,0) is β and then α, which is one turn by α+β. So the result is `(cos(α+β), sin(α+β))`. (Definition, applied to the angle α+β.)
3. The result is also given by stage one with `x = cos β` and `y = sin β`: `(cos β cos α − sin β sin α, cos β sin α + sin β cos α)`.
4. Steps 2 and 3 describe one point, so the coordinates are equal. Horizontal: `cos(α+β) = cos α cos β − sin α sin β`. (Factors reordered; multiplication of real numbers is commutative.)
5. Vertical: `sin(α+β) = sin α cos β + cos α sin β`. (Terms and factors reordered.)

Where each hypothesis is used: the definition of cosine and sine in steps 1 and 2; the rotation formula of stage one in step 3. No restriction on α or β was needed, so the formulas hold for negative angles and for angles larger than a full turn.

Check with exact values, α = π/3 and β = π/6, so α+β = π/2.

1. `cos(π/2) = cos(π/3)cos(π/6) − sin(π/3)sin(π/6)`. (Formula.)
2. `= (1/2)(√3/2) − (√3/2)(1/2)`. (Table values.)
3. `= √3/4 − √3/4 = 0`. Correct: the top of the circle has horizontal coordinate 0.
4. `sin(π/2) = sin(π/3)cos(π/6) + cos(π/3)sin(π/6) = (√3/2)(√3/2) + (1/2)(1/2)`. (Formula, then table values.)
5. `= 3/4 + 1/4 = 1`. Correct: the top of the circle has height 1.

A new value from the formula: `sin(75 degrees) = sin(π/4 + π/6)`.

1. `= sin(π/4)cos(π/6) + cos(π/4)sin(π/6)`. (Formula.)
2. `= (√2/2)(√3/2) + (√2/2)(1/2)`. (Table values.)
3. `= √6/4 + √2/4`. (`√2 × √3 = √6`; multiply the denominators.)
4. `= (√6+√2)/4 ≈ (2.4494897 + 1.4142136)/4 = 3.8637033/4 = 0.965925825 ≈ 0.9659258`. (√6 and √2 are rounded to seven decimal places at the first `≈`; the last `≈` rounds to seven places again.)

Problem 4 of the practice section confirms 0.965926 with `math.sin`.

The double-angle formulas. Set β = α in both formulas.

1. `sin(α+α) = sin α cos α + cos α sin α`. (Formula with β = α.)
2. `sin(2α) = 2 sin α cos α`. (The two terms are equal.)
3. `cos(α+α) = cos α cos α − sin α sin α`. (Formula with β = α.)
4. `cos(2α) = cos² α − sin² α`. (Notation for squares.)

Check at α = π/6: `sin(π/3) = 2 × (1/2) × (√3/2) = √3/2`, and `cos(π/3) = 3/4 − 1/4 = 1/2`. Both match the table.

**In Python, line by line.** Plain Python. The function `rotate` is the rotation formula typed as it is written.

<!-- run:017-07 -->
```python
import math

def rotate(x, y, alpha):
    """Turn the point (x, y) counterclockwise about the origin by alpha radians."""
    new_x = x * math.cos(alpha) - y * math.sin(alpha)
    new_y = x * math.sin(alpha) + y * math.cos(alpha)
    return new_x, new_y

# 1. The two unit directions, turned by a quarter turn.
print("horizontal unit, quarter turn:", [round(v, 6) for v in rotate(1, 0, math.pi / 2)])
print("vertical unit, quarter turn:  ", [round(v, 6) for v in rotate(0, 1, math.pi / 2)])

# 2. A general point: (3, 4) turned by a quarter turn, and its length before and after.
x, y = rotate(3, 4, math.pi / 2)
print("(3, 4) quarter turn:", round(x, 6), round(y, 6))
print("length before:", math.hypot(3, 4), " length after:", round(math.hypot(x, y), 6))

# 3. Turning by beta and then by alpha lands where one turn by alpha + beta lands.
alpha, beta = 0.7, 0.5
start = (1.0, 0.0)
after_beta = rotate(start[0], start[1], beta)
after_both = rotate(after_beta[0], after_beta[1], alpha)
direct = (math.cos(alpha + beta), math.sin(alpha + beta))
print("after beta:       ", [round(v, 6) for v in after_beta])
print("after beta, alpha:", [round(v, 6) for v in after_both])
print("cos, sin of sum:  ", [round(v, 6) for v in direct])

# 4. The two identities at several pairs of angles.
worst = 0.0
for alpha in [-2.0, -0.3, 0.0, 0.7, 1.9, 4.0]:
    for beta in [-1.1, 0.0, 0.5, 2.5]:
        cos_formula = math.cos(alpha) * math.cos(beta) - math.sin(alpha) * math.sin(beta)
        sin_formula = math.sin(alpha) * math.cos(beta) + math.cos(alpha) * math.sin(beta)
        worst = max(worst, abs(cos_formula - math.cos(alpha + beta)), abs(sin_formula - math.sin(alpha + beta)))
print("pairs tested: 24; largest difference below 1e-15:", worst < 1e-15)
```
<!-- out:017-07 -->
```text
horizontal unit, quarter turn: [0.0, 1.0]
vertical unit, quarter turn:   [-1.0, 0.0]
(3, 4) quarter turn: -4.0 3.0
length before: 5.0  length after: 5.0
after beta:        [0.877583, 0.479426]
after beta, alpha: [0.362358, 0.932039]
cos, sin of sum:   [0.362358, 0.932039]
pairs tested: 24; largest difference below 1e-15: True
```

- `def rotate(x, y, alpha):` defines a function with three inputs. The indented lines are its body. Say: "define rotate of x, y and alpha".
- The text in triple quotes is a **docstring**: a description stored with the function. It states the unit of `alpha`.
- `new_x = x * math.cos(alpha) - y * math.sin(alpha)` is the first coordinate of the rotation formula. Say: "new x is assigned x times cosine alpha minus y times sine alpha".
- `new_y = x * math.sin(alpha) + y * math.cos(alpha)` is the second coordinate.
- `return new_x, new_y` hands both values back as a pair.
- `[round(v, 6) for v in rotate(1, 0, math.pi / 2)]` is a **list comprehension**: it builds a list by rounding each value `v` of the returned pair. The first two prints show `[0.0, 1.0]` and `[-1.0, 0.0]`: the quarter-turn rule on the two unit points.
- `x, y = rotate(3, 4, math.pi / 2)` unpacks the returned pair. `x` holds −4 (up to float rounding) and `y` holds 3.
- `math.hypot(3, 4)` is the length √(3²+4²) = 5.0 (lesson 016). The length after the turn is also 5.0.
- Part 3 turns the start point twice. `after_beta` holds (0.877583, 0.479426), which is (cos 0.5, sin 0.5). `after_both` holds (0.362358, 0.932039). `direct` holds the cosine and sine of 1.2, computed without any rotation. The two printed pairs agree: this is stage two of the proof, run with numbers.
- Part 4 has one loop inside another: for each of 6 values of `alpha` it tries 4 values of `beta`, 24 pairs in all, including negative angles and angles beyond a half turn. `worst` keeps the largest difference seen between each formula and the direct value. It stays below 10⁻¹⁵ in this run. That observed bound belongs to these inputs and this precision. Twenty-four agreeing pairs are evidence, not a proof; the proof is the argument above.

**Picture.**

![Left: the horizontal and vertical unit arrows and their images after a turn by alpha, labelled (cos alpha, sin alpha) and (minus sin alpha, cos alpha). Right: the arrow at angle beta, dashed, and the arrow at angle alpha plus beta, solid, with the two angles marked.](../../figures/017_angle_addition.png)

Look at the left panel first. The two dotted grey arrows are the unit directions before the turn. The solid arrow is where the horizontal one goes: `(cos α, sin α)`. The dashed arrow is where the vertical one goes: `(−sin α, cos α)`. The two images still meet at a right angle. In the right panel the dashed arrow is the point at angle β, and the solid arrow is that point after a further turn of α; the two arcs show the angles adding. Both axes are coordinates. Conclude: a rotation is known completely once you know where it sends the two unit directions, and one turn after another adds the angles.

**Common mistake.** Writing `sin(α+β) = sin α + sin β`.

<!-- run:017-08 -->
```python
import math

alpha = math.pi / 2
beta = math.pi / 2
print("sin(alpha + beta)        =", round(math.sin(alpha + beta), 6))
print("sin(alpha) + sin(beta)   =", round(math.sin(alpha) + math.sin(beta), 6))
print("the correct formula      =", round(math.sin(alpha) * math.cos(beta) + math.cos(alpha) * math.sin(beta), 6))

alpha, beta = 0.01, 0.02
print("small angles, sum inside :", round(math.sin(alpha + beta), 6))
print("small angles, sum outside:", round(math.sin(alpha) + math.sin(beta), 6))
```
<!-- out:017-08 -->
```text
sin(alpha + beta)        = 0.0
sin(alpha) + sin(beta)   = 2.0
the correct formula      = 0.0
small angles, sum inside : 0.029996
small angles, sum outside: 0.029999
```

At α = β = π/2 the wrong rule gives 2.0, and the true value is 0.0. A sine can never be 2, so the range [−1,1] exposes the mistake here. The last two lines show why the mistake survives in practice: for very small angles the two values are 0.029996 and 0.029999, close enough to pass a careless test. A rule that agrees on a few convenient inputs is not an identity (lesson 010). The repair: use the addition formula, and test a candidate identity at an input where the terms are large, such as π/2.

**Why a researcher cares.** The paper that introduced the Transformer chose sines and cosines for positions because, in its words, "for any fixed offset k, PE_{pos+k} can be represented as a linear function of PE_{pos}" (Vaswani et al. 2017, section 3.5). The proof of that sentence is the two angle addition formulas, and the tutorial writes it out under the heading [PE(pos + k) is a linear function of PE(pos)](../../../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md#pepos--k-is-a-linear-function-of-pepos). There, a pair of columns holds `(sin a, cos a)` with `a = ω × pos`. Here ω (the Greek letter omega) is the pair's **angular frequency**: the fixed angle, in radians, by which that pair turns for each step of one position. In the code it is `div[i]` for pair i; the wave section below defines the term in general. Moving k positions adds the angle `b = ω × k`, and the formulas give the new pair from the old pair with coefficients that contain only b: `sin(a+b) = cos b × sin a + sin b × cos a` and `cos(a+b) = −sin b × sin a + cos b × cos a`. The tutorial arranges those four coefficients in a 2 × 2 grid of numbers, called a **matrix** (lesson 023 teaches matrices), and names it a rotation matrix. Note one difference from this lesson: the table stores the pair in the order (sine, cosine), so its grid has the minus sign in the other corner than the rotation formula above. A reader who does not notice the order of the pair gets the direction of the turn wrong. The small investigation at the end of this lesson checks this property on a float64 NumPy reconstruction of the formula. Rotary position embeddings (Su et al. 2021) apply the rotation formula of this section directly to pairs of numbers inside attention; lesson 018 takes that up.

## Inverse functions require a restricted interval

Sine is not one-to-one over all real angles: both π/6 and 5π/6 have sine 1/2, and adding full turns supplies more. Restrict sine to `[−π/2,π/2]`, where it is increasing and takes every value in [−1,1] once. Its inverse is **arcsine**, `arcsin(u)`, returning the unique angle in that interval with sine u. Thus `arcsin(1/2)=π/6`.

Similarly, **arccosine** returns an angle in [0,π] for inputs [−1,1]; **arctangent** returns an angle in `(−π/2,π/2)` for real inputs. Sometimes textbooks write `sin⁻¹(u)` for arcsine. That inverse-function notation does not mean `1/sin(u)`, which is the reciprocal. We use arcsin to avoid the ambiguity.

To solve `sin θ=1/2` for `0≤θ<2π`, use the two matching circle heights: θ=π/6 or 5π/6. Over all real θ, add `2kπ` to either family for integers k. An inverse calculator button supplies a principal angle, not necessarily the full solution set. For `sin θ=2`, there is no real solution because sine's range is [−1,1].

### Step by step: going back from a coordinate to an angle

Sine takes an angle and returns a height. This part is about the opposite question: given the height, which angle? The answer needs care, because many angles share one height.

**Say it aloud.** Read `arcsin(u)` as "arc sine of u"; by meaning: "the angle between minus pi over two and pi over two whose sine is u". Read `arcsin(1/2) = π/6` as "arc sine of one half equals pi over six". Read `sin⁻¹(u)`, when a book writes it, as "inverse sine of u" or "arc sine of u". Do not read it as "sine to the minus one" and do not compute it as `1/sin(u)`. Read `θ = π/6 + 2kπ` as "theta equals pi over six plus two k pi, for an integer k"; by meaning: "pi over six, plus or minus any whole number of full turns".

**How to think about it.**

1. *What kind of object is arcsine?* A function. Its input is a real number u in [−1,1] (a possible height). Its output is one angle in `[−π/2, π/2]`, in radians.
2. *Why must an inverse that returns one real angle choose a restricted interval?* Sine sends many angles to the same height. An inverse that returns one real angle needs a unique angle for each allowed input. Restricting sine's angle interval gives that inverse, arcsine. A different function can return a set or list as its single output: for height 1/2, one solution set on a full turn is {π/6, 5π/6}. That is one set containing two angles. Problem 4's `solve_sine` returns such a list.
3. *What is the choice?* Keep only the angles from −π/2 to π/2: the right half of the circle, from the bottom point up to the top point. On that half each height from −1 to 1 occurs exactly once. A function with that property, different inputs always giving different outputs, is called **one-to-one**. The returned angle is called the **principal** angle.
4. *What is the difference between "evaluate arcsine" and "solve the equation"?* `arcsin(1/2)` is one number. "Solve `sin θ = 1/2`" asks for the set of all θ that make the statement true. The set can have two members on one turn and infinitely many over all real numbers.
5. *What would break it?* An input outside [−1,1]: no point of the unit circle has height 2.
6. *What is it not saying?* `arcsin(sin θ) = θ` is true only for θ in `[−π/2, π/2]`. `sin(arcsin u) = u` is true for every u in [−1,1].

The same thinking gives the other two inverse functions. Arccosine keeps the upper half of the circle, angles in [0,π], where each horizontal coordinate occurs once. Arctangent keeps the open right half, angles strictly between −π/2 and π/2, where each slope occurs once.

**By hand, every step.** First, solve `sin θ = 1/2` for `0 ≤ θ < 2π`.

1. sin θ is the height of the point. The height 1/2 is positive, so the point is above the horizontal axis: quadrant I or quadrant II.
2. In quadrant I the table gives the angle with sine 1/2: θ = π/6.
3. In quadrant II the point at the same height is the mirror image across the vertical axis. Its angle stops π/6 short of a half turn: `θ = π − π/6`.
4. `π − π/6 = 6π/6 − π/6 = 5π/6`. (Common denominator 6.)
5. There are no other points: on the unit circle, height 1/2 means `x² + (1/2)² = 1`, so `x² = 3/4`, and x is √3/2 or −√3/2. Two values of x, two points, two angles on one turn.
6. Solution set on `[0, 2π)`: {π/6, 5π/6}.
7. Check: `sin(π/6) = 1/2` by the table; `sin(5π/6) = 1/2` by the related acute angle (previous part).

Second, all real solutions.

1. Adding a full turn to an angle does not move the point. (Periodicity.)
2. So every `π/6 + 2kπ` and every `5π/6 + 2kπ`, with k an integer, is a solution. k = −1 gives `π/6 − 2π = −11π/6`; k = 1 gives `π/6 + 2π = 13π/6`.
3. There are no others: every real angle differs from an angle in `[0, 2π)` by a whole number of full turns, and step 6 above found all solutions in that interval.

Third, solve `cos θ = −1/2` for `0 ≤ θ < 2π`.

1. cos θ is the horizontal coordinate. It is negative, so the point is left of the vertical axis: quadrant II or III.
2. Ignore the sign for a moment: the acute angle with cosine 1/2 is π/3 (table). This is the related acute angle.
3. Quadrant II: stop π/3 short of the half turn. `θ = π − π/3 = 2π/3`.
4. Quadrant III: go π/3 past the half turn. `θ = π + π/3 = 4π/3`.
5. Check the second with the half-turn rule: `cos(π/3 + π) = −cos(π/3) = −1/2`.
6. Solution set: {2π/3, 4π/3}. All real solutions: either one plus 2kπ. Arccosine returns only 2π/3, because 4π/3 is outside [0,π].

Fourth, evaluate `arcsin(sin(5π/6))`. Work from the inside out.

1. Inner value: `sin(5π/6) = 1/2`. (First calculation.)
2. Outer value: `arcsin(1/2)` is the angle in `[−π/2, π/2]` with sine 1/2.
3. π/6 ≈ 0.5236 is in that interval (−1.5708 to 1.5708) and has sine 1/2. So the result is π/6.
4. 5π/6 ≈ 2.6180 is larger than π/2 ≈ 1.5708, so arcsine can never return it.

Fifth, the general case: any u in [−1,1], positive, negative or zero. The calculations above used u = 1/2 only, so the mirror step must be checked for every angle.

1. For every real θ: `sin(π − θ) = sin(−θ + π)`. (Addition is commutative.)
2. `sin(−θ + π) = −sin(−θ)`. (Half-turn rule.)
3. `−sin(−θ) = −(−sin θ) = sin θ`. (Odd rule, then minus times minus is plus.)
4. So `sin(π − θ) = sin θ` for every θ, negative ones included. With `θ = arcsin(u)`: `sin(π − arcsin(u)) = sin(arcsin(u)) = u`. The mirror angle always has sine u.
5. There are no other points: a point of the unit circle at height u has `x² + u² = 1`, so x is `√(1−u²)` or `−√(1−u²)`. The angle `arcsin(u)` lies in `[−π/2, π/2]`, the right half, so its point has x ≥ 0 (cosine is nonnegative there). The mirror angle has `cos(π − θ) = −cos θ` (the same three steps with cosine, which is even: `cos(−θ+π) = −cos(−θ) = −cos θ`), so its point has the other x. Two points cover both values of x. (For u = 1 or u = −1 the two values of x are both 0, and the two angles reach the same point.)
6. Add whole turns, as in the second calculation.

A recipe that follows from these steps: for u in [−1,1], all solutions of `sin θ = u` are `θ = arcsin(u) + 2kπ` and `θ = π − arcsin(u) + 2kπ`, for every integer k.

**In Python, line by line.** Plain Python. `math.asin`, `math.acos` and `math.atan` are the three inverse functions; the official documentation states their result ranges, the same intervals as above.

<!-- run:017-09 -->
```python
import math

u = 0.5
principal = math.asin(u)
print("math.asin(0.5) =", round(principal, 6), "radians; pi/6 =", round(math.pi / 6, 6))

first = principal                 # the angle on the right half of the circle
second = math.pi - principal      # the angle at the same height on the left half
print("two angles in [0, 2*pi):", round(first, 6), round(second, 6))

print("k    first family   sine      second family  sine")
for k in [-1, 0, 1, 2]:
    a = first + 2 * k * math.pi
    b = second + 2 * k * math.pi
    print(f"{k:>2} {a:>14.6f} {math.sin(a):>9.6f} {b:>15.6f} {math.sin(b):>9.6f}")

back = math.asin(math.sin(5 * math.pi / 6))
print("asin(sin(5*pi/6)) =", round(back, 6), " 5*pi/6 =", round(5 * math.pi / 6, 6), " pi/6 =", round(math.pi / 6, 6))

print("acos(-0.5) =", round(math.acos(-0.5), 6), " 2*pi/3 =", round(2 * math.pi / 3, 6))
print("atan(1)    =", round(math.atan(1), 6), " pi/4   =", round(math.pi / 4, 6))

try:
    math.asin(2)
except ValueError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:017-09 -->
```text
math.asin(0.5) = 0.523599 radians; pi/6 = 0.523599
two angles in [0, 2*pi): 0.523599 2.617994
k    first family   sine      second family  sine
-1      -5.759587  0.500000       -3.665191  0.500000
 0       0.523599  0.500000        2.617994  0.500000
 1       6.806784  0.500000        8.901179  0.500000
 2      13.089969  0.500000       15.184364  0.500000
asin(sin(5*pi/6)) = 0.523599  5*pi/6 = 2.617994  pi/6 = 0.523599
acos(-0.5) = 2.094395  2*pi/3 = 2.094395
atan(1)    = 0.785398  pi/4   = 0.785398
ValueError: math domain error
```

- `principal = math.asin(u)` holds the principal angle 0.523599, which is π/6. Say: "principal is assigned the arc sine of u".
- `second = math.pi - principal` is step 3 of the hand calculation: the mirror angle, 2.617994, which is 5π/6.
- The loop takes k = −1, 0, 1, 2. `a` and `b` are the two families of solutions. The sine of every one of the eight angles prints as 0.500000.
- `back = math.asin(math.sin(5 * math.pi / 6))` evaluates from the inside out, as in the fourth hand calculation. It holds 0.523599, not 2.617994: the function did not return the angle that went in.
- `math.acos(-0.5)` returns 2.094395 = 2π/3, the solution in [0,π] only.
- `math.asin(2)` raises `ValueError: math domain error`. The **domain** of a function is its set of allowed inputs, and 2 is outside arcsine's domain. The `try` and `except` lines catch the error and print it, so the program ends normally.

**Picture.**

![The graph of sine from minus two pi to three pi. The part from minus pi over two to pi over two is drawn thick. A dashed horizontal line at height one half crosses the graph at six points; the one at pi over six is marked with a star and the other five with open circles.](../../figures/017_arcsin_branch.png)

The horizontal axis is the angle θ in radians and the vertical axis is sin θ. Look first at the dashed horizontal line at height 1/2: it crosses the thin curve six times in this window, and it would cross again in every further turn. Then look at the thick part of the curve inside the shaded band from −π/2 to π/2. It rises from −1 to 1 without turning back, so the dashed line crosses it exactly once, at the star, θ = π/6. The open circles are the other solutions: 5π/6, and both of them shifted by full turns. Conclude: arcsine reports the star only; solving the equation means listing the star and all the circles.

**Common mistake.** Reading `sin⁻¹` as a reciprocal.

<!-- run:017-10 -->
```python
import math

u = 0.5
print("arcsine of 0.5        :", round(math.asin(u), 6))
print("reciprocal 1/sin(0.5) :", round(1 / math.sin(u), 6))
print("sin(asin(0.5))        :", round(math.sin(math.asin(u)), 6))
print("sin(0.5) * (1/sin(0.5)):", round(math.sin(u) * (1 / math.sin(u)), 6))
```
<!-- out:017-10 -->
```text
arcsine of 0.5        : 0.523599
reciprocal 1/sin(0.5) : 2.08583
sin(asin(0.5))        : 0.5
sin(0.5) * (1/sin(0.5)): 1.0
```

The two readings give 0.523599 and 2.08583. They also differ in kind. In `math.asin(0.5)` the input 0.5 is a height and the output is an angle. In `1 / math.sin(0.5)` the input 0.5 is an angle in radians and the output is a ratio. The last two lines show what each one undoes: arcsine undoes the function (sine of arcsine of 0.5 is 0.5 again), and the reciprocal undoes a multiplication (the product is 1). How to notice the mistake: ask for the type of the input and of the output. The repair: write arcsin or `math.asin`, never `sin⁻¹`, in your own notes.

**Why a researcher cares.** A pair `(sin a, cos a)` in the positional table lets a model recover the angle a only up to whole turns, for the reason this section gives: the angles a, a + 2π, a + 4π all give the same pair. In the fastest pair of columns the angle is the position itself, in radians. Positions 0 and 44 are then almost the same point of the circle, because 44 radians is about 7.0028 full turns. Problem 7 of the practice section measures this on the table. The design answers the problem with many pairs that turn at different speeds, as a clock uses several hands: the tutorial calls this reading "a set of clock hands" in its section [Wavelengths: from 2π towards 10000·2π](../../../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md#wavelengths-from-2π-towards-100002π). When you analyse what a trained model has stored about position or about any periodic quantity (an hour of the day, a phase), remember that an inverse trigonometric function returns one principal angle and that the full set of candidates is larger.

## Period amplitude and phase describe a wave

For `f(t)=A sin(ωt+φ)+c` with nonzero real A and ω, the **amplitude** is |A|, the **angular frequency** is ω, and the **phase offset** is φ, the starting angle when t=0. The center value is c. The positive period is `T=2π/|ω|` because ωT is a signed full turn. If t is time in seconds, ω has units radians per second and φ radians. Frequency in cycles per second is `|ω|/(2π)`.

For `f(t)=3sin(2πt)+1`, amplitude is three, center one, range [−2,4], and period one second when t is in seconds. These specify the ideal function. Samples at integer seconds all equal one and conceal its oscillation. Later sampling theory will explain this loss of information; a few points do not reveal every change between them.

### Step by step: reading the four numbers of a wave

The formula `f(t)=A sin(ωt+φ)+c` has four constants. This part shows what each one does to the graph, derives the period, and explains the warning about samples.

**Say it aloud.** ω is the Greek letter omega and φ is phi (say "fie" or "fee"). Read `f(t) = A sin(ωt+φ) + c` as "f of t equals A times sine of omega t plus phi, plus c". By meaning: "start at the angle phi; turn at omega radians per unit of t; take the height on the unit circle; stretch it by A; then shift it by c". Read `T = 2π/|ω|` as "T equals two pi over the absolute value of omega"; by meaning: "the time for one full turn". Do not call ω "the frequency" without a qualifier: ω is the **angular** frequency, in radians per unit of t. The frequency in cycles per unit of t is `|ω|/(2π)`.

**How to think about it.**

1. *What kind of object is f?* A function. Its input t is a real number, often a time. Its output is a real number.
2. *What are the units?* If t is in seconds, then ωt must be an angle in radians, so ω is in radians per second. φ is in radians. A and c have the unit of the output.
3. *In what order are the operations applied to t?* Multiply by ω. Add φ. Take the sine. Multiply by A. Add c. Read a wave formula from the inside out in that order.
4. *What does each constant do?* The sine alone moves between −1 and 1. Multiplying by A stretches that to between −|A| and |A|: the **amplitude** |A| is the largest distance from the center. Adding c moves the center line from 0 to c. ω sets how fast the angle turns. φ is the angle at t = 0, so it slides the graph left or right.
5. *What is fixed and what varies?* A, ω, φ, c are fixed for one wave. t varies.
6. *What would break it?* ω = 0: the angle never changes, f is constant, and there is no period of the form 2π/|ω| (division by zero). A = 0: f is the constant c.
7. *What is it not saying?* The formula describes the function at every real t. A list of samples at chosen times is a different object and can hide the oscillation.

To find the horizontal shift, assume ω ≠ 0 and factor the angle: `ωt + φ = ω(t + φ/ω)`. If `g(t) = A sin(ωt) + c`, then `f(t) = g(t + φ/ω)`. A value that g takes at t = u appears in f where `t + φ/ω = u`, so `t = u − φ/ω`. The horizontal shift is therefore `−φ/ω` in units of t. For φ = π/2 and ω = 2π it is −1/4: left by a quarter unit. With the same φ and ω = −2π it is +1/4: right by a quarter unit. The direction depends on both signs.

**By hand, every step.** Work with `f(t) = 3 sin(2πt) + 1`, so A = 3, ω = 2π, φ = 0, c = 1, with t in seconds.

First, the range.

1. `−1 ≤ sin(2πt) ≤ 1` for every t. (Range of sine; both ends are reached.)
2. `−3 ≤ 3 sin(2πt) ≤ 3`. (Multiply all three parts by the positive number 3; the direction of the inequalities stays, lesson 007.)
3. `−2 ≤ 3 sin(2πt) + 1 ≤ 4`. (Add 1 to all three parts.)
4. The range is [−2,4]. The center is the midpoint `(−2+4)/2 = 1`, which is c. The amplitude is half the height `(4−(−2))/2 = 3`, which is |A|.

Second, the period. To show: `f(t+T) = f(t)` for every t when `T = 2π/|ω|`, for the general wave with A ≠ 0 and ω ≠ 0. (Steps 1 to 5 use only ω ≠ 0; the claim after them, that no smaller T works, also needs A ≠ 0.)

1. `f(t+T) = A sin(ω(t+T)+φ) + c`. (Replace t by t+T in the formula.)
2. `ω(t+T) + φ = ωt + ωT + φ = (ωt+φ) + ωT`. (Distributive law, then reorder the sum.)
3. The sine repeats when its angle changes by a full turn, forwards or backwards: `sin(x + 2π) = sin x` and `sin(x − 2π) = sin x`. (Periodicity.)
4. So it is enough that `ωT = 2π` or `ωT = −2π`, which is `|ω|T = 2π` for a positive T. (Absolute value covers both signs of ω.)
5. `T = 2π/|ω|`. (Divide both sides by the nonzero number |ω|.)
6. For the example: `T = 2π/(2π) = 1` second. The frequency is `|ω|/(2π) = 1` cycle per second.

No smaller positive T works. Suppose a positive T has `f(t+T) = f(t)` for every t.

1. `A sin(ωt+φ+ωT) + c = A sin(ωt+φ) + c` for every t. (Steps 1 and 2 above.)
2. `sin(ωt+φ+ωT) = sin(ωt+φ)` for every t. (Subtract c from both sides, then divide both sides by the nonzero number A. This is where A ≠ 0 is used.)
3. As t runs over all real numbers, `x = ωt+φ` also runs over all real numbers, because ω ≠ 0: for any x, take `t = (x−φ)/ω`. So `sin(x + ωT) = sin x` for every real x.
4. If ωT is positive, step 3 says ωT is a period of the sine. If ωT is negative, put `x = y − ωT` in step 3: `sin y = sin(y − ωT)` for every y, so −ωT is a period. Either way |ω|T is a period of the sine.
5. The unit-circle part proved that the smallest positive period of sine is 2π, so `|ω|T ≥ 2π`, and `T ≥ 2π/|ω|`. (Divide both sides by the positive number |ω|.)

Without A ≠ 0 the claim fails: for A = 0, f is the constant c, and every positive T satisfies `f(t+T) = f(t)`, so there is no smallest one.

Third, values at five times. The angle is 2πt.

1. t = 0: angle 0. sin 0 = 0. `f = 3 × 0 + 1 = 1`.
2. t = 1/4: angle `2π/4 = π/2`. sin(π/2) = 1. `f = 3 × 1 + 1 = 4`. The top.
3. t = 1/2: angle π. sin π = 0. `f = 1`.
4. t = 3/4: angle `3π/2`. sin(3π/2) = −1. `f = 3 × (−1) + 1 = −2`. The bottom.
5. t = 1: angle 2π. sin 2π = 0. `f = 1`. One full cycle is complete.

Fourth, why the samples at whole seconds hide the wave.

1. For a whole number n, the angle is `2πn`: n full turns.
2. `sin(2πn) = sin 0 = 0`. (Periodicity, n times.)
3. `f(n) = 3 × 0 + 1 = 1` for every whole n.
4. The samples 1, 1, 1, 1, … look like a constant, although the function moves between −2 and 4 in between.

Fifth, a second wave: `g(t) = −2 sin(4t) + 3`. Here A = −2, ω = 4, φ = 0, c = 3.

1. Amplitude `|A| = |−2| = 2`. (The amplitude is a size, so it is never negative.)
2. Center c = 3. Range `[3−2, 3+2] = [1,5]`.
3. Period `T = 2π/4 = π/2 ≈ 1.570796`.
4. The minus sign turns the graph upside down about the center line: where `2 sin(4t)+3` goes up first, g goes down first. Check at `t = π/8`: the angle is `4 × π/8 = π/2`, the sine is 1, and `g = −2 + 3 = 1`, the bottom of the range.

**In Python, line by line.** The first part is plain Python: one time value per pass of a loop. The second part uses **NumPy**, a library for arrays. An **array** holds many numbers of one type in a row, and an operation written once is applied to every entry. By convention NumPy is imported under the short name `np`.

<!-- run:017-11 -->
```python
import math
import numpy as np

def f(t):
    """f(t) = 3 sin(2 pi t) + 1, with t in seconds."""
    return 3 * math.sin(2 * math.pi * t) + 1

# Part 1: plain Python, one value at a time.
print("t      angle 2*pi*t   sin(angle)   f(t)")
for t in [0, 0.125, 0.25, 0.5, 0.75, 1.0]:
    angle = 2 * math.pi * t
    print(f"{t:<6} {angle:<14.6f} {math.sin(angle):<12.6f} {f(t):.6f}")

print("integer samples:", [round(f(t), 6) for t in [0, 1, 2, 3]])
print("period check, f(0.3) and f(1.3):", round(f(0.3), 6), round(f(1.3), 6))

# Part 2: NumPy, 1001 values at once.
t = np.linspace(0.0, 1.0, 1001)
values = 3 * np.sin(2 * np.pi * t) + 1
print("number of samples:", values.shape[0])
print("largest:", round(float(values.max()), 6), "at t =", round(float(t[values.argmax()]), 6))
print("smallest:", round(float(values.min()), 6), "at t =", round(float(t[values.argmin()]), 6))
print("amplitude from the samples:", round(float(values.max() - values.min()) / 2, 6))
print("center from the samples:   ", round(float(values.max() + values.min()) / 2, 6))
```
<!-- out:017-11 -->
```text
t      angle 2*pi*t   sin(angle)   f(t)
0      0.000000       0.000000     1.000000
0.125  0.785398       0.707107     3.121320
0.25   1.570796       1.000000     4.000000
0.5    3.141593       0.000000     1.000000
0.75   4.712389       -1.000000    -2.000000
1.0    6.283185       -0.000000    1.000000
integer samples: [1.0, 1.0, 1.0, 1.0]
period check, f(0.3) and f(1.3): 3.85317 3.85317
number of samples: 1001
largest: 4.0 at t = 0.25
smallest: -2.0 at t = 0.75
amplitude from the samples: 3.0
center from the samples:    1.0
```

- `def f(t):` defines the wave as a Python function of one input. The `return` line is the formula: multiply t by 2π, take the sine, multiply by 3, add 1. Say: "return three times the sine of two pi t, plus one".
- The loop prints one row per time. `angle` holds 2πt. The rows for t = 0, 0.25, 0.5, 0.75 and 1.0 match the hand values 1, 4, 1, −2, 1. The row for t = 0.125 is new: the angle is π/4, the sine is √2/2 ≈ 0.707107, and f is `3 × √2/2 + 1` ≈ 3.121320 (both printed to six decimal places).
- The row for t = 1.0 shows `-0.000000` for the sine: the float result is a tiny negative number, as in the unit-circle snippet.
- The "integer samples" line prints `[1.0, 1.0, 1.0, 1.0]`: the fourth hand calculation.
- The "period check" line prints the same value, 3.85317, for t = 0.3 and t = 1.3: one period apart.
- `t = np.linspace(0.0, 1.0, 1001)` makes an array of 1001 equally spaced times from 0 to 1, both ends included, so the spacing is 0.001. The name `t` now holds the array (the loop above no longer needs it). Say: "t is assigned linspace from zero to one with one thousand and one points".
- `values = 3 * np.sin(2 * np.pi * t) + 1` applies the formula to all 1001 times at once. `np.sin` takes the sine of every entry; `np.pi` is the same float as `math.pi`. `values` is an array of 1001 outputs.
- `values.shape[0]` is the number of entries, 1001.
- `values.max()` and `values.min()` are the largest and smallest entries: 4.0 and −2.0. `values.argmax()` is the index (the place in the array) of the largest entry, and `t[values.argmax()]` is the time at that place: 0.25. `float(...)` changes a NumPy number into a plain Python float so that it prints without extra text.
- The last two lines recover the amplitude 3.0 and the center 1.0 from the samples alone: half the height and the midpoint, as in step 4 of the first hand calculation.

**Picture.**

![The wave f of t equals three sine of two pi t plus one, drawn for t from zero to three seconds, with the center line at one, the top at four, the bottom at minus two, a vertical arrow for the amplitude three, a horizontal arrow for the period of one second, and four square markers at the whole seconds, all at height one.](../../figures/017_wave_parameters.png)

The horizontal axis is time t in seconds and the vertical axis is f(t). Look first at the dashed center line at height 1; the curve swings equally above and below it. The vertical double arrow from the center to the top is the amplitude, 3. The horizontal double arrow from one top to the next is the period, 1 second. Then look at the four square markers at t = 0, 1, 2, 3: all sit on the center line. The graph determines the amplitude |A|, center c and smallest positive period T. It does not determine a unique choice of all four constants: `−3 sin(2πt + π) + 1 = 3 sin(2πt) + 1`, because a half-turn negates sine. Adding 2π to φ also leaves every value unchanged.

To select one description of a nonconstant wave, choose A > 0, ω > 0 and `0 ≤ φ < 2π`. Then A is the amplitude and `ω = 2π/T`. At t = 0, the height gives `sin φ = (f(0)−c)/A`; whether the curve rises or falls distinguishes the two possible points of that height. At a maximum or minimum there is only one point. Here the curve crosses its center upwards at t = 0, so φ = 0, giving `(A, ω, φ, c) = (3, 2π, 0, 1)`. Samples taken once per period show none of the motion.

**Common mistake.** Putting a frequency in cycles per second where the formula needs ω in radians per second.

<!-- run:017-12 -->
```python
import math

# Intended: a wave that repeats once per second.
def wrong(t):
    return math.sin(1 * t)             # 1 was meant as "one cycle per second"

def right(t):
    return math.sin(2 * math.pi * 1 * t)   # omega = 2*pi*frequency

for t in [0.0, 0.25, 0.5, 1.0]:
    print(f"t = {t:<4}  wrong: {wrong(t):>9.6f}   right: {right(t):>9.6f}")

print("period of the wrong wave:", round(2 * math.pi / 1, 6), "seconds")
print("period of the right wave:", round(2 * math.pi / (2 * math.pi), 6), "seconds")
```
<!-- out:017-12 -->
```text
t = 0.0   wrong:  0.000000   right:  0.000000
t = 0.25  wrong:  0.247404   right:  1.000000
t = 0.5   wrong:  0.479426   right:  0.000000
t = 1.0   wrong:  0.841471   right: -0.000000
period of the wrong wave: 6.283185 seconds
period of the right wave: 1.0 seconds
```

The intended wave reaches its top at t = 0.25 and returns to 0 at t = 1. The wrong wave has reached only 0.247404 at t = 0.25 and is at 0.841471 at t = 1: it is far from finishing a cycle, because its period is 6.283185 seconds. How to notice the mistake: compute the period `2π/|ω|` from your code and compare it with the period you intended. The repair: `ω = 2π × frequency`. A frequency of 1 cycle per second is an angular frequency of 2π radians per second.

**Why a researcher cares.** Each column of the Transformer's positional table is a wave of this form along the position axis, with A = 1 and c = 0. In [`code/transformer.py`](../../../code/transformer.py), lines 234 and 235 compute `div`, the list of angular frequencies, one per pair of columns: `div[i] = 1/10000^(2i/D)`. Line 237 stores `sin(pos × div[i])`: phase 0. Line 238 stores `cos(pos × div[i])`, which is the same wave with phase π/2, because `sin(x + π/2) = cos x` (the addition formula with β = π/2). The period `2π/div[i]`, counted in positions, is what the tutorial calls the wavelength; for D = 4 it reports 6.2832 and 628.32 positions ([Wavelengths](../../../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md#wavelengths-from-2π-towards-100002π)). The sampling warning of this section applies directly, because positions are whole numbers. If an angular frequency were 2π radians per position, the sine column would be 0 at every position, as in the fourth hand calculation. More generally, at whole positions n the angular frequencies ω and ω + 2π give the same samples, because `(ω+2π)n = ωn + 2πn` differs from ωn by n full turns. So a design gains nothing from frequencies above 2π per position, and the largest one in the table is 1.

![Three panels for the positional table with D equal to four. First: the pair of columns zero and one for positions zero to seven, as eight points spread around the unit circle. Second: the pair of columns two and three for the same positions, as eight points packed near the top of the circle. Third: columns zero and two as waves along the position axis, one fast and one very slow.](../../figures/017_positional_pairs.png)

In the first two panels the horizontal axis is the sine column and the vertical axis is the cosine column of one pair, so each table row gives one dot per panel. Because the sine is on the horizontal axis, position 0 is at the top, (0,1), and the dots move clockwise. Check it with two steps in the first panel. Position 0 is the dot (sin 0, cos 0) = (0, 1), the top. Position 1 is (sin 1, cos 1) ≈ (0.8415, 0.5403): to the right of the top and lower. Position 2 is (sin 2, cos 2) ≈ (0.9093, −0.4161): further round, below the horizontal axis. Top, then right, then down is the clockwise direction. The reason: in this lesson's own picture the horizontal axis carries the cosine and the vertical axis the sine, and the point turns counterclockwise. Here the two axes are swapped, which is a mirror across the diagonal line through (0,0) and (1,1), and a mirror reverses the direction of turning. In the first panel one step of position turns the dot by 1 radian; the labels 0 to 7 show the order. In the second panel one step turns the dot by 0.01 radian, so the eight dots almost coincide. The third panel shows the same two sine columns against position: circles on the fast wave, squares on the slow one, with thin curves for the functions between whole positions. Conclude: the table is a set of points turning on circles at different speeds.

## Python calculation

Predict every output first, then run the block and explain its angle units. Python's `math.sin` and `math.cos` accept angles in radians. `math.asin` is arcsine: it accepts a ratio in [−1,1] and returns a principal angle in radians, as does `math.acos` for arccosine. `math.degrees` converts radians to degrees. `math.radians` converts degrees; `math.atan2(y,x)` finds a direction using both coordinate signs. The argument order is y then x, and the returned angle is in [−π,π]. See [Python trigonometric functions](https://docs.python.org/3.14/library/math.html#trigonometric-functions).

```python
import math

theta = math.radians(30)
print(round(theta, 6))
print(round(math.sin(theta), 6))
print(round(math.cos(theta), 6))
print(round(math.degrees(math.asin(0.5)), 6))
print(round(math.degrees(math.atan2(1, -1)), 6))
print(math.isclose(math.sin(theta)**2 + math.cos(theta)**2,
                   1.0, rel_tol=0.0, abs_tol=1e-12))
```

Expect `0.523599`, `0.5`, `0.866025`, `30.0`, `135.0`, `True`. `atan(1/−1)` alone would return −45 degrees and lose the quadrant. Floating-point π is approximate, so `math.sin(math.pi)` need not equal zero exactly. A finite numerical result from `math.tan(math.pi/2)` also does not make the exact mathematical tangent defined at π/2. Try zero as the input angle and predict the changed outputs before running again.

### Step by step: the six printed lines, predicted and then run

**Say it aloud.** Read `theta = math.radians(30)` as "theta is assigned math dot radians of thirty"; by meaning: "theta holds thirty degrees, converted to radians". Read `math.degrees(math.asin(0.5))` from the inside out: "the arc sine of zero point five, converted to degrees". Read `math.atan2(1, -1)` as "a tan two of one and minus one"; by meaning: "the direction angle of the point with vertical coordinate one and horizontal coordinate minus one". The order is y first, then x. Read `math.isclose(a, 1.0, rel_tol=0.0, abs_tol=1e-12)` as "is a within ten to the minus twelve of one".

**How to think about it.**

1. *What unit does each function expect and return?* `math.sin`, `math.cos`, `math.tan` expect radians and return a ratio. `math.asin`, `math.acos`, `math.atan`, `math.atan2` expect ratios or coordinates and return radians. `math.radians` expects degrees and returns radians. `math.degrees` expects radians and returns degrees. Before you run a line, name the unit of every input and output.
2. *Why two arctangent functions?* When x ≠ 0, the slope y/x is the same for the point (x,y) and for the opposite point (−x,−y): the two minus signs cancel in the division. `math.atan(y/x)` receives only the slope, so it cannot tell the two points apart, and it returns an angle in the right half of the plane. For a nonzero point, `math.atan2(y, x)` receives both coordinates, so it can return the correct angle in any quadrant, in [−π,π]. It also finds a direction when x = 0 and y ≠ 0: π/2 for y > 0 and −π/2 for y < 0. The origin (0,0) has no direction: `(0 cos θ, 0 sin θ) = (0,0)` for every θ. Python returns a value there by a software convention; it does not identify a geometric direction.
3. *Why `isclose` and not `==`?* Float results carry rounding error. Two calculations of the same exact number can differ in the last digit.
4. *What is it not saying?* A `True` from the last line checks the identity for one angle on one machine. It is a check of the program, not a proof of the identity. The proof is in the unit-circle part.

**By hand, every step.** Predict the six lines of the original block before running it.

1. `round(theta, 6)`: θ is 30 degrees in radians: `30 × π/180 = π/6`. `π/6 ≈ 3.14159265/6 = 0.523598775`. Rounded to six places: 0.523599.
2. `round(math.sin(theta), 6)`: `sin(π/6) = 1/2` from the table. Prints 0.5.
3. `round(math.cos(theta), 6)`: `cos(π/6) = √3/2 ≈ 1.7320508/2 = 0.8660254`. Rounded: 0.866025.
4. `math.degrees(math.asin(0.5))`: the principal angle with sine 1/2 is π/6, and π/6 radians is 30 degrees. Prints 30.0.
5. `math.degrees(math.atan2(1, -1))`: the point is x = −1, y = 1: left and up, quadrant II. Its related acute angle has opposite 1 and adjacent 1, so it is 45 degrees. In quadrant II the angle is `180 − 45 = 135` degrees. Prints 135.0.
6. The last line asks whether `sin² + cos²` is within 10⁻¹² of 1. By the identity it is. Prints `True`.

The suggested change, θ = 0: line 1 prints 0.0; line 2 prints 0.0 (sin 0 = 0); line 3 prints 1.0 (cos 0 = 1); lines 4 and 5 do not use θ, so they still print 30.0 and 135.0; line 6 prints `True` (0 + 1 = 1).

**In Python, line by line.** The first snippet is plain Python and prints the values that the rounding in the original block hides.

<!-- run:017-13 -->
```python
import math

theta = math.radians(30)
print("theta, unrounded:", theta)
print("pi / 6:          ", math.pi / 6)
print("sin, unrounded:  ", math.sin(theta))
print("cos, unrounded:  ", math.cos(theta))
print("sqrt(3) / 2:     ", math.sqrt(3) / 2)
print("asin(0.5) in radians:", math.asin(0.5), " in degrees:", math.degrees(math.asin(0.5)))

print("point      y/x    atan(y/x)   atan2(y, x)")
for x, y in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
    one_argument = math.degrees(math.atan(y / x))
    two_arguments = math.degrees(math.atan2(y, x))
    print(f"({x:>2},{y:>2})  {y / x:>5.1f}  {one_argument:>9.1f}  {two_arguments:>11.1f}")

total = math.sin(theta) ** 2 + math.cos(theta) ** 2
print("sin^2 + cos^2, unrounded:", total)
print("equal to 1.0 with ==:", total == 1.0)
print("close to 1.0:", math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12))
print("math.sin(math.pi):", math.sin(math.pi))
```
<!-- out:017-13 -->
```text
theta, unrounded: 0.5235987755982988
pi / 6:           0.5235987755982988
sin, unrounded:   0.49999999999999994
cos, unrounded:   0.8660254037844387
sqrt(3) / 2:      0.8660254037844386
asin(0.5) in radians: 0.5235987755982989  in degrees: 30.000000000000004
point      y/x    atan(y/x)   atan2(y, x)
( 1, 1)    1.0       45.0         45.0
(-1, 1)   -1.0      -45.0        135.0
(-1,-1)    1.0       45.0       -135.0
( 1,-1)   -1.0      -45.0        -45.0
sin^2 + cos^2, unrounded: 1.0
equal to 1.0 with ==: True
close to 1.0: True
math.sin(math.pi): 1.2246467991473532e-16
```

- `theta = math.radians(30)` holds 0.5235987755982988, the same float as `math.pi / 6`.
- `math.sin(theta)` prints `0.49999999999999994`, not 0.5. The error is in the 17th digit. The original block rounds to six places, which hides it. This is why exact comparisons of floats fail.
- `math.cos(theta)` and `math.sqrt(3) / 2` differ in the last digit: `...4387` and `...4386`. Both are approximations of √3/2.
- `math.degrees(math.asin(0.5))` prints `30.000000000000004`.
- The loop visits one point in each quadrant: (1,1) in I, (−1,1) in II, (−1,−1) in III, (1,−1) in IV. `y / x` is the slope. `one_argument` is the angle from `atan` of the slope; `two_arguments` is the angle from `atan2`.
- In the printed table, the points (1,1) and (−1,−1) have the same slope 1.0, and `atan` gives 45.0 for both. `atan2` gives 45.0 and −135.0. The points (−1,1) and (1,−1) have the same slope −1.0, and `atan` gives −45.0 for both. `atan2` gives 135.0 and −45.0. `atan` is right in quadrants I and IV only.
- `total` holds the sum of squares. Here it prints exactly `1.0` and `==` gives `True`. Write `s = math.sin(theta)` and `c = math.cos(theta)`. Exact fraction arithmetic on the already rounded products gives `Fraction(s*s) + Fraction(c*c) = 1 + 1/18014398509481984`. The final float addition rounds this slightly larger value to `1.0`; the sine and cosine errors did not cancel exactly. Do not rely on exact equality; `isclose` states the tolerance you accept.
- `math.sin(math.pi)` prints `1.2246467991473532e-16`: small, and not zero.

The second snippet does the same work with NumPy, on five angles at once.

<!-- run:017-14 -->
```python
import math
import numpy as np

degrees = np.array([0.0, 30.0, 45.0, 60.0, 90.0])
theta = np.deg2rad(degrees)
print("theta:", np.round(theta, 6))
print("sin:  ", np.round(np.sin(theta), 6))
print("cos:  ", np.round(np.cos(theta), 6))
print("sin^2 + cos^2:", np.round(np.sin(theta) ** 2 + np.cos(theta) ** 2, 12))

plain = [round(math.sin(math.radians(d)), 6) for d in [0.0, 30.0, 45.0, 60.0, 90.0]]
print("plain Python:", plain)
print("arctan2 of (1, -1):", round(float(np.rad2deg(np.arctan2(1.0, -1.0))), 1))
```
<!-- out:017-14 -->
```text
theta: [0.       0.523599 0.785398 1.047198 1.570796]
sin:   [0.       0.5      0.707107 0.866025 1.      ]
cos:   [1.       0.866025 0.707107 0.5      0.      ]
sin^2 + cos^2: [1. 1. 1. 1. 1.]
plain Python: [0.0, 0.5, 0.707107, 0.866025, 1.0]
arctan2 of (1, -1): 135.0
```

- `degrees = np.array([...])` makes an array of five floats.
- `theta = np.deg2rad(degrees)` converts every entry to radians. It is the array form of `math.radians`. `theta` holds five angles: 0, π/6, π/4, π/3, π/2.
- `np.sin(theta)` and `np.cos(theta)` take the sine and cosine of every entry; like `math.sin`, they expect radians. `np.round(..., 6)` rounds every entry. The two printed rows are the table of exact values as decimals. NumPy prints arrays in square brackets with spaces, not commas.
- `np.sin(theta) ** 2 + np.cos(theta) ** 2` squares entry by entry and adds entry by entry; rounded to 12 places the result is five ones.
- `plain` builds the same sines with a plain Python list comprehension and `math`. The two approaches agree. Use `math` for single numbers and NumPy for arrays.
- `np.arctan2(1.0, -1.0)` is NumPy's `atan2`, with the same argument order, y then x. It returns radians: 3π/4 ≈ 2.356194. `np.rad2deg(...)` is the array form of `math.degrees`; it converts that angle to degrees, `(3π/4) × (180/π) = 135`, and the line prints 135.0.

**Common mistake.** Three slips that produce a wrong number and no error message.

<!-- run:017-15 -->
```python
import math

x, y = -1, 1          # a point up and to the left: quadrant II
print("atan2(y, x), correct order:", round(math.degrees(math.atan2(y, x)), 1))
print("atan2(x, y), swapped:      ", round(math.degrees(math.atan2(x, y)), 1))

print("math.sin(30)               :", round(math.sin(30), 6))
print("math.sin(math.radians(30)) :", round(math.sin(math.radians(30)), 6))

print("math.sin(math.pi) == 0     :", math.sin(math.pi) == 0)
print("with a tolerance           :", math.isclose(math.sin(math.pi), 0.0, abs_tol=1e-12))
```
<!-- out:017-15 -->
```text
atan2(y, x), correct order: 135.0
atan2(x, y), swapped:       -45.0
math.sin(30)               : -0.988032
math.sin(math.radians(30)) : 0.5
math.sin(math.pi) == 0     : False
with a tolerance           : True
```

Swapping the arguments of `atan2` turns 135.0 degrees into −45.0 degrees: the point moves to the opposite quadrant. How to notice: test with a point whose quadrant you know, as here. `math.sin(30)` gives −0.988032, because 30 radians is not 30 degrees; a negative sine for a small positive angle is the warning sign. `math.sin(math.pi) == 0` is `False`; compare with a tolerance. Note that `math.isclose(value, 0.0)` with the default settings would also be `False`: the default tolerance is relative, and nothing except 0 is relatively close to 0. That is why the line passes `abs_tol`.

## Mental model

An angle picks a position on a unit circle; its coordinates encode direction. Right-triangle ratios are the acute-angle portion of that same construction. A rotating point projects a wave onto either axis. The circle picture does not justify ignoring units, tangent's exclusions, or the multiple angles sharing one coordinate.

## Speaking the language

Say “theta radians,” “sine of theta,” “cosine squared theta,” “principal arcsine,” “period,” “amplitude,” and “phase.” Read `sin² θ+cos² θ=1` as “the square of sine theta plus the square of cosine theta equals one.” Explain its meaning as the unit-radius constraint, not just a memorized identity.

## Translation practice

“The vertical component of a displacement of length five at angle θ” becomes `5sin θ`, or Python `5 * math.sin(theta)` with theta in radians. Repair “arcsine is one over sine”: one reverses a restricted function, the other takes a reciprocal. Repair “a 90-degree angle is 90 radians”: the radian value is π/2.

## Exercises

1. Convert 150 degrees to radians and 3π/4 radians to degrees.
2. Find sine, cosine, and tangent of the angle opposite leg five in a 5–12–13 triangle.
3. Find the exact sine and cosine of 7π/6 using the unit circle.
4. Solve `cos θ=−1/2` on `[0,2π)`. Then describe all real solutions.
5. State the amplitude, center, range, and period of `−2sin(4t)+3` for real t.
6. Derive `cos(2θ)=1−2sin² θ` from the two identities already proved.
7. Explain why `arcsin(sin(5π/6))` is π/6 rather than 5π/6.
8. A point has coordinates (−3,−3). Which quadrant contains its direction? Explain what `atan(y/x)` loses and how `atan2` preserves it.
9. Translate “one full cycle per two seconds with amplitude four and center zero” into a sine function with zero phase and then into Python.

## Worked solutions

1. `150π/180=5π/6`; `(3π/4)(180/π)=135` degrees.
2. Sine 5/13, cosine 12/13, tangent 5/12. The hypotenuse is 13.
3. Angle π+π/6 lies in the third quadrant, so sine −1/2 and cosine −√3/2.
4. `2π/3` and `4π/3`. All real solutions are either angle plus `2kπ`, k an integer. The principal arccosine gives only the first.
5. Amplitude two, center three, range [1,5], period `2π/4=π/2`. The negative sign changes orientation, not amplitude's nonnegative size.
6. `cos(2θ)=cos² θ−sin² θ`; replace cos² θ by `1−sin² θ`, giving `1−2sin² θ`.
7. The inner sine is 1/2. Arcsine returns the matching angle in `[−π/2,π/2]`, which is π/6; 5π/6 is outside that interval.
8. Third quadrant. The ratio y/x=1 also occurs in the first quadrant, so arctangent alone returns π/4. `atan2(−3,−3)` uses both signs, returning −3π/4, equivalent in direction to 5π/4.
9. Period two means ω=π radians per second. Use `f(t)=4sin(πt)` or Python `4 * math.sin(math.pi * t)`. For t=1/2, output is four; for t=1 it is mathematically zero.

## Checkpoint

Explain why the two components `(r cos θ,r sin θ)` have length |r| for real r, using the squared identity. For a length r≥0 the length equals r. Then solve `sin θ=0` over all real θ: θ=kπ for integers k. Distinguish these infinitely many solutions from the single principal value `arcsin(0)=0`.

[Previous lesson](016_geometry_distance_and_similarity.md) · [Next lesson](018_complex_numbers_and_rotations.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Ask these, in this order, whenever an angle, a sine or a cosine appears in a formula, a paper or a line of code.

1. **Unit.** Is this angle in radians or in degrees? Which unit does the function I am about to call expect?
2. **Object.** Is this symbol an angle (an input of sine) or a ratio or coordinate (an output of sine)? Arcsine takes a ratio and returns an angle; mixing the two roles is the most common error.
3. **Point.** Where is the point on the unit circle? Which quadrant, and so which signs?
4. **Domain.** Is any division by a cosine hidden here (a tangent)? Is arcsine or arccosine given an input outside [−1,1]? Arctangent accepts every real input; for example, `math.atan(2)` gives approximately 1.107149 radians. For a direction from `atan2`, is the point nonzero?
5. **How many answers.** Am I evaluating an inverse trigonometric function (one principal angle) or finding an equation's solution set (usually two angles per turn for sine or cosine at an interior value, plus full turns)? A function can also return the whole solution set as one output.
6. **Period.** What is the angular frequency, and so what is the period `2π/|ω|`? At what spacing is the wave sampled, and can the samples show the oscillation?
7. **Identity or coincidence.** Is the equality I am using true for every angle (an identity with a proof), or did I only see it hold at a few inputs?
8. **Floats.** Where the exact answer is 0 or 1, what will the float be, and am I comparing with a tolerance?

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- [`code/transformer.py`](../../../code/transformer.py), class `PositionalEncoding`, lines 225 to 243. Line 232 builds the positions 0, 1, 2, … as a column. Lines 234 and 235 build `div`, the angular frequencies `1/10000^(2i/D)`. Line 237, `pe[:, 0::2] = torch.sin(pos * div)`, fills the even columns with sines, and line 238, `pe[:, 1::2] = torch.cos(pos * div)`, fills the odd columns with cosines of the same angles. The angles are in radians.
- The tutorial reads those lines one at a time in [L1.10 Building the table: lines 232 to 238](../../../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md#l110-building-the-table-lines-232-to-238). Its part [One row by hand](../../../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md#one-row-by-hand) computes row 3 of a table with D = 4, to six decimal places: sin(3) ≈ 0.141120, cos(3) ≈ −0.989992, sin(0.03) ≈ 0.029996, cos(0.03) ≈ 0.999550. You can now check the signs of the first two without a calculator: 3 radians is between π/2 and π, quadrant II, so the sine is positive and the cosine is negative.
- The angle addition formulas are the whole content of the tutorial's [PE(pos + k) is a linear function of PE(pos)](../../../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md#pepos--k-is-a-linear-function-of-pepos). The paper's own text is explained in [the paper explainer](../../../paper/explainers/attention_is_all_you_need_1706.03762.md).
- [`code/07_modern_blocks.py`](../../../code/07_modern_blocks.py), function `rope`, lines 60 to 70. Lines 68 and 69 are `out[..., 0::2] = x1 * cos - x2 * sin` and `out[..., 1::2] = x1 * sin + x2 * cos`: the rotation formula of this lesson, `(x cos α − y sin α, x sin α + y cos α)`, applied to every pair of entries with the angle `position × theta`. [Chapter 17, section 17.4](../../../tutorial/17_linear_algebra_deeper.md#174-orthogonal-matrices-rotations-and-why-rope-works) proves why that helps attention; it needs matrices and dot products, which lessons 021 to 023 teach. Lesson 018 gives the same rotation as one multiplication of complex numbers.

### A small investigation

**Question.** The paper says that the row for position pos + k is a linear function of the row for position pos. Does a float64 NumPy reconstruction of that formula agree with the angle addition formulas at the tested positions? For the chosen shift, would adding a fixed list of numbers do the same job?

**Prediction, written before running.** For each pair of columns the row holds `(sin a, cos a)`. The angle addition formulas give `(sin(a+b), cos(a+b))` from that pair and the angle `b = k × div[i]`, with no knowledge of pos. So the predicted row should equal the stored row for every tested start position, up to float rounding. For this table and k = 3, I predict that adding one fixed list will fail the control criterion below.

**Method.** Rebuild the positional-encoding formula with NumPy float64 numbers, which use 64 bits per value. The repository's PyTorch class in lines 232 to 238 uses float32 numbers by default, which use 32 bits and have less precision. This experiment does not measure the rounding error of that implementation. Take k = 3. For each start position p from 0 to 12, predict row p + 3 from row p with the two formulas and record the largest difference from the stored row. As a control, add the fixed list `row 3 − row 0` to each row and record the largest difference.

**Criterion, decided before running.** This float64 check passes if the largest difference of the rotation prediction is below 10⁻¹² over all 13 start positions. The control fails the chosen approximation criterion if its largest difference is above 0.1. These tolerances belong to this experiment.

<!-- run:017-16 -->
```python
import math
import numpy as np

# Float64 NumPy reconstruction of the formula in code/transformer.py lines 232 to 238.
max_len, d_model = 16, 4
pos = np.arange(max_len, dtype=np.float64).reshape(max_len, 1)             # shape (16, 1)
div = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))    # shape (2,)
pe = np.zeros((max_len, d_model))
pe[:, 0::2] = np.sin(pos * div)
pe[:, 1::2] = np.cos(pos * div)

print("div (the angular frequencies):", div)
print("row 3:", np.round(pe[3], 6))
print("sum of squares of every row is close to D/2 = 2:", bool(np.allclose((pe ** 2).sum(axis=1), d_model / 2)))

def shift_by_formula(row, k):
    """Predict the row k positions later from this row alone, with the angle addition formulas."""
    out = np.zeros_like(row)
    for i in range(len(row) // 2):
        s, c = row[2 * i], row[2 * i + 1]          # sin and cos of the angle a = pos * div[i]
        b = k * div[i]                             # the extra angle
        out[2 * i] = s * math.cos(b) + c * math.sin(b)        # sin(a + b)
        out[2 * i + 1] = c * math.cos(b) - s * math.sin(b)    # cos(a + b)
    return out

k = 3
print("row 0 shifted by 3:", np.round(shift_by_formula(pe[0], k), 6))
worst = 0.0
for p in range(max_len - k):
    worst = max(worst, float(np.abs(shift_by_formula(pe[p], k) - pe[p + k]).max()))
print("positions tested:", max_len - k)
print("largest difference between prediction and table is below 1e-12:", worst < 1e-12)
print("largest difference in this float64 check is below 1e-15:", worst < 1e-15)

# Control: try to shift by ADDING one fixed vector, the one that works for position 0.
fixed = pe[k] - pe[0]
control = 0.0
for p in range(max_len - k):
    control = max(control, float(np.abs((pe[p] + fixed) - pe[p + k]).max()))
print("control, adding a fixed vector: largest difference", round(control, 6))
```
<!-- out:017-16 -->
```text
div (the angular frequencies): [1.   0.01]
row 3: [ 0.14112  -0.989992  0.029996  0.99955 ]
sum of squares of every row is close to D/2 = 2: True
row 0 shifted by 3: [ 0.14112  -0.989992  0.029996  0.99955 ]
positions tested: 13
largest difference between prediction and table is below 1e-12: True
largest difference in this float64 check is below 1e-15: True
control, adding a fixed vector: largest difference 3.940155
```

How to read the new lines. `np.arange(max_len, dtype=np.float64)` makes the array 0.0, 1.0, …, 15.0, and `.reshape(max_len, 1)` arranges it as 16 rows and 1 column. `np.arange(0, d_model, 2)` is the array 0, 2: twice the pair index. Multiplying by `-math.log(10000.0) / d_model` and applying `np.exp` gives `10000^(−2i/D)`, by the rules of lesson 014; the result is `[1.0, 0.01]`. `pos * div` multiplies a 16-by-1 array by a 2-entry array; NumPy forms all 16 × 2 products (the tutorial explains this rule, called broadcasting, where it reads code lines 237 to 238). `pe = np.zeros((max_len, d_model))` makes a 16-by-4 array full of zeros, to be filled. `pe[:, 0::2]` means "all rows, columns 0, 2, …" and `pe[:, 1::2]` means "all rows, columns 1, 3, …". `(pe ** 2).sum(axis=1)` adds the squares along each row, giving one number per row. `np.allclose(a, b)` is the array form of `math.isclose`: it returns one `True` only if every entry of `a` is close to the matching entry of `b` (with NumPy's defaults, relative tolerance `rtol=1e-05` and absolute tolerance `atol=1e-08`). `bool(...)` turns a value into a plain Python `True` or `False`. In NumPy 2.5 `np.allclose` already returns a plain Python `bool`, so here `bool(...)` changes nothing; it is a guard, because related functions such as `np.isclose` return NumPy's own true-or-false type, which `print` shows as `True` on its own but as `np.True_` inside a list. In `shift_by_formula`, `np.zeros_like(row)` makes an array of zeros with the same length and type as `row`, to hold the prediction. `len(row) // 2` is the number of pairs: `//` is **floor division**, division that keeps only the whole-number part, so `4 // 2` is 2 (and `5 // 2` would also be 2). `range(2)` then gives the pair numbers i = 0 and 1. `s` and `c` are the stored sine and cosine of pair i, and the two assignments are the two addition formulas with the pair in the table's order (sine first). In the loop over p, `shift_by_formula(pe[p], k) - pe[p + k]` is the array of four differences between prediction and stored row; `np.abs(...)` takes the absolute value of each entry, `.max()` picks the largest of the four, and `float(...)` makes it a plain Python number. `worst = max(worst, ...)` keeps the largest difference seen over all start positions. The control loop does the same with `pe[p] + fixed` as the prediction.

**Result.** Row 3 prints as `[0.14112, −0.989992, 0.029996, 0.99955]`, rounded to six decimal places, and row 0 shifted by 3 prints the same values. Over the 13 start positions the largest difference between the rotation prediction and the stored NumPy row is below 10⁻¹², so this float64 criterion is met. The next line shows that the difference is also below 10⁻¹⁵ in this run. (To see the number itself, add `print(worst)` at the end of the snippet.) Neither threshold is a measured bound for the repository's float32 table. The control's largest difference rounds to 3.940155, far above 0.1: adding this fixed list fails on the tested rows. The sum-of-squares line checks closeness to 2 = D/2 with `np.allclose`; the exact equality belongs to the mathematical formula.

**What would have changed my mind.** A largest difference near 10⁻³ or more for the rotation prediction would fail the criterion. I would check the column order, frequencies and numerical precision before assigning a cause. A small control difference would show only that fixed addition approximates this shift at the tested positions and tolerance. It would not establish straight-line motion. For example, let `row(p) = (sin(2πp/3), cos(2πp/3))`. A shift of 3 completes a full turn, so `row(p+3) = row(p)` and the fixed list is (0,0). Yet rows 0, 1 and 2 are `(0,1)`, `(√3/2,−1/2)` and `(−√3/2,−1/2)`: the latter two lie on the horizontal line y = −1/2 and the first does not. Zero control error is possible for points that do not lie on one line. **What this does not show:** the run checks a finite float64 reconstruction. The angle addition argument establishes the exact identity for every position. The run measures neither the repository's float32 rounding error nor whether a trained model uses the identity; the paper states the latter as a hypothesis, and the tutorial's section L1.12 measures what the positions buy in a small experiment.

### Say it in one minute

"The size of an angle in radians is arc length divided by radius; its sign gives the turn direction. A full turn is two pi and the ratio has no unit. Turn by theta from the point one, zero on the unit circle: the horizontal coordinate of where you stop is the cosine and the vertical coordinate is the sine. Because that point is at distance one from the origin, cosine squared plus sine squared is one. Right-triangle ratios are the same thing for acute angles, strictly between zero and a quarter turn, and two special triangles give the exact values at thirty, forty-five and sixty degrees. A rotation by alpha sends the point x, y to x cos alpha minus y sine alpha, x sine alpha plus y cos alpha; applying it to a point already at angle beta gives the two angle addition formulas. Sine is not one-to-one, so arcsine returns one principal angle between minus pi over two and pi over two, while an equation such as sine theta equals one half has two solutions per turn. For nonzero A and omega, a wave A sine of omega t plus phi, plus c has amplitude absolute A, center c and smallest positive period two pi over absolute omega. In a Transformer's positional table every pair of columns is a sine and a cosine of position times a frequency: a point turning on the unit circle. Moving k positions rotates each pair by a fixed angle, and that is the angle addition formula."

## More practice, fully worked

Work each problem on paper before you read its solution. The problems go from routine to hard.

**Problem 1 (by hand, routine).** Convert 210 degrees to radians. Convert 5π/3 radians to degrees. Find the arc length for a turn of 210 degrees on a circle of radius 2 centimetres.

*Solution.*

1. `210 degrees = 210 × π/180 radians`. (One degree is π/180 radians.)
2. `210/180 = 7/6`. (Divide top and bottom by 30.)
3. `210 degrees = 7π/6 radians ≈ 3.665191`.
4. `5π/3 radians = (5π/3) × (180/π) degrees`. (One radian is 180/π degrees.)
5. `= (5 × 180)/3 = 900/3 = 300 degrees`. (π cancels; multiply; divide.)
6. Arc length: `s = rθ` with θ in radians. `s = 2 × 7π/6 = 14π/6 = 7π/3` centimetres.
7. With π ≈ 3.14159265: `7π/3 ≈ 7 × 3.14159265/3 = 21.99114855/3 = 7.33038285 ≈ 7.330383` centimetres (rounded to six decimal places).
8. Check by fractions of a turn: 210/360 = 7/12 of the circumference `2π × 2 = 4π`. `7/12 × 4π = 28π/12 = 7π/3`. The routes agree. Check for size: the full circumference is about 12.57 cm, and 7.33 cm is a little more than half of it, as a turn of 210 degrees should be.

**Problem 2 (by hand).** Find the exact sine, cosine and tangent of 4π/3 and of −π/4.

*Solution for 4π/3.*

1. `4π/3 = π + π/3`. (3π/3 + π/3.) The turn goes π/3 past a half turn: quadrant III.
2. Half-turn rule: `sin(θ+π) = −sin θ`, `cos(θ+π) = −cos θ`, with θ = π/3.
3. `sin(4π/3) = −sin(π/3) = −√3/2`. `cos(4π/3) = −cos(π/3) = −1/2`.
4. `tan(4π/3) = (−√3/2)/(−1/2) = (√3/2) × (2/1) = √3`. (Negative over negative is positive; divide by multiplying by the reciprocal.) This also follows from the tangent's period π: `tan(π/3 + π) = tan(π/3) = √3`.
5. Check: quadrant III has both coordinates negative. `3/4 + 1/4 = 1`.

*Solution for −π/4.*

1. Even and odd rules: `cos(−θ) = cos θ`, `sin(−θ) = −sin θ`, with θ = π/4.
2. `cos(−π/4) = √2/2`. `sin(−π/4) = −√2/2`.
3. `tan(−π/4) = (−√2/2)/(√2/2) = −1`.
4. Check: a clockwise turn of 45 degrees ends in quadrant IV: cosine positive, sine negative. `2/4 + 2/4 = 1`.

**Problem 3 (find and repair the error).** A student writes: "Solve `sin θ = −1/2` for `0 ≤ θ < 2π`. My calculator gives `arcsin(−1/2) = −π/6`. So the solution is θ = −π/6." Find every error and give the correct solution set.

*Solution.* There are two errors.

1. −π/6 is not in the interval `[0, 2π)`: it is negative. The calculator returned the principal angle, which lies in `[−π/2, π/2]`, a different interval from the one asked for.
2. The student gave one angle. A height strictly between −1 and 1 is reached at two points of the circle per turn.

Repair, step by step:

1. The height −1/2 is negative: quadrant III or IV.
2. The related acute angle has sine 1/2: it is π/6.
3. Quadrant III: π/6 past the half turn. `θ = π + π/6 = 7π/6`.
4. Quadrant IV: π/6 short of the full turn. `θ = 2π − π/6 = 12π/6 − π/6 = 11π/6`.
5. Solution set: {7π/6, 11π/6}.
6. Check with the recipe of the inverse-function part: `arcsin(u) + 2kπ` with k = 1 gives `−π/6 + 2π = 11π/6`; `π − arcsin(u)` gives `π + π/6 = 7π/6`. The snippet in Problem 4 prints these as 1.166667π and 1.833333π.

**Problem 4 (coding).** Write a function `solve_sine(u)` that returns every angle in `[0, 2π)` whose sine is u. Test it for u = 0.5, −0.5, 1, 0 and 2. Then confirm the hand value `sin(75 degrees) = (√6+√2)/4`.

*Solution.* The function follows the recipe: the principal angle and its mirror angle, each moved into `[0, 2π)`.

<!-- run:017-17 -->
```python
import math

def solve_sine(u):
    """All angles theta in [0, 2*pi) with sin(theta) = u, as a sorted list. u must be in [-1, 1]."""
    if not -1.0 <= u <= 1.0:
        return []
    principal = math.asin(u)                     # in [-pi/2, pi/2]
    candidates = [principal, math.pi - principal]
    two_pi = 2 * math.pi
    reduced = [c % two_pi for c in candidates]   # move each angle into [0, 2*pi)
    unique = []
    for angle in sorted(reduced):
        if not unique or not math.isclose(angle, unique[-1], abs_tol=1e-12):
            unique.append(angle)
    return unique

for u in [0.5, -0.5, 1.0, 0.0, 2.0]:
    angles = solve_sine(u)
    as_multiples = [round(a / math.pi, 6) for a in angles]
    checks = [round(math.sin(a), 6) for a in angles]
    print(f"u = {u:>4}: angles / pi = {as_multiples}, sines = {checks}")

exact = (math.sqrt(6) + math.sqrt(2)) / 4
print("sin(75 degrees):", round(math.sin(math.radians(75)), 6), " (sqrt(6)+sqrt(2))/4:", round(exact, 6))
```
<!-- out:017-17 -->
```text
u =  0.5: angles / pi = [0.166667, 0.833333], sines = [0.5, 0.5]
u = -0.5: angles / pi = [1.166667, 1.833333], sines = [-0.5, -0.5]
u =  1.0: angles / pi = [0.5], sines = [1.0]
u =  0.0: angles / pi = [0.0, 1.0], sines = [0.0, 0.0]
u =  2.0: angles / pi = [], sines = []
sin(75 degrees): 0.965926  (sqrt(6)+sqrt(2))/4: 0.965926
```

Line by line:

- `if not -1.0 <= u <= 1.0: return []` handles the inputs with no solution first: outside the range of sine the answer is the empty list.
- `principal = math.asin(u)` is the principal angle. `candidates` holds it and the mirror angle `π − principal`.
- `c % two_pi` is the remainder after removing whole multiples of 2π. For a negative angle such as −π/6, Python's `%` with a positive right side returns a result in `[0, 2π)`: here 11π/6. This is "add full turns until the angle is in the interval". One float caveat: for a negative angle very close to 0 the exact answer is a hair below 2π, and rounding it to a float can give 2π itself. For example `(-1e-17) % (2 * math.pi) == 2 * math.pi` is `True`. The Python reference warns about this in a footnote to the `%` operator. The function therefore answers correctly for the five test values, but for an input such as u = −10⁻¹⁷ its list would be [π, 2π] (as floats), and 2π is outside `[0, 2π)` and is the same point as 0.
- The loop removes a duplicate: for u = 1 the principal angle and its mirror are both π/2, and the list must contain π/2 once. `not unique` is true when the list is still empty. `unique[-1]` is the last item of the list.
- Output: for 0.5 the angles are π/6 and 5π/6 (0.166667π and 0.833333π); for −0.5 they are 7π/6 and 11π/6; for 1 the single angle π/2; for 0 the angles 0 and π; for 2 no angle. Each sine printed beside them equals u.
- The last line confirms the hand calculation of the angle-addition part: both values print 0.965926.

**Problem 5 (explain aloud).** Explain to a colleague, in under a minute and without notes, why `cos² θ + sin² θ = 1` for every θ, and why the point `(r cos θ, r sin θ)` is at distance |r| from the origin for every real r.

*Model answer.* "Cosine theta and sine theta are defined as the two coordinates of the point you reach by turning theta from one, zero on the circle of radius one. Every point of that circle is at distance one from the origin, and distance is the square root of the sum of the squared coordinates. So the sum of the squares is one squared, which is one. Nothing about theta was used except that the point is on the circle, so it holds for every theta. For the second claim, square the coordinates and add: r squared cos squared theta plus r squared sine squared theta. Factor out r squared: r squared times the sum, and the sum is one. So the squared distance is r squared, and the distance is its nonnegative square root, which is the absolute value of r, because r itself may be negative." What makes this a good answer: it names the definition used, says where the hypothesis "radius one" enters, and handles the sign of r.

**Problem 6 (derivation).** Derive formulas for `cos(α−β)` and `sin(α−β)` from the addition formulas. Use the first to find the exact value of cos(15 degrees).

*Solution.*

1. `α − β = α + (−β)`. (Subtraction is addition of the opposite.)
2. `cos(α + (−β)) = cos α cos(−β) − sin α sin(−β)`. (Addition formula for cosine with −β in place of β; the formula holds for every real second angle.)
3. `cos(−β) = cos β` and `sin(−β) = −sin β`. (Even and odd rules.)
4. `cos(α−β) = cos α cos β − sin α × (−sin β) = cos α cos β + sin α sin β`. (Substitute; minus times minus is plus.)
5. `sin(α + (−β)) = sin α cos(−β) + cos α sin(−β)`. (Addition formula for sine.)
6. `sin(α−β) = sin α cos β − cos α sin β`. (Substitute step 3.)
7. 15 degrees is 45 − 30: `cos(π/4 − π/6) = cos(π/4)cos(π/6) + sin(π/4)sin(π/6)`.
8. `= (√2/2)(√3/2) + (√2/2)(1/2) = √6/4 + √2/4 = (√6+√2)/4 ≈ 0.965926`.
9. Check by a different route: 15 and 75 degrees are the two acute angles of one right triangle, so the cosine of one is the sine of the other (adjacent and opposite swap). Problem 4 printed 0.965926 for sin(75 degrees), rounded to six decimal places. The routes agree. Check of the formula at α = β: `cos 0 = cos² α + sin² α = 1`. Correct.

**Problem 7 (connects to machine learning; coding).** Reconstruct the positional-encoding formula of `code/transformer.py` in NumPy float64 with D = 4 and 64 positions, as in the investigation. (a) Compare row 0 with row 44, pair by pair. Why is the first pair nearly equal? (b) For two rows p and q, add the products of matching entries (first times first, plus second times second, and so on; lesson 022 will name this sum the dot product). Show by hand that the exact formula depends only on the offset p − q, and check the numerical agreement.

*Solution, part (a).* In the first pair the angle is the position, in radians. `44/(2π) ≈ 7.0028` (four decimal places; the exact value is irrational): 44 radians is 7 full turns plus about 0.0028 of a turn. By periodicity the point is almost back at the point for angle 0. In the second pair the angle is `44 × 0.01 = 0.44` radians, far from a full turn, so that pair differs by a large amount. The slow pair tells apart two positions that the fast pair confuses.

*Solution, part (b), by hand.* For one pair with angular frequency ω, row p holds `(sin ωp, cos ωp)` and row q holds `(sin ωq, cos ωq)`.

1. The sum of products for that pair is `sin ωp sin ωq + cos ωp cos ωq`.
2. By step 4 of Problem 6, read from right to left, `cos α cos β + sin α sin β = cos(α−β)`, with α = ωp and β = ωq.
3. So the pair contributes `cos(ωp − ωq) = cos(ω(p−q))`. (Factor out ω.)
4. Adding over the pairs: the sum of products of rows p and q is the sum over the pairs of `cos(ω_i (p−q))`. It contains p and q only through p − q.
5. For p = q every term is cos 0 = 1, and the sum is the number of pairs, D/2. This is the sum of squares of a row again.

<!-- run:017-18 -->
```python
import math
import numpy as np

max_len, d_model = 64, 4
pos = np.arange(max_len, dtype=np.float64).reshape(max_len, 1)
div = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
pe = np.zeros((max_len, d_model))
pe[:, 0::2] = np.sin(pos * div)
pe[:, 1::2] = np.cos(pos * div)

print("44 radians in full turns:", round(44 / (2 * math.pi), 4))
print("row 0 :", np.round(pe[0], 4))
print("row 44:", np.round(pe[44], 4))
print("pair 0 difference:", round(float(np.abs(pe[44, 0:2] - pe[0, 0:2]).max()), 4))
print("pair 1 difference:", round(float(np.abs(pe[44, 2:4] - pe[0, 2:4]).max()), 4))

def product_sum(p, q):
    """Sum of the products of matching entries of rows p and q."""
    return float((pe[p] * pe[q]).sum())

def by_formula(offset):
    return sum(math.cos(w * offset) for w in div)

for p, q in [(5, 2), (20, 17), (63, 60), (10, 10), (30, 0)]:
    print(f"rows {p:>2} and {q:>2}: sum of products {product_sum(p, q):.6f}   formula for offset {p - q:>2}: {by_formula(p - q):.6f}")
```
<!-- out:017-18 -->
```text
44 radians in full turns: 7.0028
row 0 : [0. 1. 0. 1.]
row 44: [0.0177 0.9998 0.4259 0.9048]
pair 0 difference: 0.0177
pair 1 difference: 0.4259
rows  5 and  2: sum of products 0.009558   formula for offset  3: 0.009558
rows 20 and 17: sum of products 0.009558   formula for offset  3: 0.009558
rows 63 and 60: sum of products 0.009558   formula for offset  3: 0.009558
rows 10 and 10: sum of products 2.000000   formula for offset  0: 2.000000
rows 30 and  0: sum of products 1.109588   formula for offset 30: 1.109588
```

Reading the output. Row 0 is `[0, 1, 0, 1]` and row 44 prints as `[0.0177, 0.9998, 0.4259, 0.9048]`, rounded to four decimal places. The largest absolute component difference in the first pair is approximately 0.0177; in the second it is approximately 0.4259 (both rounded to four places). In `product_sum`, `pe[p] * pe[q]` multiplies the two rows entry by entry and `.sum()` adds the four products. The three pairs of rows with offset 3, (5,2), (20,17) and (63,60), all give 0.009558, which is `cos(3) + cos(0.03)` from the formula, rounded to six decimal places. Offset 0 gives 2.000000 = D/2. What this means for research: the raw table carries relative position in a simple form, and the tutorial's Chapter 17 notes that a learned matrix placed between two rows breaks that simple form, which is one motivation for rotary embeddings (lesson 018).

**Problem 8 (hard).** A wave has largest value 7 and smallest value 1. It repeats every 4 seconds, and it is at its largest value at t = 0. Write it as `A sin(ωt+φ) + c` with A > 0 and ω > 0. Then say what samples at t = 0, 4, 8, … would show.

*Solution.*

1. Center: the midpoint of the range. `c = (7+1)/2 = 4`.
2. Amplitude: half the height of the range. `A = (7−1)/2 = 3`.
3. Angular frequency: from `T = 2π/ω` with T = 4, `ω = 2π/4 = π/2` radians per second. (Multiply both sides by ω and divide by T.)
4. Phase: at t = 0 the wave is at its top, so `3 sin(φ) + 4 = 7`.
5. `3 sin(φ) = 3`. (Subtract 4 from both sides.)
6. `sin(φ) = 1`. (Divide both sides by 3.)
7. `φ = π/2`, or π/2 plus any whole number of full turns; choose π/2. (The top of the circle is the only point with height 1.)
8. `f(t) = 3 sin(πt/2 + π/2) + 4`.
9. Simplify with the addition formula: `sin(x + π/2) = sin x cos(π/2) + cos x sin(π/2) = sin x × 0 + cos x × 1 = cos x`. So `f(t) = 3 cos(πt/2) + 4`.
10. Check: `f(0) = 3 cos 0 + 4 = 7` (the top). `f(2) = 3 cos π + 4 = −3 + 4 = 1` (the bottom, half a period later). `f(4) = 3 cos 2π + 4 = 7` (one period later, the top again).
11. Samples at t = 0, 4, 8, … are one period apart, so by periodicity all equal f(0) = 7. They show a constant 7 and hide the wave, and they also misreport its center, which is 4. Samples once per period can show any one value of the wave, depending on where in the cycle they fall.

## Notebook

The companion notebook is the workbench for this lesson: [pq017_trigonometry_and_radians.ipynb](../../../notebooks/prereq_steps/pq017_trigonometry_and_radians.ipynb). It follows the sections in order. Before each code cell it says what the cell does, gives a "Say it aloud" line and asks for a prediction; after the cell it says what to notice. Values that you can change are marked `# <- edit me`. It draws this lesson's figures live, adds a plot of a wave whose four constants you can change, rebuilds the positional table, and ends with five "Try it" exercises with worked answers that run. The file `pq017_trigonometry_and_radians.py` beside it is the same notebook as a plain Python script.

## Sources

All pages were opened on 2026-12-08.

**Primary sources**

1. Python Software Foundation, *The Python Standard Library*, version 3.13, "math — Mathematical functions". https://docs.python.org/3.13/library/math.html (accessed 2026-12-08). States that `math.sin`, `math.cos` and `math.tan` take radians; that `math.asin` returns a result "between -pi/2 and pi/2", `math.acos` "between 0 and pi", `math.atan` "between -pi/2 and pi/2" and `math.atan2` "between -pi and pi", with the signs of both inputs used to find the quadrant; what `math.radians`, `math.degrees` and `math.hypot` do; and, for `math.isclose`, that the default relative tolerance is `1e-09`, that `abs_tol` defaults to `0.0`, that the test is `abs(a-b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)` (so the larger allowance wins, which is why snippet 017-05 passes `rel_tol=0.0`), and that a comparison with 0 needs a positive `abs_tol`. Used in every "In Python" block and in the Python calculation part.
2. NumPy Developers, *NumPy v2.5 Manual*, "numpy.sin". https://numpy.org/doc/stable/reference/generated/numpy.sin.html (accessed 2026-12-08). States "Trigonometric sine, element-wise" and that the input is an "Angle, in radians". Used in the wave part, the Python calculation part and the investigation.
3. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin, "Attention Is All You Need", arXiv:1706.03762 (submitted 12 June 2017). https://arxiv.org/abs/1706.03762 and the full text at https://arxiv.org/html/1706.03762v7 (accessed 2026-12-08). Section 3.5 gives the two formulas for the positional encoding, the sentence "The wavelengths form a geometric progression from 2π to 10000⋅2π", and the sentence quoted in the angle-addition part about a fixed offset k. Used in every "Why a researcher cares" block and in the investigation.
4. OpenStax, *Precalculus 2e* (Rice University), section 5.1 "Angles". https://openstax.org/books/precalculus-2e/pages/5-1-angles (accessed 2026-12-08). Defines one radian as the central angle that "intercepts an arc equal in length to the radius", and gives `s = rθ` and the degree and radian proportion. Used in the first part.
5. OpenStax, *Precalculus 2e*, section 5.2 "Unit Circle: Sine and Cosine Functions". https://openstax.org/books/precalculus-2e/pages/5-2-unit-circle-sine-and-cosine-functions (accessed 2026-12-08). Defines sine and cosine as the y-value and x-value of the endpoint on the unit circle, states the Pythagorean identity, and lists the values at 30, 45 and 60 degrees. Used in the unit-circle part and the table part.
6. OpenStax, *Precalculus 2e*, section 7.2 "Sum and Difference Identities". https://openstax.org/books/precalculus-2e/pages/7-2-sum-and-difference-identities (accessed 2026-12-08). States the sum formulas for cosine and sine in the form used here. Used in the angle-addition part and in Problem 6.
7. Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu, "RoFormer: Enhanced Transformer with Rotary Position Embedding", arXiv:2104.09864 (submitted 20 April 2021). https://arxiv.org/abs/2104.09864 (accessed 2026-12-08; the PDF's section 3.2 was read). Describes rotating the transformed word embedding "by amount of angle multiples of its position index". Used for the pointer to rotary embeddings.
8. Python Software Foundation, *The Python Language Reference*, version 3.13, "Expressions", section "Binary arithmetic operations". https://docs.python.org/3.13/reference/expressions.html (accessed 2026-12-08). States that "The modulo operator always yields a result with the same sign as its second operand (or zero)" and that the arguments may be floating-point numbers; its footnote 1 warns that for floats `abs(x%y) < abs(y)` "may not be true numerically due to roundoff", with the example `-1e-100 % 1e100`, whose computed result "is numerically exactly equal to `1e100`". Used in Problem 4 (`c % two_pi` and its float caveat) and in the notebook.
9. NumPy Developers, *NumPy v2.5 Manual*, "numpy.linspace". https://numpy.org/doc/stable/reference/generated/numpy.linspace.html (accessed 2026-12-08). States "Return evenly spaced numbers over a specified interval" and that with the default `endpoint=True` the stop value is the last sample. Used in the wave part.
10. NumPy Developers, *NumPy v2.5 Manual*, "Broadcasting". https://numpy.org/doc/stable/user/basics.broadcasting.html (accessed 2026-12-08). States the rule that two dimensions are compatible when "they are equal, or one of them is 1", which is why `pos * div` in the investigation forms all the products. Used in the investigation and Problem 7.
11. NumPy Developers, *NumPy v2.5 Manual*, "numpy.allclose". https://numpy.org/doc/stable/reference/generated/numpy.allclose.html (accessed 2026-12-08). States "Returns True if two arrays are element-wise equal within a tolerance", the defaults `rtol=1e-05` and `atol=1e-08`, and that the result is a `bool`. Used in the walkthrough of the investigation snippet.
12. Python Software Foundation, *The Python Tutorial*, version 3.13, "Floating-Point Arithmetic: Issues and Limitations". https://docs.python.org/3.13/tutorial/floatingpoint.html (opened for this repair, 2026-12-08). States "Python only prints a decimal approximation" and explains preserving `eval(repr(x)) == x`. Used to distinguish a float's short display from its exact value after snippet 017-06.

**Secondary sources to expand with**

- I. M. Gelfand and Mark Saul, *Trigonometry* (Birkhäuser, 2001). A short book that builds the subject from the unit circle with many geometric arguments; good for a second, slower pass through the identities. (A book; no web page was opened for it.)
- OpenStax, *Precalculus 2e*, chapters 5 to 7 as a whole (same site as sources 4 to 6): many more routine exercises with answers, including graphs of sinusoidal functions and inverse trigonometric functions.
- The repository's own [paper explainer for "Attention Is All You Need"](../../../paper/explainers/attention_is_all_you_need_1706.03762.md) and [Chapter 17, section 17.4](../../../tutorial/17_linear_algebra_deeper.md#174-orthogonal-matrices-rotations-and-why-rope-works): where the rotation of this lesson becomes a matrix and is used inside attention.

**Unverified**

- Nothing in this lesson's added text rests on a source that was not opened. The Gelfand and Saul book is recommended from general knowledge of the book; its page contents were not checked today.

[Previous lesson](016_geometry_distance_and_similarity.md) · [Next lesson](018_complex_numbers_and_rotations.md) · [Course map](../../COURSE_MAP.md)
