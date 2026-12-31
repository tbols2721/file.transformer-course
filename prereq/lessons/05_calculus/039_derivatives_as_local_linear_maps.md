# 039 Derivatives as local linear maps

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete lessons 037–038, especially function limits, continuity, and the squeeze theorem. Use linear and affine maps from lesson 023: a linear map on real scalars multiplies its input by a fixed scalar, while an affine map may also add a constant. Familiarity with slopes helps, but we will define derivatives instead of treating a drawn tangent as a definition.

## Learning goals

Define the derivative as a limit and as a local linear approximation with a controlled remainder. Prove that differentiability implies continuity and understand why the converse fails. Derive constant, identity, quadratic, and positive-integer power derivatives directly. Interpret units, signs, approximation errors, and failures of differentiability without confusing a finite numerical comparison with a proof.

## Average change becomes a local rate through a limit

Let f be defined on an open interval around a. For a nonzero increment h small enough to stay in that interval, the **difference quotient** is:

```text
[f(a+h)−f(a)] / h.
```

The numerator is an output change, not an output value. The denominator is an input change, not necessarily the input a+h. The quotient is the slope of the **secant line**, the line joining the two graph points (a,f(a)) and (a+h,f(a+h)). Positive and negative h inspect opposite sides.

The function is **differentiable at a** if this quotient has a finite real limit as h→0. That limit is its **derivative**, written f′(a), read “f prime at a”:

```text
f′(a) = lim_{h→0} [f(a+h)−f(a)]/h.
```

The equivalent notation `df/dx` names differentiation with respect to the input variable x; `(df/dx)(a)` evaluates the resulting derivative at a. The prime does not mean multiplication or a second copy of f. The derivative at one point is a number; the **derivative function** f′ assigns such numbers at points where they exist.

The definition never substitutes h=0 into a quotient. Written with quantifiers, it requires that for every ε>0 some δ>0 makes `|[f(a+h)−f(a)]/h−f′(a)|<ε` whenever 0<|h|<δ. A small h is an ordinary nonzero real number. A derivative is a limit of quotients, not a quotient formed by dividing two zeros.

### Step by step: from an average rate to a rate at one point

This part takes the section above one idea at a time: what the difference quotient is made of, what it means to let the increment shrink, what the word "limit" demands, and why the increment is never set to zero.

Four words are used all the way through. An **input** is the number given to a function. An **output** is the number the function returns. An **increment** is a signed change of the input; the letter `h` names it. The **base point** is the input that stays fixed while the increment varies; the letter `a` names it.

#### Idea 1: the difference quotient is a change divided by a change

**Say it aloud.** Read `[f(a+h)−f(a)] / h` symbol by symbol as "f of a plus h, minus f of a, all divided by h". Say "all divided by" so the listener hears that the whole subtraction is the numerator. Read it by meaning as "the change in the output, per unit change in the input, when the input moves from a to a plus h". The short name is "the difference quotient": a quotient (a division) of two differences (two subtractions). Do not say "f of a plus h minus f of a over h" in one breath. A listener can hear that as `f(a+h) − f(a)/h`, which is a different number.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* For one fixed function, one fixed base point and one fixed nonzero increment, it is one number.
2. *What are its parts?* The numerator `f(a+h)−f(a)` is a change in the output: new output minus old output. The denominator `h` is a change in the input: new input minus old input, because `(a+h)−a = h`. Neither part is a position. Both are changes.
3. *What are its units?* Output units divided by input units. If the output is in metres and the input in seconds, the quotient is in metres per second.
4. *What is fixed and what varies?* The function `f` and the base point `a` are fixed. The increment `h` varies. So the quotient is a function of `h`.
5. *What would break it?* `h = 0` breaks it, because division by zero has no value. An increment that carries `a+h` outside the domain of `f` also breaks it, because `f(a+h)` would have no value.
6. *What is the smallest example?* `f(x) = x²`, `a = 3`, `h = 1`: the output moves from 9 to 16, a change of 7, while the input changes by 1. The quotient is `7/1 = 7`.
7. *What is it not saying?* It is not the rate "at" the point `a`. It is an average rate over the whole stretch from `a` to `a+h`. It is also the slope of the straight line through the two graph points `(a, f(a))` and `(a+h, f(a+h))`. That line is the **secant line**. The slope of a line is its rise (vertical change) divided by its run (horizontal change).

**By hand, every step.** Compute the difference quotient of `f(x) = x²` at the base point `a = 3` with the increment `h = 1/2`.

1. New input: `a + h = 3 + 1/2 = 6/2 + 1/2 = 7/2`. (Write 3 as `6/2` so the two fractions have the same denominator; then add the numerators.)
2. New output: `f(7/2) = (7/2)² = (7×7)/(2×2) = 49/4`. (To square a fraction, square the numerator and square the denominator.)
3. Old output: `f(3) = 3² = 9`. (Definition of `f`.)
4. Write the old output with denominator 4: `9 = 36/4`. (Multiply the numerator and the denominator of `9/1` by 4.)
5. Change in the output: `49/4 − 36/4 = 13/4`. (Same denominator, so subtract the numerators: `49 − 36 = 13`.)
6. Change in the input: `7/2 − 3 = 7/2 − 6/2 = 1/2`. This is `h`, as it must be.
7. Divide the output change by the input change: `(13/4) ÷ (1/2) = (13/4) × (2/1) = 26/4`. (To divide by a fraction, multiply by its reciprocal.)
8. Simplify: `26/4 = 13/2`. (Divide the numerator and the denominator by 2.) As a decimal, `13/2 = 6.5`.

Check by a different route. A difference of two squares factors: `u² − v² = (u − v)(u + v)`. With `u = 7/2` and `v = 3`: `(7/2)² − 3² = (7/2 − 3)(7/2 + 3) = (1/2)(13/2)`. Dividing by `h = 1/2` removes the first factor and leaves `13/2`. The check agrees.

Now the same steps with a negative increment, `h = −1/2`. A negative increment moves the input to the left of 3.

1. New input: `3 + (−1/2) = 6/2 − 1/2 = 5/2`.
2. New output: `(5/2)² = 25/4`.
3. Change in the output: `25/4 − 36/4 = −11/4`. The output went down, so the change is negative.
4. Divide by the input change: `(−11/4) ÷ (−1/2) = (−11/4) × (−2/1) = 22/4 = 11/2`. (A negative divided by a negative is positive.) As a decimal, `5.5`.

The output change was negative and the input change was negative, and the quotient is positive. A positive quotient means the output and the input moved in the same direction.

**In Python, line by line.** This snippet uses plain Python and `fractions.Fraction`, which stores a ratio of two integers exactly. No rounding happens anywhere in it.

<!-- run:039-01 -->
```python
from fractions import Fraction

def f(x):
    return x * x

a = Fraction(3)
print("h      a+h    f(a+h)   f(a)  output change  quotient  as decimal")
for h in [Fraction(1), Fraction(1, 2), Fraction(1, 4), Fraction(1, 8),
          Fraction(-1, 8), Fraction(-1, 4), Fraction(-1, 2), Fraction(-1)]:
    new_input = a + h
    new_output = f(new_input)
    old_output = f(a)
    output_change = new_output - old_output
    quotient = output_change / h
    print(f"{str(h):>5}  {str(new_input):>5}  {str(new_output):>7}  {str(old_output):>5}"
          f"  {str(output_change):>13}  {str(quotient):>8}  {float(quotient):>10.3f}")
```
<!-- out:039-01 -->
```text
h      a+h    f(a+h)   f(a)  output change  quotient  as decimal
    1      4       16      9              7         7       7.000
  1/2    7/2     49/4      9           13/4      13/2       6.500
  1/4   13/4   169/16      9          25/16      25/4       6.250
  1/8   25/8   625/64      9          49/64      49/8       6.125
 -1/8   23/8   529/64      9         -47/64      47/8       5.875
 -1/4   11/4   121/16      9         -23/16      23/4       5.750
 -1/2    5/2     25/4      9          -11/4      11/2       5.500
   -1      2        4      9             -5         5       5.000

```

- `from fractions import Fraction` makes the name `Fraction` available. Say: "from fractions import Fraction".
- `def f(x): return x * x` defines the function under study. After this line the name `f` holds a function. Say: "define f of x; return x times x".
- `a = Fraction(3)` binds the name `a` to the exact value 3, stored as the fraction 3/1. Say: "a is assigned the fraction three".
- The `print` line writes the column titles once.
- `for h in [...]` runs the indented lines once for each increment in the list, first the positive ones from large to small, then the negative ones. On each pass the name `h` holds one increment. Say: "for each h in the list".
- `new_input = a + h` holds the moved input. On the second pass it is `7/2`.
- `new_output = f(new_input)` holds `f(a+h)`. On the second pass it is `49/4`.
- `old_output = f(a)` holds `f(a)`, which is 9 on every pass, because `a` does not change.
- `output_change = new_output - old_output` holds the numerator of the difference quotient. On the second pass it is `13/4`.
- `quotient = output_change / h` holds the difference quotient. Dividing two `Fraction` values gives a `Fraction`, so the result is exact. On the second pass it is `13/2`. Say: "quotient is assigned output change divided by h".
- The last `print` writes one row. `str(h)` turns the fraction into text such as `1/2`; `:>5` pads that text on the left to five characters so that the columns line up; `float(quotient)` converts the exact fraction to a decimal for the final column, and `:>10.3f` prints it with three digits after the point.

Read the output from the top. The rows for `h = 1/2` and `h = −1/2` show `13/2` and `11/2`, the two values computed by hand. As `h` shrinks from 1 to 1/8 the quotient falls from 7 toward 6. As `h` rises from −1 to −1/8 the quotient rises from 5 toward 6. No row shows exactly 6.

**Picture.** Look first at the black dot at `(3, 9)`. It is the base point, and every line in the picture passes through it. The blue curve is `y = x²`. The three dashed and dotted lines are secant lines for `h = 2`, `h = 1` and `h = 1/2`; each one also passes through a second point on the curve, marked by a square, a triangle and a diamond. The label on each secant gives its slope: 8, 7 and 6.5. The solid orange line has slope 6. Conclude two things. As the second point slides down the curve toward the base point, the secant line turns toward the orange line. And the orange line is not a secant: it is the line the secants approach, and it is called the **tangent line**.

![The curve y equals x squared with three secant lines through the point (3, 9) for h = 2, 1 and 1/2, and the tangent line of slope 6](../../figures/039_secant_to_tangent.png)

**Moving picture.** [A secant turns toward the tangent](../../viz/pages/039_secant_to_tangent.html) Move the second point on x² toward (3, 9) through the positive and negative h values in the table. Compare the secant slope 6 + h with the tangent slope 6, then zoom in and test the corner of |x| at 0. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for |h| and zoom, choices of side and function, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute the quotients for h = 1/2 and h = −1/2 by hand.

#### Idea 2: the derivative is the limit of the quotient, and `h` never equals zero

**Say it aloud.** Read `f′(a) = lim_{h→0} [f(a+h)−f(a)]/h` symbol by symbol as "f prime of a equals the limit, as h goes to zero, of f of a plus h minus f of a, all divided by h". Read it by meaning as "the one number that the average rates get close to, and stay close to, as the stretch of input shrinks around a". The short name is "the derivative of f at a". Read `df/dx` as "d f d x" and by meaning as "the derivative of f with respect to its input x". Read `(df/dx)(a)` as "d f d x, evaluated at a". Do not read `f′` as "f times something" or as "f dash squared": the prime mark is the name of an operation on functions, not an arithmetic sign. Do not read `df/dx` as "d times f divided by d times x": the letter d is not a number here, and the two d's do not cancel.

**How to think about it.** Ask these questions in order.

1. *What kind of object is `f′(a)`?* One number, for one function and one base point. It exists only if the limit exists.
2. *What kind of object is `f′`?* A function. Its input is a base point and its output is the derivative there. Its domain is the set of base points at which the limit exists, which can be smaller than the domain of `f`.
3. *What does "limit as h goes to zero" ask for?* A number `L` such that the quotient is as close to `L` as anyone demands, for every nonzero `h` that is close enough to zero, on both sides. Lesson 038 gave this meaning with ε and δ. Idea 3 below applies it.
4. *Why is `h = 0` excluded?* At `h = 0` the quotient is `0/0`, which is not a number. The definition of a limit in lesson 038 contains the condition `0 < |h|` for exactly this reason: a limit describes values near a point and ignores the point itself.
5. *What is the smallest example?* For `f(x) = x²` at `a = 3` the table above shows quotients `6 + h`. The number they approach is 6. The next section proves that.
6. *What is it not saying?* It does not say that some quotient equals `f′(a)`. In the table no quotient equals 6. It does not say "use a very small h". There is no smallest positive real number: half of any positive `h` is a smaller positive number.

**Picture.** Look first at the open circle in the middle. The horizontal axis is the increment `h`, not the input `x`. The vertical axis is the value of the difference quotient of `x²` at `a = 3`. Each filled marker is one row of the table above: circles for positive `h`, squares for negative `h`. The markers lie on the straight line `6 + h`. The open circle sits at `h = 0`, height 6. It is open because the quotient has no value there. Conclude that the derivative is the height of the hole: the height that the markers approach from both sides, not a height that any marker has.

![The difference quotient of x squared at 3 plotted against h: points on the line 6 plus h with an open circle at h equals zero, height 6](../../figures/039_quotient_hole.png)

#### Idea 3: the ε–δ statement, applied to one case

The Greek letter ε is read "epsilon" and the Greek letter δ is read "delta". Lesson 038 used ε for a tolerance on outputs and δ for a tolerance on inputs. Here the "output" is the difference quotient and the "input" is the increment `h`.

**Say it aloud.** Read "for every ε>0 some δ>0 makes `|[f(a+h)−f(a)]/h − f′(a)| < ε` whenever `0<|h|<δ`" as "for every positive epsilon there is a positive delta such that, whenever the absolute value of h is greater than zero and less than delta, the absolute value of the difference quotient minus f prime of a is less than epsilon". By meaning: "name any closeness you want between the quotient and the derivative; I can answer with a width, and every nonzero increment inside that width achieves your closeness."

**How to think about it.** The statement is a game with two players and a fixed order of moves. A challenger moves first and names ε, a positive number, as small as they like. The defender then answers with δ, a positive number that may depend on ε. Then every `h` with `0 < |h| < δ` must pass the test. The defender wins only with a rule that answers every possible ε. One answer for one ε proves nothing. The order matters: δ is chosen after ε and before `h`.

**By hand, every step.** Take `f(x) = x²` and `a = 3`, and take as known for the moment that the quotient equals `6 + h` for `h ≠ 0` (the next section derives it). Show that the limit is 6.

1. What must be shown: for every `ε > 0` there is a `δ > 0` such that `0 < |h| < δ` implies `|(6 + h) − 6| < ε`.
2. Simplify the distance: `(6 + h) − 6 = h`. (Subtract.) So `|(6 + h) − 6| = |h|`.
3. The test `|(6 + h) − 6| < ε` is therefore the test `|h| < ε`.
4. Choose `δ = ε`. (The defender's rule.)
5. Then `0 < |h| < δ` gives `|h| < ε`, which is the test. (Replace δ by ε.) The rule works for every ε, so the limit is 6.

With numbers: the challenger says `ε = 1/100`. The defender answers `δ = 1/100`. Take `h = 1/200`, which is inside the width. The quotient is `6 + 1/200 = 1201/200`, and its distance from 6 is `1/200`, which is less than `1/100`. Take `h = −1/128`. The quotient is `6 − 1/128 = 767/128`, and its distance from 6 is `1/128`, which is less than `1/100`.

For this function δ equals ε. That is special to this case. For other limits the defender's rule is more complicated: lesson 038 needed `δ = min(1, ε/7)` to prove that `x²` has limit 9 at 3.

**In Python, line by line.** A program cannot test every `h`, so it cannot prove a limit. It can test the defender's rule on samples and report any failure. That is a check of the algebra, not a proof.

<!-- run:039-02 -->
```python
from fractions import Fraction

def quotient(a, h):
    return ((a + h) ** 2 - a ** 2) / h

a = Fraction(3)
claimed_limit = Fraction(6)
for epsilon in [Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000000)]:
    delta = epsilon
    worst = Fraction(0)
    tested = 0
    for k in range(2, 200):
        for sign in (1, -1):
            h = sign * delta / k
            distance = abs(quotient(a, h) - claimed_limit)
            tested = tested + 1
            if distance > worst:
                worst = distance
    print(f"epsilon {epsilon}: delta {delta}, tested {tested} increments, "
          f"largest distance {worst}, all below epsilon: {worst < epsilon}")
```
<!-- out:039-02 -->
```text
epsilon 1/10: delta 1/10, tested 396 increments, largest distance 1/20, all below epsilon: True
epsilon 1/100: delta 1/100, tested 396 increments, largest distance 1/200, all below epsilon: True
epsilon 1/1000000: delta 1/1000000, tested 396 increments, largest distance 1/2000000, all below epsilon: True

```

- `def quotient(a, h)` returns the difference quotient of the squaring function. `**` is Python's power operator, so `(a + h) ** 2` is "a plus h, squared".
- `claimed_limit = Fraction(6)` holds the number being tested as the limit.
- The outer `for` loop plays the challenger three times, with ε equal to one tenth, one hundredth and one millionth.
- `delta = epsilon` is the defender's rule from step 4.
- `worst = Fraction(0)` will hold the largest distance seen; `tested = 0` counts the increments tried.
- `for k in range(2, 200)` makes `k` take the values 2, 3, …, 199. `for sign in (1, -1)` makes each increment once positive and once negative.
- `h = sign * delta / k` holds a nonzero increment with `|h| = δ/k`, which is less than δ because `k` is at least 2.
- `distance = abs(quotient(a, h) - claimed_limit)` holds `|quotient − 6|`. `abs` is the absolute value.
- The `if` keeps the largest distance.
- The `print` reports the largest distance found and whether it is below ε.

In each row the largest distance is `δ/2`, reached at `k = 2`, and it is below ε. The program tried 396 increments per row. The proof in steps 1 to 5 covers all of them, including the ones the program did not try.

**Common mistake.** The wrong move is to "evaluate the derivative by putting h = 0 into the quotient". The quotient has no value there, and Python says so:

<!-- run:039-03 -->
```python
from fractions import Fraction

def quotient(a, h):
    return ((a + h) ** 2 - a ** 2) / h

for a, h in [(Fraction(3), Fraction(0)), (3.0, 0.0)]:
    try:
        print(quotient(a, h))
    except ZeroDivisionError as error:
        print(type(a).__name__, "->", type(error).__name__, ":", error)

h = Fraction(1, 1000)
print("numerator at h = 1/1000:", (3 + h) ** 2 - 9)
print("denominator at h = 1/1000:", h)
print("quotient at h = 1/1000:", quotient(Fraction(3), h))
```
<!-- out:039-03 -->
```text
Fraction -> ZeroDivisionError : Fraction(1, 0)
float -> ZeroDivisionError : float division by zero
numerator at h = 1/1000: 6001/1000000
denominator at h = 1/1000: 1/1000
quotient at h = 1/1000: 6001/1000

```

`try:` runs the indented line; if that line raises an error of the kind named after `except`, Python runs the `except` lines instead of stopping. Both the exact number type and the float type refuse to divide by zero. The text after the colon is the message each type attaches to the error; `Fraction` reports the impossible fraction it was asked to build, and `float` reports "float division by zero". Why `Fraction(1, 0)` and not `0/0`? The numerator here is indeed 0 (it is `(3 + 0)² − 9`), but `Fraction` divides by multiplying by the reciprocal of the divisor, and it checks that reciprocal before it looks at the numerator. The divisor `h = 0` is stored as `0/1`, its reciprocal would be `1/0`, and that is the fraction named in the message. (This is how the `fractions` module of Python 3.13 is written: its division function raises `ZeroDivisionError('Fraction(%s, 0)' % db)`, where `db` is the divisor's denominator, 1 here.) The message describes the step that failed, not the quotient `0/0`. The last three lines show what happens instead for a small nonzero `h`: the numerator is small, the denominator is small, and their quotient is an ordinary number near 6. How to notice the mistake: any sentence that says "at h = 0 the quotient is…" is wrong before it ends. The repair: simplify the quotient for `h ≠ 0` first (here to `6 + h`), then take the limit of the simplified expression.

**Why a researcher cares.** Training a neural network means computing, for every parameter, the derivative of one number (the loss, which measures how wrong the model is) with respect to that parameter. The difference quotient is the definition those derivatives are tested against. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) of the main tutorial checks every hand-written derivative of a Transformer against a difference quotient, and the function that does it is `numerical_gradient` in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 457: it moves one parameter by `eps`, reads the loss, and divides a change in the loss by a change in the parameter. [Math 3A, sections B.5 to B.7](../../../tutorial/00_math_foundations_3a_change_to_gradient.md) of the main tutorial works the same example as this section, the square rule at three. A researcher who thinks the derivative "is" a quotient at a small `h` will trust a finite-difference number too far, and will not know why it gets worse when `h` is made smaller. The last part of this lesson shows that failure.

## A quadratic exposes the entire approximation

For f(x)=x², direct expansion gives:

```text
f(a+h)−f(a) = 2ah+h²,
[f(a+h)−f(a)]/h = 2a+h     for h≠0.
```

Since h→0, the derivative is 2a. At a=3 it is six. The quotient at h=0.1 is 6.1, whereas at h=−0.1 it is 5.9. Both approach six, but neither is required to equal the derivative at a finite increment.

The same identity gives a prediction: `f(a+h)≈f(a)+2ah`. Its exact error, actual minus predicted, is h². At a=3 and h=0.1, the predicted output is 9.6, the actual output 9.61, and the error 0.01. A derivative supplies the leading change; it does not claim a nonlinear function is exactly linear near the point.

For a constant function f(x)=c, every quotient is zero, so f′(a)=0. For the identity f(x)=x, every quotient is one, so f′(a)=1. More generally, if f(x)=mx+b, the quotient equals m for all allowed nonzero h. These calculations distinguish the intercept, which cancels in output changes, from the slope, which survives division by the input change.

### Step by step: the square function, with every term kept

This part expands `(a+h)²` one multiplication at a time, divides by `h`, takes the limit, and then uses the same expansion to predict an output and to measure exactly how wrong the prediction is. It ends with the three simplest functions: a constant, the identity, and a straight line.

#### Idea 1: expand `(a+h)²` and subtract `a²`

**Say it aloud.** Read `f(a+h)−f(a) = 2ah+h²` as "f of a plus h, minus f of a, equals two a h plus h squared". By meaning: "when the input of the squaring function moves from a to a plus h, the output changes by two a h plus h squared, exactly". Read `(a+h)²` as "the quantity a plus h, squared". Do not say "a plus h squared", which a listener hears as `a + h²`.

**How to think about it.**

1. *What kind of statement is `f(a+h)−f(a) = 2ah+h²`?* An identity: it holds for every real `a` and every real `h`, including `h = 0`. It is not an approximation.
2. *What is fixed and what varies?* `a` is fixed. `h` varies.
3. *What are the two terms?* `2ah` is a fixed number `2a` times `h`: it is proportional to `h`. `h²` is `h` times `h`: when `h` is small it is much smaller than `h`. For `h = 1/100`, `h² = 1/10000`.
4. *What is the smallest example?* `a = 1`, `h = 1`: `(1+1)² − 1² = 4 − 1 = 3`, and `2·1·1 + 1² = 3`.
5. *What is it not saying?* It does not say `(a+h)² = a² + h²`. The term `2ah` is there, and it is the term the derivative comes from.

**By hand, every step.** First with numbers: `a = 3`, `h = 1/10`.

1. Write the square as a product: `(3 + 1/10)² = (3 + 1/10)(3 + 1/10)`. (Definition of squaring.)
2. Distribute the first bracket over the second: `3·(3 + 1/10) + (1/10)·(3 + 1/10)`. (Distributive law.)
3. Distribute again inside each part: `3·3 + 3·(1/10) + (1/10)·3 + (1/10)·(1/10)`. (Distributive law, twice.)
4. Multiply each pair: `9 + 3/10 + 3/10 + 1/100`.
5. Add the two equal middle terms: `9 + 6/10 + 1/100`. (`3/10 + 3/10 = 6/10`.)
6. Subtract the old output `3² = 9`: `6/10 + 1/100`. (The 9 cancels.)
7. Write with one denominator: `60/100 + 1/100 = 61/100`.

So the output change is `61/100`, made of `6/10` (which is `2ah = 2·3·(1/10)`) and `1/100` (which is `h²`).

Now with symbols, the same moves in six steps. (The last numeric step, writing `6/10 + 1/100` over one denominator, has no counterpart with letters: `2ah + h²` is already finished.)

1. `(a + h)² = (a + h)(a + h)`. (Definition of squaring.)
2. `= a(a + h) + h(a + h)`. (Distributive law.)
3. `= a·a + a·h + h·a + h·h`. (Distributive law, twice.)
4. `= a² + ah + ha + h²`. (Write `a·a` as `a²` and `h·h` as `h²`.)
5. `= a² + 2ah + h²`. (`ha = ah` because multiplication of real numbers is commutative; two equal terms add to twice one of them.)
6. `f(a+h) − f(a) = a² + 2ah + h² − a² = 2ah + h²`. (The `a²` cancels.)

Check by a different route: the difference of squares used in the previous part. `(a+h)² − a² = ((a+h) − a)((a+h) + a) = h(2a + h) = 2ah + h²`. The two routes agree.

**Picture.** Look first at the large blue square in the lower left. Its side is `a = 3` and its area is `a² = 9`: the old output. The whole figure is a square of side `a + h`, so its area is the new output `(a+h)²`. The part that was added has three pieces. The two orange hatched strips each have sides `a` and `h`, so together they have area `2ah`. The small red dotted square in the corner has sides `h` and `h` and area `h²`. The picture uses `h = 1/2` so that the corner is large enough to see. Conclude: the change in area is two strips plus a corner. When `h` is halved, each strip's area halves and the corner's area is quartered. The strips are the part of the change that the derivative describes; the corner is the error.

![A square of side a plus h cut into a square of area a squared, two strips of area a times h each, and a corner of area h squared](../../figures/039_square_area.png)

#### Idea 2: divide by `h`, then take the limit

**Say it aloud.** Read `[f(a+h)−f(a)]/h = 2a+h for h≠0` as "the difference quotient equals two a plus h, for h not equal to zero". Say the condition aloud every time. By meaning: "the average rate of the squaring function over the stretch from a to a plus h is two a plus h".

**By hand, every step.**

1. Start from the identity `f(a+h) − f(a) = 2ah + h²`.
2. Factor `h` out of the right side: `2ah + h² = h(2a + h)`. (Distributive law, read from right to left.)
3. Assume `h ≠ 0` and divide both sides by `h`: `[f(a+h) − f(a)]/h = h(2a + h)/h`. (Dividing both sides of an equality by the same nonzero number keeps the equality. This step is not allowed for `h = 0`.)
4. Cancel the factor `h`: `= 2a + h`. (A nonzero number divided by itself is 1.)
5. Take the limit as `h → 0`. The constant function `2a` has limit `2a`. The function `h` has limit 0. The limit of a sum is the sum of the limits. (Three limit laws from lesson 038.) So the limit is `2a + 0 = 2a`.
6. Conclusion: `f′(a) = 2a` for every real `a`. At `a = 3`, `f′(3) = 6`.

Where each hypothesis was used: `h ≠ 0` was used in steps 3 and 4 and nowhere else. The limit in step 5 never needs the value at `h = 0`, so nothing was lost.

Check by a different route: the table in snippet 039-01. With `a = 3` the formula `2a + h` predicts quotients `6 + 1/2 = 13/2` and `6 − 1/2 = 11/2`, which are the values in the table.

#### Idea 3: the prediction, and its exact error

**Say it aloud.** Read `f(a+h) ≈ f(a)+2ah` as "f of a plus h is approximately f of a plus two a h". By meaning: "to predict the new output, start from the old output and add the derivative times the input change". Then say the error: "the exact error, actual minus predicted, is h squared". Do not say "f of a plus h equals f of a plus two a h". The sign `≈` makes no claim about how close; the claim about closeness is the separate sentence about the error.

**How to think about it.**

1. *What kinds of object are here?* Three numbers for each `h`: the actual new output `f(a+h)`, the predicted new output `f(a) + f′(a)h`, and the error, which this lesson always defines as actual minus predicted.
2. *What is the prediction made from?* Only two facts about the base point: the value `f(a)` and the derivative `f′(a)`. Nothing about the function away from `a` is used.
3. *What does the error do as `h` shrinks?* For this function the error is `h²`. Halve `h` and the error is divided by four. Divide `h` by ten and the error is divided by a hundred.
4. *What is it not saying?* It does not say the function is a straight line near `a`. The error is zero only at `h = 0`.

**By hand, every step.** `a = 3`, `h = 1/10`.

1. Old output: `f(3) = 9`.
2. Derivative at the base point: `f′(3) = 2·3 = 6`.
3. Predicted change: `f′(3)·h = 6·(1/10) = 6/10`.
4. Predicted new output: `9 + 6/10 = 90/10 + 6/10 = 96/10`, which is 9.6.
5. Actual new output: `(31/10)² = 961/100`, which is 9.61. (`31 × 31 = 961`: `31×30 = 930`, plus 31.)
6. Error, actual minus predicted: `961/100 − 960/100 = 1/100`. (Write `96/10` as `960/100`.)
7. Compare with the formula: `h² = (1/10)² = 1/100`. They agree.

Now `h = −1/10`, to the left of the base point.

1. Predicted change: `6·(−1/10) = −6/10`. Predicted new output: `9 − 6/10 = 84/10`, which is 8.4.
2. Actual new output: `(29/10)² = 841/100`, which is 8.41.
3. Error: `841/100 − 840/100 = 1/100`.

The error is positive on both sides. For the squaring function the curve lies above its tangent line on both sides of the base point.

**In Python, line by line.** The first table is exact (`Fraction`). The second table repeats the calculation with floats, the number type that Python uses for values written with a decimal point. A **float** stores a number in binary with a fixed number of digits (53 binary digits), so most decimal fractions are stored as the nearest value that fits, not exactly.

<!-- run:039-04 -->
```python
from fractions import Fraction

def f(x):
    return x * x

def report(a, h):
    derivative = 2 * a
    predicted = f(a) + derivative * h
    actual = f(a + h)
    error = actual - predicted
    return predicted, actual, error

print("exact fractions")
print("    h  predicted      actual   error  error/h")
a = Fraction(3)
for h in [Fraction(1, 10), Fraction(1, 20), Fraction(1, 40), Fraction(-1, 10)]:
    predicted, actual, error = report(a, h)
    print(f"{str(h):>5}  {str(predicted):>9}  {str(actual):>10}  {str(error):>6}  {str(error / h):>7}")

print("floats")
print("     h          predicted             actual                   error")
a = 3.0
for h in [0.1, 0.05, 0.025, -0.1]:
    predicted, actual, error = report(a, h)
    print(f"{h:>6}  {predicted!r:>18}  {actual!r:>18}  {error!r:>22}")
```
<!-- out:039-04 -->
```text
exact fractions
    h  predicted      actual   error  error/h
 1/10       48/5     961/100   1/100     1/10
 1/20      93/10    3721/400   1/400     1/20
 1/40     183/20  14641/1600  1/1600     1/40
-1/10       42/5     841/100   1/100    -1/10
floats
     h          predicted             actual                   error
   0.1                 9.6   9.610000000000001    0.010000000000001563
  0.05                 9.3   9.302499999999998   0.0024999999999977263
 0.025                9.15            9.150625   0.0006249999999994316
  -0.1                 8.4                8.41    0.009999999999999787

```

- `def report(a, h)` computes the three numbers of Idea 3 and returns them together. A `return` with commas returns a tuple, a fixed-length group of values.
- `derivative = 2 * a` is the derivative proved above; it is not estimated.
- `predicted = f(a) + derivative * h` is the old output plus derivative times increment. Say: "predicted is f of a plus the derivative times h".
- `actual = f(a + h)` is the function evaluated at the moved input.
- `error = actual - predicted` is actual minus predicted.
- In the first loop `a` and `h` are `Fraction` values, so all three results are exact. `predicted, actual, error = report(a, h)` unpacks the tuple into three names. The last column prints `error / h`.
- In the second loop the same function `report` receives floats. Nothing in `report` changed: Python's `*`, `+` and `-` work on both types. `!r` asks for the `repr` text of a float, which shows every digit needed to identify the stored value.

Read the exact table first. `Fraction` always prints a fraction in lowest terms, so the predicted value `96/10` from the hand calculation appears as `48/5`; they are the same number. The errors are `1/100`, `1/400`, `1/1600`: each time `h` is halved the error is divided by four. The column `error/h` is `1/10`, `1/20`, `1/40`, and `−1/10` in the row with negative `h`: it equals `h`, so it goes to zero with `h`. The next section gives that fact a name.

Then read the float table. The predicted value for `h = 0.1` prints as `9.6`, and the actual value prints as `9.610000000000001`, not `9.61`. The float error prints as `0.010000000000001563`, not `0.01`. The exact answer is `1/100`. The extra digits are rounding: `0.1` cannot be stored exactly in binary, and the subtraction of two nearly equal numbers (9.61… minus 9.6) exposes the stored rounding. This is the first sight of an effect that the last section of this lesson measures.

#### Idea 4: constants, the identity, and straight lines

**Say it aloud.** Read "if `f(x)=mx+b`, the quotient equals m for all allowed nonzero h" as "for the function m x plus b, every difference quotient equals m". By meaning: "a straight line has the same average rate over every stretch, so its rate at a point is that same number".

**How to think about it.** A function of the form `f(x) = mx + b` is called **affine**; `m` is the slope and `b` is the intercept, the output at input zero. Ask what happens to `b` in a difference. The old output contains `+b` and the new output contains `+b`; a subtraction removes it. A derivative sees changes, and a constant added to every output changes no change.

**By hand, every step.** `f(x) = 5x − 7` at a general base point `a`.

1. New output: `f(a+h) = 5(a + h) − 7 = 5a + 5h − 7`. (Distributive law.)
2. Old output: `f(a) = 5a − 7`.
3. Subtract: `(5a + 5h − 7) − (5a − 7) = 5a + 5h − 7 − 5a + 7`. (Subtracting a bracket changes the sign of each term inside it.)
4. Collect: `5a − 5a = 0` and `−7 + 7 = 0`, which leaves `5h`.
5. Divide by `h ≠ 0`: `5h/h = 5`.
6. The quotient is the constant 5 for every nonzero `h`, so its limit is 5. `f′(a) = 5` for every `a`.

Two special cases. With `m = 0` the function is the constant `f(x) = b`: the numerator is `b − b = 0`, the quotient is `0/h = 0`, and `f′(a) = 0`. With `m = 1` and `b = 0` the function is the identity `f(x) = x`: the numerator is `(a + h) − a = h`, the quotient is `h/h = 1`, and `f′(a) = 1`.

Check by a different route: two concrete points on `5x − 7`. At `x = 2` the output is 3; at `x = 4` the output is 13. Rise 10 over run 2 is 5.

**Common mistake.** The wrong move is `(a+h)² = a² + h²`: squaring each term and dropping the product. With it the output change would be `h²`, the quotient would be `h`, and the "derivative" of `x²` would be 0 at every point. Test the claim with numbers before believing any algebra:

<!-- run:039-05 -->
```python
from fractions import Fraction

a, h = Fraction(3), Fraction(1, 10)
correct = (a + h) ** 2
wrong = a ** 2 + h ** 2
print("(a+h)^2        =", correct)
print("a^2 + h^2      =", wrong)
print("difference     =", correct - wrong, " and 2ah =", 2 * a * h)
print("wrong quotient =", (wrong - a ** 2) / h, " correct quotient =", (correct - a ** 2) / h)
```
<!-- out:039-05 -->
```text
(a+h)^2        = 961/100
a^2 + h^2      = 901/100
difference     = 3/5  and 2ah = 3/5
wrong quotient = 1/10  correct quotient = 61/10

```

The two values differ by exactly `2ah = 3/5`. The wrong quotient is `1/10`, which would go to 0; the correct quotient is `61/10`, which goes to 6. How to notice the mistake: substitute one pair of numbers into both sides of any expansion before using it. The repair: write the square as a product of two brackets and distribute, as in steps 1 to 5.

**Why a researcher cares.** The sentence "new output ≈ old output + derivative × input change" is the model behind every gradient step. An optimizer changes a parameter by a small amount and expects the loss to change by the derivative times that amount. The error of that expectation is the `h²` term here, and it is the reason a learning rate that is too large makes the loss go up instead of down. [Math 3A, section B.8](../../../tutorial/00_math_foundations_3a_change_to_gradient.md) of the main tutorial makes this prediction for the square rule, and section B.12 of the same file shows a loss step that overshoots. Problem 6 at the end of this lesson works a case by hand.

## Little-o names the error condition precisely

Write `r(h)=o(h)` as h→0 when `r(h)/h→0` for nonzero h. Read it as “r of h is little-o of h.” Equivalently, `|r(h)|/|h|→0`: the error becomes small relative to the magnitude of the input change. We may define r(0)=0 without affecting the limit.

Differentiability with derivative m is exactly the statement:

```text
f(a+h) = f(a) + mh + r(h),     r(h)=o(h).
```

To prove the equivalence, define r(h)=f(a+h)−f(a)−mh and divide by h. The resulting quotient is the difference quotient minus m, which tends to zero exactly when the derivative exists and equals m. Conversely, dividing the displayed approximation by h after subtracting f(a) recovers the derivative definition. This is an exact decomposition with an asymptotic condition on its remainder, not an equality obtained by deleting an error term.

For the quadratic, r(h)=h² and r(h)/h=h→0. By contrast, r(h)=0.01h is not o(h): the ratio stays 0.01. A small fixed percentage of h is not a percentage tending to zero. Also, o(h) does not necessarily mean an error bounded by a constant times h². The function f(h)=|h|^(3/2) at zero has derivative zero because `|f(h)/h|=√|h|→0`, but `f(h)/h²=1/√|h|` is unbounded. Here the square root tends to zero since |h|<ε² implies √|h|<ε.

The coefficient m is unique. If both m and q supplied little-o remainders, subtracting their expressions and dividing by nonzero h would make the constant m−q tend to zero. Therefore m=q. The derivative is the uniquely determined coefficient satisfying this error criterion.

### Step by step: little-o, the remainder, and how to measure its order

This part slows down four things: what `r(h) = o(h)` claims, why "differentiable with derivative m" and "linear prediction with a little-o remainder" are the same statement, why little-o is weaker than "error like h squared", and why only one coefficient `m` can work. It then shows how to read the size of a remainder from a plot.

A **remainder** is what is left of the output change after the linear prediction is subtracted: `r(h) = f(a+h) − f(a) − mh`. It is the "error, actual minus predicted" of the previous part, now with a name.

#### Idea 1: what `r(h) = o(h)` claims

**Say it aloud.** Read `r(h) = o(h) as h→0` symbol by symbol as "r of h is little-o of h, as h goes to zero". By meaning: "r of h goes to zero faster than h does: the ratio r of h over h goes to zero". Do not say "r of h equals o of h" as if `o(h)` were a number or one particular function. The equals sign here is a historical habit; it means "belongs to the class of functions that are small compared with h". Two different remainders can both be `o(h)` without being equal to each other. Do not say "big O": that is a different statement, a bound instead of a limit.

**How to think about it.**

1. *What kind of object is `r`?* A function of the increment `h`, defined for `h` near zero.
2. *What kind of statement is `r(h) = o(h)`?* A statement about a limit: `lim_{h→0} r(h)/h = 0`. It is true or false for a given `r`. It is a statement about all small `h` at once, not about any single `h`.
3. *What does it compare?* The size of the error with the size of the input change. `|r(h)|/|h|` is the error as a fraction of the step. Little-o says that this fraction can be made smaller than any positive number by taking the step small enough.
4. *What would break it?* A remainder that is a fixed fraction of `h`, however small that fraction. `r(h) = 0.01h` has ratio `0.01` for every `h`. One percent never becomes less than one percent.
5. *What is the smallest example?* `r(h) = h²`: the ratio is `h²/h = h`, which goes to zero.
6. *What is it not saying?* It gives no rate. It does not say the error is "about h squared". It does not say the error is small at `h = 0.1`. It promises behaviour in the limit only.

**By hand, every step.** Test three remainders at `h = 1/10`, `1/100` and `1/1000`.

For `r(h) = h²`:

1. `h = 1/10`: `r = 1/100`. Ratio `r/h = (1/100) ÷ (1/10) = (1/100) × 10 = 1/10`.
2. `h = 1/100`: `r = 1/10000`. Ratio `(1/10000) × 100 = 1/100`.
3. `h = 1/1000`: `r = 1/1000000`. Ratio `1/1000`.
4. In general `r/h = h²/h = h` for `h ≠ 0`, and `h → 0`. So `h² = o(h)`. True.

For `r(h) = h/100` (the lesson's `0.01h`):

1. `h = 1/10`: `r = 1/1000`. Ratio `(1/1000) × 10 = 1/100`.
2. `h = 1/100`: `r = 1/10000`. Ratio `(1/10000) × 100 = 1/100`.
3. `h = 1/1000`: ratio `1/100` again.
4. In general `r/h = 1/100` for every `h ≠ 0`. The limit of a constant is that constant: `1/100`, not 0. So `h/100` is not `o(h)`. False.

For `r(h) = |h|^(3/2)`, which means `|h|` times `√|h|`:

1. In general, for `h > 0`: `|h| = h`, so `r/h = h·√h / h = √h`. (Cancel the nonzero factor `h`.)
2. For `h < 0`: `|h| = −h`, so `r/h = (−h)·√|h| / h = −√|h|`. (Cancel the nonzero factor `h`; the minus sign stays.) Example: `h = −1/100` gives `r = (1/100)·(1/10) = 1/1000` and `r/h = (1/1000) ÷ (−1/100) = −1/10 = −√|h|`.
3. Combine the two signs: `|r/h| = √|h|` for every `h ≠ 0`. A quantity tends to 0 exactly when its absolute value does (that is the meaning of `|r/h − 0| < ε`), so it is enough to show that `√|h|` tends to 0.
4. `h = 1/100`: `√h = 1/10`. `h = 1/10000`: `√h = 1/100`.
5. Does `√|h|` go to zero? Given `ε > 0`, choose `δ = ε²`. If `0 < |h| < ε²` then `√|h| < √(ε²) = ε`, because the square root is an increasing function on nonnegative numbers. So yes. `|h|^(3/2) = o(h)`. True.

A bound is enough, by the squeeze theorem of lesson 038. Exercise 10 below assumes `f(a+h) = f(a) + 4h + r(h)` and gives the bound `|r(h)| ≤ 7h²` near zero, not a formula for `r`. The coefficient 4 comes from that assumed decomposition. The steps from the inequality to `r(h) = o(h)`:

1. For `h ≠ 0` near zero, divide the inequality by the positive number `|h|`: `|r(h)/h| = |r(h)|/|h| ≤ 7h²/|h| = 7|h|`. (Dividing by a positive number keeps the direction; `h² = |h|²`.)
2. Unpack the absolute value: `−7|h| ≤ r(h)/h ≤ 7|h|`.
3. Both outer functions tend to 0 as `h → 0`: `7|h| → 7·0 = 0`, and `−7|h| → 0`.
4. The squeeze theorem: a function trapped between two functions with the same limit has that limit too. So `r(h)/h → 0`, which is `r(h) = o(h)`.
5. Subtract `f(a)` from the assumed decomposition and divide by `h ≠ 0`: `[f(a+h) − f(a)]/h = 4 + r(h)/h → 4 + 0 = 4`. This gives `f′(a) = 4`, as in the second direction of Idea 2 below. The remainder bound alone would not determine the coefficient.

Say it: "the ratio is trapped between minus seven times the absolute value of h and plus seven times the absolute value of h, both of which go to zero, so the ratio goes to zero."

**In Python, line by line.** The increments are powers of `1/4`, so that their square roots are exact powers of `1/2` and every number in the table is an exact fraction.

<!-- run:039-06 -->
```python
from fractions import Fraction

print(" k          h |  h^2 / h | (h/100) / h | |h|^(3/2) / h | |h|^(3/2) / h^2")
for k in [1, 2, 4, 8]:
    h = Fraction(1, 4 ** k)
    root_h = Fraction(1, 2 ** k)
    assert root_h * root_h == h
    r_square = h * h
    r_percent = h / 100
    r_three_halves = h * root_h
    print(f"{k:>2} {str(h):>10} | {str(r_square / h):>8} | {str(r_percent / h):>11} |"
          f" {str(r_three_halves / h):>13} | {str(r_three_halves / (h * h)):>15}")
```
<!-- out:039-06 -->
```text
 k          h |  h^2 / h | (h/100) / h | |h|^(3/2) / h | |h|^(3/2) / h^2
 1        1/4 |      1/4 |       1/100 |           1/2 |               2
 2       1/16 |     1/16 |       1/100 |           1/4 |               4
 4      1/256 |    1/256 |       1/100 |          1/16 |              16
 8    1/65536 |  1/65536 |       1/100 |         1/256 |             256

```

- `for k in [1, 2, 4, 8]` picks four sizes. `h = Fraction(1, 4 ** k)` is `1/4`, `1/16`, `1/256`, `1/65536`.
- `root_h = Fraction(1, 2 ** k)` is the square root of `h`, because `(1/2^k)² = 1/4^k`. The `assert` line checks that claim on every pass and would stop the program if it were false.
- `r_square`, `r_percent` and `r_three_halves` hold the three remainders `h²`, `h/100` and `h·√h` at this `h`.
- The `print` shows each remainder divided by `h`, and for the third remainder also divided by `h²`.

Read the columns downward. `h²/h` shrinks: `1/4`, `1/16`, `1/256`, `1/65536`. `(h/100)/h` stays at `1/100` in every row. `|h|^(3/2)/h` shrinks, but more slowly: `1/2`, `1/4`, `1/16`, `1/256`. The last column, `|h|^(3/2)/h²`, grows: 2, 4, 16, 256. That last column is the lesson's warning. The remainder `|h|^(3/2)` is `o(h)`, yet no constant `C` gives `|r(h)| ≤ C·h²` for all small `h`, because `r(h)/h²` exceeds every constant. Little-o of `h` promises "smaller than h in the limit" and nothing more.

#### Idea 2: differentiable means "linear prediction plus a little-o remainder"

**Say it aloud.** Read `f(a+h) = f(a) + mh + r(h), r(h)=o(h)` as "f of a plus h equals f of a, plus m h, plus r of h, where r of h is little-o of h". By meaning: "the new output is the old output, plus a fixed rate times the input change, plus an error that is negligible compared with the input change".

**How to think about it.** There are two descriptions of the same property, and the lesson claims they are equivalent. "Equivalent" means each one implies the other, so a proof needs two directions. Read the displayed equation as an exact decomposition: the equals sign is a true equality for every allowed `h`, because `r(h)` is defined as whatever is left over. All the content is in the side condition `r(h) = o(h)`. Without that condition the equation would hold for every `m` and would say nothing.

**By hand, every step.** First direction. Assume `f` is differentiable at `a` with `f′(a) = m`. Show the decomposition with a little-o remainder.

1. Define `r(h) = f(a+h) − f(a) − mh` for every allowed `h`. (A definition; nothing to prove.)
2. Add `f(a) + mh` to both sides: `f(a+h) = f(a) + mh + r(h)`. (Rearranging step 1. The decomposition holds.)
3. For `h ≠ 0`, divide step 1 by `h`: `r(h)/h = [f(a+h) − f(a)]/h − m`. (Divide each term by the nonzero number `h`; `mh/h = m`.)
4. Take the limit as `h → 0`. The difference quotient has limit `m`. (This is the assumption `f′(a) = m`; it is used here and only here.) The constant `m` has limit `m`. The limit of a difference is the difference of the limits. (Limit law, lesson 038.)
5. So `r(h)/h → m − m = 0`. That is the definition of `r(h) = o(h)`.

Second direction. Assume `f(a+h) = f(a) + mh + r(h)` with `r(h) = o(h)`. Show `f′(a)` exists and equals `m`.

1. Subtract `f(a)` from both sides: `f(a+h) − f(a) = mh + r(h)`.
2. For `h ≠ 0`, divide by `h`: `[f(a+h) − f(a)]/h = m + r(h)/h`.
3. Take the limit as `h → 0`. The constant `m` has limit `m`. `r(h)/h` has limit 0. (This is the assumption `r(h) = o(h)`; it is used here and only here.) The limit of a sum is the sum of the limits.
4. So the difference quotient has the limit `m + 0 = m`. The limit exists and is finite, so `f` is differentiable at `a`, and `f′(a) = m`.

A concrete case beyond the square. Take `f(x) = x³` at `a = 1`.

1. Expand: `(1 + h)³ = (1 + h)(1 + h)² = (1 + h)(1 + 2h + h²)`. (Use the square expansion with `a = 1`.)
2. Distribute: `1·(1 + 2h + h²) + h·(1 + 2h + h²) = 1 + 2h + h² + h + 2h² + h³`.
3. Collect like terms: `1 + 3h + 3h² + h³`.
4. Match with `f(a) + mh + r(h)`: `f(1) = 1`, `m = 3`, and `r(h) = 3h² + h³`.
5. Test the remainder: `r(h)/h = 3h + h²` for `h ≠ 0`, which goes to `0 + 0 = 0`. So `r(h) = o(h)`, and by the second direction `f′(1) = 3`.

Check by a different route: at `h = 1/10`, `(11/10)³ = 1331/1000`. The linear prediction is `1 + 3/10 = 1300/1000`. The remainder is `31/1000`. The formula gives `3·(1/100) + 1/1000 = 30/1000 + 1/1000 = 31/1000`. They agree.

#### Idea 3: only one coefficient works

**Say it aloud.** "The coefficient m is unique" reads by meaning as: "if some number m gives a little-o remainder, no other number does".

**By hand, every step.** Suppose two numbers `m` and `q` both work, with remainders `r₁` and `r₂` that are both `o(h)`.

1. Write both decompositions: `f(a+h) = f(a) + mh + r₁(h)` and `f(a+h) = f(a) + qh + r₂(h)`.
2. Subtract the second from the first: `0 = (m − q)h + r₁(h) − r₂(h)`. (The left sides are equal; `f(a)` cancels.)
3. Move the remainders: `(m − q)h = r₂(h) − r₁(h)`.
4. For `h ≠ 0`, divide by `h`: `m − q = r₂(h)/h − r₁(h)/h`.
5. Take the limit as `h → 0`. The right side has limit `0 − 0 = 0`. (Both remainders are `o(h)`.) The left side does not depend on `h`, so its limit is itself.
6. So `m − q = 0`, which means `m = q`.

With numbers: for `x²` at 3 the true coefficient is 6. Try `q = 59/10` instead. The remainder becomes `(6h + h²) − (59/10)h = h/10 + h²`, and the ratio is `1/10 + h`, which goes to `1/10`, not to 0. The wrong coefficient leaves an error that is a fixed fraction of the step.

**In Python, line by line.**

<!-- run:039-07 -->
```python
from fractions import Fraction

def remainder(a, h, m):
    return (a + h) ** 2 - a ** 2 - m * h

a = Fraction(3)
print("candidate m |  r/h at h=1/10  h=1/100  h=1/1000  h=1/10000")
for m in [Fraction(59, 10), Fraction(6), Fraction(61, 10)]:
    ratios = []
    for power in [1, 2, 3, 4]:
        h = Fraction(1, 10 ** power)
        ratios.append(remainder(a, h, m) / h)
    print(f"{str(m):>11} | " + "  ".join(f"{str(x):>9}" for x in ratios))
```
<!-- out:039-07 -->
```text
candidate m |  r/h at h=1/10  h=1/100  h=1/1000  h=1/10000
      59/10 |       1/5     11/100   101/1000  1001/10000
          6 |      1/10      1/100     1/1000    1/10000
      61/10 |         0     -9/100   -99/1000  -999/10000

```

- `def remainder(a, h, m)` returns the output change of the squaring function minus the candidate linear prediction `m·h`.
- The outer loop tries three candidate coefficients: `59/10`, `6` and `61/10`.
- `ratios = []` starts an empty list. The inner loop computes `r(h)/h` for `h = 1/10, 1/100, 1/1000, 1/10000` and `append` adds each ratio to the end of the list.
- The `print` joins the four ratios into one row. `"  ".join(...)` puts two spaces between the pieces.

For `m = 6` the ratios are `1/10, 1/100, 1/1000, 1/10000`: they go to zero. For `m = 59/10` they are `1/5, 11/100, 101/1000, 1001/10000`: they approach `1/10`. For `m = 61/10` they are `0, −9/100, −99/1000, −999/10000`: they approach `−1/10`. Look at the first of those: at `h = 1/10` the wrong coefficient `61/10` has remainder exactly zero, because the difference quotient at `h = 1/10` is exactly `6 + 1/10`. A perfect fit at one increment says nothing about the limit. Only one candidate passes the test at every small increment. This is a second way to understand the derivative: it is the single slope for which the leftover error vanishes faster than the step.

#### Idea 4: measuring the order of a remainder on log–log axes

Suppose a remainder behaves like `r(h) = C·h^p` for a positive constant `C` and an exponent `p`. The exponent `p` is called the **order** of the remainder. A logarithm turns this power law into a straight line. Lesson 014 gave the laws `log(xy) = log x + log y`, `log(x/y) = log x − log y` and `log(x^p) = p·log x`. A real logarithm needs a positive input, so this part uses only positive increments `h > 0`, and `C > 0` makes `r(h)` positive too. For a remainder that can be negative, or for negative increments, the same reading is made with sizes: if `|r(h)| = C·|h|^p` for `h ≠ 0`, then `log |r| = log C + p·log |h|`. (Snippet 039-19 below takes `abs` of the remainder for this reason.)

**Say it aloud.** Read `log r = log C + p·log h` as "log of r equals log of C plus p times log of h". By meaning: "on axes that show the logarithm of h across and the logarithm of r up, a power law is a straight line, and its slope is the exponent".

**How to think about it.** A plot with ordinary axes cannot show `h = 0.1` and `h = 0.0001` together: the small values pile up at the left edge. A **log–log plot** spaces the axes by powers of ten, so each step from `10⁻¹` to `10⁻²` to `10⁻³` has the same width. On such a plot the question "how fast does the error shrink?" becomes "how steep is the line?". Slope 1 means the error shrinks in proportion to `h`. Slope 2 means that dividing `h` by ten divides the error by a hundred. A remainder that is `o(h)` and behaves like a power has slope greater than 1.

**By hand, every step.** Measure the slope for `r(h) = h²` from two points, using base-ten logarithms.

1. At `h = 1/10`: `log₁₀ h = −1`. `r = 1/100`, so `log₁₀ r = −2`.
2. At `h = 1/100`: `log₁₀ h = −2`. `r = 1/10000`, so `log₁₀ r = −4`.
3. Rise: `−4 − (−2) = −2`. Run: `−2 − (−1) = −1`.
4. Slope: `(−2)/(−1) = 2`. The slope is the exponent of `h²`.

Now `r(h) = 3h² + h³`, the remainder of the cube at `a = 1`. It is not a pure power, so the slope between two points is not exactly 2.

1. At `h = 1/10`: `r = 3/100 + 1/1000 = 31/1000`.
2. At `h = 1/100`: `r = 3/10000 + 1/1000000 = 301/1000000`.
3. Ratio of the two remainders: `(31/1000) ÷ (301/1000000) = 31000/301`, which is about 102.99.
4. Read the two points from left to right: subtract the smaller-`h` point from the larger-`h` point. The rise is `log₁₀ r(1/10) − log₁₀ r(1/100) = log₁₀(r(1/10) / r(1/100))` (quotient law of logarithms, lesson 014) `= log₁₀(31000/301)`.
5. The run is `log₁₀(1/10) − log₁₀(1/100) = −1 − (−2) = 1`: one power of ten.
6. Slope: rise divided by run, `log₁₀(31000/301) / 1 = log₁₀(31000/301) ≈ 2.0128`, rounded to four decimal places. That is a little more than 2, because `log₁₀(100) = 2` and `31000/301 > 100`. (Reading from right to left instead flips the sign of both rise and run and gives the same slope, as in the `h²` calculation above.) The snippet below prints 2.0128.
7. As `h` shrinks, the term `h³` matters less and less beside `3h²`, and the slope approaches 2.

**In Python, line by line.** This snippet uses `math.log10` for single numbers first, and then NumPy for the whole list at once. **NumPy** is the array library used throughout machine learning; an **array** is a block of numbers of one type on which arithmetic acts entry by entry.

<!-- run:039-08 -->
```python
import math
import numpy as np

remainders = {
    "h^2            (square at 3)": lambda h: h ** 2,
    "3h^2 + h^3     (cube at 1)  ": lambda h: 3 * h ** 2 + h ** 3,
    "|h|^(3/2)                   ": lambda h: abs(h) ** 1.5,
    "h/100          (not o(h))   ": lambda h: h / 100,
}
steps = [10.0 ** -k for k in range(1, 6)]

print("slope between neighbouring steps (plain Python, math.log10)")
for name, r in remainders.items():
    slopes = []
    for big, small in zip(steps, steps[1:]):
        rise = math.log10(r(small)) - math.log10(r(big))
        run = math.log10(small) - math.log10(big)
        slopes.append(rise / run)
    print(" ", name, " ".join(f"{s:.4f}" for s in slopes))

print("one fitted slope through all five points (NumPy)")
h = np.array(steps)
for name, r in remainders.items():
    slope, intercept = np.polyfit(np.log10(h), np.log10(r(h)), 1)
    print(" ", name, f"{slope:.4f}")
```
<!-- out:039-08 -->
```text
slope between neighbouring steps (plain Python, math.log10)
  h^2            (square at 3) 2.0000 2.0000 2.0000 2.0000
  3h^2 + h^3     (cube at 1)   2.0128 2.0013 2.0001 2.0000
  |h|^(3/2)                    1.5000 1.5000 1.5000 1.5000
  h/100          (not o(h))    1.0000 1.0000 1.0000 1.0000
one fitted slope through all five points (NumPy)
  h^2            (square at 3) 2.0000
  3h^2 + h^3     (cube at 1)   2.0030
  |h|^(3/2)                    1.5000
  h/100          (not o(h))    1.0000

```

- `import math` and `import numpy as np` load the two libraries. `np` is the conventional short name for NumPy.
- `remainders = {...}` is a dictionary: each text label is paired with a small function. `lambda h: h ** 2` is a function written in one line; it takes `h` and returns `h ** 2`.
- `steps = [10.0 ** -k for k in range(1, 6)]` builds the list `0.1, 0.01, 0.001, 0.0001, 0.00001`. These are floats.
- `for big, small in zip(steps, steps[1:])` walks through neighbouring pairs: `(0.1, 0.01)`, `(0.01, 0.001)`, and so on. `steps[1:]` is the list without its first entry, and `zip` pairs the two lists entry by entry.
- `rise` is the change in `log₁₀ r` and `run` is the change in `log₁₀ h`. `rise / run` is the slope between the two points, as in the hand calculation.
- `h = np.array(steps)` turns the list into a NumPy array. `r(h)` then applies the remainder to all five entries at once, and `np.log10(...)` takes all five logarithms at once.
- `np.polyfit(x, y, 1)` returns the slope and intercept of the straight line that fits the points `(x, y)` best in the least-squares sense (the line that makes the sum of squared vertical distances smallest). The `1` asks for a polynomial of degree one, which is a line.

Read the first block. `h²` has slope 2.0000 between every pair. The cube's remainder has slopes 2.0128, 2.0013, 2.0001, 2.0000: they approach 2 from above. `|h|^(3/2)` has slope 1.5000. `h/100` has slope 1.0000. The fitted slopes in the second block say the same with one number each (2.0030 for the cube, because the fit includes the largest steps, where the `h³` term still matters). For an exact power law `|r(h)| = C·|h|^p` with `C > 0`, the ratio `|r(h)|/|h| = C·|h|^(p−1)` tends to zero exactly when `p > 1`. The sampled slopes alone do not establish a power law or a limit. A general little-o remainder need not have a limiting slope above 1; Problem 5 gives counterexamples.

**Picture.** Look first at the grey dashed line. It is `r = h`, slope 1, the boundary case: a remainder as large as the step itself. Both axes are logarithmic, but their labelled ticks are spaced differently. Along the bottom, each labelled tick is a factor of ten smaller than the one to its right (`10⁻¹`, `10⁻²`, …). Up the side, the labelled ticks are a factor of a hundred apart (`10⁻²`, `10⁻⁴`, `10⁻⁶`, …): one vertical tick is two powers of ten. The blue circles are the remainder `h²` of the square at 3; the green triangles are the remainder `3h² + h³` of the cube at 1. The blue points fall one labelled vertical tick, which is two powers of ten, for each tick to the left: slope 2. The green points fall slightly farther; their slopes approach 2 as the increments shrink. (Check one step: `h` goes from `10⁻¹` to `10⁻²` and `h²` goes from `10⁻²` to `10⁻⁴`.) The orange squares are `|h|^(3/2)`, slope 1.5: three powers of ten down for every two ticks to the left, steeper than the grey line, less steep than the blue. The red crosses are `h/100`: they start low, but they run parallel to the grey line, slope 1: one power of ten (half a vertical tick) for each tick to the left. For these known formulas, the power-law slopes explain why the first three remainders are `o(h)` and `h/100` is not. The formulas and the limit of `r(h)/h` establish this; a finite plot alone cannot decide it.

![Log-log plot of four remainders against the increment h: h squared with slope 2 and the cube remainder with slope approaching 2, h to the three halves with slope 1.5, and h over 100 parallel to the reference line of slope 1](../../figures/039_remainder_loglog.png)

**Common mistake.** The wrong move is to call an error "little-o of h" because it is small at the one `h` that was tried. At `h = 1/10` the remainder `h/100` equals `1/1000`, and the remainder `h²` equals `1/100`. The one that is not `o(h)` is ten times smaller at that step. Snippet 039-06 shows what one sample hides: the ratio for `h/100` never moves from `1/100`, and the ratio for `h²` falls below it as soon as `h < 1/100`. How to notice the mistake: the claim was made from a single increment. The repair: compute the ratio `r(h)/h` at a sequence of shrinking increments, or measure the slope on log–log axes, and for a proof, simplify `r(h)/h` and take its limit.

**Why a researcher cares.** The order of an error is how numerical evidence is read in practice. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) reports that the whole-model gradient check has relative error `2·10⁻⁷` and argues that this is truncation error and not a bug, with this sentence: growing the step tenfold grows the error a hundredfold, "the O(ε²) signature". That is a slope-2 reading on log–log axes, the reading practised here. A researcher who cannot make this argument cannot tell a correct gradient with a visible truncation error from a wrong gradient, and will either chase a bug that does not exist or accept one that does.

## The derivative is linear on increments

For real inputs and outputs, define the derivative map at a by `Df(a)[h]=f′(a)h`. It is a linear map of the increment h: it preserves addition and scalar multiplication. Every linear map T:ℝ→ℝ has this form, because `T(h)=T(h·1)=hT(1)`.

The approximation to the output is `f(a)+Df(a)[h]`. As a function of the new input x=a+h, it is `f(a)+f′(a)(x−a)`, the **tangent line**. It is generally affine, since the output offset need not vanish. Calling the entire tangent formula “a linear map” would lose that distinction. The derivative is the linear response of output changes to input changes at a fixed base point.

Different base points can have different derivative maps. For x², the map at three sends h to 6h, while the map at −2 sends h to −4h. Later, a multivariable derivative will use a matrix for this same role: input increments map linearly to predicted output increments. That extension still needs its own definition and proof; these scalar calculations do not establish it by analogy.

### Step by step: the derivative as a map that acts on increments

This part separates three objects that are often blurred: the derivative value `f′(a)` (a number), the derivative map `Df(a)` (a function that takes an increment and returns a predicted output change), and the tangent line (a function that takes an input and returns a predicted output).

A **map** is another word for a function. Lesson 023 defined a **linear map** `T` as one that satisfies two rules for all inputs `u`, `v` and every scalar `c`: `T(u + v) = T(u) + T(v)` (it preserves addition) and `T(cu) = cT(u)` (it preserves scalar multiplication). An **affine map** is a linear map plus a constant.

Two pieces of notation. `T:ℝ→ℝ` is read "T from the reals to the reals": `ℝ` is the set of real numbers (lesson 009), the colon says "is a function", the set before the arrow is where the inputs come from and the set after it is where the outputs land. So the lesson's sentence "every linear map T:ℝ→ℝ has this form" says "every linear function that takes one real number and returns one real number is multiplication by a fixed number". The arrow with a bar, `↦`, is read "maps to" and names a function by its rule without giving it a letter: `h ↦ 6h` is "h maps to six h", the function that takes an input `h` and returns `6h`. Do not confuse the two arrows: `→` sits between two sets, `↦` sits between an input and the formula for its output.

#### Idea 1: `Df(a)[h] = f′(a)h`

**Say it aloud.** Read `Df(a)[h] = f′(a)h` symbol by symbol as "D f at a, applied to h, equals f prime of a times h". By meaning: "the derivative map at the base point a takes an input change h and returns the predicted output change, which is the derivative times h". The square brackets around `h` are a convention: they mark the argument of the linear map and keep it apart from the base point in round brackets. Do not read `Df(a)[h]` as "D times f times a times h".

**How to think about it.**

1. *What kind of object is `Df(a)`?* A function from increments to predicted output changes. Its input is an input change, in input units. Its output is an output change, in output units.
2. *What is fixed and what varies?* The function `f` and the base point `a` are fixed; they select which map is meant. The increment `h` is the map's input and varies freely. The map is defined for every real `h`, large or small; the claim that it predicts well is made only for small `h`.
3. *What is the smallest example?* For `x²` at `a = 3`: `Df(3)[h] = 6h`. The increment `1/10` is sent to `6/10`.
4. *What would break linearity?* Adding a constant. `h ↦ 6h + 9` is not linear, because it sends 0 to 9, and every linear map sends 0 to 0.
5. *What is it not saying?* It does not say `f` is linear. `f(x) = x²` is not linear: `f(1 + 1) = 4` and `f(1) + f(1) = 2`. The derivative map is a linear stand-in for the change of `f` near one base point.

**By hand, every step.** Check both linearity rules for the map `T(h) = 6h`.

1. Addition, with numbers. `T(1/10 + 2/10) = T(3/10) = 18/10`. Separately, `T(1/10) + T(2/10) = 6/10 + 12/10 = 18/10`. Equal.
2. Addition, with symbols. `T(h₁ + h₂) = 6(h₁ + h₂) = 6h₁ + 6h₂ = T(h₁) + T(h₂)`. (Distributive law.)
3. Scalar multiplication, with numbers. `T(5 · 1/10) = T(5/10) = 30/10`. Separately, `5 · T(1/10) = 5 · 6/10 = 30/10`. Equal.
4. Scalar multiplication, with symbols. `T(ch) = 6(ch) = c(6h) = cT(h)`. (Multiplication is associative and commutative.)

Now the converse fact from the lesson: every linear map `T` from the real numbers to the real numbers is multiplication by one fixed number.

1. Take any real `h`. Write `h = h · 1`. (One is the multiplicative identity.)
2. Apply `T`: `T(h) = T(h · 1)`.
3. Use the scalar rule with scalar `h` and input 1: `T(h · 1) = h · T(1)`.
4. `T(1)` is one fixed number; call it `m`. So `T(h) = mh` for every `h`.

So a linear map on real numbers is determined by one number, its value at 1. For the derivative map that number is `Df(a)[1] = f′(a)`. This is why, for functions of one real variable, people say "the derivative is a number". The number and the map carry the same information. In several variables (lesson 045) the map is still linear but needs a whole matrix of numbers, and the distinction can no longer be skipped.

#### Idea 2: the tangent line is affine, not linear

**Say it aloud.** Read `f(a)+f′(a)(x−a)` as "f of a, plus f prime of a times the quantity x minus a". By meaning: "start at the old output, and add the derivative times how far the input x is from the base point". This is the tangent line as a function of the input `x`.

**How to think about it.** Two coordinate systems describe the same line. In *increment coordinates* the horizontal variable is `h` (distance from the base point) and the vertical variable is the predicted output change; the line passes through the origin, and it is the linear map `h ↦ f′(a)h`. In *input–output coordinates* the horizontal variable is `x = a + h` and the vertical variable is the predicted output; the same line now passes through the point `(a, f(a))`, usually not through the origin, and it is the affine map `x ↦ f(a) + f′(a)(x − a)`. Moving between them is a shift: subtract `a` from the input, subtract `f(a)` from the output.

**By hand, every step.** The tangent line of `x²` at `a = 3`.

1. Substitute `f(3) = 9` and `f′(3) = 6`: `L(x) = 9 + 6(x − 3)`.
2. Distribute: `9 + 6x − 18`.
3. Collect: `L(x) = 6x − 9`. The slope is 6 and the intercept is −9.
4. Test the addition rule: `L(1 + 1) = L(2) = 12 − 9 = 3`. Separately, `L(1) + L(1) = (6 − 9) + (6 − 9) = −3 + −3 = −6`. Not equal. `L` is not linear.
5. Test the value at zero: `L(0) = −9`, not 0. A linear map must send 0 to 0.

So the tangent line is affine. Only its slope part, `h ↦ 6h`, is linear.

Check by a different route that `L` is the tangent line: at `x = 3`, `L(3) = 18 − 9 = 9 = f(3)`, so it passes through the base point; and its slope 6 equals `f′(3)`.

#### Idea 3: each base point has its own map

**By hand, every step.** For `f(x) = x²`, `f′(a) = 2a`.

1. At `a = 3`: `Df(3)[h] = 6h`. The increment `1/10` is sent to `6/10`.
2. At `a = −2`: `Df(−2)[h] = −4h`. The increment `1/10` is sent to `−4/10`. A step to the right lowers the output there.
3. At `a = 0`: `Df(0)[h] = 0h = 0`. Every increment is sent to 0: to first order the output does not move.

**In Python, line by line.**

<!-- run:039-09 -->
```python
from fractions import Fraction
import numpy as np

def derivative_map(a):
    slope = 2 * a
    def T(h):
        return slope * h
    return T

def tangent_line(a):
    def L(x):
        return a * a + 2 * a * (x - a)
    return L

T = derivative_map(Fraction(3))
L = tangent_line(Fraction(3))
h1, h2, c = Fraction(1, 10), Fraction(2, 10), Fraction(5)

print("derivative map T(h) = 6h")
print("  T(h1 + h2) =", T(h1 + h2), "  T(h1) + T(h2) =", T(h1) + T(h2))
print("  T(c * h1)  =", T(c * h1), "  c * T(h1)     =", c * T(h1))
print("  T(0)       =", T(Fraction(0)))
print("tangent line L(x) = 9 + 6(x - 3)")
print("  L(1 + 1)   =", L(Fraction(2)), "  L(1) + L(1)   =", L(Fraction(1)) + L(Fraction(1)))
print("  L(0)       =", L(Fraction(0)))

print("the map at three base points, applied to h = 1/10")
for a in [Fraction(3), Fraction(-2), Fraction(0)]:
    print(f"  a = {str(a):>2}: Df(a)[1/10] = {derivative_map(a)(h1)}")

increments = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
print("NumPy, five increments at once, a = 3")
print("  predicted changes:", derivative_map(3.0)(increments))
print("  actual changes:   ", np.round((3.0 + increments) ** 2 - 9.0, 10))
```
<!-- out:039-09 -->
```text
derivative map T(h) = 6h
  T(h1 + h2) = 9/5   T(h1) + T(h2) = 9/5
  T(c * h1)  = 3   c * T(h1)     = 3
  T(0)       = 0
tangent line L(x) = 9 + 6(x - 3)
  L(1 + 1)   = 3   L(1) + L(1)   = -6
  L(0)       = -9
the map at three base points, applied to h = 1/10
  a =  3: Df(a)[1/10] = 3/5
  a = -2: Df(a)[1/10] = -2/5
  a =  0: Df(a)[1/10] = 0
NumPy, five increments at once, a = 3
  predicted changes: [-1.2 -0.6  0.   0.6  1.2]
  actual changes:    [-1.16 -0.59  0.    0.61  1.24]

```

- `def derivative_map(a)` builds and returns a function. Inside it, `slope = 2 * a` computes `f′(a)` once. The inner `def T(h)` is the map itself; it remembers `slope`. `return T` hands back the map, not a number. Say: "derivative map of a returns the function that multiplies by two a".
- `def tangent_line(a)` builds the affine function `L(x) = a² + 2a(x − a)` in the same way.
- `T = derivative_map(Fraction(3))` binds `T` to the map `h ↦ 6h`. `L = tangent_line(Fraction(3))` binds `L` to `x ↦ 9 + 6(x − 3)`.
- The first three result-printing lines test the two linearity rules and the value at zero for `T`.
- The next two result-printing lines test the addition rule and the value at zero for `L`. They do not test its scalar-multiplication rule.
- The `for` loop builds the map at three base points and applies each one to the same increment. `derivative_map(a)(h1)` first calls `derivative_map(a)` to get a map and then calls that map on `h1`.
- `increments = np.array([...])` holds five increments. `derivative_map(3.0)(increments)` multiplies all five by 6 at once: arithmetic between a number and an array acts on every entry.
- The last line computes the actual output changes `(3 + h)² − 9` for all five increments. `np.round(..., 10)` rounds to ten decimal places so that float rounding in the last digits does not clutter the display.

Read the output. For `T` both rules hold: `9/5` equals `9/5`, and `3` equals `3`; `T(0) = 0`. For `L` the addition rule fails, `3` against `−6`, and `L(0) = −9`. At the three base points the same increment `1/10` is sent to `3/5`, `−2/5` and `0`. In the NumPy rows, compare predicted with actual: `1.2` against `1.24` for `h = 0.2`, and `0.6` against `0.61` for `h = 0.1`. The differences, `0.04` and `0.01`, are `h²`.

**Picture.** Look at the left panel first. Its horizontal axis is the increment `h` and its vertical axis is the predicted output change. The orange line is the derivative map `h ↦ 6h` at the base point 3. It passes through the origin, marked by a black dot: zero input change predicts zero output change. The blue dashed curve is the actual change `6h + h²`; near the origin it cannot be told from the line. Now the right panel. Its axes are the input `x` and the output `y`. The same orange line appears again, as the tangent line `y = 9 + 6(x − 3)`, and the black dot is now at `(3, 9)`. The line misses the origin of this panel: it crosses the vertical axis at −9, marked by a cross. Conclude: the two panels show one line in two coordinate systems. Measured from the base point it is linear. Measured from the origin of the input–output plane it is affine.

![Two panels: on the left the derivative map 6h through the origin of increment coordinates; on the right the tangent line through (3, 9) in input-output coordinates, crossing the vertical axis at minus 9](../../figures/039_linear_vs_affine.png)

**Common mistake.** The wrong move is to predict a change at one base point with the derivative from another. Here the slope at 3 is used to predict the change near −2:

<!-- run:039-10 -->
```python
from fractions import Fraction

def f(x):
    return x * x

h = Fraction(1, 10)
base = Fraction(-2)
actual_change = f(base + h) - f(base)
wrong = 2 * Fraction(3) * h
right = 2 * base * h
print("actual change of x^2 from -2 to -19/10:", actual_change)
print("predicted with the map at  3:", wrong, " error", actual_change - wrong)
print("predicted with the map at -2:", right, " error", actual_change - right)
```
<!-- out:039-10 -->
```text
actual change of x^2 from -2 to -19/10: -39/100
predicted with the map at  3: 3/5  error -99/100
predicted with the map at -2: -2/5  error 1/100

```

The map from the wrong base point predicts a rise of `3/5` where the output falls by `39/100`: the prediction has the wrong sign and is wrong by almost a whole unit. The map from the right base point is wrong by `1/100`, which is `h²`. How to notice the mistake: every derivative value must be said with its base point, "f prime at minus two", never "the derivative" alone. The repair: recompute the derivative at the point where the step starts. In training code this is the reason a gradient is recomputed after every parameter update: the old gradient belongs to the old parameters.

**Why a researcher cares.** Backpropagation is built from derivative maps, one per layer. Each layer's `backward` method applies a linear map to an incoming array of sensitivities. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py) the `Linear` layer computes `y = x @ W + b` in `forward` (an affine function of `x`, with the constant `b`), and its `backward` returns `dy @ self.params["W"].T` (line 155): the bias `b` does not appear in that line, because a constant added to the output cancels in every difference, as in Idea 4 of the previous part. [Chapter 15, section 15.4](../../../tutorial/15_backprop_by_hand.md) derives that formula. Lesson 045 of this course replaces the single number `f′(a)` by a matrix, the Jacobian, with the same role: increments in, predicted output changes out. A researcher who thinks of a derivative only as "a slope" has no way to make sense of that matrix; one who thinks "linear map on increments at a base point" needs to change nothing.

## Differentiability forces continuity

Suppose f is differentiable at a with derivative m. Its difference quotient approaches m, so it is bounded in magnitude by |m|+1 for sufficiently small nonzero h. Multiplying by |h| gives:

```text
|f(a+h)−f(a)| ≤ (|m|+1)|h|.
```

For any requested output tolerance ε>0, require h to be inside that neighborhood and also |h|<ε/(|m|+1). Then the output change is below ε; at h=0 it is zero. This proves continuity at a, including the quantifier needed to turn a quotient bound into an output bound.

The converse is false. For f(x)=|x| at zero, |f(h)−f(0)|=|h|, so it is continuous. Its difference quotient is one for h>0 and −1 for h<0. The one-sided limits disagree, hence the derivative does not exist. A function can have arbitrarily small output changes without having a single linear coefficient that approximates all those changes.

### Step by step: why a derivative forces continuity, and why the reverse fails

This part restates the theorem, lists what may be assumed, and goes through the proof one inequality at a time. Then it takes the counterexample `|x|` apart.

Recall from lesson 038: `f` is **continuous at a** when for every `ε > 0` there is a `δ > 0` such that `|f(x) − f(a)| < ε` for every `x` in the domain with `|x − a| < δ`. With `x = a + h` this reads: `|f(a+h) − f(a)| < ε` whenever `|h| < δ`. In words: small input changes produce small output changes.

#### Idea 1: the theorem and its proof

**Say it aloud.** Read `|f(a+h)−f(a)| ≤ (|m|+1)|h|` as "the absolute value of f of a plus h minus f of a is at most the quantity absolute value of m plus one, times the absolute value of h". By meaning: "near the base point, the output cannot move more than a fixed multiple of how far the input moved". The theorem itself is said: "if f is differentiable at a, then f is continuous at a".

**How to think about it.**

1. *What kind of statement is this?* An implication with a hypothesis (the derivative at `a` exists) and a conclusion (continuity at `a`).
2. *What may be assumed?* Only that the difference quotient has a finite limit `m` as `h → 0`.
3. *What must be produced?* For each `ε`, a `δ`.
4. *What is the idea?* The output change equals quotient times `h`. The quotient stays near `m`, so it is bounded. A bounded number times something going to zero goes to zero.
5. *What is it not saying?* It does not say the bound `(|m| + 1)|h|` holds for all `h`. It holds for `h` close enough to zero, and the proof must say how close. It does not say `f` is continuous anywhere other than at `a`.

**By hand, every step.** Write `Q(h)` for the difference quotient `[f(a+h) − f(a)]/h`, defined for allowed `h ≠ 0`.

1. Hypothesis: `Q(h) → m` as `h → 0`.
2. Apply the definition of the limit with the particular tolerance 1. (The definition works for every positive tolerance, so it works for 1.) It gives a number `δ₁ > 0` such that `0 < |h| < δ₁` implies `|Q(h) − m| < 1`.
3. Bound the quotient itself. Write `Q(h) = (Q(h) − m) + m`. By the triangle inequality (lesson 037: `|u + v| ≤ |u| + |v|`), `|Q(h)| ≤ |Q(h) − m| + |m| < 1 + |m|` for `0 < |h| < δ₁`.
4. Recover the output change. By the definition of `Q`, `f(a+h) − f(a) = Q(h)·h` for `h ≠ 0`. (Multiply the quotient by `h`.)
5. Take absolute values: `|f(a+h) − f(a)| = |Q(h)|·|h|`. (The absolute value of a product is the product of the absolute values.)
6. Insert the bound from step 3: `|f(a+h) − f(a)| ≤ (|m| + 1)|h|` for `0 < |h| < δ₁`. (Multiplying an inequality by the positive number `|h|` keeps its direction.)
7. Now let `ε > 0` be given. Choose `δ = min(δ₁, ε/(|m| + 1))`. Both numbers are positive, so `δ > 0`. The division is allowed because `|m| + 1 ≥ 1 > 0`.
8. Take any `h` with `0 < |h| < δ`. Then `|h| < δ₁`, so step 6 applies; and `|h| < ε/(|m| + 1)`. So `|f(a+h) − f(a)| ≤ (|m| + 1)|h| < (|m| + 1)·ε/(|m| + 1) = ε`.
9. The case `h = 0`: `|f(a) − f(a)| = 0 < ε`.
10. Steps 8 and 9 cover every `h` with `|h| < δ`. That is continuity at `a`.

Where the hypothesis was used: once, in step 2. Why the "+1": the proof needs some bound on `|Q(h)|`, and `|m|` alone is not a valid one, because `Q(h)` can be larger than `m` in absolute value (for `x²` at 3, `Q(1/2) = 6.5 > 6`). Any positive number in place of 1 would do. Why two conditions in `δ`: `δ₁` makes the bound valid, and `ε/(|m| + 1)` makes the bound small enough. This is the "quantifier needed to turn a quotient bound into an output bound" in the lesson's words.

Now with numbers: `f(x) = x²`, `a = 3`, `m = 6`, and the request `ε = 7/100`.

1. `Q(h) = 6 + h`, so `|Q(h) − 6| = |h|`, which is below 1 when `|h| < 1`. Take `δ₁ = 1`.
2. Bound: `|Q(h)| < 7` for `0 < |h| < 1`, so `|f(3+h) − 9| ≤ 7|h|`.
3. `δ = min(1, (7/100)/7) = min(1, 1/100) = 1/100`.
4. Test `h = 9/1000`, which is inside: the output change is `6·(9/1000) + (9/1000)² = 54/1000 + 81/1000000 = 54081/1000000`. Compare with `ε = 70000/1000000`. It is below.

**Picture.** Look first at the black dot at `(3, 9)` and the two grey dashed lines through it. Their slopes are `+7` and `−7`, which is `±(|m| + 1)` for `m = 6`. They bound a shaded double wedge. The blue curve `y = x²` stays inside the wedge for every input between 2 and 4, that is for `|h| < 1`; the vertical dotted lines mark that range. Outside it the curve is allowed to leave the wedge, and on the right it does. Conclude: inside the wedge the output is trapped within `7|h|` of 9, so squeezing `h` toward zero squeezes the output toward 9. That squeeze is continuity.

![The curve y equals x squared near (3, 9), enclosed between two lines of slope plus and minus 7 through that point for inputs between 2 and 4](../../figures/039_continuity_wedge.png)

#### Idea 2: the converse fails at a corner

The **converse** of "if P then Q" is "if Q then P". A true statement can have a false converse. To show that a converse is false, one counterexample is enough.

**Say it aloud.** "The converse is false" reads by meaning: "continuous at a does not imply differentiable at a; the absolute value function at zero is continuous and has no derivative".

**By hand, every step.** `f(x) = |x|` at `a = 0`.

1. Continuity: `|f(h) − f(0)| = ||h| − 0| = |h|`. Given `ε`, choose `δ = ε`; then `|h| < δ` gives `|f(h) − f(0)| < ε`. So `f` is continuous at 0.
2. Quotient for a positive increment, `h = 1/4`: `f(1/4) = 1/4`, so the quotient is `(1/4 − 0)/(1/4) = 1`.
3. Quotient for any `h > 0`: `|h| = h`, so the quotient is `h/h = 1`.
4. Quotient for a negative increment, `h = −1/4`: `f(−1/4) = 1/4`, so the quotient is `(1/4 − 0)/(−1/4) = −1`.
5. Quotient for any `h < 0`: `|h| = −h`, so the quotient is `(−h)/h = −1`.
6. The right-hand limit is 1 and the left-hand limit is −1. A two-sided limit exists only when both one-sided limits exist and agree (lesson 038). They do not agree. So `f′(0)` does not exist.

In little-o language: is there one `m` with `|h| = mh + r(h)` and `r(h)/h → 0`? For `h > 0` the ratio is `r(h)/h = 1 − m`, which forces `m = 1`. For `h < 0` the ratio is `−1 − m`, which forces `m = −1`. No single `m` serves both sides.

**In Python, line by line.**

<!-- run:039-11 -->
```python
from fractions import Fraction

def square(x):
    return x * x

a, m = Fraction(3), Fraction(6)
bound_factor = abs(m) + 1
print("x^2 at 3: is |output change| <= 7|h| ?")
for h in [Fraction(9, 10), Fraction(-9, 10), Fraction(1, 100), Fraction(-1, 1000), Fraction(3, 2)]:
    change = abs(square(a + h) - square(a))
    bound = bound_factor * abs(h)
    print(f"  h = {str(h):>7}: |change| = {str(change):>15}, 7|h| = {str(bound):>7}, holds: {change <= bound}")

print("|x| at 0: difference quotients")
for h in [Fraction(1, 4), Fraction(1, 400), Fraction(-1, 400), Fraction(-1, 4)]:
    quotient = (abs(Fraction(0) + h) - abs(Fraction(0))) / h
    print(f"  h = {str(h):>6}: |change| = {str(abs(h)):>5}, quotient = {quotient}")
```
<!-- out:039-11 -->
```text
x^2 at 3: is |output change| <= 7|h| ?
  h =    9/10: |change| =         621/100, 7|h| =   63/10, holds: True
  h =   -9/10: |change| =         459/100, 7|h| =   63/10, holds: True
  h =   1/100: |change| =       601/10000, 7|h| =   7/100, holds: True
  h = -1/1000: |change| =    5999/1000000, 7|h| =  7/1000, holds: True
  h =     3/2: |change| =            45/4, 7|h| =    21/2, holds: False
|x| at 0: difference quotients
  h =    1/4: |change| =   1/4, quotient = 1
  h =  1/400: |change| = 1/400, quotient = 1
  h = -1/400: |change| = 1/400, quotient = -1
  h =   -1/4: |change| =   1/4, quotient = -1

```

- `bound_factor = abs(m) + 1` holds `|m| + 1 = 7`.
- The first loop takes five increments. Four have `|h| < 1`; the last, `3/2`, is deliberately outside the range `|h| < δ₁ = 1` where the proof promises the bound.
- `change` holds `|f(a+h) − f(a)|` and `bound` holds `7|h|`. The comparison `change <= bound` is printed as `True` or `False`.
- The second loop computes the difference quotient of `abs` at 0 for two positive and two negative increments.

Read the output. For the four increments inside the range the bound holds. For `h = 3/2` it fails: the change is `45/4 = 11.25` and the bound is `21/2 = 10.5`. That row is not an error in the theorem; the theorem promised the bound only for `|h| < 1`. In the second block, the output change `|h|` shrinks with `h` (continuity), while the quotient is `1` on the right and `−1` on the left at every size (no derivative).

**Common mistake.** The wrong move is to read the theorem backwards: "the function has no jump here, so it has a derivative here". The second block of snippet 039-11 is the counter-evidence: the outputs of `|x|` come together and the quotients do not. How to notice the mistake: the argument mentions only output values and never a quotient. The repair: compute the difference quotient from both sides; continuity is necessary for a derivative and is not sufficient.

**Why a researcher cares.** The most common activation function in deep learning, ReLU, is `max(0, x)`: zero for negative inputs and `x` for positive inputs. It is continuous everywhere and has a corner at zero, like `|x|`. Its difference quotient at 0 is 1 from the right and 0 from the left, so it has no derivative there. Software must pick a value anyway. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), `ReLU.forward` stores `self.mask = x > 0` (line 165) and `backward` returns `dy * self.mask` (line 169), which uses slope 0 at exactly zero; [Chapter 15, section 15.4](../../../tutorial/15_backprop_by_hand.md) says so in words. A researcher who knows that a corner has no derivative knows that this is a convention, not a theorem, and knows why a gradient check that lands exactly on the corner can disagree with the code.

## Power derivatives can be proved without a derivative rule

For a positive integer n, the algebraic identity

```text
u^n−v^n = (u−v) Σ_{j=0}^{n−1} u^(n−1−j) v^j
```

follows by multiplying out: neighboring terms cancel, leaving the first u^n and last −v^n. Put u=a+h and v=a. For nonzero h, cancel its factor. Each of the n remaining terms tends to a^(n−1), by the finite product and sum limit laws. Therefore the derivative of x^n at a is `n a^(n−1)`.

Here zeroth powers in the polynomial identity mean the constant polynomial one, including at zero; this is a convention for polynomial coefficients, not an attempt to settle every use of the expression 0^0. For n=1 the derivative is one; for n≥2 and a=0 it is zero. The n=0 constant case was already proved separately. This argument covers nonnegative integer powers; negative and noninteger powers require additional domain and differentiation arguments in later lessons.

For a cubic, the quotient expands explicitly to `3a²+3ah+h²`. At a=−1 it tends to three, so increasing x slightly makes x³ increase even though the base input is negative. The derivative's sign refers to local output change per input change, not to the sign of the output value.

### Step by step: the power rule from one algebraic identity

This part reads the identity with the summation sign, checks it with numbers, proves it by showing which terms cancel, and then uses it to get the derivative of `x^n` with no differentiation rule assumed. `n` is a positive integer throughout.

#### Idea 1: the identity `u^n − v^n = (u − v)·(a sum of n terms)`

The sign `Σ` (capital Greek sigma) means "add up". `Σ_{j=0}^{n−1} u^(n−1−j) v^j` means: let the index `j` take each whole-number value from 0 to `n − 1`; for each one form the term `u^(n−1−j) v^j`; add all the terms. Lesson 015 introduced this notation.

**Say it aloud.** Read `u^n − v^n = (u−v) Σ_{j=0}^{n−1} u^(n−1−j) v^j` as "u to the n minus v to the n equals the quantity u minus v, times the sum, for j from zero to n minus one, of u to the power n minus one minus j, times v to the power j". By meaning: "a difference of two n-th powers always has the factor u minus v, and the other factor is a sum of n terms in which the power of u steps down from n minus one to zero while the power of v steps up from zero to n minus one".

**How to think about it.**

1. *What kind of statement is this?* An identity: true for all real `u` and `v` and every positive integer `n`.
2. *How many terms does the sum have?* `j` runs over `0, 1, …, n − 1`. That is `n` values, so `n` terms.
3. *What do the terms look like?* In each term the two exponents add to `n − 1`: `(n − 1 − j) + j = n − 1`. Written out for `n = 4`: `u³ + u²v + uv² + v³`.
4. *What is the smallest example?* `n = 1`: the sum has the single term `u⁰v⁰ = 1`, and the identity reads `u − v = (u − v)·1`. For `n = 2` it is `u² − v² = (u − v)(u + v)`, the difference of squares used earlier in this lesson.
5. *Why is it useful here?* With `u = a + h` and `v = a`, the factor `u − v` is exactly `h`, the denominator of the difference quotient. The identity is a way to divide by `h` exactly.

**By hand, every step.** First with numbers: `n = 3`, `u = 3`, `v = 2`.

1. Left side: `3³ − 2³ = 27 − 8 = 19`.
2. The sum, term by term. `j = 0`: `u²v⁰ = 9·1 = 9`. `j = 1`: `u¹v¹ = 3·2 = 6`. `j = 2`: `u⁰v² = 1·4 = 4`.
3. Add: `9 + 6 + 4 = 19`.
4. Right side: `(3 − 2)·19 = 1·19 = 19`. The two sides agree.

Now the proof for `n = 3` with symbols.

1. Start from the right side: `(u − v)(u² + uv + v²)`.
2. Distribute `u` over the second bracket: `u·u² + u·uv + u·v² = u³ + u²v + uv²`.
3. Distribute `−v` over the second bracket: `−v·u² − v·uv − v·v² = −u²v − uv² − v³`.
4. Add the two results: `u³ + u²v + uv² − u²v − uv² − v³`.
5. Cancel: `+u²v` with `−u²v`, and `+uv²` with `−uv²`.
6. What is left: `u³ − v³`. That is the left side.

The same cancellation happens for every `n`. Multiplying the sum by `u` raises the power of `u` by one in every term; multiplying by `−v` raises the power of `v` by one in every term and changes the sign. Label the terms of each list by the same index `j` as the sum, from 0 to `n − 1` (so "index 0" is the first term). The first list (the sum times `u`) has `u^(n−j) v^j` at index `j`; the second list (the sum times `−v`) has `−u^(n−1−j) v^(j+1)` at index `j`. For every `j` from 0 to `n − 2`, the term at index `j + 1` of the first list is `u^(n−(j+1)) v^(j+1) = u^(n−1−j) v^(j+1)`, and the term at index `j` of the second list is `−u^(n−1−j) v^(j+1)`: they cancel in pairs. (The range stops at `n − 2` because the first list has no index `n`.) Only index 0 of the first list, `u^n`, and index `n − 1` of the second list, `−u⁰v^n = −v^n`, have no partner. For `n = 3`: the first list is `u³, u²v, uv²` and the second is `−u²v, −uv², −v³`; the pairs are `j = 0` (`±u²v`) and `j = 1` (`±uv²`), as in steps 2 to 5 above. A sum in which neighbouring terms cancel is called a **telescoping** sum.

#### Idea 2: from the identity to the derivative of `x^n`

**Say it aloud.** The result reads "the derivative of x to the n at a is n times a to the n minus one". By meaning: "bring the exponent down as a multiplier, and lower the exponent by one". Say the multiplier first; the common slip is to forget it.

**By hand, every step.** Take `f(x) = x^n` and a base point `a`.

1. Put `u = a + h` and `v = a` in the identity: `(a+h)^n − a^n = ((a+h) − a)·Σ_{j=0}^{n−1} (a+h)^(n−1−j) a^j`.
2. Simplify the first factor: `(a + h) − a = h`.
3. So `f(a+h) − f(a) = h·Σ_{j=0}^{n−1} (a+h)^(n−1−j) a^j`.
4. For `h ≠ 0`, divide by `h`: the difference quotient equals `Σ_{j=0}^{n−1} (a+h)^(n−1−j) a^j`. (The factor `h` cancels. This is the only step that needs `h ≠ 0`.)
5. Take the limit of one term as `h → 0`. `a + h → a`. (Sum law.) So `(a+h)^(n−1−j) → a^(n−1−j)`. (Product law, used `n − 1 − j` times; with exponent zero the term is the constant 1.) And `a^j` is a constant. So the term has limit `a^(n−1−j)·a^j = a^(n−1)`. (Add exponents.)
6. Every one of the `n` terms has the same limit `a^(n−1)`.
7. The limit of a finite sum is the sum of the limits. (Sum law, used `n − 1` times.) So the quotient has limit `a^(n−1) + a^(n−1) + … + a^(n−1)` with `n` terms, which is `n·a^(n−1)`.
8. Conclusion: `f′(a) = n·a^(n−1)`.

Where the hypotheses were used: `n` is a positive integer, so the sum has finitely many terms and the finite limit laws apply (steps 5 and 7); `h ≠ 0` in step 4. The argument says nothing about `x^(1/2)` or `x^(−1)`; those need other proofs, in lessons 040 and 041.

About the zeroth power. In the term with `j = n − 1` the factor `(a+h)⁰` appears, and in the term with `j = 0` the factor `a⁰` appears. In this identity those are the constant 1, also when `a = 0`. That is a convention about polynomials (the empty product is 1), and Python's integer and `Fraction` arithmetic follows it: `Fraction(0) ** 0` is `1`.

Now a concrete case, the cubic at `a = −1`.

1. `n = 3`, so the quotient is `(a+h)² + (a+h)·a + a²` with `a = −1`: `(−1 + h)² + (−1 + h)(−1) + (−1)²`.
2. First term: `(−1 + h)² = 1 − 2h + h²`. (Square expansion with `a = −1`: `a² + 2ah + h²`.)
3. Second term: `(−1 + h)(−1) = 1 − h`. (Distributive law.)
4. Third term: `(−1)² = 1`.
5. Add: `1 − 2h + h² + 1 − h + 1 = 3 − 3h + h²`.
6. Compare with the lesson's formula `3a² + 3ah + h²` at `a = −1`: `3 − 3h + h²`. The same.
7. Limit as `h → 0`: `3 − 0 + 0 = 3`. So the derivative of `x³` at −1 is 3, and `n·a^(n−1) = 3·(−1)² = 3`.

Check by a different route, with numbers: at `h = 1/10` the quotient is `[(−9/10)³ − (−1)³]/(1/10) = [−729/1000 + 1000/1000]·10 = 271/100`. The formula gives `3 − 3/10 + 1/100 = 300/100 − 30/100 + 1/100 = 271/100`. They agree.

**How to think about it.** The sign of the result deserves a second look. At `a = −1` the output `(−1)³ = −1` is negative and the derivative 3 is positive. The derivative describes the direction of change, not the position. Moving the input from −1 to −9/10 moves the output from −1 to −729/1000: the output increased (it became less negative). Ask separately "where is the output?" and "which way is it moving?".

**In Python, line by line.** The first block prints the `n` terms of the quotient for `n = 4` at `a = 2` with exact fractions. The second block asks SymPy for the same derivative. **SymPy** is a Python library for symbolic algebra: it manipulates expressions that contain letters, where NumPy and plain Python compute with numbers.

<!-- run:039-12 -->
```python
from fractions import Fraction
import sympy

n, a = 4, Fraction(2)
print(f"terms (a+h)^(n-1-j) * a^j of the quotient, n = {n}, a = {a}; each has limit a^(n-1) = {a ** (n - 1)}")
for h in [Fraction(1, 10), Fraction(1, 1000), Fraction(-1, 1000)]:
    terms = [(a + h) ** (n - 1 - j) * a ** j for j in range(n)]
    total = sum(terms)
    direct = ((a + h) ** n - a ** n) / h
    print(f"  h = {str(h):>7}: terms {[round(float(t), 6) for t in terms]}")
    print(f"               sum {float(total):.6f}, direct quotient {float(direct):.6f}, equal exactly: {total == direct}")
print("  n * a^(n-1) =", n * a ** (n - 1))
print("zeroth power convention: Fraction(0) ** 0 =", Fraction(0) ** 0)

x, h = sympy.symbols("x h")
for power in [1, 2, 3, 4, 7]:
    quotient = sympy.cancel(((x + h) ** power - x ** power) / h)
    limit = sympy.limit(quotient, h, 0)
    print(f"SymPy, n = {power}: limit of the quotient = {limit},  diff = {sympy.diff(x ** power, x)}")
```
<!-- out:039-12 -->
```text
terms (a+h)^(n-1-j) * a^j of the quotient, n = 4, a = 2; each has limit a^(n-1) = 8
  h =    1/10: terms [9.261, 8.82, 8.4, 8.0]
               sum 34.481000, direct quotient 34.481000, equal exactly: True
  h =  1/1000: terms [8.012006, 8.008002, 8.004, 8.0]
               sum 32.024008, direct quotient 32.024008, equal exactly: True
  h = -1/1000: terms [7.988006, 7.992002, 7.996, 8.0]
               sum 31.976008, direct quotient 31.976008, equal exactly: True
  n * a^(n-1) = 32
zeroth power convention: Fraction(0) ** 0 = 1
SymPy, n = 1: limit of the quotient = 1,  diff = 1
SymPy, n = 2: limit of the quotient = 2*x,  diff = 2*x
SymPy, n = 3: limit of the quotient = 3*x**2,  diff = 3*x**2
SymPy, n = 4: limit of the quotient = 4*x**3,  diff = 4*x**3
SymPy, n = 7: limit of the quotient = 7*x**6,  diff = 7*x**6

```

- `n, a = 4, Fraction(2)` binds two names in one line: `n` is 4 and `a` is the exact 2.
- `terms = [(a + h) ** (n - 1 - j) * a ** j for j in range(n)]` builds the list of the `n` terms. `range(n)` gives `j = 0, 1, 2, 3`. Say: "the list of a plus h to the n minus one minus j, times a to the j, for j in range n".
- `total = sum(terms)` adds them: this is the right side of the identity after division by `h`.
- `direct = ((a + h) ** n - a ** n) / h` is the difference quotient computed straight from its definition.
- `total == direct` compares two exact fractions. `True` here is a check of the identity at these numbers.
- `x, h = sympy.symbols("x h")` creates two symbols. After this line `x` and `h` are not numbers; they are letters that SymPy can do algebra with. This rebinds the name `h`, which held a fraction before.
- `sympy.cancel(...)` puts the expression over a common denominator and cancels common factors: it performs the division by `h` symbolically.
- `sympy.limit(quotient, h, 0)` computes the limit of the expression as `h` goes to 0.
- `sympy.diff(x ** power, x)` asks SymPy for the derivative directly, as an independent answer.

Read the output. At `h = 1/10` the four terms are 9.261, 8.82, 8.4 and 8.0: not yet equal. At `h = 1/1000` they are within 0.02 of 8, and the sum is near 32. On the left side, `h = −1/1000`, the sum is a little below 32. The exact comparison prints `True` in all three rows. `n·a^(n−1) = 4·2³ = 32`. The SymPy rows give `1`, `2*x`, `3*x**2`, `4*x**3`, `7*x**6` twice each: once as the limit of the quotient and once from `diff`. SymPy's agreement is a check by a third route. It is not the proof; the proof is the eight steps above.

**Picture.** Look first at the black dot at `(−1, −1)`. The blue curve is `y = x³`. The dot lies below the horizontal axis: the output there is negative. The orange line through the dot is the tangent line, with slope 3. It rises from left to right: the derivative there is positive. The second dot, at `(0, 0)`, has a horizontal dashed tangent: slope `3·0² = 0`. The third dot, at `(1, 1)`, has a tangent of slope 3 again, parallel to the first. Conclude: the height of a point on the curve and the tilt of the tangent there are separate facts. A negative output with a positive derivative is not a contradiction.

![The curve y equals x cubed with tangent lines at x equals minus 1, 0 and 1; the tangent at minus 1 rises although the point lies below the axis](../../figures/039_cubic_tangents.png)

**Common mistake.** Two wrong formulas are common: dropping the multiplier (`x^(n−1)`) and keeping the exponent (`n·x^n`). Compare each with a difference quotient before trusting it:

<!-- run:039-13 -->
```python
from fractions import Fraction

n, a = 3, Fraction(2)
h = Fraction(1, 1000)
quotient = ((a + h) ** n - a ** n) / h
candidates = {
    "n * a^(n-1)  (correct)": n * a ** (n - 1),
    "a^(n-1)      (multiplier dropped)": a ** (n - 1),
    "n * a^n      (exponent not lowered)": n * a ** n,
}
print("difference quotient at h = 1/1000:", float(quotient))
for name, value in candidates.items():
    print(f"  {name:<38} {str(value):>3}   distance from the quotient {float(abs(quotient - value)):.6f}")
```
<!-- out:039-13 -->
```text
difference quotient at h = 1/1000: 12.006001
  n * a^(n-1)  (correct)                  12   distance from the quotient 0.006001
  a^(n-1)      (multiplier dropped)        4   distance from the quotient 8.006001
  n * a^n      (exponent not lowered)     24   distance from the quotient 11.993999

```

The quotient at `h = 1/1000` is 12.006001. The correct formula gives 12, at distance 0.006001, which is `6h + h²`. The two wrong formulas give 4 and 24, at distances of about 8 and 12. How to notice the mistake: a large discrepancy is a reason to investigate the candidate, the increment and the arithmetic. It rejects the candidate only when the finite-difference error is controlled; here the exact expansion gives that error as `6h + h²`. For contrast, `f(x) = 1000000x²` at 0 has quotient `1000000h → 0`, so its derivative is 0. At `h = 1/1000` the exact quotient is 1000, far from that correct derivative. A step that sounds small need not make the error small. The repair: derive the formula once from the identity, for `n = 3`, by hand, so that the source of the multiplier `n` (the count of terms in the sum) is remembered and not the formula alone.

**Why a researcher cares.** Polynomials are the first functions for which everything can be checked exactly, and research code is tested on them for that reason. A squared error `(prediction − target)²` is a second power; its derivative with respect to the prediction (the target held fixed) is `2·(prediction − target)`: the power rule with `n = 2`, applied to the residual `prediction − target`, which moves one for one with the prediction. (With respect to the target the derivative would be `−2·(prediction − target)`, because the residual falls when the target rises; lesson 040's chain rule makes that step a rule.) The derivative with respect to the prediction is the first quantity computed in the backward pass of a regression model. [Math 3A, section B.7](../../../tutorial/00_math_foundations_3a_change_to_gradient.md) of the main tutorial derives the square case by expansion, as this lesson does. When a symbolic tool such as SymPy and a hand derivation disagree, the hand derivation is usually the one with the dropped multiplier; being able to produce the difference quotient settles which.

## Units signs and finite error matter

If the input has units seconds and output meters, a derivative has units meters per second. Consider position `s(t)=q t²` with q=1 meter per second squared. The same quotient expansion gives s′(t)=2qt, so at t=3 seconds the velocity is 6 meters per second. For h=0.1 seconds, the linear predicted displacement is 0.6 meters; the exact displacement is 0.61 meters; the error qh² is 0.01 meters. Unit-bearing coefficients make each term dimensionally consistent.

A positive derivative at a implies sufficiently small positive increments increase the output relative to f(a). Indeed, when m>0, make the difference quotient lie within m/2 of m, so it is positive; multiplying by h>0 preserves its sign. Negative increments give negative changes. This statement compares nearby values with the base point. It does not yet prove monotonicity across an entire interval; that later conclusion needs hypotheses throughout the interval and the mean value theorem.

A zero derivative does not identify a maximum or minimum. At zero, x² has a minimum, −x² has a maximum, and x³ has neither, although all three derivatives are zero there. Local first-order information can leave the direction of smaller remaining terms undecided.

### Step by step: units, the meaning of the sign, and what a zero derivative leaves open

This part carries units through a derivative one step at a time, proves the statement about a positive derivative slowly, and looks at three functions that share a zero derivative and behave in three different ways.

#### Idea 1: a derivative has units "output unit per input unit"

**Say it aloud.** Read `s′(t) = 2qt` as "s prime of t equals two q t". By meaning: "the velocity at time t is two times q times t". With units: "six metres per second". Say "per" for the division of units. Do not say "six metres" for a velocity, and do not say "the derivative of position is position": it is a rate of position.

**How to think about it.**

1. *What units does the difference quotient have?* The numerator is a difference of two outputs, so it has the output's unit. The denominator is a difference of two inputs, so it has the input's unit. The quotient has output unit divided by input unit.
2. *Does the limit change the units?* No. Every quotient in the limiting process has the same units, so the limit has them too.
3. *What units does the derivative map's output have?* `s′(t)·h` is (metres per second) times seconds, which is metres: a predicted change of the output, in the output's unit.
4. *What does the coefficient `q` do?* In `s(t) = q t²` the factor `t²` has units seconds squared. For `s` to be in metres, `q` must have units metres per second squared. A coefficient with units is what makes each term of a formula dimensionally consistent.
5. *What would a unit check catch?* A missing factor `h`, a derivative taken with respect to the wrong variable, or a sum of a position and a velocity.

**By hand, every step.** `s(t) = q t²` with `q = 1 m/s²`, base point `t = 3 s`, increment `h = 0.1 s = 1/10 s`.

1. Old position: `s(3 s) = (1 m/s²)·(3 s)² = (1 m/s²)·(9 s²) = 9 m`. (`s²` cancels against `1/s²`.)
2. New time: `3 s + 1/10 s = 31/10 s`. (Seconds plus seconds.)
3. New position: `(1 m/s²)·(31/10 s)² = (1 m/s²)·(961/100 s²) = 961/100 m`, which is 9.61 m.
4. Displacement (change in position): `961/100 m − 900/100 m = 61/100 m`. (Metres minus metres.)
5. Average velocity: `(61/100 m) ÷ (1/10 s) = 61/10 m/s`, which is 6.1 metres per second.
6. Derivative from the quotient expansion: `s′(t) = 2qt`. At `t = 3 s`: `2·(1 m/s²)·(3 s) = 6 m/s`. (One factor of seconds cancels: `s/s² = 1/s`.)
7. Predicted displacement: `s′(3 s)·h = (6 m/s)·(1/10 s) = 6/10 m`. (Seconds cancel.)
8. Error, actual minus predicted: `61/100 m − 60/100 m = 1/100 m`.
9. The error formula: `q h² = (1 m/s²)·(1/100 s²) = 1/100 m`. It agrees, and its unit is metres, as an error in a position must be.

Check by a different route: change the unit of time and see that the physics does not change. In milliseconds, `h = 100 ms` and the velocity is `6 m/s = 0.006 m/ms`. The predicted displacement is `0.006 m/ms × 100 ms = 0.6 m`. The same.

#### Idea 2: what a positive derivative guarantees

**Say it aloud.** "A positive derivative at a implies sufficiently small positive increments increase the output relative to f(a)" reads by meaning: "if f prime at a is positive, then for every small enough step to the right the output is above f of a, and for every small enough step to the left the output is below f of a".

**How to think about it.** This is a statement that compares nearby outputs with the one output `f(a)`. It does not compare two nearby outputs with each other. "Increasing on an interval" means `f(x₁) < f(x₂)` for every pair `x₁ < x₂` in the interval; "decreasing" reverses the second inequality. The lesson's word **monotonicity** means being increasing on the whole interval, or being decreasing on the whole interval (lesson 014 used "strictly monotonic" for the same idea about `b^x` and `log_b`). That is a statement about all pairs, and the derivative at the single point `a` does not give it. The later tool for whole intervals is the mean value theorem (lesson 042).

**By hand, every step.** Assume `f′(a) = m > 0`. Write `Q(h)` for the difference quotient.

1. Apply the definition of the limit with the tolerance `m/2`. (It is positive because `m > 0`; this is where the hypothesis is used.) There is a `δ > 0` such that `0 < |h| < δ` implies `|Q(h) − m| < m/2`.
2. Unpack the absolute value: `−m/2 < Q(h) − m < m/2`.
3. Add `m` to the left inequality: `Q(h) > m − m/2 = m/2`.
4. Since `m/2 > 0`, `Q(h) > 0` for every `h` with `0 < |h| < δ`.
5. For `0 < h < δ`: `f(a+h) − f(a) = Q(h)·h` is a positive number times a positive number, so it is positive. `f(a+h) > f(a)`.
6. For `−δ < h < 0`: `Q(h)·h` is a positive number times a negative number, so it is negative. `f(a+h) < f(a)`.

With numbers: `x²` at `a = 3`, `m = 6`, tolerance `m/2 = 3`. `Q(h) = 6 + h`, and `|Q(h) − 6| = |h| < 3` when `|h| < 3`. So `δ = 3` works, and for those increments `Q(h) > 3 > 0`. The output at `3 + h` is above 9 for `0 < h < 3` and below 9 for `−3 < h < 0`. Test: `h = −2` gives `1² = 1 < 9`.

#### Idea 3: a zero derivative decides nothing about maxima and minima

A function has a **local minimum** at `a` if `f(a) ≤ f(x)` for all `x` near `a`, and a **local maximum** if `f(a) ≥ f(x)` for all `x` near `a`. Either one is called a **local extremum** (plural: extrema); Exercise 8 uses the word "extremum" in this sense.

**Say it aloud.** "A zero derivative does not identify a maximum or minimum" reads by meaning: "f prime at a equals zero says the linear prediction is flat; whether the function goes up, goes down, or passes through is decided by the remainder".

**By hand, every step.** Three functions at `a = 0`, each tested at `h = 1/10` and `h = −1/10`.

1. `f(x) = x²`. Quotient at 0: `(h² − 0)/h = h → 0`, so `f′(0) = 0`. Values: `f(1/10) = 1/100` and `f(−1/10) = 1/100`. Both are above `f(0) = 0`.
2. `f(x) = −x²`. Quotient: `−h → 0`, so `f′(0) = 0`. Values: `−1/100` and `−1/100`. Both are below 0.
3. `f(x) = x³`. Quotient: `h³/h = h² → 0`, so `f′(0) = 0`. Values: `1/1000` and `−1/1000`. One above 0, one below.

Those samples suggest classifications; the definitions require all nearby inputs. Here is the missing argument.

1. For every real `h ≠ 0`, `h² > 0 = f(0)`. A nonzero number times itself is positive. At `h = 0` there is equality. Thus `x²` has a minimum at 0, including a local minimum.
2. Negating the square gives `−h² < 0` for every `h ≠ 0`. Thus `−x²` has a maximum at 0, including a local maximum.
3. For the cube, take any neighborhood radius `δ > 0`. Both `h = δ/2` and `h = −δ/2` satisfy `|h| < δ`. Their cubes are `δ³/8 > 0` and `−δ³/8 < 0`. Every neighborhood therefore contains an output above `f(0)` and one below it. Zero is neither a local maximum nor a local minimum of `x³`.

In all three the decomposition is `f(h) = 0 + 0·h + r(h)`: the linear part is zero and the whole output is remainder. The remainders are `h²`, `−h²` and `h³`. First-order information is the same; the difference is in the remainder, which the derivative does not see.

**In Python, line by line.**

<!-- run:039-14 -->
```python
from fractions import Fraction

q = Fraction(1)            # metres per second squared
t = Fraction(3)            # seconds
h = Fraction(1, 10)        # seconds

def position(time):        # metres
    return q * time ** 2

displacement = position(t + h) - position(t)        # metres
average_velocity = displacement / h                 # metres per second
velocity = 2 * q * t                                # metres per second
predicted = velocity * h                            # metres
print("displacement     ", displacement, "m")
print("average velocity ", average_velocity, "m/s")
print("velocity at 3 s  ", velocity, "m/s")
print("predicted        ", predicted, "m")
print("error            ", displacement - predicted, "m    q*h^2 =", q * h ** 2, "m")

print("three functions with derivative zero at 0")
functions = {"x^2": lambda x: x ** 2, "-x^2": lambda x: -x ** 2, "x^3": lambda x: x ** 3}
for name, f in functions.items():
    left, right = f(-h), f(h)
    quotients = [str((f(step) - f(0)) / step) for step in (h, h / 10, -h / 10, -h)]
    if left > 0 and right > 0:
        kind = "minimum"
    elif left < 0 and right < 0:
        kind = "maximum"
    else:
        kind = "neither"
    print(f"  {name:>4}: f(-1/10) = {str(left):>7}, f(1/10) = {str(right):>6}, quotients {quotients} -> {kind}")
```
<!-- out:039-14 -->
```text
displacement      61/100 m
average velocity  61/10 m/s
velocity at 3 s   6 m/s
predicted         3/5 m
error             1/100 m    q*h^2 = 1/100 m
three functions with derivative zero at 0
   x^2: f(-1/10) =   1/100, f(1/10) =  1/100, quotients ['1/10', '1/100', '-1/100', '-1/10'] -> minimum
  -x^2: f(-1/10) =  -1/100, f(1/10) = -1/100, quotients ['-1/10', '-1/100', '1/100', '1/10'] -> maximum
   x^3: f(-1/10) = -1/1000, f(1/10) = 1/1000, quotients ['1/100', '1/10000', '1/10000', '1/100'] -> neither

```

- The first three lines bind the coefficient, the base time and the increment. Python numbers carry no units, so each unit is written in a comment after `#`. Keeping the units is the programmer's job.
- `def position(time)` returns `q` times `time` squared. The comment records that the result is in metres.
- `displacement`, `average_velocity`, `velocity` and `predicted` repeat steps 4 to 7 of the hand calculation, each with its unit in a comment.
- The five `print` lines write each quantity with its unit as text.
- `functions = {...}` pairs three names with three one-line functions.
- In the loop, `left, right = f(-h), f(h)` holds the outputs one step to each side of zero.
- `quotients` is a list of four difference quotients at 0, for the increments `1/10`, `1/100`, `−1/100`, `−1/10`.
- The `if`/`elif`/`else` block classifies from the two neighbouring values: both above zero, both below zero, or mixed. This classifies these two sample points; the proof for all nearby points is the algebra in Idea 3.

Read the output. The first block reproduces `61/100 m`, `61/10 m/s`, `6 m/s`, `3/5 m` (which is `6/10 m`) and the error `1/100 m`. In the second block all three lists of quotients shrink toward 0, and the three verdicts differ.

**Picture.** Look at the three black dots at the origin of the three panels, and at the orange dashed horizontal line through each. That line is the tangent line, and it is the same in all three panels: slope zero. The blue curves differ. In the left panel (`x²`) the curve lies above the tangent on both sides. In the middle panel (`−x²`) it lies below on both sides. In the right panel (`x³`) it lies below on the left and above on the right, and crosses the tangent at the dot. Conclude: a horizontal tangent tells you where to look for a maximum or minimum. It does not tell you which one you found, or whether you found one at all.

![Three panels showing x squared, minus x squared and x cubed near zero, each with the same horizontal tangent line at the origin](../../figures/039_zero_derivative.png)

**Common mistake.** The wrong move is to add a rate to a position: "the new position is the old position plus the velocity". The units object, and so does the number:

<!-- run:039-15 -->
```python
from fractions import Fraction

position_m = Fraction(9)          # metres, at t = 3 s
velocity_m_per_s = Fraction(6)    # metres per second, at t = 3 s
h_s = Fraction(1, 10)             # seconds

wrong = position_m + velocity_m_per_s            # metres + metres per second: not a quantity
right = position_m + velocity_m_per_s * h_s      # metres + metres
actual = (Fraction(3) + h_s) ** 2
print("wrong  (no factor h):", wrong, "  error", actual - wrong)
print("right  (rate times h):", right, "  error", actual - right)
```
<!-- out:039-15 -->
```text
wrong  (no factor h): 15   error -539/100
right  (rate times h): 48/5   error 1/100

```

Python adds 9 and 6 without complaint and prints 15, because the numbers carry no units. The actual position is `961/100`, about 9.61. How to notice the mistake: write the unit beside every quantity and check that both sides of every `+` and `=` have the same unit. The repair: a rate must be multiplied by an amount of the input before it can be added to an output.

**Why a researcher cares.** A gradient has units "loss per unit of parameter". A parameter change multiplies it to make a predicted loss change, exactly as `h` multiplies a velocity to make a displacement: (metres per second) × seconds = metres, and (loss per parameter) × parameter = loss. The gradient step itself is different. It multiplies the gradient by a learning rate `η` to make a parameter change, an input change and not an output change, so the units must satisfy `η × (loss per parameter) = parameter`, which forces `η` to have units of parameter² per loss. A consequence: if the loss is multiplied by 10 (say, a sum over ten examples instead of a mean), the gradient is multiplied by 10, and the same parameter step needs a learning rate ten times smaller; [Math 3A, section B.3](../../../tutorial/00_math_foundations_3a_change_to_gradient.md) of the main tutorial introduces rates with their units, and section B.12 takes a loss step and overshoots. The third idea matters as much: a training run whose gradient is near zero has not necessarily reached a minimum. Lesson [047](047_hessians_extrema_and_the_spectral_theorem.md) of this course classifies such points with second derivatives. A researcher who reads "gradient norm near zero" as "converged to a minimum" has made the `x³` mistake in many dimensions.

## Ways a derivative can fail

A jump discontinuity cannot have a derivative because differentiability implies continuity. A corner such as |x| can be continuous but have unequal one-sided slopes. An unbounded quotient gives no finite real derivative: at the endpoint zero, √x has right difference quotient `√h/h=1/√h`, which grows without bound as h decreases through positive values. It has no finite right derivative; a two-sided derivative was not available on its domain in the first place.

A **one-sided derivative** explicitly restricts the increment to positive or negative values. It is useful at boundaries but is a different stated condition. Even at an interior point, a symmetric quotient alone cannot certify differentiability. For |x| at zero, `[f(h)−f(−h)]/(2h)=0` for every h≠0, despite the missing derivative. The required definition compares each nearby point with the base point; symmetric comparisons can hide disagreement between sides.

### Step by step: four ways the limit can fail, and one way the computer fails

This part computes the difference quotient at a jump, at a corner and at a vertical tangent, shows how a symmetric quotient can hide a corner, and then turns to a different kind of failure: a function with a perfectly good derivative whose quotient, computed in floats, goes wrong when the increment is too small.

#### Idea 1: a jump

**Say it aloud.** "A jump discontinuity cannot have a derivative because differentiability implies continuity" reads by meaning: "if the outputs do not come together at a, no derivative exists at a". The logic is the **contrapositive** of the theorem two sections back: "if P then Q" is the same statement as "if not Q then not P". Differentiable implies continuous; so not continuous implies not differentiable.

**By hand, every step.** Define the step function `s(x) = 0` for `x < 0` and `s(x) = 1` for `x ≥ 0`. Base point `a = 0`, where `s(0) = 1`.

1. Right side, `h = 1/10`: `s(1/10) = 1`. Quotient: `(1 − 1)/(1/10) = 0`.
2. Right side, any `h > 0`: the quotient is `0/h = 0`. The right-hand limit is 0.
3. Left side, `h = −1/10`: `s(−1/10) = 0`. Quotient: `(0 − 1)/(−1/10) = (−1)·(−10) = 10`.
4. Left side, `h = −1/1000`: quotient `(0 − 1)/(−1/1000) = 1000`.
5. Left side, any `h < 0`: the quotient is `−1/h = 1/|h|`, which exceeds every bound as `h → 0`. There is no finite left-hand limit.
6. So the two-sided limit does not exist. `s′(0)` does not exist.

The numerator stays at size 1 while the denominator shrinks. A quotient whose numerator does not shrink cannot have a finite limit.

#### Idea 2: a corner, and one-sided derivatives

The corner `|x|` at 0 was computed in the continuity part: quotient `+1` on the right, `−1` on the left.

**Say it aloud.** A **one-sided derivative** restricts the increment to one sign. The **right derivative** at `a` is `lim_{h→0, h>0} [f(a+h)−f(a)]/h`, read "the limit as h goes to zero through positive values of the difference quotient". The **left derivative** uses `h < 0`. By meaning: "the rate seen by someone who only ever steps to the right", and "the rate seen by someone who only ever steps to the left".

An **interior point** of the domain of `f` is a point `a` with a whole open interval `(a − δ, a + δ)`, for some `δ > 0`, inside the domain: there is room to step a little to the left and a little to the right. Every point of `(0, ∞)` is an interior point of the domain of `√x`; the endpoint 0 is not, because no step to the left stays in the domain. The original text's phrase "even at an interior point" means "even where both sides exist".

**How to think about it.** A (two-sided) derivative exists at an interior point exactly when both one-sided derivatives exist, are finite, and are equal. For `|x|` at 0 the right derivative is 1 and the left derivative is −1: both exist, and they are not equal. A one-sided derivative is a different, weaker condition. It is the right notion at the end of a domain, where only one side exists.

#### Idea 3: an unbounded quotient

**By hand, every step.** `f(x) = √x` at `a = 0`. The domain is `x ≥ 0`, so only `h > 0` is allowed.

1. `h = 1/4`: `√(1/4) = 1/2`. Quotient: `(1/2 − 0)/(1/4) = (1/2)·4 = 2`.
2. `h = 1/100`: `√(1/100) = 1/10`. Quotient: `(1/10)·100 = 10`.
3. `h = 1/10000`: `√(1/10000) = 1/100`. Quotient: `(1/100)·10000 = 100`.
4. In general: `√h/h = √h/(√h·√h) = 1/√h` for `h > 0`. (Write `h` as `√h·√h` and cancel one factor.)
5. As `h → 0` through positive values, `√h → 0`, so `1/√h` exceeds every bound. No finite right derivative exists.

Here the function is continuous at 0 (the outputs `√h` go to 0) and there is no corner. The quotient fails for a third reason: it grows without bound. The graph becomes vertical at the origin.

#### Idea 4: the symmetric quotient can hide a corner

**Say it aloud.** The lesson writes the symmetric quotient for the base point 0, where `a + h = h` and `a − h = −h`. Read `[f(h)−f(−h)]/(2h)` as "f of h minus f of minus h, all divided by two h". By meaning: "the slope of the secant line through the two graph points at equal distances on either side of zero". At a general base point `a` the symmetric quotient is `[f(a+h)−f(a−h)]/(2h)`, read "f of a plus h, minus f of a minus h, all divided by two h", and by meaning "the slope of the secant line through the two points at equal distances on either side of the base point a". Do not drop the `a` when the base point is not zero. In both forms the base point's own output does not appear.

**How to think about it.** The symmetric quotient at a base point `a` is the average of two ordinary difference quotients, one for the increment `h` and one for the increment `−h`. That is an identity, shown below. An average can be well-behaved when the two things averaged disagree.

**By hand, every step.** First the identity.

1. The ordinary quotient with increment `h`: `R = [f(a+h) − f(a)]/h`.
2. The ordinary quotient with increment `−h`: `L = [f(a−h) − f(a)]/(−h)`. Multiply numerator and denominator by −1: `L = [f(a) − f(a−h)]/h`.
3. Add: `R + L = [f(a+h) − f(a) + f(a) − f(a−h)]/h = [f(a+h) − f(a−h)]/h`. (`f(a)` cancels.)
4. Halve: `(R + L)/2 = [f(a+h) − f(a−h)]/(2h)`. That is the symmetric quotient.

Now apply it to `|x|` at `a = 0` with `h = 1/4`.

1. `R = 1` (right-side quotient). `L = −1` (left-side quotient).
2. Average: `(1 + (−1))/2 = 0`.
3. Directly: `[|1/4| − |−1/4|]/(2·1/4) = [1/4 − 1/4]/(1/2) = 0`.

The symmetric quotient is 0 for every `h ≠ 0`, so its limit is 0. A person who looked only at symmetric quotients would report "derivative 0" at a point where no derivative exists. The symmetric quotient is a good estimator when the derivative is known to exist. It is not a test for existence.

**In Python, line by line.**

<!-- run:039-16 -->
```python
from fractions import Fraction

def step(x):
    return Fraction(1) if x >= 0 else Fraction(0)

def root(x):                       # exact square root for the fractions used below
    for k in range(40):
        candidate = Fraction(1, 10 ** k)
        if candidate * candidate == x:
            return candidate
    raise ValueError("not a square of a power of 1/10")

print("       h | step: ordinary  symmetric | abs: ordinary  symmetric | sqrt: ordinary")
for h in [Fraction(1, 100), Fraction(1, 10000), Fraction(-1, 10000), Fraction(-1, 100)]:
    zero = Fraction(0)
    step_ordinary = (step(zero + h) - step(zero)) / h
    step_symmetric = (step(zero + h) - step(zero - h)) / (2 * h)
    abs_ordinary = (abs(zero + h) - abs(zero)) / h
    abs_symmetric = (abs(zero + h) - abs(zero - h)) / (2 * h)
    sqrt_ordinary = str((root(h) - 0) / h) if h > 0 else "not in domain"
    print(f"{str(h):>8} | {str(step_ordinary):>14} {str(step_symmetric):>10} |"
          f" {str(abs_ordinary):>13} {str(abs_symmetric):>10} | {sqrt_ordinary:>14}")
```
<!-- out:039-16 -->
```text
       h | step: ordinary  symmetric | abs: ordinary  symmetric | sqrt: ordinary
   1/100 |              0         50 |             1          0 |             10
 1/10000 |              0       5000 |             1          0 |            100
-1/10000 |          10000       5000 |            -1          0 |  not in domain
  -1/100 |            100         50 |            -1          0 |  not in domain

```

- `def step(x)` is the step function of Idea 1. `Fraction(1) if x >= 0 else Fraction(0)` is a conditional expression: it gives the first value when the condition holds and the second otherwise.
- `def root(x)` finds an exact square root for the increments used here by trying `1, 1/10, 1/100, …` and squaring each. It avoids floats, so the table stays exact. `raise ValueError(...)` stops with an error if no candidate works.
- The loop takes two positive and two negative increments.
- `step_ordinary` and `abs_ordinary` are the ordinary difference quotients at 0. `step_symmetric` and `abs_symmetric` are the symmetric ones.
- `sqrt_ordinary` is the quotient `(√h − √0)/h`, with `√0 = 0` written as the literal `0`. For negative `h` the text "not in domain" is shown, because `√` has no real value there. `X if condition else Y` chooses between the two.

Read the output by columns. Step function, ordinary quotient: `0` for positive `h` and `100`, `10000` for negative `h`: unbounded on the left. Step function, symmetric quotient: `50`, `5000`: also unbounded; this failure is not hidden. Absolute value, ordinary: `1` and `−1`. Absolute value, symmetric: `0` in every row: the corner is hidden. Square root, ordinary: `10`, `100`: growing as `h` shrinks.

**Picture.** Look at the top row first: three graphs, with a black dot at the base point of each. On the left the step function jumps from height 0 to height 1. In the middle `|x|` makes a corner. On the right `√x` leaves the origin vertically. Now the bottom row, directly under each graph: the difference quotient at the base point, plotted against `h`, with squares for `h < 0` and circles for `h > 0`. Under the jump, the squares climb more and more steeply as `h` approaches 0 from the left (1.25, 2.5, 5, 10, 20, 40), while the circles on the right stay at 0. Under the corner, the squares sit at −1 and the circles at +1: two flat levels that never meet. Under the square root, the circles climb as `h` approaches 0. Conclude: a derivative exists when the bottom plot has a single finite height that both sides approach. Each of these three fails that test in its own way.

![Top row: a step function, the absolute value function and the square root function near zero. Bottom row: the difference quotient of each at zero plotted against h, unbounded on one side, stuck at minus one and plus one, and unbounded](../../figures/039_three_failures.png)

#### Idea 5: a failure of the arithmetic, not of the function

Everything so far used exact fractions. Research code uses floats. For a float computation of a difference quotient there are two errors that pull in opposite directions.

**How to think about it.** Take `f(x) = x³` at `a = 1`, where `f′(1) = 3`. The exact difference quotient is `3 + 3h + h²` (the expansion of `(1+h)³` from the little-o part, divided by `h`).

1. *Truncation error.* The quotient differs from the derivative by `3h + h²`, about `3h` for small `h`. This error comes from stopping at a nonzero `h`. It shrinks when `h` shrinks.
2. *Rounding error.* A float holds 53 binary digits. Immediately above 1.0 (from 1 up to 2), neighbouring floats are `2⁻⁵²`, about `2.22 × 10⁻¹⁶`, apart; this gap is called **machine epsilon**. Immediately below 1.0 (from 1/2 up to 1) the gap is half as wide, `2⁻⁵³`, about `1.11 × 10⁻¹⁶`, because the same 53 binary digits now cover a range half as long. So `f(a+h)` and `f(a)` are each stored with a relative error of up to about `10⁻¹⁶`. Their difference, which is small, inherits an absolute error of about `10⁻¹⁶`. Dividing by `h` magnifies it to about `10⁻¹⁶/h`. This is a scale estimate for rounding error; the actual error can fluctuate and can have either sign.
3. *A rough scale for the total error* is `3h + 10⁻¹⁶/h`. For large `h` the first term tends to dominate; for tiny `h` the second tends to dominate. Balancing them gives `3h ≈ 10⁻¹⁶/h`, so `h² ≈ 3.3 × 10⁻¹⁷` and `h ≈ 6 × 10⁻⁹`. This suggests a useful range of increments. It does not predict every row: rounding can reinforce or partly cancel truncation error.
4. *The extreme case.* If a positive `h` is less than half of machine epsilon (`h < 2⁻⁵³`), the float sum `1.0 + h` rounds to exactly `1.0`, because 1.0 is the nearest float. Then the forward numerator is exactly 0 and the computed forward quotient is exactly 0. The difference `1.0 − h` behaves differently, because below 1.0 the gap is only `2⁻⁵³`: for `h = 10⁻¹⁶`, the nearest float to `1 − 10⁻¹⁶` is `1 − 2⁻⁵³`, not 1.0. The table below shows what that does to the central quotient.

**In Python, line by line.**

<!-- run:039-17 -->
```python
import sys

def f(x):
    return x ** 3

a = 1.0
true_derivative = 3.0
print("machine epsilon:", sys.float_info.epsilon)
print("1.0 + 1e-15 - 1.0 =", (1.0 + 1e-15) - 1.0, "   1.0 + 1e-16 == 1.0:", 1.0 + 1e-16 == 1.0)
print(" k   forward quotient      forward error   central quotient      central error")
for k in range(1, 18):
    h = 10.0 ** -k
    forward = (f(a + h) - f(a)) / h
    central = (f(a + h) - f(a - h)) / (2 * h)
    print(f"{k:>2}   {forward:<18.15g}  {abs(forward - true_derivative):>13.3e}"
          f"   {central:<18.15g}  {abs(central - true_derivative):>13.3e}")
```
<!-- out:039-17 -->
```text
machine epsilon: 2.220446049250313e-16
1.0 + 1e-15 - 1.0 = 1.1102230246251565e-15    1.0 + 1e-16 == 1.0: True
 k   forward quotient      forward error   central quotient      central error
 1   3.31                    3.100e-01   3.01                    1.000e-02
 2   3.03010000000001        3.010e-02   3.00010000000001        1.000e-04
 3   3.00300099999973        3.001e-03   3.00000099999986        1.000e-06
 4   3.00030000999874        3.000e-04   3.00000000999945        9.999e-09
 5   3.00003000011095        3.000e-05   3.00000000009737        9.737e-11
 6   3.00000299979786        3.000e-06   2.99999999991973        8.027e-11
 7   3.00000030151182        3.015e-07   3.00000000008627        8.627e-11
 8   3.00000000397205        3.972e-09   2.99999999286982        7.130e-09
 9   3.00000024822111        2.482e-07   3.00000008168766        8.169e-08
10   3.00000024822111        2.482e-07   3.00000024822111        2.482e-07
11   3.00000024822111        2.482e-07   3.00000024822111        2.482e-07
12   3.00026670174702        2.667e-04   3.00010016829333        1.002e-04
13   2.99760216648792        2.398e-03   2.99926750102486        7.325e-04
14   2.99760216648792        2.398e-03   2.99760216648792        2.398e-03
15   3.33066907387547        3.307e-01   3.1641356201817         1.641e-01
16   0                       3.000e+00   1.66533453693773        1.335e+00
17   0                       3.000e+00   0                       3.000e+00

```

- `import sys` loads the module that describes the running interpreter. `sys.float_info.epsilon` is machine epsilon: the difference between 1.0 and the next larger float.
- The second `print` shows two facts. `(1.0 + 1e-15) - 1.0` does not give back `1e-15`: the sum was rounded to the nearest float, which is five gaps above 1.0. And `1.0 + 1e-16 == 1.0` is `True`: the increment was lost completely.
- `for k in range(1, 18)` takes `k = 1, …, 17`, and `h = 10.0 ** -k` is `10⁻ᵏ` as a float.
- `forward` is the ordinary (one-sided, "forward") difference quotient. `central` is the symmetric quotient, usually called the central difference.
- The format `:<18.15g` prints 15 significant digits, left-aligned; `:>13.3e` prints the error in scientific notation, where `3.100e-01` means `3.1 × 10⁻¹`.

Read the forward columns. From `k = 1` through `k = 7` the error falls by about a factor of ten per row, from `3.100e-01` to `3.015e-07`. This follows the leading truncation term `3h`, slope 1. From `k = 7` to `k = 8`, the displayed errors give `(3.015 × 10⁻⁷)/(3.972 × 10⁻⁹) ≈ 75.91`, rounded to two decimal places: about a factor of 76. At `h = 10⁻⁸`, exact arithmetic gives truncation error `3h + h² = 3.00000001 × 10⁻⁸`; the smaller measured total error `3.972e-09` means rounding has partly cancelled it. Then it turns. At `k = 9` the error is `2.482e-07`, about sixty times worse than the row above. At `k = 12` it is `2.667e-04`. At `k = 15` the quotient is `3.33`. At `k = 16` and `k = 17` the forward quotient is exactly `0`, with error 3: the increment vanished in the addition. The best `h` was `10⁻⁸`, close to the prediction `6 × 10⁻⁹`.

The central quotient's exact formula needs a subtraction before we read its errors. The little-o section expanded `(1+h)³`. Replace `h` by `−h` for the other side:

1. `(1+h)³ = 1 + 3h + 3h² + h³`.
2. `(1−h)³ = 1 − 3h + 3h² − h³`. (Odd powers change sign; even powers do not.)
3. Subtract the second expression from the first: `(1+h)³ − (1−h)³ = (1−1) + (3h+3h) + (3h²−3h²) + (h³+h³) = 6h + 2h³`.
4. Divide by `2h ≠ 0`: `(6h + 2h³)/(2h) = 3 + h²`. This is the exact central quotient; its error from the derivative 3 is `h²`.

Read the central columns. From `k = 1` through `k = 4` the error falls by about a hundred per row, `1.0e-02`, `1.0e-04`, `1.0e-06`, about `1.0e-08`, following that exact truncation error `h²`: slope 2. It reaches about `10⁻¹⁰` at `k = 5` to `7` and then rises for the same rounding reason. Its best error, `8.027e-11`, is about fifty times smaller than the forward quotient's best, and it is reached at a larger `h`.

Why the central quotient at `k = 16` is `1.66533453693773` and not 0. Write `u = 2⁻⁵³`, the gap immediately below 1.0.

1. `1.0 + 1e-16` rounds to `1.0`, so `f(a + h) = 1.0`. (Point 4 above; the snippet's second line prints `True` for this.)
2. `1.0 - 1e-16` rounds to `1 − u`, the largest float below 1.0, because `10⁻¹⁶` is closer to `u ≈ 1.11 × 10⁻¹⁶` than to 0.
3. `(1 − u)³ = 1 − 3u + 3u² − u³`. The last two terms are far below the gap `u`, and `1 − 3u` is itself a float (it is three gaps below 1.0), so the computed cube is `1 − 3u`.
4. Numerator: `1 − (1 − 3u) = 3u = 3 × 2⁻⁵³ ≈ 3.33 × 10⁻¹⁶`.
5. Divide by `2h = 2 × 10⁻¹⁶`: `3u/(2 × 10⁻¹⁶) ≈ 1.6653`, the printed value.

Only the left point moved, and it moved by a whole gap instead of by `h`, so the quotient is wrong by more than a third of the derivative. At `k = 17` both `1.0 + h` and `1.0 − h` round to `1.0` (`10⁻¹⁷` is less than half of `u`), and the central quotient is 0 as well.

**Picture.** Look first at the lowest point of each curve. Both axes are logarithmic. The horizontal axis is the increment `h`, from `10⁻¹⁷` on the left to `10⁻¹` on the right. The vertical axis is the absolute error of the computed quotient. The blue circles are the forward quotient; the orange squares are the central quotient. Read each curve from the right. Moving left, the blue curve descends along a straight line of slope 1 and the orange along a steeper line of slope 2: truncation error, shrinking with `h`. To the left of the minimum, each curve generally rises with fluctuations and plateaus. The grey dashed guide has slope −1 and shows the rough rounding scale `10⁻¹⁶/h`; it does not predict each measured point. At the far left the error is 3: the quotient is zero. Conclude: there is a best increment, it is not the smallest one, and it differs between the two quotients.

![Log-log plot of the error of the forward and central difference quotients of x cubed at 1 against the increment h: both fall as h decreases, reach a minimum, then rise as rounding error takes over](../../figures/039_float_failure.png)

**Common mistake.** The wrong move is "for the most accurate derivative, use the smallest h the machine allows". The result is the last rows of the table above: with `h = 10⁻¹⁶` the program returns `0` for a derivative that equals 3, and raises no error. How to notice the mistake: the estimate changes erratically, or becomes exactly zero, when `h` is changed by a factor of ten. The repair: for a forward quotient in 64-bit floats use `h` near `10⁻⁸ × max(|a|, 1)`; for a central quotient use `h` near `10⁻⁵ × max(|a|, 1)` or `10⁻⁶ × max(|a|, 1)`. The factor `max(|a|, 1)` is the size of the input `a`, except that it never drops below 1: a step of `10⁻⁸ × |a|` alone would be exactly 0 at the base point `a = 0` (used often in this lesson), and the quotient would divide by zero. For inputs larger than 1 the factor grows with `|a|`, because the gap between neighbouring floats grows in proportion to the size of the number. And always compute the estimate at two or three increments and check that they agree to the expected number of digits. In exact mathematics the limit has no such problem, because there is no smallest positive real number and no rounding.

**Why a researcher cares.** Gradient checking is the standard test of a hand-written backward pass, and every choice in it comes from this section. [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) states the choices: central and not one-sided differences; 64-bit floats; `ε = 10⁻⁵`; and the remark that shrinking the step to `10⁻⁶` "does not help, because roundoff then dominates". The code is [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 457 (`def numerical_gradient(loss_fn, x, eps=1e-5)`) and line 469 (`g[idx] = (fp - fm) / (2 * eps)`). The corner matters too: [Math 3A, section B.9](../../../tutorial/00_math_foundations_3a_change_to_gradient.md) shows the symmetric check returning 0 at the corner of `|x|`. Because a gradient checker uses the symmetric quotient, it can agree with a wrong derivative at a corner and can disagree with a right one near a corner. A researcher who knows both failure modes reads a gradient-check report correctly; one who does not will either lower `ε` until the check breaks or trust a check that cannot see the bug.

## Mental model

Imagine replacing a function's response near one input by a scale factor applied to a small input change. The replacement earns the name derivative only when its remaining error divided by the input-change magnitude tends to zero. A tangent drawing, a small observed error, or one symmetric numerical estimate may suggest the coefficient but does not establish that limit.

## Speaking the language

Read f′(a) as “f prime at a,” meaning the derivative value at that specified input. Read `Df(a)[h]` as “the derivative map at a applied to increment h.” Read r(h)=o(h) as a claim about a limiting ratio, not as literal equality to a new number named o. Distinguish a value f(a), a change f(a+h)−f(a), an average rate, and a limiting rate.

## Translation practice

“At three, the square's output change is approximately six times its input change” becomes `f(3+h)−f(3)=6h+h²`. Predict the quotient and exact prediction error for each rational increment below.

```python
from fractions import Fraction

center = Fraction(3)
for denominator in (2, 4, 8):
    h = Fraction(1, denominator)
    change = (center + h)**2 - center**2
    quotient = change / h
    error = change - 6 * h
    print(h, quotient, error)
```

Expected output:

```text
1/2 13/2 1/4
1/4 25/4 1/16
1/8 49/8 1/64
```

`Fraction` makes these rational calculations exact. Each iteration rebinds h and computes a finite quotient; `error` is actual change minus linear prediction. Explain aloud why halving h halves the quotient's discrepancy from six but quarters the output prediction error. Test negative increments by reasoning from the identity. Repair “the derivative is the quotient at the smallest h”: the mathematical definition has no smallest positive real increment, and computer rounding can make very small perturbations ineffective.

## Exercises

1. Derive the derivative of f(x)=5x−7 from its quotient at a general a.
2. For f(x)=x² at a=−2 and h=1/10, find the derivative, finite quotient, predicted change, exact change, and prediction error.
3. Decide which remainders are o(h): h², 3h, |h|, and h³.
4. State and prove differentiability implies continuity using a bounded quotient.
5. Explain precisely why |x| is continuous but not differentiable at zero.
6. Derive the derivative of x³ at a=2 by expanding its quotient.
7. Why does a velocity have units of length divided by time? What units does its product with a time increment have?
8. Give examples showing that derivative zero at a point does not identify the kind of extremum or guarantee one exists.
9. Does a symmetric quotient equal to zero for every h prove a derivative of zero? Supply a counterexample.
10. If f(a+h)=f(a)+4h+r(h) and |r(h)|≤7h² near zero, prove f′(a)=4.

## Worked solutions

1. The numerator is 5(a+h)−7−(5a−7)=5h. For nonzero h the quotient is five, so its limit and derivative are five.
2. The derivative is −4; the quotient is −4+1/10=−39/10. Predicted change is −2/5; exact change is −39/100; actual minus predicted is 1/100. A negative change can still have a positive prediction error.
3. h²/h=h→0 and h³/h=h²→0, so those two are o(h). The ratio 3h/h is three, and |h|/h is ±1, so the other two fail.
4. If the quotient tends to m, its magnitude is at most |m|+1 near zero. Therefore the output difference is bounded by (|m|+1)|h|, which can be made smaller than any ε>0. Include h=0 separately, where the change is zero.
5. Its output distance from zero is |h|, which tends to zero. The quotient is one on the right and −1 on the left, so there is no common finite limit.
6. `(2+h)³−8=12h+6h²+h³`. Division by h gives 12+6h+h², tending to twelve.
7. A derivative divides a position change by a time change before taking a limit, so the quotient has length/time units. Multiplying by a time increment gives a predicted position change with length units.
8. At zero, x² has a minimum, −x² a maximum, and x³ neither. Each has derivative zero by a direct quotient or the power argument.
9. No. For f(x)=|x| at zero, f(h)=f(−h), making every symmetric quotient zero, while the ordinary difference quotient has incompatible one-sided limits.
10. For nonzero h, |r(h)/h|≤7|h|→0, so r(h)=o(h). Dividing the given expression by h after subtracting f(a) yields a quotient tending to four.

## Checkpoint

Translate between the quotient definition and the little-o remainder definition. Explain why the derivative acts linearly on increments while the tangent prediction is affine. Derive a power example without invoking a memorized differentiation rule, track its units and finite error, and produce a continuous counterexample to differentiability. Product, quotient, chain, elementary-function, and inverse rules will be proved in the next lessons.

[Previous lesson](038_limits_and_continuity.md) · [Next lesson](040_product_quotient_and_chain_rules.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a derivative, a gradient, a "slope" or a finite-difference number appears in a paper, a log or your own code.

1. **Of what, with respect to what, at which point?** A derivative has a function, an input variable and a base point. "The derivative is 6" is incomplete; "the derivative of x squared with respect to x at 3 is 6" is a statement.
2. **What are the units?** Output unit per input unit. The derivative times an input change must have the output's unit.
3. **Is this number a derivative or a difference quotient?** A quotient belongs to one nonzero increment. A derivative is a limit. If the number came from a program with a step size in it, it is a quotient.
4. **Does the limit exist?** Check both sides. Look for jumps, corners, vertical tangents and domain endpoints.
5. **What is the remainder, and what is its order?** Write `f(a+h) = f(a) + mh + r(h)`. Is `r(h)/h → 0`? If the error is measured at several `h`, what is the slope on log–log axes?
6. **How large is the increment I intend to use, compared with where the linear prediction is good?** The derivative gives no promise at a fixed `h`. The remainder does.
7. **If a computer produced it: which quotient (one-sided or symmetric), which step, which float type?** Would the answer change if the step were ten times larger or ten times smaller?
8. **Does a second route agree?** Expansion by hand, an exact `Fraction` computation, a symbolic tool, a difference quotient at two step sizes. Agreement between independent routes is evidence. Agreement at one point is not a proof for all points.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The definition, used as a test.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 457: `def numerical_gradient(loss_fn, x, eps=1e-5)`; line 469: `g[idx] = (fp - fm) / (2 * eps)`. A symmetric difference quotient with step `10⁻⁵`, applied to every entry of a parameter array, one entry at a time.
- **The reasons for those choices.** [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md), "Gradient checking as a discipline": central and not one-sided differences, 64-bit floats, and the "O(ε²) signature" argument that separates truncation error from a bug.
- **A derivative map with the constant dropped.** The same code file, line 155: `return dy @ self.params["W"].T`. The bias of the affine layer does not appear in the backward formula.
- **A convention at a corner.** The same code file, lines 165 and 169: `self.mask = x > 0` and `return dy * self.mask`. ReLU's slope at exactly zero is set to 0.
- **The same example, at a gentler pace.** [Math 3A](../../../tutorial/00_math_foundations_3a_change_to_gradient.md), sections B.5 (nearby inputs and finite evidence), B.7 (the limiting rate by expansion), B.8 (predict a change, then a new output), B.9 (a corner and a misleading symmetric check) and B.12 (a loss step and overshoot). Its notebook is [nb00m_3a_change_to_gradient.ipynb](../../../notebooks/nb00m_3a_change_to_gradient.ipynb), and its visual companion is [Change Lab](../../../interactive/change-lab/change-lab.html).
- **The first appearance in the main sequence.** [Chapter 2, section 2.10](../../../tutorial/02_math_from_zero.md), "Derivatives: how a change in input changes the output", which nudges `x = 3` to `3.001` and reads the quotient `0.006001/0.001`.
- **Where the number becomes a matrix.** Lessons [045](045_multivariable_derivatives_and_jacobians.md) and [046](046_multivariable_chain_rule_and_reverse_mode.md) of this course.

### A small investigation

**Question.** In 64-bit floats, which increment gives the most accurate difference quotient, and does the answer depend on the kind of quotient and on the function?

**Prediction, written before running.** From Idea 5 of the last step-by-step part: the forward quotient has truncation error proportional to `h` and rounding error proportional to `10⁻¹⁶/h`, so its best increment should be near `10⁻⁸`. The central quotient has truncation error proportional to `h²`, so the balance `h² ≈ 10⁻¹⁶/h` gives `h³ ≈ 10⁻¹⁶` and a best increment near `10⁻⁵` or `10⁻⁶`; its best error should be at least ten times smaller than the forward quotient's best. For a quadratic function there is a sharper prediction: the central quotient is exact in exact arithmetic, because `[(a+h)² − (a−h)²]/(2h) = 4ah/(2h) = 2a` with no `h` left. Its only error is rounding. The rough `1/h` rounding scale suggests the largest increment tried may be best, but individual errors need not change monotonically. This is a numerical prediction to test.

**Method.** For three polynomials, compute both quotients at `h = 10⁻¹, 10⁻², …, 10⁻¹⁵` in floats, compare each with the exact derivative, and report the increment with the smallest error.

**Criterion, decided before running.** The prediction is confirmed if, for the cubic and the fifth power, (a) the best forward increment is `10⁻⁷`, `10⁻⁸` or `10⁻⁹`, (b) the best central increment is `10⁻⁵`, `10⁻⁶` or `10⁻⁷`, (c) the best central error is at least ten times smaller than the best forward error; and (d) for the quadratic, the best central increment is `10⁻¹`. Any one failure refutes it.

<!-- run:039-18 -->
```python
def best_increment(f, a, true_derivative, kind):
    best_error, best_k = None, None
    for k in range(1, 16):
        h = 10.0 ** -k
        if kind == "forward":
            quotient = (f(a + h) - f(a)) / h
        else:
            quotient = (f(a + h) - f(a - h)) / (2 * h)
        error = abs(quotient - true_derivative)
        if best_error is None or error < best_error:
            best_error, best_k = error, k
    return best_k, best_error

cases = [
    ("x^3 at 1.0      ", lambda x: x ** 3, 1.0, 3.0),
    ("x^5 at 1.5      ", lambda x: x ** 5, 1.5, 5 * 1.5 ** 4),
    ("x^2 - 4x at 0.7 ", lambda x: x ** 2 - 4 * x, 0.7, 2 * 0.7 - 4),
]
for name, f, a, true_derivative in cases:
    k_forward, e_forward = best_increment(f, a, true_derivative, "forward")
    k_central, e_central = best_increment(f, a, true_derivative, "central")
    print(f"{name} forward: best h = 1e-{k_forward:<2} error {e_forward:.2e} | "
          f"central: best h = 1e-{k_central:<2} error {e_central:.2e} | ratio {e_forward / e_central:.0f}")
```
<!-- out:039-18 -->
```text
x^3 at 1.0       forward: best h = 1e-8  error 3.97e-09 | central: best h = 1e-6  error 8.03e-11 | ratio 49
x^5 at 1.5       forward: best h = 1e-8  error 1.85e-07 | central: best h = 1e-6  error 1.74e-09 | ratio 106
x^2 - 4x at 0.7  forward: best h = 1e-8  error 6.92e-09 | central: best h = 1e-1  error 2.22e-15 | ratio 3116329

```

**Result.** All four parts of the criterion hold. For the cubic and the fifth power the best forward increment is `10⁻⁸` and the best central increment is `10⁻⁶`; the central quotient's best error is 49 and 106 times smaller. For the quadratic the central quotient is best at the largest increment, `10⁻¹`, with an error of `2.22e-15`, which is rounding alone. The forward quotient for the quadratic behaves like the others, best at `10⁻⁸`, because its truncation error `h` is not zero.

**What would have changed my mind.** A best forward increment of `10⁻¹²` or smaller would have contradicted the rounding model. A central quotient that was no better than the forward one would have refuted the prediction about their best measured errors in these cases. A quadratic whose floating-point central error grew with `h` would have challenged my rounding prediction, not the exact algebra. For `f(x) = x² − 4x`, expansion gives `f(a+h) − f(a−h) = 4ah − 8h = 2h(2a − 4)`. Dividing by `2h` gives the exact derivative for every nonzero `h`, regardless of the float error. What this investigation does not show: the best increment for a function whose values are far from 1 in size, or for 32-bit floats, where machine epsilon is about `10⁻⁷` and the larger rounding scale can change the useful range of increments. The rule "near `10⁻⁸`" belongs to 64-bit floats and inputs of ordinary size.

### Say it in one minute

"The derivative of f at a is a limit: the number that the difference quotient, change in output over change in input, approaches as the input change h goes to zero from both sides. h is never zero; I simplify the quotient for nonzero h and then take the limit. For x squared the quotient is two a plus h, so the derivative is two a. The same fact, said a second way: f of a plus h equals f of a, plus m times h, plus a remainder that is little-o of h, meaning the remainder divided by h goes to zero. Only one m can do that, and that m is the derivative. So the derivative is the best linear description of how changes in the input become changes in the output near one base point. The map from h to m h is linear; the tangent line, which adds f of a, is affine. A derivative forces continuity, but a continuous function can have a corner, like absolute value at zero, where the two sides disagree and no derivative exists. A derivative of zero does not tell me whether I am at a minimum, a maximum or neither. And on a computer a difference quotient estimates the derivative. Truncation error tends to zero when the derivative exists, but rounding can spoil the estimate at tiny steps. In these 64-bit experiments, useful steps were around ten to the minus eight for the forward quotient and ten to the minus five or six for the central quotient of the cubic and fifth power. I must check the step for each function."

## More practice, fully worked

Try each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Find the derivative of `f(x) = 3x² − 2x + 1` at `a = 2` from the difference quotient. Then give the linear prediction and its exact error at `h = 1/10`.

**Solution.**

1. Old output: `f(2) = 3·4 − 2·2 + 1 = 12 − 4 + 1 = 9`.
2. New output, first piece: `3(2 + h)² = 3(4 + 4h + h²) = 12 + 12h + 3h²`. (Square expansion with `a = 2`, then distribute the 3.)
3. New output, second piece: `−2(2 + h) = −4 − 2h`.
4. New output: `12 + 12h + 3h² − 4 − 2h + 1 = 9 + 10h + 3h²`. (Collect constants: `12 − 4 + 1 = 9`. Collect `h` terms: `12h − 2h = 10h`.)
5. Output change: `(9 + 10h + 3h²) − 9 = 10h + 3h²`.
6. Divide by `h ≠ 0`: `10 + 3h`.
7. Limit as `h → 0`: `10 + 0 = 10`. So `f′(2) = 10`.
8. Remainder: `r(h) = 10h + 3h² − 10h = 3h²`, and `r(h)/h = 3h → 0`, so it is `o(h)`.
9. At `h = 1/10`: the predicted output is `9 + 10·(1/10) = 10`. The actual output is `9 + 1 + 3/100 = 1003/100`. The error is `3/100`, which is `3h²`.

Check by a different route: the pieces separately. `3x²` has derivative `3·2a = 12` at 2 (three times the square's quotient), `−2x + 1` is affine with slope −2, and `12 − 2 = 10`. Adding quotients term by term is justified in lesson 040; here it serves as a check.

### Problem 2 (by hand, a function that is not a polynomial)

Find the derivative of `f(x) = 1/x` at `a = 2` from the definition, and write the remainder.

**Solution.** The domain excludes 0, so increments must keep `2 + h ≠ 0`; any `|h| < 2` does.

1. Output change: `1/(2 + h) − 1/2`.
2. Common denominator `2(2 + h)`: `1/(2 + h) = 2/[2(2 + h)]` and `1/2 = (2 + h)/[2(2 + h)]`.
3. Subtract the numerators: `[2 − (2 + h)]/[2(2 + h)] = −h/[2(2 + h)]`.
4. Divide by `h ≠ 0`: `−1/[2(2 + h)]`. (The factor `h` cancels.)
5. Limit as `h → 0`: the denominator `2(2 + h)` has limit 4, which is not zero, so the quotient law of lesson 038 applies. The limit is `−1/4`.
6. So `f′(2) = −1/4`. The output falls as the input rises.
7. Remainder: `r(h) = 1/(2 + h) − 1/2 + h/4`. Over the common denominator `4(2 + h)`: `[4 − 2(2 + h) + h(2 + h)]/[4(2 + h)] = [4 − 4 − 2h + 2h + h²]/[4(2 + h)] = h²/[4(2 + h)]`.
8. Test: `r(h)/h = h/[4(2 + h)] → 0/8 = 0`. So `r(h) = o(h)`.

Check with numbers, `h = 1/2`: `f(5/2) = 2/5`. Prediction: `1/2 − (1/4)(1/2) = 3/8`. Error: `2/5 − 3/8 = 16/40 − 15/40 = 1/40`. Formula: `(1/4)/[4·(5/2)] = (1/4)/10 = 1/40`. They agree.

### Problem 3 (find and repair the error)

A student writes: "Let `g(x) = x·|x|`. The factor `|x|` has a corner at 0 and is not differentiable there. So `g` is not differentiable at 0."

Find the error, decide whether `g′(0)` exists, and compute it if it does.

**Solution.** The error is the step from "one factor has no derivative" to "the product has no derivative". No theorem in this lesson says that. The definition decides, so compute the quotient.

1. `g(0) = 0·|0| = 0`.
2. For `h ≠ 0`: `[g(h) − g(0)]/h = h·|h|/h = |h|`. (Cancel the nonzero `h`.)
3. `|h| → 0` as `h → 0`, from both sides.
4. So `g′(0)` exists and equals 0.

Check from each side. For `h > 0`, `g(h) = h²` and the quotient is `h`. For `h < 0`, `g(h) = h·(−h) = −h²` and the quotient is `−h = |h|`. Both one-sided limits are 0, and they agree. The repair to the student's sentence: "`|x|` is not differentiable at 0, so no rule about products applies there; I must use the definition." The factor `x`, which is zero at the corner, flattens it. The habit to keep: when the hypotheses of a rule fail, the rule is silent. It does not say the derivative fails to exist.

### Problem 4 (explain aloud)

Explain aloud, in under a minute, why the sentence "the derivative of x squared at 3 is the slope you get at a very small h" is wrong, and give the correct sentence.

**Model answer.** "At every nonzero h the slope of the secant line for x squared at 3 is six plus h. That is never six. If I take h to be one millionth I get six point zero zero zero zero zero one, and a smaller h gives a different number again, so 'the slope at a very small h' does not name one number. The derivative is the limit of those slopes as h goes to zero, which is six exactly. I get it by simplifying the quotient to six plus h for h not zero and then taking the limit; I never put h equal to zero in the quotient. On a computer there is a second reason the sentence is wrong: with floats, a very small h makes the estimate worse, and a small enough h gives zero."

### Problem 5 (coding)

Write a function that estimates the order of the remainder `r(h) = f(a+h) − f(a) − mh` from two increments, and use it to investigate candidate derivatives. If `f` is differentiable and `m` is wrong, then `r(h)/h → f′(a) − m ≠ 0`. In exact arithmetic the remainder's magnitude then approaches a nonzero constant times `|h|`, and the estimated slope between successive factor-of-ten steps approaches 1. A correct `m` requires only `r(h)/h → 0`; it need not give a power law or a limiting slope above 1.

If `|r(h)|/(C·|h|^p) → 1` for some `C > 0` and `p > 1`, then the estimated slope between those shrinking steps approaches `p`. Read this condition as "the remainder's size divided by C times the step size to the power p tends to one": the power gives its leading behaviour. For `x⁴` at 1 the remainder is `6h² + 4h³ + h⁴`, so the slope approaches 2. For `x³` at 0 it is `h³`, order 3; for `|x|^1.5` at 0 it has order 1.5. An affine function with the correct coefficient has zero remainder and no logarithmic slope.

**Solution.** Estimate the slope between `h₁ = 10⁻²` and `h₂ = 10⁻³` as `[log |r(h₂)| − log |r(h₁)|]/[log h₂ − log h₁]`. The increments must be positive and distinct, and both remainder magnitudes must be nonzero. The absolute values matter: for `x⁴` at 1 with `m = 4.5`, the remainders are `−0.00439599` and `−0.000493995999`. Their real logarithms do not exist; their magnitudes have logarithms. These fixed increments do not guarantee an accurate estimate for every function. Use a positive `cutoff` to skip very small remainders; this is a chosen threshold, not an estimate of rounding uncertainty.

<!-- run:039-19 -->
```python
import math

def remainder_order(f, a, m, h_big=1e-2, h_small=1e-3, cutoff=1e-12):
    r_big = abs(f(a + h_big) - f(a) - m * h_big)
    r_small = abs(f(a + h_small) - f(a) - m * h_small)
    if r_big < cutoff or r_small < cutoff:
        return None
    return (math.log(r_small) - math.log(r_big)) / (math.log(h_small) - math.log(h_big))

tests = [
    ("x^4 at 1, m = 4 (correct)        ", lambda x: x ** 4, 1.0, 4.0),
    ("x^4 at 1, m = 4.5 (wrong)        ", lambda x: x ** 4, 1.0, 4.5),
    ("x^4 at 1, m = 1 (multiplier lost)", lambda x: x ** 4, 1.0, 1.0),
    ("x*|x| at 0, m = 0                ", lambda x: x * abs(x), 0.0, 0.0),
    ("|x|^1.5 at 0, m = 0              ", lambda x: abs(x) ** 1.5, 0.0, 0.0),
    ("|x| at 0, m = 0 (no derivative)  ", lambda x: abs(x), 0.0, 0.0),
    ("5x - 7 at 2, m = 5               ", lambda x: 5 * x - 7, 2.0, 5.0),
    ("x^2*(11-1000x) at 0, m = 0      ", lambda x: x*x*(11-1000*x), 0.0, 0.0),
    ("1e-7*x^2 at 0, m = 0            ", lambda x: 1e-7*x*x, 0.0, 0.0),
]
for name, f, a, m in tests:
    order = remainder_order(f, a, m)
    shown = "remainder below chosen cutoff" if order is None else f"order {order:.3f}"
    print(name, shown)
```
<!-- out:039-19 -->
```text
x^4 at 1, m = 4 (correct)         order 2.003
x^4 at 1, m = 4.5 (wrong)         order 0.949
x^4 at 1, m = 1 (multiplier lost) order 1.008
x*|x| at 0, m = 0                 order 2.000
|x|^1.5 at 0, m = 0               order 1.500
|x| at 0, m = 0 (no derivative)   order 1.000
5x - 7 at 2, m = 5                remainder below chosen cutoff
x^2*(11-1000x) at 0, m = 0       order 1.000
1e-7*x^2 at 0, m = 0             remainder below chosen cutoff
```

Line by line. `remainder_order` computes the remainder at a larger and a smaller increment, takes absolute values, and returns the slope between the two points in logarithmic coordinates. `math.log` is the natural logarithm, and any base gives the same slope because the change-of-base factor cancels in the ratio. If either magnitude is smaller than `cutoff = 10⁻¹²`, the function returns `None` and declines to estimate an order. `None` means no estimate was returned; it does not mean the remainder is rounding noise. Each test is a label, a function, a base point and a candidate coefficient.

Reading the output. The correct coefficient for `x⁴` gives order 2.003. The two wrong coefficients give 0.949 and 1.008, consistent with their nonzero linear remainder terms. Dropping the multiplier 4 from `4·1³` leaves `1³ = 1`, which explains the third candidate. `x·|x|` at 0 with `m = 0` gives 2.000, consistent with Problem 3's proof. `|x|^1.5` gives 1.500, as its exact power law predicts. `|x|` with `m = 0` gives 1.000; the earlier two-sided quotient argument proves that it has no derivative at 0. The affine function's exact remainder is zero, so its computed residual comes from rounding and is below the cutoff. The function reports only that it is below the cutoff.

The last two rows show why the output needs interpretation.

1. For `f(x) = x²(11 − 1000x)` at 0 with `m = 0`, the quotient is `11h − 1000h² → 0`. Thus the candidate is correct. Yet the exact remainders at `h = 1/100` and `1/1000` are `1/10000` and `1/100000`. Both the remainder and the increment shrink by ten, giving slope 1 between these two points. The printed 1.000 does not reject the derivative.
2. For `f(x) = 10⁻⁷x²` at 0, the derivative is also 0. Its exact remainders at those increments are `10⁻¹¹` and `10⁻¹³`. The second is below the cutoff, so the function returns `None`, although the calculation subtracts only zeros from these small function values. A small remainder need not be rounding noise.

Even a limiting slope of 1 does not rule out little-o. Define `f(0) = 0` and `f(x) = x/ln(1/|x|)` for `0 < |x| < 1/2`, where `ln` is the natural logarithm. Then `f(h)/h = 1/ln(1/|h|) → 0`, so `f′(0) = 0`. At `h = 10⁻ᵏ` the remainder magnitude is `10⁻ᵏ/(k·ln 10)`. The ratio of successive magnitudes is `(1/10)·k/(k+1)`. Taking base-ten logarithms and dividing by the log-step `−1` gives slope `1 + log₁₀((k+1)/k) → 1`. Differentiability alone therefore gives no exponent greater than 1.

These sampled slopes can help diagnose derivative code when a power-law error model is justified. They cannot certify or reject a candidate without controlling the remainder and the arithmetic. This code also tries only positive increments, so it can miss a disagreement on the negative side.

### Problem 6 (connects to machine learning)

A model has one parameter `w`. Its prediction for the input 2 is `2w`, the target is 3, and the loss is the squared error `L(w) = (2w − 3)²`. The current parameter is `w = 1`. One step of gradient descent replaces `w` by `w − η·L′(w)`, where `η` (the Greek letter eta) is a positive number called the learning rate. (a) Find `L′(1)` from the definition. (b) For `η = 1/16, 1/8, 1/4, 3/8`, find the loss change the derivative predicts and the actual loss change. (c) Explain the pattern.

**Solution.**

(a) The derivative, from the quotient.

1. `L(w + h) = (2(w + h) − 3)² = ((2w − 3) + 2h)²`. (Distribute the 2 and regroup.)
2. Expand the square with first part `2w − 3` and second part `2h`: `(2w − 3)² + 2·(2w − 3)·(2h) + (2h)² = (2w − 3)² + 4(2w − 3)h + 4h²`.
3. Output change: `L(w + h) − L(w) = 4(2w − 3)h + 4h²`.
4. Divide by `h ≠ 0`: `4(2w − 3) + 4h`. Limit as `h → 0`: `L′(w) = 4(2w − 3)`.
5. At `w = 1`: `L(1) = (2 − 3)² = 1` and `L′(1) = 4·(−1) = −4`. The derivative is negative: increasing `w` lowers the loss.
6. The remainder is `r(h) = 4h²`, exactly.

(b) The step is `h = −η·L′(1) = 4η`. The predicted change is `L′(1)·h = −4·4η = −16η`. The actual change is `−16η + 4h² = −16η + 64η²`.

<!-- run:039-20 -->
```python
from fractions import Fraction

def loss(w):
    return (2 * w - 3) ** 2

w = Fraction(1)
derivative = 4 * (2 * w - 3)
print("L(1) =", loss(w), "  L'(1) =", derivative)
print("  eta  step h  new w  new loss  predicted change  actual change  error = 4h^2")
for eta in [Fraction(1, 16), Fraction(1, 8), Fraction(1, 4), Fraction(3, 8)]:
    h = -eta * derivative
    new_w = w + h
    predicted_change = derivative * h
    actual_change = loss(new_w) - loss(w)
    print(f"{str(eta):>5}  {str(h):>6}  {str(new_w):>5}  {str(loss(new_w)):>8}  {str(predicted_change):>16}"
          f"  {str(actual_change):>13}  {str(actual_change - predicted_change):>12}")
```
<!-- out:039-20 -->
```text
L(1) = 1   L'(1) = -4
  eta  step h  new w  new loss  predicted change  actual change  error = 4h^2
 1/16     1/4    5/4       1/4                -1           -3/4           1/4
  1/8     1/2    3/2         0                -2             -1             1
  1/4       1      2         1                -4              0             4
  3/8     3/2    5/2         4                -6              3             9

```

(c) Reading the table. With `η = 1/16` the step is `1/4`; the derivative predicts a change of −1 and the actual change is `−3/4`. With `η = 1/8` the step is `1/2` and the loss reaches 0, its smallest possible value, at `w = 3/2`; the prediction was −2, which would have meant a loss of −1, impossible for a square. With `η = 1/4` the step is 1, the prediction is −4, and the actual change is 0: the parameter jumped across the minimum and landed at the same height on the other side. With `η = 3/8` the predicted change is −6 and the actual change is `+3`: the loss went up.

The derivative was correct every time. What failed is the linear prediction at a large increment: the remainder `4h²` grows with the square of the step, and at `h = 1` it equals the whole predicted decrease. The lesson for training: a gradient tells the direction of decrease for small enough steps, and the learning rate decides whether the step is small enough. [Math 3A, section B.12](../../../tutorial/00_math_foundations_3a_change_to_gradient.md) shows the same effect for a loss with two parameters. The threshold here (`η < 1/4` for a decrease) belongs to this loss; lesson [048](048_convexity_smoothness_and_gradient_descent.md) derives such thresholds in general.

### Problem 7 (hard: a proof about the symmetric quotient)

Prove: if `f` is differentiable at `a` with `f′(a) = m`, then the symmetric quotient `[f(a+h) − f(a−h)]/(2h)` has limit `m` as `h → 0`. Then state the converse and show that it is false.

**Solution.** What may be assumed: `Q(h) = [f(a+h) − f(a)]/h → m` as `h → 0`. What must be shown: the symmetric quotient `S(h)` tends to `m`.

1. By the identity in Idea 4 of the last step-by-step part, `S(h) = [Q(h) + Q(−h)]/2` for `h ≠ 0`. (There `R = Q(h)` and `L = Q(−h)`.)
2. `Q(h) → m` as `h → 0`. (The hypothesis.)
3. `Q(−h) → m` as `h → 0`. Reason, from the definition: given `ε > 0`, the hypothesis supplies `δ > 0` such that `0 < |k| < δ` implies `|Q(k) − m| < ε`. If `0 < |h| < δ` then `k = −h` satisfies `0 < |k| < δ`, because `|−h| = |h|`. So `|Q(−h) − m| < ε`. The same `δ` works.
4. The limit of a sum is the sum of the limits, and a constant factor `1/2` passes through a limit. (Limit laws.) So `S(h) → (m + m)/2 = m`.

The converse would say: "if the symmetric quotient has a limit at `a`, then `f` is differentiable at `a`." It is false. For `f(x) = |x|` at `a = 0`, `S(h) = [|h| − |−h|]/(2h) = 0` for every `h ≠ 0`, so the limit is 0; but the ordinary quotient is `+1` for `h > 0` and `−1` for `h < 0`, so `f′(0)` does not exist. The hypothesis "differentiable at `a`" was used in steps 2 and 3. Without it, the average in step 1 can converge while its two parts do not agree.

## Notebook

The companion notebook is [pq039_derivatives_as_local_linear_maps.ipynb](../../../notebooks/prereq_steps/pq039_derivatives_as_local_linear_maps.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the function, the base point and the list of increments for the secant table; the candidate coefficient for the remainder test; the function for the float experiment. The notebook draws this lesson's figures live, adds a plot of the secant lines that you can change, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq039_derivatives_as_local_linear_maps.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. OpenStax, *Calculus Volume 1*, section 3.1 "Defining the Derivative", <https://openstax.org/books/calculus-volume-1/pages/3-1-defining-the-derivative>, accessed 2026-12-08. Defines the difference quotient "with increment h" and the derivative `f′(a)` as the limit of `[f(a+h) − f(a)]/h` "provided this limit exists", and the secant line through two graph points. Used in "Average change becomes a local rate through a limit" and its step-by-step part.
2. The same book, section 3.2 "The Derivative as a Function", <https://openstax.org/books/calculus-volume-1/pages/3-2-the-derivative-as-a-function>, accessed 2026-12-08. States the theorem "Differentiability Implies Continuity", that `|x|` "is continuous everywhere; however, f′(0) is undefined", and an example with "a vertical tangent line at 0". Used in "Differentiability forces continuity" and "Ways a derivative can fail".
3. The same book, section 3.3 "Differentiation Rules", <https://openstax.org/books/calculus-volume-1/pages/3-3-differentiation-rules>, accessed 2026-12-08. States the power rule for a positive integer `n`. Used in "Power derivatives can be proved without a derivative rule".
4. Wikipedia, "Big O notation", section on little-o notation, <https://en.wikipedia.org/wiki/Big_O_notation>, accessed 2026-12-08. States "f(x) = o(g(x)) as x→x₀ if lim f(x)/g(x) = 0", and says of the related big-O statement that, despite the equals sign, it "does not refer to an equality". Used in "Little-o names the error condition precisely".
5. Wikipedia, "Symmetric derivative", <https://en.wikipedia.org/wiki/Symmetric_derivative>, accessed 2026-12-08. States that a differentiable function "is also symmetrically differentiable, but the converse is not true", and that `|x|` "is symmetrically differentiable" at 0 "with symmetric derivative 0". Used in "Ways a derivative can fail" and Problem 7.
6. Wikipedia, "Numerical differentiation", <https://en.wikipedia.org/wiki/Numerical_differentiation>, accessed 2026-12-08. States that the forward-difference slope differs from the tangent slope "by an amount that is approximately proportional to h", that in the symmetric quotient "the first-order errors cancel", that "as h is reduced, the roundoff error" increases, the suggested step `h := sqrt(eps) * x`, and that machine epsilon "is typically of the order of 2.2×10⁻¹⁶ for double precision". Used in Idea 5 of the last step-by-step part and in the investigation.
7. Python Software Foundation, "`sys` — System-specific parameters and functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/sys.html>, accessed 2026-12-08. Defines `float_info.epsilon` as the "difference between 1.0 and the least value greater than 1.0 that is representable as a float". Used in snippet 039-17.
8. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. States that "most decimal fractions cannot be represented exactly as binary fractions", that "almost all platforms map Python floats to IEEE 754 binary64" values, and that those "contain 53 bits of precision". Used in snippets 039-04 and 039-17.
9. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that the module "provides support for rational number arithmetic" and that a zero denominator "raises a ZeroDivisionError". Used in every snippet that builds a `Fraction`, and in snippet 039-03.
10. Python Software Foundation, "Errors and Exceptions", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/errors.html>, accessed 2026-12-08. Describes how the `try` clause runs and how a matching `except` clause is executed. Used in snippet 039-03.
11. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. Describes `math.log10(x)`: "Return the base-10 logarithm of x". Used in snippet 039-08.
12. NumPy Developers, "`numpy.polyfit`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.polyfit.html>, accessed 2026-12-08. "Least squares polynomial fit"; returns coefficients "highest power first" that minimise "the squared error". Used in snippet 039-08.
13. SymPy Development Team, "Calculus", SymPy 1.14.0 introductory tutorial, <https://docs.sympy.org/latest/tutorials/intro-tutorial/calculus.html>, accessed 2026-12-08. "To take derivatives, use the diff() function"; "SymPy can compute symbolic limits with the limit() function", with the syntax `limit(f(x), x, x0)`. Used in snippet 039-12.
14. SymPy Development Team, "Simplification", SymPy 1.14.0 introductory tutorial, <https://docs.sympy.org/latest/tutorials/intro-tutorial/simplification.html>, accessed 2026-12-08. "cancel() will take any rational function and put it into the standard canonical form". Used in snippet 039-12.

**Secondary sources to expand with**

- Stanford CS231n course notes, "Neural Networks Part 3: Learning and Evaluation", section "Gradient Checks", <https://cs231n.github.io/neural-networks-3/>: practical advice that matches this lesson's last part: use the centered formula, use double precision, beware kinks such as ReLU, and a step of about `1e-5`, with the remark that smaller is not always better.
- 3Blue1Brown (Grant Sanderson), "The paradox of the derivative", Calculus series, chapter 2, <https://www.3blue1brown.com/lessons/derivatives>: an animated account of why a rate "at an instant" has to be a limit of rise-over-run slopes.
- MIT OpenCourseWare, 18.01SC *Single Variable Calculus* (David Jerison), <https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/>: lectures, notes and problem sets on the definition of the derivative and the basic rules, for more practice at the level of this lesson.
- Wikipedia, "Chain rule", <https://en.wikipedia.org/wiki/Chain_rule>: its second proof uses the same "linear part plus error function" form of differentiability as this lesson's little-o section, and the next lesson builds on it.

**Unverified**

- The rule of thumb "a central-difference step near `10⁻⁵` or `10⁻⁶`" is supported here by this lesson's own runs (snippets 039-17 and 039-18) and by the CS231n notes' "approximately 1e-5 or so"; no primary source was opened that derives the cube-root-of-epsilon rule, so the lesson presents it as a balance-of-errors estimate and not as a cited theorem.

[Previous lesson](038_limits_and_continuity.md) · [Next lesson](040_product_quotient_and_chain_rules.md) · [Course map](../../COURSE_MAP.md)
