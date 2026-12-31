# Fractions and rational numbers

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer, added on 2026-12-08. The original text is unchanged. Each section is now followed by a "Step by step" part that slows it down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python explained line by line, a picture, a common mistake with its real output, and where a researcher meets the idea. Run every snippet yourself and predict its output first.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

A fraction describes a quantity relative to equal parts of a whole. It also represents division. Fractions make exact arithmetic possible when a whole number is not enough: half a second, three quarters of a dataset, or a probability of one in six.

## Prerequisites

[Lesson 003](003_signed_numbers_and_order.md). You should understand signed numbers, multiplication, division, and parentheses.

## Learning goals

Interpret a fraction, recognize equivalent representations, simplify and compare fractions, perform the four operations, and check an answer with exact rational arithmetic. Lesson 005 will teach decimal representations and their approximations.

## Numerator and denominator

In `3/4`, the number 3 is the **numerator** and 4 is the **denominator**. The denominator states that one whole is divided into four equal parts. The numerator counts three of those parts. Equal parts are essential: taking three arbitrary pieces of a cut object need not give three quarters of it.

The same notation also means three divided by four. If three whole objects are shared equally among four people, each person receives three quarters of an object.

A **rational number** is a ratio of integers `a/b` with `b ≠ 0`. Integers are included because `a = a/1`. A rational value may be positive, zero, or negative. We usually put any negative sign in the numerator and make the denominator positive: `3/(-4) = (-3)/4 = -3/4`. Multiplying both numerator and denominator by negative one explains the first equality.

### Step by step: what the two numbers of a fraction mean

This section holds four ideas: a fraction as a count of equal parts; the same fraction as a division; the definition of a rational number; and where the negative sign goes. The Python used here builds on the step-by-step part of lesson 003 (names, lists, `for` loops, `if`, functions, `try`/`except`); each new piece is explained when it first appears.

**Say it aloud.**

- `3/4` — symbol by symbol: "three over four". By meaning, choose the reading that fits the question: "three quarters" or "three fourths" (three parts, each one quarter of the whole), or "three divided by four" (a quotient). "Three over four" names the symbols only; use it when you dictate, and one of the others when you explain.
- `3 ÷ 4` — "three divided by four". The sign `÷` means the same division as `/`; it helps separate the operation from the bars inside fractions, as in `(3/4) ÷ (1/2)`. Python uses `/`, not `÷`.
- "numerator" and "denominator" — the denominator *denominates*: it names the kind of part (quarters). The numerator *enumerates*: it counts those parts (three).
- `a/b` with `b ≠ 0` — "a over b, with b not equal to zero". By meaning: "a divided by the nonzero number b".
- `a = a/1` — "a equals a over one". By meaning: "a whole number is a count of parts of size one".
- `3/(-4) = (-3)/4 = -3/4` — "three over negative four equals negative three over four equals negative three quarters". By meaning: "one negative sign, wherever it is written, makes the whole fraction negative".
- How not to say it: "three out of four" for every fraction. That reading works for a part of a whole and fails for `5/4` (five out of four?) and for `-3/4`. Also avoid "the top" and "the bottom" in explanations; the two numbers have names.

**How to think about it.**

1. *What kind of object is `3/4`?* One number: a single point on the number line, between 0 and 1. It is written with two integers, but it is not two numbers.
2. *What is the whole?* Ask this first, every time. Three quarters of a pizza and three quarters of a dataset are different amounts. A fraction as a part has no meaning until the whole is named.
3. *What does each integer do?* The denominator says into how many equal parts one whole is cut, so it fixes the size of a part: a larger denominator means smaller parts. The numerator counts parts of that size.
4. *What are the two readings, and why do they agree?* "Three parts of size one quarter" and "three wholes shared among four". The by-hand steps below show that they give the same amount.
5. *What would break it?* Unequal parts (then "one quarter" names nothing), and a denominator of zero (a whole cannot be cut into zero parts; division by zero is undefined).
6. *What is the smallest example?* `1/2`: one whole, two equal parts, one of them.
7. *What is it not saying?* The fraction `3/4` does not say how many objects there were. Three of four records and seven hundred fifty of one thousand records are both three quarters. The fraction keeps the proportion and discards the counts.

**By hand, every step.** Calculation A: show that three objects shared equally among four people give each person `3/4` of an object.

1. Cut each of the three objects into four equal parts. Each part is `1/4` of an object. (Definition of the denominator.)
2. Count the parts: `3 × 4 = 12` parts, each of size `1/4`.
3. Share the 12 parts among 4 people: `12 / 4 = 3` parts each. (Whole-number division, lesson 002.)
4. Each person holds 3 parts of size `1/4`. That amount is written `3/4`. (Definition of the numerator.)
5. Check by a different route: give the shares back. Four people each return `3/4`: `4 × 3 = 12` quarters, and `12` quarters make `12 / 4 = 3` whole objects. The original three objects are recovered.

Calculation B: move the negative sign in `3/(-4)`.

1. Multiply the numerator by `-1`: `3 × (-1) = -3`. (A positive times a negative is negative, lesson 003.)
2. Multiply the denominator by `-1`: `(-4) × (-1) = 4`. (A negative times a negative is positive.)
3. Multiplying numerator and denominator by the same nonzero number does not change the value (the next section shows why). So `3/(-4) = (-3)/4`.
4. `(-3)/4` is negative three divided by four: a negative number divided by a positive number, which is negative. It is the additive inverse of `3/4`, written `-3/4`.
5. Check with the division sign rules of lesson 003: in `3/(-4)` the signs differ, so the quotient is negative; in `(-3)/4` the signs differ, so the quotient is negative; in `(-3)/(-4)` the signs agree, so the quotient is positive and equals `3/4`.

Calculation C: three special cases.

1. An integer as a fraction: `5 = 5/1`, because five parts of size one whole make five wholes.
2. A zero numerator: `0/4 = 0`. Zero parts of size one quarter is nothing. This is allowed.
3. A zero denominator: `4/0` is undefined. No number times zero gives four. This is never allowed.

**In Python, line by line.** `Fraction` is in Python's standard library (the code that comes with Python). It is plain Python, not NumPy.

<!-- run:004-01 -->
```python
from fractions import Fraction

f = Fraction(3, 4)
print(f)
print(f.numerator, f.denominator)
print(Fraction(3, -4))
print(Fraction(3, -4) == Fraction(-3, 4))
print(Fraction(-3, -4))
print(Fraction(5), Fraction(5).denominator)
print(Fraction(0, 4))
print(4 * Fraction(3, 4))
print(3 / 4)
```
<!-- out:004-01 -->
```text
3/4
3 4
-3/4
True
3/4
5 1
0
3
0.75
```

- Line 1, `from fractions import Fraction`. The standard library is divided into **modules**; `fractions` is one. This line takes the name `Fraction` out of that module so that the program can use it. Say: "from fractions import Fraction."
- Line 3, `f = Fraction(3, 4)`. `Fraction(3, 4)` **constructs** (builds) the exact value three quarters from the two integers. The first argument is the numerator, the second the denominator. The name `f` now refers to that value. Say: "f is assigned the fraction three, four."
- Line 4 prints it as `3/4`.
- Line 5: `f.numerator` and `f.denominator` are the two integers stored inside the value. The dot means "the part of `f` called ...". Output: `3 4`.
- Line 6: `Fraction(3, -4)` prints as `-3/4`. Python moves the negative sign to the numerator and keeps the denominator positive, which is the convention the section describes.
- Line 7 compares two fractions with `==`. Output `True`: `3/(-4)` and `(-3)/4` are the same number.
- Line 8: two negative signs cancel. Output `3/4`.
- Line 9: `Fraction(5)` with one argument is the integer five as a fraction. It prints as `5`, and its denominator is `1`.
- Line 10: `Fraction(0, 4)` prints as `0`.
- Line 11: `4 * Fraction(3, 4)` is the check of Calculation A: four shares of three quarters. It prints `3`, an exact whole number.
- Line 12: `3 / 4` with Python's ordinary division does not make a `Fraction`. It makes a **float**, Python's floating-point numeric type, displayed here as `0.75`. For three quarters that decimal is exact; for most fractions it is not, as the section on the exact calculator shows.

**Picture.**

![Top: one bar cut into four equal parts with three shaded. Below: three equal-width bars stacked vertically, each cut into four parts, with the first part of each marked A for person A](../../figures/004_part_and_quotient.png)

Look first at the top bar. It is one whole. The cuts make four parts of equal width: that is the denominator. Three parts are shaded and hatched: that is the numerator. Then look at the three bars below it. Every bar in the picture has the same width and height, so every whole uses the same scale. There are three whole objects, each cut into four parts labelled A, B, C, D for four people. Person A's parts are shaded: one quarter from each of three objects, three quarters in all. The shaded amount in the top bar and the total shaded amount in the three lower bars are equal. Conclude: "three of four equal parts of one thing" and "three things divided among four" are the same number.

![A number line from negative one to two with every quarter marked, and points at negative three quarters, three quarters and five quarters](../../figures/004_number_line_fractions.png)

This picture places fractions on the number line of lesson 003. Each unit is cut into four equal steps. The circle is `3/4`: three steps right of zero. The square is `-3/4`: three steps left of zero, the additive inverse. The triangle is `5/4`: five steps right, which is one whole and one more quarter. Conclude: a fraction is a point on the same line as the integers, and the denominator sets the step size. (The label `-3/4 = -1 + 1/4` uses the floor from lesson 003: the nearest whole number to the left is `-1`.)

**Common mistake.** The wrong move is to let a denominator be zero, usually because it came from a count that happened to be empty ("accuracy on the examples of class 7", when there are none). Run this:

<!-- run:004-02 -->
```python
from fractions import Fraction

print(Fraction(0, 5))
correct = 0
total = 0
try:
    print(Fraction(correct, total))
except ZeroDivisionError as e:
    print(type(e).__name__, "-", e)
```
<!-- out:004-02 -->
```text
0
ZeroDivisionError - Fraction(0, 0)
```

The first output line is fine: zero of five is `0`. The second attempt builds `Fraction(0, 0)`. Python refuses and raises `ZeroDivisionError`; the `try`/`except` (lesson 003's step-by-step part) catches the error and prints its type and message so that the program can continue. How to notice in real work: an error of this type in an evaluation script nearly always means an empty group. The repair is a decision, not arithmetic: check `total` before dividing, and report "no examples" for that group. Do not report `0`, which would claim that every example was wrong.

**Why a researcher cares.** Every rate in machine learning is a fraction with a named whole: accuracy is correct predictions over all predictions. For a finite, nonempty list of equally likely possible outcomes, an event's probability is its favourable-outcome count divided by the total count. Here "favourable" means the outcomes belonging to that event. [Math 4A, unit 4A.4](../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md) builds this rule. Counting successes in observed trials instead gives an observed frequency, which need not equal the underlying probability. For example, suppose a coin has head probability `3/4` and tail probability `1/4`. Counting its two possible labels would give heads `1/2`, not `3/4`: the labels are not equally likely. A **token** is one item a language model can predict, such as a character or word piece. **Padding** adds placeholder tokens to shorter sequences so that several sequences can be stored at the same length. These placeholders are not real prediction targets. A non-padding token is a real token rather than a placeholder. When two papers report different numbers for "the same" metric, check their denominators: all tokens or only non-padding tokens, all examples or only the answered ones. The loss in [`code/transformer.py`](../../../code/transformer.py) is an example: line 348 builds `keep = target != pad_idx`: `pad_idx` is the padding token ID, and `!=` keeps positions whose target ID differs from it. The average then uses only those real targets in both its total and its count. Before comparing two rates, ask of each: "what is the whole?"

The main tutorial's slow treatment is [Math 1A, unit A.12](../../../tutorial/00_math_foundations_1a_arithmetic.md#fraction-meaning).

## Equivalent fractions

Dividing each quarter into two equal parts turns three quarters into six eighths. The amount has not changed, only the size and count of the parts:

```text
3/4 = 6/8
```

Algebraically, multiplying numerator and denominator by the same nonzero value multiplies the fraction by one. In the formulas below, letters stand for numbers; adjacent letters such as `ad` mean multiplication, `a × d`. The [notation reference](../../references/NOTATION.md) explains this shorthand:

```text
(a × k)/(b × k) = (a/b) × (k/k) = a/b
```

The assumptions are `b ≠ 0` and `k ≠ 0`. Multiplying both by zero would produce `0/0`, which is undefined.

**Simplifying** reverses this operation using a common factor. A factor of an integer divides it with no remainder. Since six divides both 18 and 24, `18/24 = 3/4`. The **greatest common divisor**, or GCD, is the largest positive integer that divides both numbers. Dividing by the GCD produces a fraction whose numerator and denominator have no common factor greater than one.

For `18/24`, the common positive factors are 1, 2, 3, and 6; the GCD is 6. You may simplify in stages: `18/24 = 9/12 = 3/4`. The final value is independent of the route.

### Step by step: the same amount with different parts

This section holds four ideas: cutting every part into `k` pieces multiplies both integers by `k`; the general rule and its two conditions; simplifying with a common factor; and the greatest common divisor.

**Say it aloud.**

- `3/4 = 6/8` — "three quarters equals six eighths". By meaning: "the same amount, counted in parts half as large".
- `(a × k)/(b × k) = a/b` — symbol by symbol: "a times k, over b times k, equals a over b". By meaning: "multiplying the numerator and the denominator by the same nonzero number does not change the value".
- `18/24 = 3/4` — "eighteen twenty-fourths equals three quarters". By meaning: "dividing both by their common factor six gives the same amount in larger parts".
- "the GCD of 18 and 24 is 6" — "the greatest common divisor of eighteen and twenty-four is six".
- How not to say it: "cancel the sixes" or "cross out the same thing on top and bottom". Say "divide the numerator and the denominator by the common factor six". "Cancel" hides the operation, and the hidden operation must be a division of *factors*.

**How to think about it.**

1. *What kind of statement is `3/4 = 6/8`?* An equality between two names for one number. The fractions look different and mark the same point on the number line.
2. *What changes and what stays fixed?* The size of a part and the count of parts both change. The amount stays fixed. If the parts become `k` times smaller, `k` times as many are needed.
3. *What are the conditions?* `b ≠ 0`, so that `a/b` exists, and `k ≠ 0`, so that `b × k` is not zero.
4. *When is a fraction "simplified"?* When numerator and denominator have no common factor greater than one. This form is also called **lowest terms**. Every rational number has exactly one such form with a positive denominator.
5. *How do I test whether two fractions are equal?* Bring both to lowest terms and compare, or use the cross-product test from the by-hand steps: `a/b = c/d` exactly when `a × d = c × b`.
6. *What would break it?* Adding or subtracting the same nonzero number in numerator and denominator is not the equivalent-fraction rule. If the original fraction is not one and the new denominator is nonzero, its value changes. Adding zero leaves every fraction unchanged; a fraction equal to one stays one unless the new denominator is zero, which is undefined.
7. *What is it not saying?* Simplifying does not change the number. It does discard information that may matter: `18/24` could record 18 correct answers out of 24, and `3/4` no longer shows how many answers there were.

**By hand, every step.** Calculation A: rewrite `3/4` in eighths.

1. Each quarter is cut into 2 equal pieces. One whole now has `4 × 2 = 8` pieces, so each piece is `1/8`.
2. The 3 quarters that were counted become `3 × 2 = 6` pieces.
3. So `3/4 = 6/8`. In the general form: `(3 × 2)/(4 × 2)`, with `k = 2`.
4. Check by the cross-product test: `3 × 8 = 24` and `6 × 4 = 24`. Equal.

Calculation B: simplify `18/24` with the greatest common divisor.

1. List the factors of 18. Test each integer from 1 to 18 as a divisor and keep those that leave remainder zero: `1, 2, 3, 6, 9, 18`.
2. List the factors of 24: `1, 2, 3, 4, 6, 8, 12, 24`.
3. The numbers on both lists are the common factors: `1, 2, 3, 6`.
4. The greatest of them is `6`. So the GCD of 18 and 24 is 6.
5. Divide the numerator by 6: `18 / 6 = 3`.
6. Divide the denominator by 6: `24 / 6 = 4`.
7. So `18/24 = 3/4`. The factors of 3 are `1, 3`; the factors of 4 are `1, 2, 4`; the only common factor is 1, so the fraction is in lowest terms.
8. Check by a different route, in two stages. Divide both by 2: `18/24 = 9/12`. Divide both by 3: `9/12 = 3/4`. The same result, as the section says: "the final value is independent of the route".
9. Check by the cross-product test: `18 × 4 = 72` and `3 × 24 = 72`. Equal.

Why the cross-product test works. *To show:* for nonzero `b` and `d`, `a/b = c/d` exactly when `a × d = c × b`.

1. Rewrite `a/b` with denominator `b × d`: multiply numerator and denominator by `d`. `a/b = (a × d)/(b × d)`. (Equivalent fractions, `k = d`, allowed because `d ≠ 0`.)
2. Rewrite `c/d` with the same denominator: multiply numerator and denominator by `b`. `c/d = (c × b)/(d × b)`. (Allowed because `b ≠ 0`.)
3. `d × b = b × d` by the commutative law. This common denominator is nonzero because both factors are nonzero. It need not be positive.
4. If the two fractions are equal, multiply both sides by `b × d`. Division and multiplication by that same nonzero number undo each other, leaving `a × d = c × b`. Equality is preserved even if the multiplier is negative.
5. Conversely, if `a × d = c × b`, divide both sides by the nonzero number `b × d`. The two fractions are equal. These two directions prove "exactly when".
6. Check a negative denominator: `2/(-2) = (-3)/3 = -1`. Their cross products are `2 × 3 = 6` and `(-3) × (-2) = 6`. The common denominator is `-6`; the equality test still works.

Both hypotheses were used: `d ≠ 0` in step 1 and `b ≠ 0` in step 2.

About the section's algebraic line, `(a × k)/(b × k) = (a/b) × (k/k) = a/b`: it uses the rule for multiplying fractions, which the lesson teaches three sections later, and the fact that `k/k = 1` for nonzero `k`. Calculation A gave the same result from the meaning of the parts, with no forward reference. With `k = 0` the left side would be `0/0`. That expression has no value: every number `x` satisfies `x × 0 = 0`, so the division picks out no single answer.

**In Python, line by line.** Plain Python and the standard library.

<!-- run:004-03 -->
```python
import math
from fractions import Fraction


def factors(n):
    found = []
    for d in range(1, n + 1):
        if n % d == 0:
            found.append(d)
    return found


f18 = factors(18)
f24 = factors(24)
common = [d for d in f18 if d in f24]
print(f18)
print(f24)
print(common)
g = max(common)
print(g, math.gcd(18, 24))
print(18 // g, 24 // g)
print(Fraction(18, 24))
print(Fraction(3, 4) == Fraction(6, 8) == Fraction(18, 24))
print(3 * 8 == 6 * 4, 18 * 4 == 3 * 24)
```
<!-- out:004-03 -->
```text
[1, 2, 3, 6, 9, 18]
[1, 2, 3, 4, 6, 8, 12, 24]
[1, 2, 3, 6]
6 6
3 4
3/4
True
True True
```

- Lines 1 and 2 import the `math` module and the `Fraction` constructor.
- Lines 5 to 10 define a function `factors` with one parameter `n`. `found = []` starts an empty list. The loop tries every `d` from 1 to `n`; `range(1, n + 1)` stops before `n + 1`, so `n` itself is included. `n % d == 0` asks whether the remainder is zero (lesson 003). If so, `found.append(d)` adds `d` to the end of the list. `return found` hands the list back.
- Lines 13 and 14 call the function twice. `f18` and `f24` hold the two factor lists of the hand calculation.
- Line 15 builds the list of common factors: "the list of d, for each d in f18, if d is in f24". The word `in` tests membership.
- Lines 16 to 18 print the three lists. Compare them with hand steps 1 to 3.
- Line 19: `max(common)` is the greatest common factor, `6`.
- Line 20 prints it beside `math.gcd(18, 24)`, the standard library's function for the same thing. They agree.
- Line 21 divides both integers by the GCD with floor division (exact here, because 6 divides both): `3 4`.
- Line 22: `Fraction(18, 24)` prints as `3/4`. The constructor always reduces to lowest terms. You cannot make it store `18/24`.
- Line 23 chains two `==` comparisons: all three fractions are equal, `True`.
- Line 24 prints the two cross-product tests: `True True`.

**Picture.**

![Four bars of equal length cut into four, eight, twelve and twenty-four parts, with three, six, nine and eighteen parts shaded. A dashed vertical line shows that the shading ends at the same place in every bar](../../figures/004_equivalent_fractions.png)

**Moving picture.** [Fractions as strips and areas](../../viz/pages/004_fraction_strips_and_areas.html) Recut 3/4 as 6/8 without moving its end, then add 1/2 + 1/3 in sixths and subtract 3/4 − 1/6 in twelfths. Take half of three quarters in a square to see 3/8. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, numerator and denominator sliders for fractions from zero to one, a subdivision slider and a picture choice, 2 questions to answer before you look, and a Python program that prints the same numbers. First write 3/4 in eighths, add 1/2 + 1/3 and count the cells for (1/2) × (3/4) by hand.

Look first at the dashed vertical line. In every row the shading stops exactly there. Then read the rows from top to bottom: the parts get smaller (4, 8, 12, 24 per whole) and the count of shaded parts gets larger (3, 6, 9, 18). The label at the right of each row gives the multiplier `k`. Conclude: the four fractions are four names for one length. To simplify, compare each lower row directly with the top row. Merge twenty-fourths in groups of 6, twelfths in groups of 3, or eighths in groups of 2. Dividing both counts by that group size gives `18/24 = 3/4`, `9/12 = 3/4`, or `6/8 = 3/4`. These are three separate routes to quarters, not successive merges through adjacent rows.

**Common mistake.** Two wrong moves. The first is to add (or subtract) the same number in the numerator and the denominator and expect an equal fraction. The second is to cross out matching digits. Run this:

<!-- run:004-04 -->
```python
from fractions import Fraction

print(Fraction(3 * 2, 4 * 2) == Fraction(3, 4))
print(Fraction(3 + 2, 4 + 2), Fraction(3 + 2, 4 + 2) == Fraction(3, 4))
print(Fraction(16, 64), Fraction(1, 4))
print(Fraction(13, 39), Fraction(1, 9))
```
<!-- out:004-04 -->
```text
True
5/6 False
1/4 1/4
1/3 1/9
```

Output line 1 multiplies both by 2: the value is unchanged, `True`. Output line 2 adds 2 to both: the result is `5/6`, which is not `3/4`. Adding the same positive number to a positive numerator and positive denominator moves the fraction strictly toward 1 unless it is already 1. A fraction equal to 1 stays fixed: `(3 + 2)/(3 + 2) = 1`. The signs matter: `(-3)/(-4) = 3/4`, but adding 2 to both gives `(-1)/(-2) = 1/2`, farther from 1. Adding 4 instead makes the denominator zero. Output line 3 shows a coincidence: crossing out the digit 6 in `16/64` gives `1/4`, and `16/64` really is `1/4`. Output line 4 shows that the digit trick is not a rule: crossing out the 3 in `13/39` gives `1/9`, but `13/39` is `1/3`. How to notice: a legal simplification divides both integers by a common factor, and you can always name that factor (for `16/64` it is 16). If you cannot name the factor, the step is not allowed.

**Why a researcher cares.** Two habits follow from this section.

- *Compare results in a common form, and keep the counts.* `45/60` and `3/4` are the same accuracy. But "45 of 60 correct" tells a reader how much evidence there is, and "three quarters" does not. An accuracy of `3/4` measured on 4 examples and one measured on 4000 examples are equal as fractions and very different as evidence; the statistics lessons later make this precise. Report the unsimplified counts beside the rate.
- *Equal values can be stored differently.* `Fraction(18, 24)` and `Fraction(3, 4)` compare equal because Python normalises both. Calculations with floats do not have this guarantee, as the exact-calculator section shows. When a test must say "these two results are the same", know which kind of equality the test uses.

The main tutorial's slow treatment is [Math 1A, unit A.13](../../../tutorial/00_math_foundations_1a_arithmetic.md#equivalent).

## Comparing fractions

When denominators are equal and positive, compare numerators: `3/8 < 5/8`. The parts have the same size. When denominators differ, first make the parts comparable. Since `2/3 = 8/12` and `3/4 = 9/12`, two thirds is smaller than three quarters.

For positive denominators `b` and `d`, comparing `a/b` with `c/d` is equivalent to comparing `ad` with `cb`. Multiply both fractions by the positive number `bd`; multiplying by a positive value preserves order. This is **cross multiplication**. Its sign assumption matters; blindly multiplying an inequality by a negative denominator can reverse the order.

### Step by step: which of two fractions is larger

This section holds three ideas: equal positive denominators compare by numerator; unequal denominators can be rewritten with a common denominator; and cross multiplication compares the new numerators without writing that denominator. In this lesson's procedure, first make both denominators positive.

**Say it aloud.**

- `3/8 < 5/8` — "three eighths is less than five eighths". By meaning: "fewer parts of the same size".
- `2/3 = 8/12` and `3/4 = 9/12`, so `2/3 < 3/4` — "two thirds equals eight twelfths, three quarters equals nine twelfths, so two thirds is less than three quarters".
- "compare `ad` with `cb`" — "compare a times d with c times b". By meaning: "compare the two numerators after both fractions are written over the common denominator b times d".
- How not to say it: "the bigger the denominator, the bigger the fraction". For a fixed positive numerator and positive denominators the opposite is true: `1/8` is less than `1/6`, because eighths are smaller parts than sixths.

**How to think about it.**

1. *What kind of statement is `2/3 < 3/4`?* A comparison of two numbers: a claim about their positions on the number line.
2. *Can I compare the counts directly?* Only if the parts have the same positive size, which means equal positive denominators.
3. *If not, what is the plan?* First make both denominators positive, then rewrite both with a common denominator. A **positive multiple** of a positive integer is that integer times a positive integer. A **common multiple** of two positive denominators is a positive integer that both divide without remainder. Any such common multiple works; their product always works. For example, `12 = 3 × 4 = 4 × 3`, so 12 works for thirds and quarters.
4. *What is cross multiplication?* The same plan with the common denominator `b × d`. The new numerators are `a × d` and `c × b`, and since the denominators are now equal and positive, only the numerators need to be compared.
5. *What sign condition keeps the comparison's direction?* The product `b × d` must be positive. Both denominators positive guarantees this; both negative does too. Opposite signs give a negative product and reverse the comparison (lesson 007 treats this in full). For example, `1/(-2) = -1/2 < -1/3 = 1/(-3)`. The cross products are `1 × (-3) = -3` and `1 × (-2) = -2`, and `-3 < -2` gives the same order because `(-2) × (-3) = 6` is positive. Making both denominators positive first is a convenient convention, not a necessary condition.
6. *What is a quick sanity check?* Compare each fraction with a benchmark such as `1/2` or `1`. `2/3` and `3/4` are both more than a half and less than one, so here the benchmark does not decide; the calculation is needed.
7. *What is it not saying?* A larger numerator alone, or a smaller denominator alone, does not decide the order when both differ.

**By hand, every step.** Calculation A: compare `2/3` and `3/4` with a common denominator.

1. Find a common multiple of the denominators 3 and 4. Multiples of 3: `3, 6, 9, 12`. Multiples of 4: `4, 8, 12`. The first number on both lists is 12.
2. Rewrite `2/3` in twelfths. `12 / 3 = 4`, so multiply numerator and denominator by 4: `(2 × 4)/(3 × 4) = 8/12`.
3. Rewrite `3/4` in twelfths. `12 / 4 = 3`, so multiply numerator and denominator by 3: `(3 × 3)/(4 × 3) = 9/12`.
4. The parts now have the same size. Compare the counts: `8 < 9`.
5. So `8/12 < 9/12`, which means `2/3 < 3/4`.
6. Check by a different route, cross multiplication: `a × d = 2 × 4 = 8` and `c × b = 3 × 3 = 9`. `8 < 9`, the same two numbers as in step 4 and the same conclusion.
7. A third check, by distance from one whole: `2/3` is `1/3` short of 1, and `3/4` is `1/4` short of 1. A quarter is a smaller part than a third, so `3/4` is closer to 1. It is the larger.

Why cross multiplication is valid, with the hypothesis shown. *To show:* for positive `b` and `d`, `a/b < c/d` exactly when `a × d < c × b`.

1. `a/b = (a × d)/(b × d)`. (Equivalent fractions.)
2. `c/d = (c × b)/(b × d)`. (Equivalent fractions.)
3. Both have the denominator `b × d`, which is positive because `b` and `d` are positive. (A positive times a positive is positive. This is where the hypothesis is used.)
4. Parts of positive size `1/(b × d)`: more parts means a larger amount. So the first fraction is less than the second exactly when its count `a × d` is less than the count `c × b`.

What happens when the hypothesis is dropped. Compare `1/(-2)` and `1/3`.

1. The true order: `1/(-2) = -1/2`, a negative number; `1/3` is positive. So `1/(-2) < 1/3`.
2. Blind cross multiplication with `a = 1`, `b = -2`, `c = 1`, `d = 3`: `a × d = 3` and `c × b = -2`. Since `3 > -2`, the blind rule concludes `1/(-2) > 1/3`. That is false.
3. The cause: `b × d = -6` is negative, so in step 4 above "more parts" means a *smaller* amount, and the comparison reverses.
4. The repair: first move the sign to the numerator, `1/(-2) = (-1)/2`. Now `a = -1`, `b = 2`: `a × d = -3` and `c × b = 2`. `-3 < 2`, so `(-1)/2 < 1/3`. Correct.

Calculation B: compare two negative fractions, `-2/3` and `-3/4`.

1. Common denominator 12: `-2/3 = -8/12` and `-3/4 = -9/12`.
2. Compare the numerators as signed numbers: `-9 < -8` (lesson 003: farther left).
3. So `-3/4 < -2/3`. The order is the reverse of the order of `2/3` and `3/4`, as it is for any pair of numbers and their additive inverses.

**In Python, line by line.** Plain Python with `Fraction`.

<!-- run:004-05 -->
```python
from fractions import Fraction

a, b = 2, 3
c, d = 3, 4
print(Fraction(a, b) < Fraction(c, d))
print(a * d, c * b, a * d < c * b)
print(sorted([Fraction(3, 4), Fraction(2, 3), Fraction(5, 6), Fraction(7, 9), Fraction(1, 2)]))
print(Fraction(-3, 4) < Fraction(-2, 3))

a, b = 1, -2
c, d = 1, 3
print("true order:", Fraction(a, b) < Fraction(c, d))
print("blind cross products:", a * d, c * b, "->", a * d < c * b)
```
<!-- out:004-05 -->
```text
True
8 9 True
[Fraction(1, 2), Fraction(2, 3), Fraction(3, 4), Fraction(7, 9), Fraction(5, 6)]
True
true order: True
blind cross products: 3 -2 -> False
```

- Line 3, `a, b = 2, 3`, assigns two names at once: `a` is `2` and `b` is `3`. Line 4 does the same for `c` and `d`.
- Line 5 compares the two `Fraction` values with `<`. Python does the exact comparison. Output `True`.
- Line 6 prints the two cross products, `8` and `9`, and their comparison, `True`: the hand calculation.
- Line 7 sorts a list of five fractions into increasing order. The output shows each one in the form `Fraction(1, 2)`, which is how Python displays a `Fraction` inside a list. Read the result: `1/2 < 2/3 < 3/4 < 7/9 < 5/6`.
- Line 8 confirms Calculation B: `-3/4 < -2/3` is `True`.
- Lines 10 and 11 assign the counterexample, with a negative denominator.
- Line 12 prints the true order, from exact arithmetic: `True`, meaning `1/(-2) < 1/3`.
- Line 13 prints the blind cross products `3` and `-2` and the comparison `3 < -2`, which is `False`. The blind rule gives the opposite of the truth. `Fraction` is not fooled, because it normalises the sign into the numerator before it compares.

**Picture.**

![Four bars. Two thirds and three quarters in their own parts, then the same two amounts as eight twelfths and nine twelfths, with dashed lines marking where each shading ends](../../figures/004_comparing.png)

Look first at the top two bars: `2/3` in thirds and `3/4` in quarters. The parts have different widths, so the counts 2 and 3 cannot be compared. Then look at the bottom two bars: both amounts are redrawn in twelfths. The shaded lengths are the same as above; only the cuts changed. Now the counts 8 and 9 can be compared, and the two dashed vertical lines show the one-twelfth gap between them. Conclude: the comparison is decided by the counts only after the parts are the same size.

**Common mistake.** The wrong move is to judge by the denominator alone, or by the numerator alone. Run this:

<!-- run:004-06 -->
```python
from fractions import Fraction

print(Fraction(1, 8) > Fraction(1, 6))
print(Fraction(5, 9) > Fraction(3, 4))
print(5 * 4, 3 * 9)
```
<!-- out:004-06 -->
```text
False
False
20 27
```

Output line 1: "eight is more than six, so one eighth is more than one sixth" is `False`. With equal positive numerators and positive denominators, the larger denominator gives the smaller fraction. A negative shared numerator reverses this: `-1/8 > -1/6`. A zero numerator gives a tie: `0/8 = 0/6 = 0`. Output line 2: "five is more than three, so five ninths is more than three quarters" is also `False`. Output line 3 shows why: the cross products are `20` and `27`, so `5/9 < 3/4`. How to notice: a comparison of fractions that did not use a common denominator, a cross product or a benchmark has not been justified. The repair is one of those three.

**Why a researcher cares.** Comparing two models means comparing two rates, and the rates usually have different denominators: 45 correct of 60 on one test set against 70 correct of 100 on another. As exact fractions, `45/60 = 3/4` and `70/100 = 7/10`; with the common denominator 20 they are `15/20` and `14/20`, so the first is larger by one twentieth. Two cautions follow. First, the comparison of the fractions is exact, but it does not say that the first model is better: the test sets differ, and the difference may be within the noise ([Math 4B](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) in the main tutorial teaches how to judge that). Second, floating-point arithmetic can make expressions that are equal as exact fractions compare as unequal. The exact-calculator section below shows `0.1 + 0.2 == 0.3` returning `False` after addition. Compare the integer cross products when exactness matters.

The main tutorial's slow treatment is [Math 1A, unit A.14](../../../tutorial/00_math_foundations_1a_arithmetic.md#fraction-compare).

## Adding and subtracting

Add counts only when the parts have the same size:

```text
2/7 + 3/7 = 5/7
```

If denominators differ, convert to equivalent fractions with a common denominator:

```text
1/2 + 1/3 = 3/6 + 2/6 = 5/6
```

Adding the denominators would give `2/5`, which is less than one half even though you added a positive third. That estimate already disproves the proposed rule.

In general:

```text
a/b + c/d = (ad + cb)/(bd)
```

This common denominator always works for nonzero `b` and `d`, though it may not be the smallest possible denominator. For `1/6 + 1/4`, twelve is a smaller common denominator than twenty four: `2/12 + 3/12 = 5/12`. A **common multiple** is divisible by both denominators. Their **least common multiple**, or LCM, is the smallest positive common multiple.

Subtraction uses the same procedure: `3/4 - 1/6 = 9/12 - 2/12 = 7/12`. Signed fraction arithmetic follows the signed number rules.

### Step by step: adding and subtracting counts of same-size parts

This section holds five ideas: equal denominators add by numerator; unequal denominators are converted first; the general formula; the least common multiple; and subtraction by the same procedure.

**Say it aloud.**

- `2/7 + 3/7 = 5/7` — "two sevenths plus three sevenths equals five sevenths". By meaning: "two parts and three parts of the same size make five parts of that size". Hear the grammar: "sevenths" is a unit, like "metres", and the numerators are the counts.
- `1/2 + 1/3 = 3/6 + 2/6 = 5/6` — "one half plus one third equals three sixths plus two sixths equals five sixths".
- `a/b + c/d = (ad + cb)/(bd)` — symbol by symbol: "a over b plus c over d equals a d plus c b, all over b d". By meaning: "write both over the common denominator b times d, then add the new numerators".
- "the LCM of 6 and 4 is 12" — "the least common multiple of six and four is twelve".
- How not to say it: "add the tops and add the bottoms". That computes a different quantity (see the common mistake below). Say "convert to a common denominator, then add the numerators; the denominator stays".

**How to think about it.**

1. *What kind of object is a sum of fractions?* One number. Its unit, the part size, has to be the same for both terms before the counts can be added, exactly as 2 metres and 3 centimetres cannot be added as "5".
2. *What common reference size do the amounts use?* Name it before adding proportions as amounts. The datasets can be different. For two disjoint datasets (no record is in both) of 60 records each, half of the first is `60/2 = 30` records and a third of the second is `60/3 = 20`. Together they contain `30 + 20 = 50` records: `50/60 = 5/6` of a 60-record unit, but `50/120 = 5/12` of the combined dataset. If the datasets have different sizes, first express both selected amounts relative to one named reference size.
3. *Which common denominator?* Any common multiple works. The product `b × d` always works. The least common multiple keeps the numbers small. The final answer in lowest terms is the same either way.
4. *What should the size of the answer be?* Estimate first. Adding a positive number must give more than you started with: `1/2 + 1/3` must exceed `1/2`. It must also be less than `1/2 + 1/2 = 1`.
5. *What stays fixed?* The denominator, once it is common. Only the numerators are added or subtracted.
6. *What would break it?* Adding the denominators; or forgetting to scale a numerator when its denominator is scaled.
7. *What is it not saying?* It does not say that a sum of fractions is always less than one: `2/3 + 3/4` is more than one.

**By hand, every step.** Calculation A: `1/2 + 1/3`.

1. The denominators 2 and 3 differ, so convert. Multiples of 2: `2, 4, 6`. Multiples of 3: `3, 6`. The least common multiple is 6.
2. Rewrite `1/2` in sixths: `6 / 2 = 3`, so `(1 × 3)/(2 × 3) = 3/6`.
3. Rewrite `1/3` in sixths: `6 / 3 = 2`, so `(1 × 2)/(3 × 2) = 2/6`.
4. Add the numerators; keep the denominator: `3/6 + 2/6 = (3 + 2)/6 = 5/6`.
5. Simplify if possible: the factors of 5 are `1, 5`; of 6, `1, 2, 3, 6`. The only common factor is 1, so `5/6` is in lowest terms.
6. Check the estimate: `5/6` is more than `1/2 = 3/6` and less than `1 = 6/6`. It is in the predicted range.
7. Check by the inverse operation: `5/6 - 1/3 = 5/6 - 2/6 = 3/6 = 1/2`. The other term is recovered.

Where the general formula comes from. *To show:* for nonzero `b` and `d`, `a/b + c/d = (ad + cb)/(bd)`.

1. `a/b = (a × d)/(b × d)`. (Equivalent fractions with `k = d`; allowed because `d ≠ 0`.)
2. `c/d = (c × b)/(d × b)`. (Equivalent fractions with `k = b`; allowed because `b ≠ 0`.)
3. `d × b = b × d`. (Commutative law.) Both fractions now have the denominator `bd`.
4. Add the numerators over the common denominator: `(ad + cb)/(bd)`.

Calculation B: `1/6 + 1/4` by two routes.

1. Route one, the formula: `(1 × 4 + 1 × 6)/(6 × 4) = (4 + 6)/24 = 10/24`.
2. Simplify: the GCD of 10 and 24 is 2, so `10/24 = 5/12`.
3. Route two, the least common multiple. Multiples of 6: `6, 12`. Multiples of 4: `4, 8, 12`. The LCM is 12.
4. `1/6 = 2/12` (multiply by 2). `1/4 = 3/12` (multiply by 3).
5. `2/12 + 3/12 = 5/12`.
6. The two routes agree. The LCM route kept the numbers smaller and, here, needed no simplification at the end. That is its only advantage, and it is not guaranteed: `1/6 + 1/3 = 1/6 + 2/6 = 3/6`, which still simplifies to `1/2`.

Calculation C: `3/4 - 1/6`, and the same subtraction in the other order.

1. LCM of 4 and 6: 12. `3/4 = 9/12`. `1/6 = 2/12`.
2. `9/12 - 2/12 = (9 - 2)/12 = 7/12`.
3. Check: `7/12 + 2/12 = 9/12 = 3/4`.
4. The other order: `1/6 - 3/4 = 2/12 - 9/12 = (2 - 9)/12 = -7/12`. The numerators follow the signed-number rules of lesson 003: `2 - 9 = -7`.

**In Python, line by line.** Plain Python with the standard library. The function prints every intermediate value of the hand method and then asks `Fraction` for the answer.

<!-- run:004-07 -->
```python
import math
from fractions import Fraction


def add_by_hand(a, b, c, d):
    common = math.lcm(b, d)
    scale_first = common // b
    scale_second = common // d
    top = a * scale_first + c * scale_second
    g = math.gcd(top, common)
    print(a, "/", b, " + ", c, "/", d)
    print("   common denominator:", common)
    print("   rewritten:", a * scale_first, "/", common, " + ", c * scale_second, "/", common)
    print("   sum before simplifying:", top, "/", common)
    print("   divide both by the GCD", g, "->", top // g, "/", common // g)
    print("   Fraction says:", Fraction(a, b) + Fraction(c, d))


add_by_hand(1, 2, 1, 3)
add_by_hand(1, 6, 1, 4)
add_by_hand(3, 4, -1, 6)
add_by_hand(1, 6, 1, 3)
```
<!-- out:004-07 -->
```text
1 / 2  +  1 / 3
   common denominator: 6
   rewritten: 3 / 6  +  2 / 6
   sum before simplifying: 5 / 6
   divide both by the GCD 1 -> 5 / 6
   Fraction says: 5/6
1 / 6  +  1 / 4
   common denominator: 12
   rewritten: 2 / 12  +  3 / 12
   sum before simplifying: 5 / 12
   divide both by the GCD 1 -> 5 / 12
   Fraction says: 5/12
3 / 4  +  -1 / 6
   common denominator: 12
   rewritten: 9 / 12  +  -2 / 12
   sum before simplifying: 7 / 12
   divide both by the GCD 1 -> 7 / 12
   Fraction says: 7/12
1 / 6  +  1 / 3
   common denominator: 6
   rewritten: 1 / 6  +  2 / 6
   sum before simplifying: 3 / 6
   divide both by the GCD 3 -> 1 / 2
   Fraction says: 1/2
```

- Line 5 defines a function with four parameters: the numerator and denominator of the first fraction, then of the second.
- Line 6: `math.lcm(b, d)` is the least common multiple of the two denominators. `common` holds it.
- Lines 7 and 8 compute the two multipliers: how many of the new small parts fit into one old part. Floor division is exact here, because `common` is a multiple of `b` and of `d`.
- Line 9 scales each numerator and adds: this is "add the counts of same-size parts".
- Line 10 finds the GCD of the new numerator and the common denominator, for the final simplification.
- Lines 11 to 15 print the stages in the order of the hand calculation.
- Line 16 computes the same sum with `Fraction` objects. The `+` between two `Fraction` values does the whole procedure and returns the result in lowest terms.
- Lines 19 to 22 call the function four times. The third call passes `-1` as the second numerator: subtracting `1/6` is adding `(-1)/6`, by lesson 003's rule `a - b = a + (-b)`. Read the first three blocks of output against Calculations A, B and C; in each of them the GCD at the end is 1, so nothing is left to simplify. The fourth call, `1/6 + 1/3`, shows that the least common denominator does not always give lowest terms: the sum is `3/6`, the GCD is 3, and the result is `1/2`.

**Picture.**

![Five bars. One half and one third in their own parts; the same two amounts as three sixths and two sixths; and one bar with three plus two sixths shaded, with a dashed line marking where the wrong answer two fifths would lie](../../figures/004_adding.png)

Read from top to bottom. The top two bars show `1/2` and `1/3` in their own parts: different sizes, so the counts cannot be added. The middle two bars show the same amounts in sixths. The bottom bar lays them end to end: three sixths (one hatch direction) followed by two sixths (the other direction), five sixths in all. Then look at the dashed vertical line on the bottom bar: it marks `2/5`, the result of the wrong rule. It lies to the left of the end of the first term alone. Conclude: the wrong rule's answer is smaller than one of the numbers being added, which no sum of positive numbers can be.

**Common mistake.** The wrong move is to add the numerators and add the denominators. Run this:

<!-- run:004-08 -->
```python
from fractions import Fraction

right = Fraction(1, 2) + Fraction(1, 3)
wrong = Fraction(1 + 1, 2 + 3)
print(right, wrong)
print(wrong < Fraction(1, 2))
print(Fraction(1, 3) < wrong < Fraction(1, 2))
print(1 / 2 + 1 / 3)
```
<!-- out:004-08 -->
```text
5/6 2/5
True
True
0.8123456789005333
```

Line 5 prints the correct sum `5/6` and the wrong rule's `2/5`. Line 6 confirms the estimate argument: `2/5` is less than `1/2`, although a positive third was added. Line 7 shows where the wrong answer does lie: strictly between the two fractions. The fraction built from the two numerators added and the two denominators added is called the **mediant**, and for positive denominators it always lies between the two fractions (Problem 8 at the end proves this). It answers a different question: if one group has 1 success in 2 trials and another has 1 success in 3 trials, the pooled group has 2 successes in 5 trials. Pooling counts is legitimate; it is not addition of the two numbers. How to notice the mistake: estimate before you calculate. Line 8 shows a second trap: Python's `/` on integers gives floats, so `1 / 2 + 1 / 3` prints `0.8123456789005333`, an approximation, not `5/6`.

**Why a researcher cares.** Three places.

- *Probabilities of exclusive outcomes (outcomes that cannot happen together) add, and a full set of them must sum to exactly one.* [Math 4A, unit 4A.12](../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md) calls such a table a probability distribution. A language model's **vocabulary** is its collection of possible tokens; `V` is their count. **Label smoothing** replaces a target that puts all weight on the correct token with one that gives some weight to other tokens. In this repository's convention, `eps`, pronounced "epsilon", is the total weight assigned to those other tokens, with `0 ≤ eps ≤ 1` and integer `V > 1`. The code in [`code/transformer.py`](../../../code/transformer.py) (lines 345 and 346) gives the correct token `1 - eps` and each of the `V - 1` others `eps / (V - 1)`. For `V = 4` and `eps = 1/10`, these are `9/10` and `1/30`: `9/10 + 3 × (1/30) = 27/30 + 3/30 = 1`. Problem 7 works through this calculation.
- *Pooling against averaging.* The mediant is how two accuracies combine when the examples are pooled. The **arithmetic mean**, or plain average, of a nonempty list of numbers is their sum divided by their count. For two numbers, add them and divide by 2. The plain average gives each group equal weight; the pooled rate gives each example equal weight. Their values can differ, but need not: for 1 success in 3 trials and 2 successes in 3 trials, the average is `(1/3 + 2/3)/2 = 1/2` and the pooled rate is `(1 + 2)/(3 + 3) = 1/2` too. Both appear in papers under the word "average"; scikit-learn's documentation describes "micro" as pooling (it "sums the dividends and divisors") and "macro" as equal weighting (it "calculates the mean of the binary metrics"). Problem 6 below works a case where the values differ.
- *Amounts from different wholes need a common reference size.* Before adding "half the training set and a third of the test set", state both dataset sizes and the unit for the result. The 60-record example above shows why the same selected amount is `5/6` of one dataset's size and `5/12` of the combined size.

The main tutorial's slow treatment is [Math 1A, unit A.15](../../../tutorial/00_math_foundations_1a_arithmetic.md#fraction-add).

## Multiplying

Half of three quarters is three eighths. A rectangle divided into four columns and two rows has eight equal cells; half of three columns occupies three cells. Thus:

```text
(1/2) × (3/4) = 3/8
(a/b) × (c/d) = (ac)/(bd)
```

Multiplication combines scaling factors. It does not always make a number larger. Multiplying a positive number by a factor between zero and one makes it smaller. Multiplying by a factor greater than one makes it larger.

You can cancel common factors before multiplying. For `(6/7) × (14/15)`, simplify 14 with 7 and 6 with 15:

```text
(6 × 14)/(7 × 15) = (2 × 2)/5 = 4/5
```

Cancellation applies to factors, things being multiplied. It does not permit deleting a term from a sum. For example, `(2 + 3)/2 = 5/2`, not `1 + 3`. Later algebra will develop this distinction carefully.

### Step by step: a fraction of a fraction

This section holds four ideas: the product as a part of a part; the rule for the product; multiplication as scaling, which can shrink; and cancelling common factors, which applies to factors only.

**Say it aloud.**

- `(1/2) × (3/4) = 3/8` — "one half times three quarters equals three eighths". By meaning: "half of three quarters is three eighths". In "half *of* three quarters" the word "of" is the multiplication.
- `(a/b) × (c/d) = (ac)/(bd)` — symbol by symbol: "a over b, times c over d, equals a c over b d". By meaning: "multiply the numerators for the new count; multiply the denominators for the new part size".
- `(6 × 14)/(7 × 15) = (2 × 2)/5 = 4/5` — "six times fourteen, over seven times fifteen, equals two times two over five, equals four fifths".
- How not to say it: "multiplying makes it bigger". Multiplying a positive number by a factor between zero and one makes it smaller. And not "cancel the twos" for `(2 + 3)/2`: the 2 in the numerator there is a **term** (something added), not a **factor** (something multiplied).

**How to think about it.**

1. *What kind of object is `(1/2) × (3/4)`?* One number: the amount you get by taking the fraction `1/2` of the amount `3/4`.
2. *What is the whole for each factor?* They differ. `3/4` is a fraction of the original whole. `1/2` is a fraction of the `3/4`. The product is a fraction of the original whole again. Exercises 6 and 7 of this lesson turn on exactly this.
3. *Why do the denominators multiply?* Cutting each of `d` parts into `b` smaller pieces gives `b × d` pieces per whole.
4. *Why do the numerators multiply?* Out of each of the `c` chosen parts you keep `a` small pieces: `a × c` pieces in all.
5. *How large is the answer?* For a positive starting number and a positive multiplier, compare the multiplier with one. Between zero and one: the result is smaller. Equal to one: unchanged. Greater than one: larger. For any nonzero starting number, compare the multiplier's magnitude with one to tell whether the magnitude shrinks, stays fixed or grows. A negative multiplier also flips the sign. Zero times any multiplier stays zero. For example, `(-12) × (1/2) = -6`: smaller in magnitude but larger on the number line. And `(-12) × (-2) = 24`: the factor `-2` is below one, but its magnitude doubles the starting magnitude.
6. *What would break it?* Cross-multiplying (that is the comparison procedure, or division), and cancelling across a plus sign.
7. *What is it not saying?* No common denominator is needed. That step belongs to addition.

**By hand, every step.** Calculation A: `(1/2) × (3/4)` from the meaning.

1. Start with `3/4`: one whole cut into 4 columns, 3 of them taken.
2. To take half, cut every column into 2 pieces. The whole now has `4 × 2 = 8` pieces, each `1/8`.
3. The 3 taken columns contain `3 × 2 = 6` pieces.
4. Half of them is `6 / 2 = 3` pieces: one piece out of each column's two, `1 × 3 = 3`.
5. So half of three quarters is `3/8`.
6. By the rule: `(1 × 3)/(2 × 4) = 3/8`. The same.
7. Check by a different route: `3/4 = 6/8` (equivalent fractions), and half of six eighths is three eighths.
8. Check the size: the multiplier `1/2` is less than one, so the product must be less than `3/4 = 6/8`. `3/8` is.

Calculation B: `(6/7) × (14/15)` with cancellation before multiplying.

1. Write the product as one fraction: `(6 × 14)/(7 × 15)`.
2. Split each number into factors: `6 = 2 × 3`, `14 = 2 × 7`, `15 = 3 × 5`, and 7 stays. The fraction is `(2 × 3 × 2 × 7)/(7 × 3 × 5)`.
3. The factor 7 appears in the numerator and in the denominator. Divide both by 7: `(2 × 3 × 2)/(3 × 5)`. (Equivalent fractions, read from right to left, with `k = 7`.)
4. The factor 3 appears in both. Divide both by 3: `(2 × 2)/5`.
5. Multiply what is left: `4/5`.
6. Check by a different route, with no cancellation: `6 × 14 = 84` and `7 × 15 = 105`, so the product is `84/105`. The GCD of 84 and 105 is 21 (`84 = 21 × 4`, `105 = 21 × 5`). Dividing both by 21 gives `4/5`. The same. Note that `21 = 7 × 3`: the two factors cancelled in steps 3 and 4.

Calculation C: why a term cannot be cancelled. Evaluate `(2 + 3)/2`.

1. The numerator is a sum. Operation order (lesson 003): the fraction bar groups the whole numerator, so add first: `2 + 3 = 5`.
2. The value is `5/2`, which is two and a half.
3. The illegal move "cross out the 2s" would leave `1 + 3 = 4` (or `3`). Neither equals `5/2`.
4. Why it is illegal: dividing the numerator by 2 must divide *all* of it. `(2 + 3)/2 = 2/2 + 3/2 = 1 + 3/2`. The 3 must be divided too.

Calculation D: scaling 12 by four different factors.

1. `12 × (1/2) = 12/2 = 6`. Factor less than one: smaller.
2. `12 × 1 = 12`. Factor one: unchanged.
3. `12 × (3/2) = 36/2 = 18`. Factor greater than one: larger.
4. `12 × (-1/2) = -12/2 = -6`. Negative factor: the sign flips, and the magnitude halves.

**In Python, line by line.** Plain Python with `Fraction`.

<!-- run:004-09 -->
```python
import math
from fractions import Fraction

print(Fraction(1, 2) * Fraction(3, 4))
top = 6 * 14
bottom = 7 * 15
g = math.gcd(top, bottom)
print(top, bottom, g, top // g, bottom // g)
print(Fraction(6, 7) * Fraction(14, 15))
for factor in [Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(-1, 2)]:
    print("12 times", factor, "=", 12 * factor)
print(Fraction(1, 2) ** 10)
```
<!-- out:004-09 -->
```text
3/8
84 105 21 4 5
4/5
12 times 1/2 = 6
12 times 1 = 12
12 times 3/2 = 18
12 times -1/2 = -6
1/1024
```

- Line 4 multiplies two `Fraction` values with `*`. Output `3/8`: Calculation A.
- Lines 5 and 6 multiply the numerators and the denominators separately, with ordinary integers: `84` and `105`.
- Line 7 finds their GCD, `21`.
- Line 8 prints the unsimplified numerator and denominator, the GCD, and the two integers after division: `84 105 21 4 5`. This is the "different route" of Calculation B.
- Line 9 lets `Fraction` do it in one step: `4/5`.
- Lines 10 and 11 loop over four scale factors and print 12 times each: `6`, `12`, `18`, `-6`. An integer times a `Fraction` gives a `Fraction`; when the result is a whole number it prints without a denominator.
- Line 12 raises one half to the tenth power: ten factors of `1/2` multiplied together. The result, `1/1024`, shows how fast repeated multiplication by a factor below one shrinks a number.

**Picture.**

![A unit square cut into four columns and two rows. Three columns are shaded, and the top row of those three columns is cross-hatched: three of the eight cells](../../figures/004_multiplying_area.png)

The square is one whole. Look first at the columns: there are four, and three are shaded, which is `3/4` of the width. Then look at the rows: there are two, and the top one is marked, which is `1/2` of the height. The cross-hatched cells are in the shaded columns and in the marked row at once. Count: the square has `2 × 4 = 8` cells and `1 × 3 = 3` are cross-hatched. Conclude: the product's denominator is the number of cells in the whole (denominators multiplied), and its numerator is the number of doubly marked cells (numerators multiplied).

**Common mistake.** Two wrong moves: cancelling a term of a sum, and cross-multiplying when the task is to multiply. Run this:

<!-- run:004-10 -->
```python
from fractions import Fraction

print(Fraction(2 + 3, 2))
print(1 + 3)
print(Fraction(2 * 3, 2))
print(Fraction(1, 2) * Fraction(3, 4))
print(Fraction(1 * 4, 2 * 3))
```
<!-- out:004-10 -->
```text
5/2
4
3
3/8
2/3
```

Output line 1 is `(2 + 3)/2`, correctly `5/2`. Output line 2 is what crossing out the 2s produces: `4`, which is wrong. Output line 3 is the case where cancelling *is* legal, `(2 × 3)/2`: the 2 is a factor, and the result is `3`. The test before cancelling: is the thing I am removing multiplied by everything else in the numerator, and by everything else in the denominator? Output lines 4 and 5 show the second mistake. The true product is `3/8`. The "butterfly" pattern, numerator of one times denominator of the other, gives `4/6 = 2/3`, which is the result of *dividing* `1/2` by `3/4`, a different operation. How to notice: estimate. Because `3/4 < 1`, half of `3/4` must be less than half of 1, which is `1/2`. But `2/3 = 4/6 > 3/6 = 1/2`, so the wrong answer fails this bound. The correct `3/8 < 4/8 = 1/2` passes. Passing a bound is a check, not a proof of the exact answer.

**Why a researcher cares.** Three places.

- *Probabilities of a sequence multiply.* A language model assigns a text the product of its next-token probabilities. Each factor is between zero and one, inclusive, so the product cannot increase. It decreases at a step if the previous product is positive and the next factor is less than one: ten factors of one half give `1/1024`. This example is exact even as a float: Python's `0.5**10` gives `0.0009765625`, exactly `1/1024`. A much smaller positive product computed in floating point can lose precision near the format's lower limit, or round to zero. This is **underflow**; a product of factors below one does not by itself establish it. `Fraction` products stay exact. [Chapter 16, section 16.4](../../../tutorial/16_probability_and_information_theory.md) explains how logarithms turn products into sums to avoid forming tiny probability products. Read its underflow claim with this floating-point condition.
- *A fraction of a remainder is not a fraction of the whole.* "Keep `9/10` for training, then hold out `1/10` of that for validation" leaves `9/10 × 1/10 = 9/100` of the original for validation, not `1/10`. Exercises 6 and 7 of this lesson are the pattern; split descriptions in papers are often ambiguous in exactly this way.
- *Scale factors compose by multiplication.* A learning rate multiplied by `1/2` at each of three milestones ends at `1/8` of its starting value, not at "minus three halves".

The main tutorial's slow treatment is [Math 1A, unit A.16](../../../tutorial/00_math_foundations_1a_arithmetic.md#fraction-multiply).

## Dividing

Dividing by a nonzero number multiplies by its **reciprocal**, the number that gives one when multiplied by it. The reciprocal of `c/d` is `d/c`, with both c and d nonzero. In the following division formula, b, c, and d must all be nonzero; a may be zero:

```text
(a/b) / (c/d) = (a/b) × (d/c)
```

Why? If `x = (a/b)/(c/d)`, then `x × (c/d) = a/b`. Multiplying this equation by `d/c` isolates x, because `(c/d) × (d/c) = 1`.

For `(3/4)/(1/2)`, ask how many halves fit into three quarters. One half plus another half of a half fits, so the answer is one and a half: `(3/4) × 2 = 3/2`.

A **proper fraction** has nonnegative numerator smaller than positive denominator. Under this nonnegative convention, an **improper fraction** has numerator greater than or equal to its positive denominator: `4/4 = 1` and `5/4` are both improper. A **mixed number** expresses a whole number plus a proper fraction: `1 1/2 = 1 + 1/2 = 3/2`. In this course, write `1 + 1/2` in calculations to avoid mistaking the notation for multiplication.

### Step by step: dividing by a fraction, and mixed numbers

This section holds four ideas: the reciprocal; why division is multiplication by the reciprocal; the "how many fit" reading; and proper fractions, improper fractions and mixed numbers.

**Say it aloud.**

- "the reciprocal of `c/d` is `d/c`" — "the reciprocal of c over d is d over c". By meaning: "the number that multiplies `c/d` to give one".
- `(a/b) / (c/d) = (a/b) × (d/c)` — symbol by symbol: "a over b, divided by c over d, equals a over b, times d over c". By meaning: "to divide by a nonzero fraction, multiply by its reciprocal".
- `(3/4)/(1/2) = 3/2` — "three quarters divided by one half equals three halves". By meaning: "one and a half halves fit into three quarters".
- `1 + 1/2 = 3/2` — "one plus one half equals three halves", or "one and a half".
- How not to say it: "flip and multiply", with no statement of *which* fraction is flipped. Say "multiply by the reciprocal of the divisor". The divisor is the fraction you divide *by*, the second one.

**How to think about it.**

1. *What kind of object is `(3/4)/(1/2)`?* One number: a quotient. It answers either "how many pieces of size one half fit into three quarters?" or "three quarters is one half of what?".
2. *What is a reciprocal, and which numbers have one?* The reciprocal of `x` is the number `y` with `x × y = 1`. Every nonzero number has exactly one. Zero has none, because zero times anything is zero, never one.
3. *What are the conditions in the formula?* `b ≠ 0` and `d ≠ 0` so that both fractions exist. `c ≠ 0` so that the divisor `c/d` is not zero and has a reciprocal. `a` may be zero: zero divided by a nonzero number is zero.
4. *How large is the answer?* For a positive dividend and a positive divisor, compare the divisor with one. A divisor between zero and one makes the quotient larger than the dividend; a divisor greater than one makes it smaller. For any nonzero dividend, dividing by a positive number below one increases the magnitude. For example, `(-3/4) / (1/2) = -3/2`: the magnitude grows but the value moves left. Dividing the same dividend by 2 gives `-3/8`, which is larger on the number line. A zero dividend stays zero. For a negative divisor, compare its magnitude with one and also flip the sign.
5. *How do I check?* Multiply back: quotient times divisor must give the dividend.
6. *What would break it?* Taking the reciprocal of the dividend instead of the divisor; or dividing by a fraction whose numerator is zero.
7. *What is it not saying?* A quotient of fractions need not be less than one, and need not be a whole number.

**By hand, every step.** Calculation A: `(3/4)/(1/2)` by the rule.

1. Identify the divisor: `1/2`.
2. Find its reciprocal: swap numerator and denominator, `2/1`. Check: `(1/2) × (2/1) = 2/2 = 1`.
3. Multiply the dividend by the reciprocal: `(3/4) × (2/1) = (3 × 2)/(4 × 1) = 6/4`.
4. Simplify: the GCD of 6 and 4 is 2, so `6/4 = 3/2`.
5. Check by multiplying back: `(3/2) × (1/2) = 3/4`. The dividend is recovered.
6. Check the size: the divisor `1/2` is less than one, so the quotient must be larger than `3/4`. `3/2` is.

Calculation A again, by counting how many halves fit (a different route).

1. Write both amounts in quarters: `3/4` stays, and `1/2 = 2/4`.
2. Take one whole piece of size `2/4` out of `3/4`: `3/4 - 2/4 = 1/4` is left.
3. The leftover `1/4` is half of the piece size `2/4`. So half of another piece fits.
4. In all: `1 + 1/2` pieces. As a single fraction: `2/2 + 1/2 = 3/2`.

The proof, slowed down. *To show:* `(a/b)/(c/d) = (a/b) × (d/c)`. *What may be used:* division undoes multiplication (lesson 002: `12/3 = 4` because `3 × 4 = 12`); the rule for multiplying fractions; `b`, `c`, `d` are all nonzero.

1. Give the unknown quotient a name: `x = (a/b)/(c/d)`.
2. By the meaning of division, `x` is the number that satisfies `x × (c/d) = a/b`.
3. Multiply both sides of that equation by `d/c`. (This fraction exists because `c ≠ 0`.) Left side: `x × (c/d) × (d/c)`. Right side: `(a/b) × (d/c)`.
4. Work out `(c/d) × (d/c)`: by the product rule it is `(c × d)/(d × c)`. Numerator and denominator are the same nonzero number, so the value is `1`. (Nonzero because `c ≠ 0` and `d ≠ 0`.)
5. The left side is therefore `x × 1 = x`. (One is the multiplicative identity.)
6. So `x = (a/b) × (d/c)`.

Where each hypothesis is used: `c ≠ 0` in step 3 (the reciprocal must exist) and step 4; `d ≠ 0` in step 4 and for `c/d` to exist; `b ≠ 0` for `a/b` to exist. If `c = 0`, the divisor is `0/d = 0`, step 3 has nothing to multiply by, and the division is undefined.

Calculation B: improper fractions and mixed numbers, in both directions.

1. `19/6` to a whole number plus a proper fraction. Divide 19 by 6 with remainder (lesson 002): `19 = 6 × 3 + 1`. So `19/6 = (6 × 3)/6 + 1/6 = 3 + 1/6`.
2. `2 + 3/7` to a single fraction. Write 2 in sevenths: `2 = 14/7`. Then `14/7 + 3/7 = 17/7`.
3. A negative case. `-7/3`: the quotient and remainder of lesson 003 give `-7 = 3 × (-3) + 2`, so `-7/3 = -3 + 2/3`. The everyday mixed-number notation writes the same number as `-(2 + 1/3)`. Check that they agree: `-3 + 2/3 = -9/3 + 2/3 = -7/3`, and `-(2 + 1/3) = -(6/3 + 1/3) = -7/3`.
4. This is why the lesson writes `1 + 1/2` and not `1 1/2` in calculations: with a negative sign, or next to other symbols, the bare notation is ambiguous.

**In Python, line by line.** Plain Python with `Fraction`.

<!-- run:004-11 -->
```python
from fractions import Fraction

dividend = Fraction(3, 4)
divisor = Fraction(1, 2)
reciprocal = 1 / divisor
print(reciprocal, divisor * reciprocal)
print(dividend * reciprocal)
print(dividend / divisor)
print((dividend / divisor) * divisor == dividend)
for n, d in [(19, 6), (17, 7), (-7, 3)]:
    whole, rest = divmod(n, d)
    print(Fraction(n, d), "=", whole, "+", Fraction(rest, d))
try:
    print(dividend / Fraction(0, 5))
except ZeroDivisionError as e:
    print(type(e).__name__)
```
<!-- out:004-11 -->
```text
2 1
3/2
3/2
True
19/6 = 3 + 1/6
17/7 = 2 + 3/7
-7/3 = -3 + 2/3
ZeroDivisionError
```

- Lines 3 and 4 name the two inputs. Say: "dividend is assigned the fraction three, four; divisor is assigned the fraction one, two."
- Line 5: `1 / divisor`. When one side of `/` is a `Fraction` and the other is an integer or another `Fraction`, the result is an exact `Fraction`, provided the divisor is nonzero. A float on either side gives a float instead: `1 / Fraction(1, 2)` is the exact `Fraction` 2, but `1.0 / Fraction(1, 2)` is the float `2.0`. One divided by a number is its reciprocal. `reciprocal` holds `2`.
- Line 6 prints the reciprocal and the check `divisor * reciprocal`, which is `1`.
- Line 7 multiplies the dividend by the reciprocal: `3/2`.
- Line 8 divides directly with `/`: also `3/2`. The two lines are the two sides of the rule.
- Line 9 multiplies back and compares with the dividend: `True`.
- Line 10 loops over three pairs. `for n, d in [...]` takes each pair apart into `n` and `d`.
- Line 11: `divmod(n, d)` returns the floor quotient and the remainder together (lesson 003). `whole, rest = ...` takes that pair apart.
- Line 12 prints the fraction, the whole part and the remaining proper fraction. Read the third line of this output: `-7/3 = -3 + 2/3`, the floor form from Calculation B.
- Lines 13 to 16 try to divide by `Fraction(0, 5)`, which is zero. Python raises `ZeroDivisionError`; the program prints the error's type and continues.

**Picture.**

![A number line from zero to one marked in quarters. Above it, a bar of length three quarters, and below that one whole piece of length one half followed by half of another piece](../../figures/004_dividing.png)

Look first at the top bar: the amount to be measured, `3/4`. Then look at the second row: pieces of length `1/2` laid along it. One whole piece fits, from 0 to `2/4`. The next piece would run past the dashed line at `3/4`; only its dotted first half fits. The outline shows the part of that piece that does not fit. Conclude: `1 + 1/2` pieces fit, so the quotient is `3/2`, and it is greater than one because the piece is shorter than the amount.

**Common mistake.** Two wrong moves: taking the reciprocal of the wrong fraction, and typing a mixed number as it is written on paper. Run this:

<!-- run:004-12 -->
```python
from fractions import Fraction

right = Fraction(3, 4) * Fraction(2, 1)
wrong = Fraction(4, 3) * Fraction(1, 2)
print(right, wrong, right * wrong)
print(1 + Fraction(1, 2))
print(1 * Fraction(1, 2))
```
<!-- out:004-12 -->
```text
3/2 2/3 1
3/2
1/2
```

Line 5 prints the correct quotient `3/2`, the wrong one `2/3`, and their product `1`. Flipping the dividend instead of the divisor produces the reciprocal of the right answer. How to notice: the size check. Dividing `3/4` by a number smaller than one must give more than `3/4`, and `2/3` is less. Lines 6 and 7 show the notation trap. "One and a half" is the sum `1 + 1/2`, which prints as `3/2`. If the space in `1 1/2` is read as multiplication, as it would be between letters in algebra, the value is `1/2`. Typed literally into Python, `1 1/2` is a syntax error. The repair is to write the plus sign.

**Why a researcher cares.** Three places.

- *Temperature.* Text generation divides the model's scores by a positive number called the temperature before turning them into probabilities; [`code/01_first_taste.py`](../../../code/01_first_taste.py) does it on line 122 (`logits.double() / temperature`), and [Math 4A, unit 4A.18](../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md) explains the effect. A temperature of `1/2` divides by one half, which doubles every score. When the scores are not all equal, this concentrates probability more strongly on the highest scores than temperature 1 does. Equal scores remain equally probable: two zero scores stay zero after division, so each keeps probability `1/2`. A person who expects "dividing makes things smaller" would miss that division by one half doubles the gaps between unequal scores.
- *Per-item averages.* "Loss per token" is a total divided by a count; "tokens per second" is a count divided by a time. Each is a quotient whose divisor must be named, and the reciprocal is a different, equally common metric (seconds per token). When two reports disagree by a large factor, check whether one of them reports the reciprocal.
- *Dividing by a small probability.* Several methods weight an example by one over a probability. If that probability is `1/1000`, the weight is `1000`. Division by a fraction near zero produces very large numbers, and division by exactly zero fails; code that divides by a quantity that can be zero needs an explicit decision about that case.

The main tutorial's slow treatment is [Math 1A, unit A.17](../../../tutorial/00_math_foundations_1a_arithmetic.md#fraction-divide).

## Exact calculator experiment

Python's standard library includes `Fraction`. In these experiments, `from fractions import Fraction` makes the fraction constructor available, and `Fraction(1, 2)` constructs the exact value one half. You will learn imports and constructors in the Python sequence. For now, treat the calls as an exact calculator interface. See the [official Fraction documentation](https://docs.python.org/3.12/library/fractions.html).

```python
from fractions import Fraction

print(Fraction(18, 24))
print(Fraction(1, 2) + Fraction(1, 3))
print(Fraction(3, 4) - Fraction(1, 6))
print(Fraction(6, 7) * Fraction(14, 15))
print(Fraction(3, 4) / Fraction(1, 2))
```

The outputs are `3/4`, `5/6`, `7/12`, `4/5`, and `3/2`. Compare each with your hand calculation. Using `Fraction(1, 10)` constructs exactly one tenth. Constructing a fraction from an already rounded floating point value answers a different question about that stored value.

### Step by step: exact fractions against floats

This section holds three ideas: how to build a `Fraction`; that arithmetic on `Fraction` values is exact; and that a `Fraction` built from an already rounded float records the rounded value, not the number you had in mind.

**Say it aloud.**

- `from fractions import Fraction` — "from fractions import Fraction". By meaning: "make the exact-fraction constructor available".
- `Fraction(1, 2) + Fraction(1, 3)` — "the fraction one, two, plus the fraction one, three". By meaning: "one half plus one third, computed exactly".
- `Fraction(1, 10)` — "the fraction one, ten". By meaning: "exactly one tenth".
- `Fraction(0.1)` — "the fraction of the float zero point one". By meaning: "the exact value of the stored approximation to one tenth". A **float** (short for floating-point number) is a numeric type with limited precision and range. It stores finite values in binary (base two). The type is not defined by how its value is printed: `1e20` is a float with no decimal point in its spelling. It means `1 × 10^20`, as in lesson 003's scientific-notation example. The two-integer `Fraction` type stores exact rational values instead.
- How not to say it: "`Fraction(0.1)` is one tenth". It is not; the snippet below prints what it is.

**How to think about it.**

1. *What kind of object is a `Fraction`?* A Python value that stores two integers, a numerator and a positive denominator, in lowest terms. Python's integers have no size limit, so nothing is ever rounded.
2. *What kind of object is a float?* A number stored in a fixed amount of memory in base two. Most fractions, including one tenth, have no exact base-two form of that size, so the stored value is the nearest one that fits. Lesson 005 and later lessons treat this properly; here you only need the fact.
3. *Which operations keep exactness?* `+`, `-`, `*`, `/` between `Fraction` values, or between a `Fraction` and an integer, give an exact `Fraction` (division requires a nonzero divisor). Mixing a `Fraction` with a float gives a float, so exactness is no longer guaranteed; some results, such as `2.0`, are still exact.
4. *Where does the value come from?* Ask this of every `Fraction(...)` call. Two integers or a string of decimal digits: exact, as written. A float: exact, but of the float's stored value.
5. *What is the cost?* Speed and size. Numerators and denominators can grow very long in a long calculation. That is why numerical libraries such as NumPy compute with floats, and why `Fraction` is the tool for checking small calculations, not for training models.
6. *What is it not saying?* It does not say that floats are wrong or useless. Floats represent some values exactly and approximate others; operations can round too. A rounding error can be small relative to the value being rounded yet large relative to a later result. Nearly all scientific computing uses floats, so check how rounding affects the answer you need. The subtraction example below shows why a small error in one step does not guarantee a small final error.

**By hand, every step.** Predict each of the section's five outputs before running it. Each was calculated in an earlier section; here are the answers with the one-line reason.

1. `Fraction(18, 24)`: the GCD is 6, so `3/4`.
2. `Fraction(1, 2) + Fraction(1, 3)`: `3/6 + 2/6 = 5/6`.
3. `Fraction(3, 4) - Fraction(1, 6)`: `9/12 - 2/12 = 7/12`.
4. `Fraction(6, 7) * Fraction(14, 15)`: `84/105`, GCD 21, so `4/5`.
5. `Fraction(3, 4) / Fraction(1, 2)`: `(3/4) × (2/1) = 6/4 = 3/2`.

A sixth calculation, exact by hand and inexact in floats: `1/10 + 2/10`.

1. The denominators are equal. Add the numerators: `1 + 2 = 3`.
2. The sum is `3/10`, exactly.
3. So the statement `1/10 + 2/10 = 3/10` is true. The snippet shows what the same statement gives when it is typed with decimal points.

**In Python, line by line.** After the imports on lines 1 and 3, lines 5 to 11 are seven plain-Python print statements using the standard library. Lines 12 to 14 use NumPy.

<!-- run:004-13 -->
```python
from fractions import Fraction

import numpy as np

print(0.1 + 0.2)
print(0.1 + 0.2 == 0.3)
print(Fraction(1, 10) + Fraction(2, 10) == Fraction(3, 10))
print(Fraction(0.1))
print(Fraction("0.1"), Fraction(0.1) == Fraction(1, 10))
print(Fraction(0.1).limit_denominator(1000))
print(float(Fraction(1, 3)))
print(np.array([1, 1]) / np.array([2, 3]))
exact = np.array([Fraction(1, 2), Fraction(1, 3)])
print(exact.dtype, exact.sum())
```
<!-- out:004-13 -->
```text
0.30000000000000004
False
True
3602879701896397/36028797018963968
1/10 False
1/10
0.1234567890053333
[0.5        0.33333333]
object 5/6
```

- Line 1 imports `Fraction` from the standard library.
- Line 3, `import numpy as np`, loads NumPy and gives it the short name `np`. Say "import NumPy as n p". The prefix `np.` selects something from that library.
- Line 5 adds two floats. The output is not `0.3`: it has a `4` in the seventeenth significant digit. Each of `0.1` and `0.2` was stored slightly off, and the sum shows it.
- Line 6 asks whether that sum equals the float `0.3`. Output `False`. A true statement of arithmetic has become false in floats.
- Line 7 asks the same question with exact fractions. Output `True`.
- Line 8 prints `Fraction(0.1)`: the exact value that the float `0.1` stores. It is a fraction whose denominator is a large power of two (`36028797018963968` is 55 factors of two multiplied together, `2^55`), very close to one tenth and not equal to it.
- Line 9: `Fraction("0.1")` receives a **string**, the characters zero, point, one. It reads them as decimal digits and gives exactly `1/10`. The second value on the line is `False`: the fraction made from the float is not one tenth.
- Line 10: `.limit_denominator(1000)` returns the closest fraction whose denominator is at most 1000. For this input that is `1/10`. It can recover an intended simple fraction, but it does not know which fraction you intended. If that fraction in lowest terms has a denominator above 1000, this limit cannot return it: for example, `Fraction(1, 1001).limit_denominator(1000)` gives `1/1000`. Even a denominator within the limit does not guarantee recovery if the input has already rounded too far.
- Line 11 converts in the other direction: `float(Fraction(1, 3))` is the nearest float to one third, displayed with sixteen 3s. The digits stop; the exact value would need infinitely many.
- Line 12 is NumPy. An **array** stores a collection of entries; here it is a row of numbers. `np.array([1, 1])` builds an array from the list `[1, 1]`. Dividing one array of integers by another, place by place, gives an array of floats: `0.5` and an approximation to one third. NumPy has no built-in exact fraction type.
- Lines 13 and 14 put two `Fraction` values into a NumPy array. The attribute `.dtype`, short for **data type**, describes how an array stores its entries. NumPy stores these entries as general Python objects, so `exact.dtype` reports `object`, and `.sum()` then adds them with `Fraction` arithmetic: `5/6`, exact. This works, but it is slow and is used only for checking.

**In Python, line by line.** A small rounding error can erase a later result. In exact arithmetic, `(10000000000000000 + 1) - 10000000000000000 = 1`. Predict whether the float calculation keeps that one.

<!-- run:004-21 -->
```python
big = 10000000000000000
print("exact addition:", big + 1)
print("exact difference:", (big + 1) - big)
stored = float(big)
print("float addition unchanged:", stored + 1.0 == stored)
print("float difference:", (stored + 1.0) - stored)
```
<!-- out:004-21 -->
```text
exact addition: 10000000000000001
exact difference: 1
float addition unchanged: True
float difference: 0.0
```

Line 1 names an exact integer. Lines 2 and 3 add one, then subtract the starting value: the result is exactly 1. Line 4 converts that starting integer to a float; this particular integer is exactly representable. Line 5 shows that adding `1.0` rounds back to the starting float. The lost one is small relative to the large addition result, but line 6 subtracts the starting value and leaves `0.0`. The entire intended answer, 1, has been lost. This example concerns rounding during an operation, not just rounding an input literal.

**Picture.**

Read the powers on the axes first. `10^0 = 1`. A negative exponent means a reciprocal: `10^-17 = 1/(10^17) = 0.00000000000000001`, and `10^-12 = 0.000000000001`. In Python, write `10**-17`; the `^` in this prose is mathematical notation, not Python power syntax. The superscript labels in the picture use the same convention.

![A plot on logarithmic axes: the absolute error of the running float sum of one tenth against the number of additions, from one to one thousand. The error rises overall from about ten to the power negative seventeen to about ten to the power negative twelve, with a few sharp dips](../../figures/004_float_drift.png)

The picture shows what happens when the float nearest to `1/10` is added to a running total again and again. The horizontal axis is the number of additions `k`, from 1 to 1000. The vertical axis is the distance between the float total and the exact value `k/10`, measured with `Fraction` arithmetic. Both axes are logarithmic: each major grid line is ten times the previous one. Look first at the left end: after one addition the error is already not zero, because `0.1` itself is stored inexactly. Then follow the dots to the right: the error grows overall, by about five powers of ten over a thousand additions. The plotted dips have small positive errors. Some sums are exact: at `k = 5`, `45` and `190`, the error is zero. Those dots are omitted because a logarithmic axis cannot place zero. For example, five additions of `0.1` round to exactly `0.5`, equal to `5/10`. Conclude: a float operation can introduce a rounding error; successive errors can reinforce or cancel each other. The total error need not increase at every step. The same sum with `Fraction` values has error zero at every step, so it would not appear on this plot at all.

**Common mistake.** The wrong move is to build a `Fraction` from a float, or to write `1/3` inside the call, and believe this recovers the intended rational number. The result is exact for the float's stored value; that may differ from the intended fraction. Run this:

<!-- run:004-14 -->
```python
from fractions import Fraction

print(Fraction(1 / 3) == Fraction(1, 3))
print(Fraction(1 / 3))
total = 0.0
for i in range(10):
    total = total + 0.1
print(total, total == 1.0)
exact_total = Fraction(0)
for i in range(10):
    exact_total = exact_total + Fraction(1, 10)
print(exact_total, exact_total == 1)
```
<!-- out:004-14 -->
```text
False
6004799503160661/18014398509481984
0.9999999999999999 False
1 True
```

Line 3 is `False`: inside `Fraction(1 / 3)` Python first computes the float `1 / 3`, and only then makes a fraction of that rounded value. Line 4 prints the fraction it made: a numerator of sixteen digits over a denominator of seventeen digits, close to one third and not equal to it. Lines 5 to 8 add the float `0.1` ten times: the total prints as `0.9999999999999999`, and the test `total == 1.0` is `False`. Lines 9 to 12 do the same with `Fraction(1, 10)`: the total is exactly `1`, and the test is `True`. How to notice the mistake: unexpectedly long integers are a reason to inspect the input to `Fraction`; they do not prove that it came from a float. The repair for this input is to pass two integers, `Fraction(1, 3)`, or a string of digits for an intended finite decimal.

**Why a researcher cares.** Two working rules come from this section.

- *Allow for rounding when comparing computed floats.* A check such as "the probabilities sum to 1" or "the two losses are equal" usually needs a tolerance, because the calculation can accumulate rounding errors. Choose the tolerance for the calculation. Exact equality still has a use when the question is whether two stored values are identical, as in the diagnostic snippets above. Tests in this repository allow for rounding; for example [`code/test_interpretability.py`](../../../code/test_interpretability.py) compares with `pytest.approx` (line 33). A test that assumes computed floats must agree exactly can pass on one machine and fail on another.
- *Use exact arithmetic to check a derivation, floats to run it.* When you derive a formula by hand, verify it on small cases with `Fraction`, where a disagreement means a real algebra error and not rounding. The main tutorial does this throughout its mathematics chapters; [Math 3A](../../../tutorial/00_math_foundations_3a_change_to_gradient.md) compares exact fractions with floats when a step size becomes very small.

## Worked example

You assign half a dataset to training, one third to validation, and the rest to testing. The assigned proportion is `1/2 + 1/3 = 5/6`. The remaining proportion is `1 - 5/6 = 1/6`.

If the dataset has 120 records and the groups are disjoint, the counts are 60 training, 40 validation, and 20 test. Check the proportions by dividing each count by 120, and check that the counts sum to 120. This example teaches arithmetic; later lessons will explain why splitting by related groups, time, or source can matter more than these particular ratios.

### Step by step: splitting a dataset with fractions of one whole

The example uses three operations of this lesson in a row: an addition of fractions, a subtraction from one whole, and three multiplications of a fraction by a count.

**Say it aloud.**

- `1/2 + 1/3 = 5/6` — "one half plus one third equals five sixths". By meaning: "training and validation together take five sixths of the dataset".
- `1 - 5/6 = 1/6` — "one minus five sixths equals one sixth". By meaning: "one sixth of the dataset is left for testing".
- `120 × 1/2 = 60` — "one hundred twenty times one half equals sixty", or "half of one hundred twenty is sixty".
- How not to say it: "a third for validation" with no whole named. Say "one third of the original dataset". "A third of what remains after training" would be a different number of records.

**How to think about it.**

1. *What is the whole?* The full dataset of 120 records. All three fractions refer to it.
2. *What must be true of the fractions?* The groups are disjoint (no record is in two groups) and together cover everything, so the fractions must add to exactly 1.
3. *What must be true of the counts?* Each count is the fraction times 120, each must be a whole number, and the counts must add to 120.
4. *What would break it?* A total that the denominators do not divide. A hundred records cannot be split into exact thirds.
5. *What is it not saying?* The arithmetic says how many records go in each group. It does not say which records, and that choice matters more, as the lesson notes.

**By hand, every step.**

1. Add the two assigned fractions. LCM of 2 and 3 is 6: `1/2 = 3/6`, `1/3 = 2/6`, and `3/6 + 2/6 = 5/6`.
2. Subtract from the whole. Write 1 in sixths: `1 = 6/6`. Then `6/6 - 5/6 = 1/6`.
3. Training count: `120 × 1/2 = 120/2 = 60`.
4. Validation count: `120 × 1/3 = 120/3 = 40`.
5. Test count: `120 × 1/6 = 120/6 = 20`.
6. Check the counts: `60 + 40 = 100`, and `100 + 20 = 120`. They add to the total.
7. Check the fractions from the counts: `60/120 = 1/2` (divide both by 60), `40/120 = 1/3` (divide both by 40), `20/120 = 1/6` (divide both by 20).
8. Check the fractions add to one: `3/6 + 2/6 + 1/6 = 6/6 = 1`.

The same split with 100 records, where it does not come out even.

1. Training: `100 × 1/2 = 50`. A whole number.
2. Validation: `100 × 1/3 = 100/3`. Divide with remainder: `100 = 3 × 33 + 1`, so `100/3 = 33 + 1/3`. Not a whole number: there is no such thing as a third of a record.
3. A decision is needed. One common choice: take the floor for training and validation, and give everything left to the test group. Training `100 // 2 = 50`, validation `100 // 3 = 33`, test `100 - 50 - 33 = 17`.
4. Check: `50 + 33 + 17 = 100`. The counts add to the total. The actual fractions are now `50/100 = 1/2`, `33/100` and `17/100`: close to the intended `1/3` and `1/6`, and not equal to them.

**In Python, line by line.** Plain Python with `Fraction`.

<!-- run:004-15 -->
```python
from fractions import Fraction

parts = [("training", Fraction(1, 2)), ("validation", Fraction(1, 3))]
used = sum(f for name, f in parts)
rest = 1 - used
print("assigned:", used, "| remaining:", rest)
parts.append(("test", rest))
for total in [120, 100]:
    print("dataset of", total, "records")
    for name, f in parts:
        exact = total * f
        print("   ", name, f, "->", exact, "| whole number:", exact.denominator == 1)
train = 100 // 2
val = 100 // 3
test = 100 - train - val
print("floor split of 100:", train, val, test, "| sum:", train + val + test)
```
<!-- out:004-15 -->
```text
assigned: 5/6 | remaining: 1/6
dataset of 120 records
    training 1/2 -> 60 | whole number: True
    validation 1/3 -> 40 | whole number: True
    test 1/6 -> 20 | whole number: True
dataset of 100 records
    training 1/2 -> 50 | whole number: True
    validation 1/3 -> 100/3 | whole number: False
    test 1/6 -> 50/3 | whole number: False
floor split of 100: 50 33 17 | sum: 100
```

- Line 3 makes a list of two pairs. Each pair, written in parentheses, holds a name (a string) and a `Fraction`.
- Line 4 adds the fractions: "the sum of f, for each pair name, f in parts". `used` holds `5/6`.
- Line 5: `1 - used`. An integer minus a `Fraction` is an exact `Fraction`. `rest` holds `1/6`.
- Line 6 prints both.
- Line 7 appends the third pair, for the test group, to the list.
- Line 8 loops over two dataset sizes.
- Lines 10 to 12 loop over the three groups. `total * f` is the exact number of records. `exact.denominator == 1` is `True` exactly when that number is whole.
- For 120 the three counts are `60`, `40`, `20`, all whole. For 100 they are `50`, `100/3` and `50/3`: two of the three are not whole numbers.
- Lines 13 to 16 make the floor split for 100 with integer arithmetic only and check that the counts add to 100.

**Picture.**

![One bar for the whole dataset of 120 records, split into training one half with 60 records, validation one third with 40 records, and test one sixth with 20 records, over a scale marked in sixths](../../figures/004_dataset_split.png)

The bar is the whole dataset. Look first at the scale under it, marked in sixths: sixths are the common part size of `1/2` and `1/3`. Training covers three sixths, validation two sixths, test the last one. Each region carries its name, its fraction and its record count, and a different hatch pattern. Conclude: the three fractions fill the bar with no gap and no overlap, which is the picture of "they add to one".

**Common mistake.** The wrong move is to compute a count from a fraction stored as a float and cut off the result with `int`. Run this:

<!-- run:004-16 -->
```python
print(100 * 0.29)
print(int(100 * 0.29))
print(100 * 29 // 100)
```
<!-- out:004-16 -->
```text
28.999999999999996
28
29
```

The intent is "29 hundredths of 100 records", which is 29. Line 1 shows that the float product is a hair below 29, because `0.29` is stored slightly low. Line 2 shows the damage: `int` truncates toward zero (lesson 003), so the count becomes `28`. One record has moved to another group, with no warning. Line 3 is the repair: keep the fraction as two integers, multiply first and floor-divide last. It gives `29`. How to notice: after any split, print the group sizes and check that they add to the total and match the sizes you expected.

**Why a researcher cares.** [`code/03_train_tiny_gpt.py`](../../../code/03_train_tiny_gpt.py) splits its text with `split = int(0.9 * len(data))` on line 104 and takes everything before that position for training and the rest for validation (line 105). That one line contains this whole lesson: a fraction (nine tenths) of a named whole (all the tokens), a float product, a truncation to a whole number, and a remainder that goes to the other group. For that script an off-by-one in the split position does not matter. It does matter when two runs must use exactly the same split, or when a group is so small that one example changes its size noticeably. In a paper, state the split as counts ("60 / 40 / 20 records") and not only as fractions, so that a reader can reproduce it.

## Mental model

A fraction can be a part of a specified whole, a quotient, or a scale factor. Equivalent fractions rename the same quantity using different sized parts. Addition requires comparable parts; multiplication composes scales. Always identify the whole: half of one large dataset and half of a smaller dataset are not interchangeable record counts.

## Speaking the language

Read `3/4` as “three quarters,” “three fourths,” or “three divided by four,” depending on the question. Say **numerator** for the number or expression above the division bar and **denominator** for the number or expression below it. Say “multiply by the reciprocal of a nonzero divisor” when explaining fraction division. Say “cancel a common nonzero factor,” not “delete matching symbols.”

## Translation practice

Translate “one half plus one third of the same whole” to `1/2 + 1/3` and to `Fraction(1, 2) + Fraction(1, 3)` after the import. Repair “one half plus one third is two fifths”: halves and thirds are different sized parts, so first express them as sixths. Explain why adding numerators becomes valid only after that conversion.

## Exercises

1. Simplify `42/56`, showing a common divisor.
2. Compare `5/6` and `7/9` without converting to decimals.
3. Calculate `2/5 + 1/6` and `7/8 - 1/3`.
4. Calculate `(9/10) × (5/12)` and `(2/3)/(4/5)`.
5. Convert `2 + 3/7` to a single fraction, then convert `19/6` to a whole number plus a proper fraction.
6. What remains after using `2/5` and then another `1/4` of the original total?
7. A different process uses `2/5` of the total and then `1/4` of what remains. What fraction of the original total remains now? Explain why this differs from exercise 6.
8. Two thirds of the original total remains, and you keep three fifths of that remainder. Translate the sentence to a fraction product and exact Python expression. Identify what each denominator describes.

## Worked solutions

1. The GCD is 14, so `42/56 = 3/4`. Dividing by 7 first would give `6/8`, which can be simplified further.
2. Use denominator 18: `5/6 = 15/18` and `7/9 = 14/18`. Thus `5/6 > 7/9`.
3. `2/5 + 1/6 = 12/30 + 5/30 = 17/30`. `7/8 - 1/3 = 21/24 - 8/24 = 13/24`.
4. `(9 × 5)/(10 × 12) = 45/120 = 3/8`. Dividing gives `(2/3) × (5/4) = 10/12 = 5/6`.
5. `2 + 3/7 = 14/7 + 3/7 = 17/7`. `19/6 = 18/6 + 1/6 = 3 + 1/6`.
6. The used proportion is `2/5 + 1/4 = 8/20 + 5/20 = 13/20`. The remaining proportion is `7/20`.
7. After the first use, `3/5` remains. Keeping three quarters of that gives `(3/5) × (3/4) = 9/20`. The second process uses one quarter of a smaller base, rather than one quarter of the original total. The denominator's meaning changes the answer.
8. `(2/3) × (3/5) = 2/5` of the original total. After importing Fraction, Python is `Fraction(2, 3) * Fraction(3, 5)`. Thirds describe parts of the original total; fifths describe parts of the remainder being scaled. The product expresses the result relative to the original total.

### Step by step: the two remainders in exercise 7

**By hand, every step.** Keep track of which whole each fraction describes.

1. The original total is one whole, `1 = 5/5`.
2. Subtract the first use: `5/5 - 2/5 = 3/5` of the original remains.
3. Treat that remainder as the whole for the second use. One whole of this remainder is `4/4`.
4. Subtract the fraction used in the second step: `4/4 - 1/4 = 3/4` of the remainder is kept.
5. Return to the original whole: `(3/5) × (3/4) = 9/20` of the original remains.
6. Check by counting what was used: the second use is `(3/5) × (1/4) = 3/20` of the original. Together the uses are `8/20 + 3/20 = 11/20`; subtracting from `20/20` leaves `9/20`. In exercise 6 the second use was `1/4 = 5/20` of the original, so only `7/20` remained.

## Checkpoint

Explain why fraction addition requires comparable parts and why dividing by a fraction multiplies by its reciprocal. Then calculate `1 - (3/8 + 1/6)` exactly. The remaining fraction is `11/24`. You should be able to check that it is positive and less than one without relying on Python.

### Step by step: the checkpoint

**A correction to the text above.** The answer `11/24` is correct, but the final fraction alone does not show the conversions or the bounds check. Try the checkpoint on paper before reading this working.

**Say it aloud.** "One minus the quantity three eighths plus one sixth." By meaning: "subtract both used portions from one whole." Addition combines counts of the same-size parts, so first give them a common denominator. Division by a nonzero fraction multiplies by its reciprocal because the divisor times its reciprocal is 1; multiplying the quotient back by the divisor recovers the dividend.

**By hand, every step.**

1. Find the least common multiple of 8 and 6. Multiples of 8 are `8, 16, 24`; multiples of 6 are `6, 12, 18, 24`. The first shared value is 24.
2. Rewrite three eighths: multiply numerator and denominator by 3, so `3/8 = (3 × 3)/(8 × 3) = 9/24`. (Equivalent fractions.)
3. Rewrite one sixth: multiply numerator and denominator by 4, so `1/6 = (1 × 4)/(6 × 4) = 4/24`.
4. Add the counts: `9/24 + 4/24 = (9 + 4)/24 = 13/24`.
5. Write the whole in the same parts: `1 = 24/24`.
6. Subtract the used count: `24/24 - 13/24 = (24 - 13)/24 = 11/24`.
7. Check the bounds without decimals: `0 < 11 < 24`. Divide all three numbers by positive 24, which preserves order: `0 < 11/24 < 1`.
8. Check by adding back: `11/24 + 13/24 = 24/24 = 1`. The remainder and the used amount recover the whole.

**In Python, line by line.** Check the paper calculation with exact fractions.

<!-- run:004-22 -->
```python
from fractions import Fraction
used = Fraction(3, 8) + Fraction(1, 6)
remaining = 1 - used
print("used:", used, "| remaining:", remaining)
print("positive and less than one:", 0 < remaining < 1)
print("add-back check:", remaining + used)
```
<!-- out:004-22 -->
```text
used: 13/24 | remaining: 11/24
positive and less than one: True
add-back check: 1
```

The first line imports `Fraction`. The next two lines add the used portions and subtract their sum from 1. The three print calls show the used amount and remainder, test both bounds, and add the portions back together. Python checks the arithmetic; the hand steps explain why each conversion is allowed.

[Previous lesson](003_signed_numbers_and_order.md) · [Next lesson](005_ratios_percentages_and_units.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a fraction, a rate or a proportion appears.

1. *What is the whole?* Name it in words. When adding proportions as amounts, express both relative to one common reference size.
2. *Which reading applies?* Part of a whole, quotient, or scale factor. The arithmetic is the same; the meaning of the result is not.
3. *Can the denominator be zero?* If it comes from a count, ask when that count is empty and decide what to report then.
4. *About how large is the answer?* Compare with 0, `1/2` and 1 before calculating. For a product, compare the multiplier with 1. For a quotient, compare the divisor with 1.
5. *Which operation, and which procedure belongs to it?* Add or subtract: common denominator first. Multiply: numerators together, denominators together. Divide: multiply by the reciprocal of the divisor. Compare: common denominator, or cross products with positive denominators.
6. *Am I cancelling a factor or a term?* Only a factor of the whole numerator and of the whole denominator may be divided out.
7. *Exact or approximate?* Integers and `Fraction` values are exact. A float may be rounded; allow for that when comparing computed results. `==` tests exact equality of the stored values.
8. *Do the parts cover the whole without overlap?* If so, their fractions add to 1 and their counts add to the total. Two separate quarters give only `1/4 + 1/4 = 1/2`; adding the unassigned half completes the whole.
9. *How can I check by another route?* The inverse operation, an estimate, a picture, or `Fraction` in Python.

### Where this lives in real systems

Each pointer below was checked by opening the file on 2026-12-08.

| Idea in this lesson | Where it is used | What to look at |
|---|---|---|
| A rate needs a named whole | [`code/transformer.py`](../../../code/transformer.py), line 348 | `keep = target != pad_idx`: padding positions are removed before the loss is averaged, so the denominator is the count of real tokens. |
| Non-overlapping parts that cover one whole have fractions summing to 1 | [`code/transformer.py`](../../../code/transformer.py), lines 345 and 346 | Label smoothing: `eps / (V - 1)` for each wrong token and `1.0 - eps` for the correct one. See [Chapter 10, section 10.3](../../../tutorial/10_training_and_inference.md). |
| Favourable over total gives probability for equally likely possible outcomes | [Math 4A, unit 4A.4](../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md) | Counts of observed successes instead give observed frequency. |
| Products of positive probabilities can become too small for a float | [Chapter 16, section 16.4](../../../tutorial/16_probability_and_information_theory.md) | Logarithms avoid forming tiny products. Underflow depends on the product and the floating-point format; the exact product `1/1024` is also exactly representable here as a float. |
| Dividing a nonzero value by a positive divisor below one increases its magnitude | [`code/01_first_taste.py`](../../../code/01_first_taste.py), line 122 | `logits.double() / temperature`. See [Math 4A, unit 4A.18](../../../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md). |
| A fraction of a count, cut to a whole number | [`code/03_train_tiny_gpt.py`](../../../code/03_train_tiny_gpt.py), lines 104 and 105 | `split = int(0.9 * len(data))`. |
| Floats are compared with a tolerance | [`code/test_interpretability.py`](../../../code/test_interpretability.py), line 33 | `pytest.approx(1.0 / T)`. |

The main tutorial covers the same six topics one small unit at a time in [Math 1A, units A.12 to A.17](../../../tutorial/00_math_foundations_1a_arithmetic.md#fraction-meaning).

### A small investigation

**Question.** The common mistake in the addition section produced `(a + c)/(b + d)`, the mediant of `a/b` and `c/d`. For `1/2` and `1/3` it lay between the two. Does the mediant always lie strictly between two different fractions?

**Prediction, written before running.** Yes, when both denominators are positive. Reason: the mediant is the pooled rate of two groups, and a pooled rate should lie between the two group rates.

**Method.** Test every pair of fractions `a/b < c/d` with denominators from 1 to 12 and numerators from 0 up to the denominator. For each pair, test whether `a/b < (a + c)/(b + d) < c/d` with exact `Fraction` comparisons. Count the pairs and the failures.

**Criterion, decided before running.** The prediction is supported on this range if the count of failures is zero. One failure refutes it.

**A second question, also written first.** Can the between-property fail when the denominators have opposite signs? Prediction: yes. Test `1/2` and `1/(-3)`.

<!-- run:004-17 -->
```python
from fractions import Fraction

pairs = 0
failures = 0
for b in range(1, 13):
    for d in range(1, 13):
        for a in range(0, b + 1):
            for c in range(0, d + 1):
                x = Fraction(a, b)
                y = Fraction(c, d)
                if x < y:
                    pairs = pairs + 1
                    mediant = Fraction(a + c, b + d)
                    if not (x < mediant < y):
                        failures = failures + 1
print("pairs tested:", pairs, "| failures:", failures)

a, b, c, d = 1, 2, 1, -3
print(Fraction(c, d), Fraction(a, b), "| mediant written this way:", Fraction(a + c, b + d))
```
<!-- out:004-17 -->
```text
pairs tested: 3834 | failures: 0
-1/3 1/2 | mediant written this way: -2
```

How to read the program. Four nested loops produce every numerator and denominator in the range. `x < mediant < y` is a chained comparison: both parts must hold. `not (...)` is `True` when the chain fails, and then the failure counter goes up.

**Result.** On 3834 pairs there is no failure: the mediant lies strictly between the two fractions every time. The second prediction is also supported: with opposite-sign denominators, the two fractions are `-1/3` and `1/2`, and the mediant formula gives `2/(-1) = -2`, which is to the left of both. This shows failure is possible with opposite signs; it does not show that both denominators must be positive. Both negative also works: `1/(-2) = -1/2 < -2/5 < -1/3 = 1/(-3)`, with mediant `2/(-5) = -2/5`. In general, negating all four integers makes both denominators positive and leaves each fraction and the mediant unchanged. The same number `-1/3` written as `(-1)/3` gives the mediant `(1 + (-1))/(2 + 3) = 0`, which does lie between; the mediant depends on how the fractions are written, not only on their values. It is an operation on the numerator-denominator pairs, which can represent counts when those counts are nonnegative.

**What would have changed my mind.** One pair with positive denominators whose mediant falls outside. None appeared in 3834 pairs. A test on a finite range is evidence, not proof; Problem 8 below gives the proof, and the proof uses the positivity of `b` and `d` exactly where the counterexample breaks.

### Say it in one minute

Speak this from memory, to a colleague or to a recorder.

"A fraction is one number written with two integers. The denominator says into how many equal parts the whole is cut; the numerator counts parts. The same symbol also means the numerator divided by the denominator, and the denominator is never zero. Multiplying or dividing both integers by the same nonzero number gives an equivalent fraction: the same amount in parts of a different size. Dividing both by their greatest common divisor gives lowest terms. To compare or add fractions, first write them with a positive common denominator, so that the parts have the same positive size; then compare or add the numerators. With positive denominators, adding numerators and denominators separately gives the mediant, which is a pooled rate and lies between the two fractions; it is not their sum. To multiply, multiply numerators and multiply denominators: a part of a part. Multiplying a positive number by a positive factor below one shrinks it. To divide by a nonzero divisor, multiply by its reciprocal, because the reciprocal is the number that turns the divisor into one; dividing a positive number by a positive number below one enlarges it. In Python, Fraction of two integers is exact. Floats can round values and operations; zero point one plus zero point two does not equal zero point three. And before any of this: I name the whole."

## More practice, fully worked

Work each problem on paper before reading its solution. The problems go from routine to hard.

**Problem 1 (by hand, routine).** Calculate `5/12 + 7/18 - 1/4` and give the result in lowest terms.

*Solution.*

1. Find the least common multiple of 12, 18 and 4. Multiples of 18: `18, 36`. Is 36 a multiple of 12? `36 = 12 × 3`, yes. Of 4? `36 = 4 × 9`, yes. Is 18 itself a multiple of 12? No. So the LCM is 36.
2. Rewrite each fraction in thirty-sixths. `5/12`: `36 / 12 = 3`, so `(5 × 3)/36 = 15/36`. `7/18`: `36 / 18 = 2`, so `(7 × 2)/36 = 14/36`. `1/4`: `36 / 4 = 9`, so `(1 × 9)/36 = 9/36`.
3. Combine the numerators left to right: `15 + 14 = 29`, then `29 - 9 = 20`. The result is `20/36`.
4. Simplify. Factors of 20: `1, 2, 4, 5, 10, 20`. Of these, 4 is the largest that divides 36 (`36 = 4 × 9`; 5, 10 and 20 do not divide 36). The GCD is 4.
5. `20 / 4 = 5` and `36 / 4 = 9`. The result is `5/9`.
6. Check by estimate: `5/12` and `7/18` are each more than a quarter and less than a half, so their sum is between a half and one, and subtracting a quarter leaves a result between a quarter and three quarters. `5/9` is in that range. Now check exactly, by the inverse operation: `5/9 + 1/4 = 20/36 + 9/36 = 29/36`, and `15/36 + 14/36 = 29/36`. Equal.

**Problem 2 (by hand, signs and order).** Calculate `(-3/8) ÷ (9/16) × (2/3)`.

*Solution.*

1. Division and multiplication share a level and go left to right (lesson 003). Do the division first.
2. `(-3/8) ÷ (9/16) = (-3/8) × (16/9)`. (Multiply by the reciprocal of the divisor `9/16`.)
3. Predict the sign: one negative factor, so the product is negative.
4. Cancel before multiplying. `16 = 8 × 2`, so the 8 in the denominator divides out against the 16: `(-3 × 2)/9`. `9 = 3 × 3`, so the 3 divides out: `(-1 × 2)/3 = -2/3`.
5. Now multiply by `2/3`: `(-2/3) × (2/3) = (-2 × 2)/(3 × 3) = -4/9`.
6. The value is `-4/9`.
7. Check by a different route, with no cancellation: `(-3 × 16)/(8 × 9) = -48/72`. The GCD of 48 and 72 is 24, giving `-2/3`. Then `-4/9` as before.
8. What the wrong grouping would give: `(-3/8) ÷ ((9/16) × (2/3)) = (-3/8) ÷ (18/48) = (-3/8) ÷ (3/8) = -1`. A different number, which is why the left-to-right rule matters.

**Problem 3 (find and repair the error).** A student writes: "`2/3 + 1/4 = 3/7`. Then `(3/7) ÷ (1/2) = 3/14`." Find every error and give the correct results.

*Solution.*

1. First error: `2/3 + 1/4 = 3/7`. The student added numerators and added denominators. An estimate exposes it: `3/7` is less than a half, but the first term alone, `2/3`, is more than a half.
2. Repair: the LCM of 3 and 4 is 12. `2/3 = 8/12` and `1/4 = 3/12`. The sum is `11/12`.
3. Second error: `(3/7) ÷ (1/2) = 3/14`. The student multiplied by `1/2` instead of by its reciprocal. The size check exposes it: dividing the positive `3/7` by the positive `1/2`, which is below one, must give a larger result, and `3/14` is smaller than `3/7`.
4. Repair, applied to the student's own (wrong) input, to isolate this error: `(3/7) × (2/1) = 6/7`.
5. Repair of the whole chain with the correct sum: `(11/12) ÷ (1/2) = (11/12) × (2/1) = 22/12`. The GCD of 22 and 12 is 2: `11/6`.
6. Check by multiplying back: `(11/6) × (1/2) = 11/12`. Correct.
7. The correct results are `11/12` and `11/6 = 1 + 5/6`.

**Problem 4 (explain aloud).** Explain to a colleague, in about thirty seconds, why dividing by one half doubles a number.

*Model answer.* "Dividing asks how many pieces of the divisor's size fit into the amount. If the piece is one half, two pieces fit into every whole, so the count of pieces is twice the amount. More formally: the quotient is the number that gives back the amount when multiplied by one half. Multiply both sides by two, the reciprocal of one half; one half times two is one, so the quotient equals the amount times two. In general, dividing by a nonzero number is multiplying by its reciprocal, and the reciprocal of a positive number below one is above one. That is why dividing a positive number by a positive divisor below one increases its value. For any nonzero dividend it increases the magnitude; zero stays zero."

What makes this answer complete: it gives the "how many fit" meaning, the definition of a quotient by multiplying back, the reciprocal with its defining property, and the general consequence about size.

**Problem 5 (coding).** Write a function `gcd_euclid(a, b)` for positive integers that finds the greatest common divisor by repeated remainders: replace the pair `(a, b)` by `(b, a % b)` until the second number is zero; the first number is then the GCD. Show its steps for 84 and 105, compare it with `math.gcd` on every pair from 1 to 60, and explain why the method is correct.

*Solution.*

<!-- run:004-18 -->
```python
import math
from fractions import Fraction


def gcd_euclid(a, b, show=False):
    while b != 0:
        if show:
            print(a, "=", b, "x", a // b, "+", a % b)
        a, b = b, a % b
    return a


g = gcd_euclid(84, 105, show=True)
print("gcd:", g, "| simplified:", 84 // g, "/", 105 // g, "|", Fraction(84, 105))
disagreements = 0
for a in range(1, 61):
    for b in range(1, 61):
        if gcd_euclid(a, b) != math.gcd(a, b):
            disagreements = disagreements + 1
print("pairs:", 60 * 60, "| disagreements with math.gcd:", disagreements)
```
<!-- out:004-18 -->
```text
84 = 105 x 0 + 84
105 = 84 x 1 + 21
84 = 21 x 4 + 0
gcd: 21 | simplified: 4 / 5 | 4/5
pairs: 3600 | disagreements with math.gcd: 0
```

1. `def gcd_euclid(a, b, show=False):` defines a function with two required parameters and one optional parameter. `show=False` means: if the caller does not pass a third value, `show` is `False`.
2. `while b != 0:` starts a **while loop**: Python repeats the indented lines as long as the condition is true. Unlike a `for` loop, the number of repetitions is not fixed in advance.
3. Inside the loop, the optional `print` shows the division with remainder, `a = b × q + r`.
4. `a, b = b, a % b` replaces the pair. Python evaluates both right-hand values first, with the old `a` and `b`, and then assigns them. The new `a` is the old `b`; the new `b` is the old remainder.
5. When `b` reaches zero the loop ends and the function returns `a`.
6. Read the printed steps for 84 and 105. First `84 = 105 × 0 + 84`: the quotient is zero and the remainder is 84, so the pair becomes `(105, 84)`: the step swapped them. Then `105 = 84 × 1 + 21`, pair `(84, 21)`. Then `84 = 21 × 4 + 0`, pair `(21, 0)`. The loop stops and the GCD is 21, the value found by factoring in the multiplication section.
7. The function agrees with `math.gcd` on all 3600 pairs.

Why the method is correct. *To show:* the pairs `(a, b)` and `(b, r)`, where `a = b × q + r`, have the same common divisors.

1. Suppose `n` divides both `a` and `b`. Then `n` divides `b × q` (a multiple of `b`), and so `n` divides `a - b × q`, which is `r`. (A difference of two multiples of `n` is a multiple of `n`.) So `n` is a common divisor of `b` and `r`.
2. Suppose `n` divides both `b` and `r`. Then `n` divides `b × q + r`, which is `a`. (A sum of two multiples of `n` is a multiple of `n`.) So `n` is a common divisor of `a` and `b`.
3. The two pairs have exactly the same common divisors, so the same greatest one.
4. Each step replaces the second number by a remainder, which is smaller than the divisor (lesson 002: `0 ≤ r < b`). The second number decreases at every step and is never negative, so it must reach zero.
5. At the end the pair is `(g, 0)`. Every positive integer divides zero, so the common divisors of `g` and `0` are the divisors of `g`, and the greatest is `g` itself.

This method is the Euclidean algorithm. It needs far fewer steps than listing all factors.

**Problem 6 (connects to machine learning).** A classifier is tested on two sets. On set A it gets 9 of 10 examples right. On set B it gets 30 of 90 right. (a) Give each accuracy in lowest terms. (b) Compute the mean of the two accuracies. (c) Compute the accuracy on all 100 examples pooled. (d) Explain why (b) and (c) differ and what each one measures.

*Solution.*

(a) Set A: `9/10`, already in lowest terms. Set B: `30/90`; the GCD is 30; `1/3`.

(b)

1. Add the two accuracies. The LCM of 10 and 3 is 30: `9/10 = 27/30` and `1/3 = 10/30`. Sum: `37/30`.
2. The mean of two numbers is their sum divided by 2 (lesson 005 treats means): `(37/30) ÷ 2 = (37/30) × (1/2) = 37/60`.

(c)

1. Pool the counts: correct `9 + 30 = 39`; total `10 + 90 = 100`.
2. Pooled accuracy: `39/100`. This is the mediant of `9/10` and `30/90` as written with their counts.

(d)

1. Compare with the common denominator 300: `37/60 = 185/300` and `39/100 = 117/300`. The mean of the rates is much higher than the pooled rate.
2. The mean of the two rates gives each *set* equal weight: set A, with only 10 examples, counts as much as set B with 90.
3. The pooled rate gives each *example* equal weight, so the large set dominates.
4. Neither is "the" accuracy. The first answers "how does the model do on a typical set?", the second "how does it do on a typical example from this collection?". In classification metrics the two styles are called macro-averaging and micro-averaging. State which one a reported number is.

<!-- run:004-19 -->
```python
from fractions import Fraction

acc_a = Fraction(9, 10)
acc_b = Fraction(30, 90)
mean_of_rates = (acc_a + acc_b) / 2
pooled = Fraction(9 + 30, 10 + 90)
print(acc_a, acc_b)
print(mean_of_rates, pooled)
print(mean_of_rates > pooled, mean_of_rates - pooled)
```
<!-- out:004-19 -->
```text
9/10 1/3
37/60 39/100
True 17/75
```

The program prints the two accuracies, then the two kinds of average, then the comparison and the exact gap between them, `17/75`.

**Problem 7 (label smoothing, harder).** Label smoothing replaces the target "all weight on the correct token" by a softer table of weights. With a vocabulary of `V = 4` tokens and `eps = 1/10`, there are two conventions. Convention 1 (this repository's `code/transformer.py`): the correct token gets `1 - eps`, and each of the other `V - 1` tokens gets `eps/(V - 1)`. Convention 2 (PyTorch's built-in option, as described in Chapter 10, section 10.3): `eps` is spread equally over all `V` tokens, and the correct token gets `1 - eps` in addition. For each convention, find the weight of the correct token and of each other token as exact fractions, and check that the four weights add to 1.

*Solution.*

Convention 1.

1. Correct token: `1 - 1/10 = 10/10 - 1/10 = 9/10`.
2. Each other token: `(1/10) ÷ 3 = (1/10) × (1/3) = 1/30`. (Dividing by 3 is multiplying by its reciprocal.)
3. Sum: `9/10 + 3 × (1/30) = 9/10 + 3/30 = 9/10 + 1/10 = 10/10 = 1`.

Convention 2.

1. The share spread over all four tokens: `(1/10) ÷ 4 = 1/40` each.
2. Each other token: `1/40`.
3. Correct token: `1 - 1/10 + 1/40`. Common denominator 40: `40/40 - 4/40 + 1/40 = 37/40`.
4. Sum: `37/40 + 3 × (1/40) = 37/40 + 3/40 = 40/40 = 1`.

Comparison.

1. Correct token: `9/10 = 36/40` against `37/40`. They differ by `1/40`.
2. Other tokens: `1/30` against `1/40`.
3. As decimals, `37/40` is `0.925` and `1/40` is `0.025`, the values that Chapter 10 quotes for the second convention at `V = 4`.
4. Both tables add to 1, so both are legitimate target distributions, and both are described as "label smoothing with eps = 0.1". Two implementations with the same stated setting therefore train against different targets. The exact fractions make the difference visible; the phrase alone hides it.

<!-- run:004-20 -->
```python
from fractions import Fraction

V = 4
eps = Fraction(1, 10)
c1_true, c1_other = 1 - eps, eps / (V - 1)
c2_true, c2_other = 1 - eps + eps / V, eps / V
print(c1_true, c1_other, c1_true + (V - 1) * c1_other)
print(c2_true, c2_other, c2_true + (V - 1) * c2_other)
print(float(c2_true), float(c2_other))
```
<!-- out:004-20 -->
```text
9/10 1/30 1
37/40 1/40 1
0.925 0.025
```

**Problem 8 (proof, hard).** Let `a/b` and `c/d` be fractions with positive denominators and `a/b < c/d`. Prove that the mediant lies strictly between them: `a/b < (a + c)/(b + d) < c/d`. Say where the positivity of `b` and `d` is used.

*Solution.* *What may be used:* cross multiplication for positive denominators (the comparing section): for positive `q` and `s`, `p/q < r/s` exactly when `p × s < r × q`. The distributive law. Adding the same number to both sides of a comparison keeps its direction (sliding both points along the line by the same amount).

First, translate the hypothesis. `a/b < c/d` with `b`, `d` positive means `a × d < c × b`. Call this fact (H).

Left inequality. *To show:* `a/b < (a + c)/(b + d)`.

1. Both denominators are positive: `b` is positive by hypothesis, and `b + d` is a sum of two positive numbers. So cross multiplication applies: the claim is equivalent to `a × (b + d) < (a + c) × b`.
2. Expand the left side: `a × b + a × d`. (Distributive law.)
3. Expand the right side: `a × b + c × b`. (Distributive law.)
4. The claim is now `a × b + a × d < a × b + c × b`.
5. Both sides contain the same term `a × b`. Removing it from both sides (adding `-(a × b)` to both) keeps the direction: the claim is equivalent to `a × d < c × b`.
6. That is fact (H), which is true. So the left inequality holds.

Right inequality. *To show:* `(a + c)/(b + d) < c/d`.

1. Both denominators, `b + d` and `d`, are positive. Cross multiplication: the claim is equivalent to `(a + c) × d < c × (b + d)`.
2. Expand the left side: `a × d + c × d`.
3. Expand the right side: `c × b + c × d`.
4. Remove the common term `c × d` from both sides: the claim is equivalent to `a × d < c × b`.
5. That is fact (H) again. So the right inequality holds.

Where positivity is used: it guarantees positive denominator products when translating the hypothesis into (H) and in step 1 of each half. The comparisons are multiplied by `bd`, `b(b + d)` and `d(b + d)`, respectively. Both negative denominators also make all three products positive; the investigation explains why the between-property holds in that case too. With `b = 2` and `d = -3`, as in the investigation, `b(b + d) = -2` is negative, so the left comparison would reverse and the proof cannot keep its stated direction. The conclusion fails for that example.

Check with numbers: `a/b = 1/3`, `c/d = 1/2`. (H): `1 × 2 = 2 < 1 × 3 = 3`, true. Mediant `2/5`. Left: `1 × 5 = 5 < 2 × 3 = 6`, true. Right: `2 × 2 = 4 < 1 × 5 = 5`, true. So `1/3 < 2/5 < 1/2`.

## Notebook

The companion notebook is [`pq004_fractions.ipynb`](../../../notebooks/prereq_steps/pq004_fractions.ipynb) (its source of truth is the paired file `pq004_fractions.py` in the same folder). It follows this lesson's order. Each code cell is preceded by what the cell does, a "Say it aloud" line and a "Predict first" prompt, and followed by "What to notice". Every number you can change is marked `# <- edit me`: the numerator and denominator of the fraction that is drawn, the multipliers of the equivalent fractions, the two fractions that are compared, added, multiplied and divided, the step and the number of additions in the float experiment, and the dataset size and split. Follow each cell's stated input range: a one-whole bar or square cannot show every signed or improper fraction. The notebook checks the ranges before drawing. It redraws every figure of this lesson from those numbers and ends with five "Try it" exercises, each with an answer cell that runs. Open it from the repository root with `.venv/bin/jupyter lab notebooks/prereq_steps/pq004_fractions.ipynb`.

## Sources

The original source checks are recorded in `runs/prereq_steps_20261208/004_sources_checked.md`; the first repair records its additional checks in `runs/prereq_steps_20261208/neon_review/004_disposition.md`. Source 9 and the sources reopened for the second repair are recorded in `runs/prereq_steps_20261208/second_pass/004_disposition.md`. These records give the supporting words and the access date for each check. The third repair records its checks in `runs/prereq_steps_20261208/third_pass/004_disposition.md`. The check made after that repair records its evidence in `runs/prereq_steps_20261208/first_ten/004_neon_disposition.md`.

**Primary sources**

1. Python Software Foundation, *The Python Standard Library* (Python 3.13), "fractions: Rational numbers". <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. Supports: the constructor forms `Fraction(numerator, denominator)`, `Fraction(float)` and `Fraction(string)`; a zero denominator raises `ZeroDivisionError`; the `denominator` is "in lowest terms" and "guaranteed to be positive"; `Fraction(1.1)` does not return `Fraction(11, 10)`; `limit_denominator`. Used in every "In Python" part and in "Exact calculator experiment".
2. Python Software Foundation, *The Python Tutorial* (Python 3.13), chapter 15, "Floating-Point Arithmetic: Issues and Limitations". <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Accessed 2026-12-08. Supports: "the decimal value 0.1 cannot be represented exactly as a base 2 fraction"; `0.1 + 0.1 + 0.1 == 0.3` is `False`; the exact stored value of `0.1` is `3602879701896397/36028797018963968`. Used in "Exact calculator experiment" and in the worked example's common mistake.
3. Python Software Foundation, *The Python Standard Library* (Python 3.13), "math": `math.gcd`, `math.lcm`. <https://docs.python.org/3.13/library/math.html>. Accessed 2026-12-08. Supports: `gcd` returns "the largest positive integer that is a divisor of all arguments"; `lcm` returns "the smallest positive integer that is a multiple of all arguments". Used in "Equivalent fractions", "Adding and subtracting" and Problem 5.
4. Python Software Foundation, *The Python Standard Library* (Python 3.13), "Built-in Types" and "Built-in Functions": `int()` of a float truncates; `divmod`. <https://docs.python.org/3.13/library/stdtypes.html> and <https://docs.python.org/3.13/library/functions.html>. Accessed 2026-12-08. Used in "Dividing" and in the worked example's common mistake.
5. Lynn Marecek, MaryAnne Anthony-Smith and Andrea Honeycutt Mathis, *Prealgebra 2e*, OpenStax, 2020, sections 4.1 "Visualize Fractions" and 4.2 "Multiply and Divide Fractions". <https://openstax.org/books/prealgebra-2e/pages/4-1-visualize-fractions> and <https://openstax.org/books/prealgebra-2e/pages/4-2-multiply-and-divide-fractions>. Accessed 2026-12-08. Supports the standard statements used here: a fraction is written `a/b` with integers `a`, `b` and `b ≠ 0`; equivalent fractions "have the same value"; the equivalent fractions property, fraction multiplication, the reciprocal, and "to divide fractions, multiply the first fraction by the reciprocal of the second". Used in the first six step-by-step parts.
6. scikit-learn developers, *scikit-learn User Guide*, "Metrics and scoring", section "From binary to multiclass and multilabel". <https://scikit-learn.org/stable/modules/model_evaluation.html>. Accessed 2026-12-08. Supports: "macro" averaging "calculates the mean of the binary metrics, giving equal weight to each class"; "micro" averaging "sums the dividends and divisors that make up the per-class metrics to calculate an overall quotient". Used in "Adding and subtracting" and Problem 6.

7. NumPy developers, *NumPy v2.5 Manual*, "NumPy: the absolute basics for beginners". <https://numpy.org/doc/stable/user/absolute_beginners.html>. Opened 2026-12-08. The import convention gives a "short, recognizable prefix (`np.`)"; "One way to initialize an array is using a Python sequence, such as a list." Supports the new explanations of lines 3 and 12 in the exact-calculator snippet.
8. NumPy developers, *NumPy v2.5 Manual*, "Data type objects (dtype)". <https://numpy.org/doc/stable/reference/arrays.dtypes.html>. Opened 2026-12-08. A dtype describes the "Type of the data (integer, float, Python object, etc.)". Supports the new explanation of `.dtype` in lines 13 and 14.
9. NumPy developers, *NumPy v2.5 Manual*, "numpy.finfo". <https://numpy.org/doc/stable/reference/generated/numpy.finfo.html>. Opened 2026-12-08 for the second review repair. It describes "Machine limits for floating point types" and states that "subnormal numbers may have significantly reduced precision". Supports the distinction between a shrinking exact product and floating-point underflow. Source 2 was also reopened for the rounding example `004-21`: "every float operation can suffer a new rounding error". The second-review disposition records these checks separately from the earlier source record.

10. Python Software Foundation, *Python 3.13 documentation*, [Numeric Types](https://docs.python.org/3.13/library/stdtypes.html#numeric-types-int-float-complex) and [Floating-Point Arithmetic](https://docs.python.org/3.13/tutorial/floatingpoint.html). Opened 2026-12-09 for the third repair. The type reference says numeric literals with "a decimal point or an exponent sign yield floating-point numbers". The tutorial says floating-point numbers are represented "as base 2 (binary) fractions". Supports the distinction between a float's type, stored value and printed notation.

**Secondary sources to expand with**

- *Prealgebra 2e* (OpenStax, same links as item 5), the rest of chapter 4: many graded exercises on each operation, with fraction tiles and number lines as the physical model.
- Wikipedia, "Mediant (mathematics)". <https://en.wikipedia.org/wiki/Mediant_(mathematics)>. Accessed 2026-12-08. Gives the name and the statement that the mediant "lies strictly between the two fractions" under a condition on the denominators; adds its links to other topics in number theory.
- Wikipedia, "Euclidean algorithm". <https://en.wikipedia.org/wiki/Euclidean_algorithm>. Accessed 2026-12-08. Describes the method of Problem 5 as "an efficient method for computing the greatest common divisor (GCD) of two integers" and traces it to Euclid's *Elements*; adds the history and the analysis of how many steps it takes.
- This repository's [Math 1A](../../../tutorial/00_math_foundations_1a_arithmetic.md#fraction-meaning), units A.12 to A.17: the same six topics in the main tutorial, each with a runnable unit and two exercises.

**Unverified**

- The statement in Problem 7 about PyTorch's built-in label smoothing convention rests on this repository's Chapter 10, section 10.3, and on the comment in `code/transformer.py`; the PyTorch documentation itself was not opened for this lesson.
