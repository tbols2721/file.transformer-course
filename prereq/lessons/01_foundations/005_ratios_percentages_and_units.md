# Ratios percentages and measurement units

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

A rate is a relationship between quantities. The denominator determines what the rate means. This lesson develops percentages, weighted averages, dimensional checks, and unit conversions so that later performance and compute reports are interpretable.

**In plain words.** A dimensional check asks whether a calculation describes the right kind of quantity, such as time or a count. Track its units to check: records divided by seconds gives records per second. The section [Unit conversion by cancellation](#unit-conversion-by-cancellation) shows how to carry units through a calculation.

## Prerequisites

[Lesson 004](004_fractions.md). You should be able to calculate with fractions and explain why “a fraction of the original total” differs from “a fraction of the remainder.”

## Learning goals

Convert fractions, decimals, and percentages; distinguish relative change from percentage point change; combine unequal groups correctly; convert units using cancellation; and explain why pooled rates and individual averages can answer different questions.

## Decimal place value

Digits to the right of a decimal point represent progressively smaller parts: tenths, hundredths, thousandths, and so on. Thus:

```text
2.375 = 2 + 3/10 + 7/100 + 5/1000 = 19/8
```

To convert a terminating decimal to a fraction, remove the decimal point to form the numerator and divide by ten raised to the number of decimal places. Then simplify. For example, `2.375 = 2375/1000 = 19/8` and `0.125 = 125/1000 = 1/8`. Retain a negative sign if present. To convert a fraction to a decimal, divide numerator by denominator. `3/4 = 0.75`.

For `3/4`, an equivalent fraction directly gives decimal places: multiply numerator and denominator by 25 to obtain `75/100 = 0.75`. Another method is decimal long division. Three divided into four equal shares gives zero whole units per share and three left over. Convert those three units to thirty tenths. Each of the four shares receives seven tenths, using twenty eight tenths and leaving two tenths. Convert that remainder to twenty hundredths. Each share receives another five hundredths, using all twenty. Each share now has seven tenths and five hundredths: 0.75.

Some fractions do not terminate in base ten. For `1/3`, there are zero whole units and remainder one. Convert that one to ten tenths; dividing ten by three gives digit three and remainder one. Convert the remainder to ten of the next smaller place and repeat. Every step again gives digit three and remainder one, producing `0.333...`. Writing `0.333` stops after three digits, so it is an approximation, not exact equality. Use `≈` when you round: `1/3 ≈ 0.333`.

Rounding to two decimal places compares the next digit with five under a chosen rounding rule. For ordinary positive examples away from exact ties, 2.374 rounds to 2.37 and 2.376 rounds to 2.38. Tie conventions differ; report one when it matters. Later numerical lessons will distinguish decimal rounding rules from the behavior of stored floating point values.

### Step by step: decimal place value

**A correction to the text above.** The phrase "ten raised to the number of decimal places" uses powers before [lesson 006](006_powers_roots_and_scale.md) teaches them. For now, read it as "a one followed by as many zeros as there are decimal places". Three places give 1000, so `2.375 = 2375/1000 = 19/8`.

This part takes the section above one idea at a time: what each digit after the point is worth, how to turn a decimal into a fraction, how to turn a fraction into a decimal by long division, why some divisions never stop, and what rounding does.

#### Idea 1: each place is one tenth of the place to its left

**Say it aloud.** Read `2.375` symbol by symbol as "two point three seven five". Read each digit after the point separately. Do not say "two point three hundred seventy-five": that reading treats `375` as a whole number, and it leads to the false belief that `2.375` is larger than `2.4` because 375 is larger than 4. Read it by meaning as "two ones, three tenths, seven hundredths and five thousandths". A formal word name is also correct: "two and three hundred seventy-five thousandths", where "and" marks the point and the last word names the smallest place. Read `2.375 = 2 + 3/10 + 7/100 + 5/1000` as "two point three seven five equals two plus three tenths plus seven hundredths plus five thousandths".

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* `2.375` is one number. The digits `2`, `3`, `7`, `5` are not four numbers; they are four instructions for building one number.
2. *What does the position of a digit do?* In [lesson 002](002_numbers_and_place_value.md) each place to the left was worth ten times more: ones, tens, hundreds. The same rule runs to the right of the point: each place is worth ten times less. One step right of the ones place is tenths. The next is hundredths. The next is thousandths.
3. *What is fixed and what varies?* The place values are fixed by the notation. The digits vary from number to number.
4. *What is the smallest example?* `0.1` is one tenth, `1/10`. `0.01` is one hundredth, `1/100`.
5. *What is it not saying?* A longer decimal is not a larger number. `2.375` has four digits and `2.4` has two, and `2.375 < 2.4`. Compare place by place from the left: the ones agree (2 and 2); the tenths differ (3 against 4); the comparison is decided there.

**Picture.** Look first at the top line. It shows the part of the number line from 2 to 3, cut into ten equal pieces called tenths. The triangle marks 2.375. It sits between 2.3 and 2.4, so the tenths digit is 3. The shaded band is that one tenth. The middle line is the shaded band magnified ten times and cut into ten hundredths. The triangle sits between 2.37 and 2.38, so the hundredths digit is 7. The bottom line magnifies that hundredth and cuts it into thousandths. The triangle sits on the tick labelled `2.375`, five ticks past `2.370` (the sixth tick from the left), so the thousandths digit is 5 and the decimal ends. Conclude that each digit after the point answers one question: "which of the ten pieces at this zoom level holds the number?"

![Three number lines, each a tenfold magnification of the one above, with the position of 2.375 marked on all three](../../figures/005_decimal_zoom.png)

#### Idea 2: a terminating decimal as a fraction

A decimal **terminates** when its digits stop. `2.375` terminates after three decimal places.

**Say it aloud.** Read `2.375 = 2375/1000 = 19/8` as "two point three seven five equals two thousand three hundred seventy-five thousandths, which equals nineteen eighths". By meaning: "the smallest place used is thousandths, so count the whole number in thousandths; then simplify."

**By hand, every step.** Convert `2.375` to a simplified fraction.

1. Count the digits after the point: `3`, `7`, `5`. There are three decimal places. (Counting.)
2. The third place after the point is thousandths, so the denominator is 1000: a one followed by three zeros, one zero per decimal place. (Place value.)
3. Write the digits without the point as the numerator: `2375`. So `2.375 = 2375/1000`. (Each of the 2 ones is 1000 thousandths, the 3 tenths are 300 thousandths, the 7 hundredths are 70 thousandths and the 5 thousandths are 5 thousandths: `2000 + 300 + 70 + 5 = 2375`.)
4. Both numbers end in 5 or 0, so 5 divides both. Divide numerator and denominator by 5: `2375 ÷ 5 = 475` and `1000 ÷ 5 = 200`. So `2375/1000 = 475/200`. (Equivalent fractions, lesson 004: dividing both by the same nonzero number keeps the value.)
5. Both still end in 5 or 0. Divide both by 5 again: `475 ÷ 5 = 95` and `200 ÷ 5 = 40`. So `475/200 = 95/40`. (Same rule.)
6. Divide both by 5 a third time: `95 ÷ 5 = 19` and `40 ÷ 5 = 8`. So `95/40 = 19/8`. (Same rule.)
7. Stop. The only whole numbers that divide 19 exactly are 1 and 19, and 19 does not divide 8. No common factor larger than one remains. The simplified fraction is `19/8`.

Check by a different route. `19/8` is `16/8 + 3/8 = 2 + 3/8`. Multiply the numerator and denominator of `3/8` by 125 to reach a denominator of 1000: `3 × 125 = 375` and `8 × 125 = 1000`. So `3/8 = 375/1000 = 0.375`, and `2 + 0.375 = 2.375`. The check agrees.

The general rule, in symbols. A nonnegative terminating decimal with `d` decimal places equals the whole number formed by its digits, divided by a one followed by `d` zeros. If the decimal is negative, retain the minus sign: `-2.375 = -2375/1000 = -19/8`. Then simplify.

#### Idea 3: a fraction as a decimal by long division

**Say it aloud.** Read `3/8 = 0.375` as "three eighths equals zero point three seven five". By meaning: "three units shared equally among eight shares gives each share three tenths, seven hundredths and five thousandths of a unit."

**How to think about it.** Long division is one small action repeated. You hold a remainder. You exchange each leftover unit for ten units of the next smaller place (one unit is ten tenths; one tenth is ten hundredths). You hand out as many of those as fit equally. You write the number handed to each share as the next digit. What is left is the new remainder. The questions to ask at each step are "how many do I hold now, and in which place?" and "how many complete rounds of the divisor fit?"

**By hand, every step.** Divide 3 by 8.

1. Ones place: 3 ones shared among 8. Zero complete rounds of 8 fit in 3. Digit `0`. Remainder 3 ones. (Division with remainder, lesson 002: `3 = 8 × 0 + 3`.)
2. Exchange: 3 ones are 30 tenths. (One unit is ten tenths.)
3. Tenths place: 30 tenths shared among 8. `8 × 3 = 24` fits and `8 × 4 = 32` does not. Digit `3`. Remainder `30 - 24 = 6` tenths.
4. Exchange: 6 tenths are 60 hundredths.
5. Hundredths place: `8 × 7 = 56` fits in 60 and `8 × 8 = 64` does not. Digit `7`. Remainder `60 - 56 = 4` hundredths.
6. Exchange: 4 hundredths are 40 thousandths.
7. Thousandths place: `8 × 5 = 40` fits exactly. Digit `5`. Remainder `40 - 40 = 0`.
8. The remainder is zero, so the division ends. Read the digits in order: `0.375`.

Check by a different route: multiply back. `0.375 × 8 = 375/1000 × 8 = 3000/1000 = 3`. The check agrees.

Now divide 1 by 3 the same way.

1. Ones place: zero rounds of 3 fit in 1. Digit `0`. Remainder 1.
2. Exchange: 1 one is 10 tenths.
3. Tenths place: `3 × 3 = 9` fits in 10 and `3 × 4 = 12` does not. Digit `3`. Remainder `10 - 9 = 1` tenth.
4. Exchange: 1 tenth is 10 hundredths.
5. Hundredths place: again 10 shared among 3. Digit `3`. Remainder 1.
6. Stop and look. Step 5 began with the same remainder (1) as step 3. The same remainder produces the same digit and the same next remainder. So every later step repeats step 3, and the digit 3 never stops.

This is an argument, not a guess from a few digits: the next step depends only on the current remainder, and the remainder has returned to a value it held before. A remainder when dividing by 3 can only be 0, 1 or 2, so a repeat must happen within three steps. In general, dividing a nonnegative integer by a positive integer `b` leaves an integer remainder from `0` to `b - 1`. For a negative fraction, carry out this procedure on its magnitude and restore its sign at the end. Either the remainder reaches 0 and the decimal terminates, or some nonzero remainder returns and the digits repeat from there on.

**In Python, line by line.** The snippet below does the long division exactly as the hand steps do. It uses plain Python only. The function expects a nonnegative integer numerator, a positive integer denominator, and a positive integer number of places. Two operators come from lesson 002: `//` gives the number of complete rounds, and `%` gives the remainder.

<!-- run:005-01 -->
```python
def long_division(numerator, denominator, places):
    whole = numerator // denominator
    remainder = numerator % denominator
    print(f"{numerator}/{denominator}: whole part {whole}, remainder {remainder}")
    digits = ""
    for place in range(1, places + 1):
        held = remainder * 10
        digit = held // denominator
        remainder = held % denominator
        digits = digits + str(digit)
        print(f"  place {place}: hold {held}, digit {digit}, remainder {remainder}")
        if remainder == 0:
            print("  remainder 0, so the decimal terminates")
            break
    print(f"  digits found: {whole}.{digits}")

long_division(3, 8, 6)
long_division(1, 3, 6)
long_division(1, 7, 8)
```
<!-- out:005-01 -->
```text
3/8: whole part 0, remainder 3
  place 1: hold 30, digit 3, remainder 6
  place 2: hold 60, digit 7, remainder 4
  place 3: hold 40, digit 5, remainder 0
  remainder 0, so the decimal terminates
  digits found: 0.375
1/3: whole part 0, remainder 1
  place 1: hold 10, digit 3, remainder 1
  place 2: hold 10, digit 3, remainder 1
  place 3: hold 10, digit 3, remainder 1
  place 4: hold 10, digit 3, remainder 1
  place 5: hold 10, digit 3, remainder 1
  place 6: hold 10, digit 3, remainder 1
  digits found: 0.333333
1/7: whole part 0, remainder 1
  place 1: hold 10, digit 1, remainder 3
  place 2: hold 30, digit 4, remainder 2
  place 3: hold 20, digit 2, remainder 6
  place 4: hold 60, digit 8, remainder 4
  place 5: hold 40, digit 5, remainder 5
  place 6: hold 50, digit 7, remainder 1
  place 7: hold 10, digit 1, remainder 3
  place 8: hold 30, digit 4, remainder 2
  digits found: 0.14285714
```

Line by line:

- `def long_division(numerator, denominator, places):` defines a **function**: a named block of instructions that runs when it is called. The three names in parentheses are its **parameters**; they receive the values given in the call. Say: "define long division of numerator, denominator and places". The indented lines below it are the body of the function. Nothing runs yet.
- `whole = numerator // denominator` computes the complete rounds and stores the result under the name `whole`. In Python a single `=` is **assignment**: it attaches the name on the left to the value on the right. Say: "whole gets numerator floor-divided by denominator", not "whole equals". For `3` and `8`, `whole` holds `0`.
- `remainder = numerator % denominator` stores what is left over. Say: "remainder gets numerator modulo denominator". For `3` and `8`, `remainder` holds `3`.
- `print(f"...")` prints a line. The `f` before the quotation mark makes an **f-string**: each `{name}` inside is replaced by the value of that name. Say: "print the formatted string".
- `digits = ""` starts with an empty piece of text. The found digits will be joined to it.
- `for place in range(1, places + 1):` is a **loop**. It runs the indented block once for each value of `place`: 1, 2, 3, up to `places`. `range(1, 7)` produces 1, 2, 3, 4, 5, 6; the end value 7 is not included. Say: "for place in the range from one up to but not including places plus one".
- `held = remainder * 10` is the exchange step: each leftover unit becomes ten of the next smaller place. On the first pass for `3/8`, `held` is `30`.
- `digit = held // denominator` is the number each share receives at this place. First pass: `30 // 8` is `3`.
- `remainder = held % denominator` **rebinds** the name `remainder` to the new leftover. First pass: `30 % 8` is `6`. The old value 3 is gone.
- `digits = digits + str(digit)` turns the digit into text with `str` and joins it to the end of `digits`. For text, `+` means "join".
- `if remainder == 0:` asks a question. A double `==` is **comparison**: "is remainder equal to zero?" When the answer is yes, the two indented lines run. `break` leaves the loop early.
- The last three lines **call** the function with three different sets of values. This is where the work happens.

Read the output for `1/3`: every place holds 10, gives digit 3 and leaves remainder 1. The line never changes, which is the repetition argued above. Read the output for `1/7`: the remainders go 3, 2, 6, 4, 5, 1, and at place 6 the remainder is back to 1, the value it started with. At places 7 and 8 the digits 1 and 4 begin again. The repeating block `142857` has six digits, the largest length possible for a divisor of 7, because only the six nonzero remainders 1 to 6 are available.

#### Idea 4: an approximation is not an equality, and rounding has rules

**Say it aloud.** Read `1/3 ≈ 0.333` as "one third is approximately equal to zero point three three three". Do not say "one third equals zero point three three three". Read `0.333...` as "zero point three repeating"; the three dots mean the pattern continues without end.

**How to think about it.** Ask "what is the size of the difference?" An approximation is useful only with some idea of its error. Here the error can be computed exactly: `1/3 - 333/1000`. Use the common denominator 3000: `1/3 = 1000/3000` and `333/1000 = 999/3000`. The difference is `1/3000`. It is small and it is not zero. Rounding is a rule that picks the nearest value with a chosen number of decimal places. The rule needs one more decision for a tie, a value exactly halfway between two candidates.

**By hand, every step.** Round `2.374` and `2.376` to two decimal places.

1. Two decimal places means the candidates are multiples of one hundredth. `2.374` lies between `2.37` and `2.38`. (Place value.)
2. The halfway point between the candidates is `2.375`. (Midpoint: `2.37` plus half of one hundredth, and half of one hundredth is five thousandths.)
3. `2.374 < 2.375`, so `2.374` is nearer to `2.37`. It rounds to `2.37`. (Compare the thousandths digit: 4 is less than 5.)
4. `2.376 > 2.375`, so `2.376` is nearer to `2.38`. It rounds to `2.38`. (The thousandths digit 6 is greater than 5.)
5. `2.375` itself is a tie: it is five thousandths from both candidates. A convention must decide. "Round half up" gives `2.38`. "Round half to even" picks the candidate whose last digit is even, also `2.38` here, but for `2.365` it gives `2.36` while "round half up" gives `2.37`.

Check by a different route: distances. `2.374 - 2.37 = 0.004` and `2.38 - 2.374 = 0.006`; the first is smaller, so `2.37` is nearer.

**In Python, line by line.** This snippet uses three tools. `Fraction` (lesson 004) is exact. A **float** is Python's built-in decimal-point number, such as `0.75`. It is stored in **binary**, or base two: each place is worth twice the place to its right, and each digit is 0 or 1. One such digit is a **bit**. After the binary point the places are halves, quarters and eighths, instead of tenths, hundredths and thousandths. Floats have a fixed number of bits, so many decimals are stored as the nearest available value and not exactly. `Decimal` from the standard library stores decimal digits exactly and lets you name the rounding rule.

<!-- run:005-02 -->
```python
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from fractions import Fraction

print(Fraction(2375, 1000))
print(Fraction("2.375"))
print(float(Fraction(19, 8)))
print(Fraction(1, 3) - Fraction(333, 1000))
print(Fraction(1, 3) == Fraction(333, 1000))

print(round(2.374, 2), round(2.376, 2))
print(round(0.5), round(1.5), round(2.5), round(3.5))
print(round(2.675, 2))
print(Decimal(2.675))

cent = Decimal("0.01")
print(Decimal("2.675").quantize(cent, rounding=ROUND_HALF_UP))
print(Decimal("2.675").quantize(cent, rounding=ROUND_HALF_EVEN))
print(Decimal("2.665").quantize(cent, rounding=ROUND_HALF_UP))
print(Decimal("2.665").quantize(cent, rounding=ROUND_HALF_EVEN))
```
<!-- out:005-02 -->
```text
19/8
19/8
2.375
1/3000
False
2.37 2.38
0 2 2 4
2.67
2.67499999999999982236431605997495353221893310546875
2.68
2.68
2.67
2.66
```

Line by line:

- The two `import` lines make names from Python's standard library available. Say: "from decimal import Decimal, round half even, round half up".
- `Fraction(2375, 1000)` builds the fraction and simplifies it at once. The output `19/8` matches the hand result.
- `Fraction("2.375")` builds the same fraction from text. The quotation marks matter: the text `"2.375"` is read digit by digit, so no float is involved.
- `float(Fraction(19, 8))` converts to a float and prints `2.375`. Eighths can be stored exactly in binary, so nothing is lost here.
- `Fraction(1, 3) - Fraction(333, 1000)` prints `1/3000`: the exact error of the three-digit approximation. The next line prints `False`: the two are not equal.
- `round(2.374, 2)` is Python's built-in rounding to two decimal places. The output matches the hand steps.
- `round(0.5), round(1.5), round(2.5), round(3.5)` prints `0 2 2 4`. Python's `round` sends an exact tie to the even neighbour. A reader who expects "half always goes up" would predict `1 2 3 4`.
- `round(2.675, 2)` prints `2.67`, not `2.68`. This is not the tie rule. The next line shows why: `Decimal(2.675)` prints the exact value that the float stores, and it is `2.67499999999999982236431605997495353221893310546875`, slightly below the tie. The float was never a tie. Python's documentation describes this exact example.
- `cent = Decimal("0.01")` binds `cent` to an exact hundredth. Its two decimal places specify the rounding precision.
- The dot in `.quantize(...)` calls a **method**, an operation attached to the decimal before the dot. `rounding=ROUND_HALF_UP` is a **keyword argument**: it supplies the value `ROUND_HALF_UP` to the input named `rounding`; it does not assign a new variable. Say: "call quantize on this decimal, using cent and the half-up rounding rule".
- `Decimal("2.675").quantize(cent, rounding=ROUND_HALF_UP)` rounds the exact decimal `2.675` to the same number of places as `cent` (two) with the named rule. Half up gives `2.68`. Half even also gives `2.68`, because 8 is even.
- For `2.665` the two rules differ: half up gives `2.67`; half even gives `2.66`.

**Common mistake.** Writing `1/3 = 0.333` and then calculating with `0.333` as if it were exact. The error is `1/3000` per use, and it grows when multiplied: three thirds should be one whole, but `3 × 0.333 = 0.999`. Notice the mistake by multiplying back: if the product does not return the original number, a rounded value was treated as exact. The repair is to keep the fraction `1/3` through the calculation and round once at the end, and to write `≈` whenever a rounded value appears. A second mistake is to assume the rounding rule: `round(2.5)` is `2` in Python, as the run above shows. When ties can occur and matter, state the rule in your report.

**Why a researcher cares.** A reported metric may be rounded. A **percentage point** measures the difference between percentages: 75 percent minus 74 percent is one percentage point. Rounding an accuracy to the nearest tenth of a percent changes it by at most 0.05 percentage points. Two accuracies that print the same can differ by as much as 0.1 percentage points, depending on the tie rule. Yet smaller differences can remain visible: 75.04 percent and 75.06 percent differ by 0.02 percentage points and round to 75.0 and 75.1 percent. The relative-change section below develops this distinction further. A **model weight** is an adjustable number inside a model; training changes these numbers. Here we consider weights stored as floats. The gap between a decimal you type and the value that is stored is real: the main tutorial's [Chapter 40, section 40.1](../../../tutorial/40_numerics_and_mixed_precision.md) studies how a float is stored and section 40.2 studies where rounding loses information. A **loss** is the numerical score that training tries to reduce. A researcher who treats its printed, rounded value as exact can mistake a difference in display precision for a difference between runs. Model weights are distinct from the weights used later to say how much each group counts in an average.

## Ratios and proportions

A **ratio** compares two quantities by division. If there are three red examples for every two blue examples, the red to blue ratio is `3:2`. There are five parts in total, so the red fraction of all examples is `3/5`, not `3/2`. The denominator changes when you compare red with blue versus red with the total.

A **proportion** states that two ratios are equal. If three objects cost twelve units of currency at a constant price per object, then `12/3 = 4` currency units per object. Five objects cost `5 × 4 = 20`. The assumption of constant unit price is part of the reasoning. A fixed fee or volume discount would invalidate direct proportional scaling.

### Step by step: ratios and proportions

#### Idea 1: a ratio compares part with part; a fraction of the total compares part with whole

**Say it aloud.** Read `3:2` as "three to two". By meaning: "for every three red examples there are two blue examples." Read `3/5` as "three fifths"; by meaning, "three of every five examples are red." Do not read the ratio `3:2` as "three halves of the examples are red". Three halves is more than one whole, and no part of a collection can be more than the whole collection.

**How to think about it.**

1. *What kind of object is this?* A ratio is a comparison of two quantities by division. It is a pair of numbers that can be scaled together: `3:2`, `6:4` and `30:20` describe the same comparison.
2. *What is being compared with what?* Red with blue (part with part), or red with everything (part with whole)? Name both things before you write a number.
3. *What is the denominator?* For "red to blue" it is the blue count. For "red share of all" it is the total count, red plus blue.
4. *What is fixed and what varies?* The ratio fixes the relative sizes. It does not fix the actual counts: 3 red and 2 blue, or 300 red and 200 blue, both have ratio `3:2`.
5. *What would break it?* A ratio with a zero second term (for example `3:0`) cannot be turned into the division `3/0`. The share of the total still works: `3/(3+0) = 1`.
6. *What is it not saying?* `3:2` does not say there are five examples. It says the collection can be cut into five equal parts, three red and two blue.

**By hand, every step.** A dataset has red and blue examples in the ratio `3:2`, and 40 examples in total. Find each count.

1. Add the ratio terms to count the equal parts in the whole: `3 + 2 = 5` parts. (Part plus part equals whole.)
2. Find the size of one part: `40 ÷ 5 = 8` examples per part. (Equal sharing.)
3. Red has 3 parts: `3 × 8 = 24` examples. (Equal groups.)
4. Blue has 2 parts: `2 × 8 = 16` examples. (Equal groups.)
5. The red share of the total is `24/40`. Divide numerator and denominator by 8: `3/5`. (Equivalent fractions.)

Check by a different route. The counts must add to the total: `24 + 16 = 40`. The counts must keep the ratio: `24/16`; divide both by 8 to get `3/2`. Both checks agree.

**Picture.** Look first at the bar: five equal parts, three hatched with diagonal lines and labelled red, two dotted and labelled blue. The arrows above the bar count the two kinds separately; that comparison is the ratio `3:2`. The arrow below the bar spans all five parts; comparing the red parts with that whole gives the fraction `3/5`. Conclude that the picture is the same and only the comparison base changes: 2 for the ratio, 5 for the share.

![A bar of five equal parts, three labelled red and two labelled blue, with the ratio 3 to 2 and the shares three fifths and two fifths marked](../../figures/005_ratio_bar.png)

#### Idea 2: a proportion says two ratios are equal, and it needs an assumption

**Say it aloud.** Read `12/3 = 4` with its units: "twelve currency units divided by three objects equals four currency units per object". Read `12/3 = 20/5` as "twelve is to three as twenty is to five". By meaning: "the price per object is the same in both purchases."

**How to think about it.** A proportion is a statement, and it can be true or false. Ask "what stays constant?" Here it is the price per object. Then ask "is that constancy a fact or an assumption?" The original text says it is an assumption. When the constant quantity really is constant, any amount can be scaled: find the amount for one unit, then multiply.

**By hand, every step.** Three objects cost 12 currency units at a constant price per object. Find the cost of five objects.

1. Find the cost of one object: `12 ÷ 3 = 4` currency units per object. (Definition of a unit rate: divide the amount by the count.)
2. Multiply by the new count: `5 × 4 = 20` currency units. (Equal groups: five objects at 4 each.)

Check by a different route: scale the whole purchase. Going from 3 objects to 5 objects multiplies the count by `5/3`. Multiply the cost by the same factor: `12 × 5/3 = 60/3 = 20`. The check agrees.

Now drop the assumption and watch the reasoning fail. Suppose the seller charges a fixed fee of 3 currency units per order plus 3 currency units per object.

1. Three objects cost `3 + 3 × 3 = 3 + 9 = 12`. This matches the observed price.
2. Five objects cost `3 + 5 × 3 = 3 + 15 = 18`, not 20.
3. The "price per object" is `12/3 = 4` for the first order and `18/5 = 3.6` for the second. It is not constant, so no proportion holds.

One observation (three objects cost 12) cannot tell the two pricing rules apart. The proportion needs the stated assumption, or a second observation that tests it.

**In Python, line by line.**

<!-- run:005-03 -->
```python
from fractions import Fraction

red, blue = 3, 2
total_parts = red + blue
examples = 40
per_part = Fraction(examples, total_parts)
print("one part:", per_part)
print("red count:", red * per_part, " blue count:", blue * per_part)
print("red to blue:", Fraction(red, blue), " red share:", Fraction(red, total_parts))
print("is 3/2 a possible share of a whole?", Fraction(red, blue) <= 1)

unit_price = Fraction(12, 3)
print("constant price, 5 objects:", 5 * unit_price)

def fee_price(count):
    return 3 + 3 * count

print("fixed fee, 3 objects:", fee_price(3))
print("fixed fee, 5 objects:", fee_price(5))
print("price per object:", Fraction(fee_price(3), 3), "then", Fraction(fee_price(5), 5))
```
<!-- out:005-03 -->
```text
one part: 8
red count: 24  blue count: 16
red to blue: 3/2  red share: 3/5
is 3/2 a possible share of a whole? False
constant price, 5 objects: 20
fixed fee, 3 objects: 12
fixed fee, 5 objects: 18
price per object: 4 then 18/5
```

Line by line:

- `red, blue = 3, 2` assigns two names in one line: `red` holds 3 and `blue` holds 2. Say: "red and blue get three and two".
- `total_parts = red + blue` holds 5: the number of equal parts in the whole.
- `per_part = Fraction(examples, total_parts)` holds `Fraction(40, 5)`, which simplifies to 8.
- The next `print` shows the counts 24 and 16. `print` with several values separated by commas prints them on one line with spaces between.
- `Fraction(red, blue)` is the ratio as a quotient, `3/2`. `Fraction(red, total_parts)` is the share, `3/5`. They are different numbers because the denominators are different quantities.
- `Fraction(red, blue) <= 1` asks "is three halves at most one?" and prints `False`. A share of a whole is never more than 1, so `3/2` cannot be a share.
- `unit_price = Fraction(12, 3)` holds 4, and `5 * unit_price` prints 20.
- `def fee_price(count):` defines the fixed-fee rule. `return 3 + 3 * count` hands the computed value back to the place that called the function.
- The last three prints show 12, 18, and the two different prices per object, `4` and `18/5`.

**Common mistake.** Using the part-to-part ratio as if it were the share: saying "the dataset is `3/2` red", or computing the red count as `3/2 × 40 = 60`, which is more than the 40 examples that exist. Notice it by checking that a share is between 0 and 1 and that the parts add to the whole. The repair is to add the ratio terms first: the share is `3/(3 + 2)`.

## Percentages

**Percent** means per hundred. Thus `25% = 25/100 = 1/4 = 0.25`. To convert a proportion to a percentage, multiply by 100. To find 25 percent of 80, multiply `0.25 × 80 = 20`.

If 18 out of 24 questions are answered correctly, the observed accuracy is `18/24 = 3/4 = 0.75`, or 75 percent. Always state the denominator and how the questions were selected. A percentage alone does not reveal sample size, uncertainty, or representativeness.

### Step by step: percentages

**A correction to the text above.** "To convert a proportion to a percentage" uses a second meaning of **proportion**: a share, the part divided by its whole. It means a number here, not the statement that two ratios are equal from the preceding section. For example, the share `1/4 = 0.25` becomes `0.25 × 100 = 25`, written `25%`.

**Say it aloud.** Read `25%` as "twenty-five percent". By meaning: "twenty-five per hundred", or "twenty-five hundredths". Read `25% = 25/100 = 1/4 = 0.25` as "twenty-five percent equals twenty-five hundredths, equals one quarter, equals zero point two five". Read `18/24` in this setting as "eighteen out of twenty-four". When you report a percentage, say the base aloud: "seventy-five percent of the twenty-four questions", not "seventy-five percent".

**How to think about it.**

1. *What kind of object is this?* A percentage is a number written with the denominator 100 hidden inside the `%` sign. `75%` and `0.75` and `3/4` are three spellings of one number.
2. *Percent of what?* A percentage is always a share of some base quantity. The base is the denominator of the fraction it came from. Without the base, a percentage cannot be turned back into a count.
3. *What are its units?* A share of a whole has no unit: questions divided by questions leaves a pure number. The `%` sign is a scale (hundredths), not a unit of measurement.
4. *What is fixed and what varies?* The same percentage can come from very different counts: `3/4`, `18/24` and `750/1000` are all 75 percent. The count of observations is lost when only the percentage is reported.
5. *What would break it?* A base of zero: "what percent of zero questions were correct" asks for a division by zero and has no answer.
6. *What is it not saying?* "75 percent accuracy" does not say how many questions there were, how they were chosen, or how much the number would move with a different sample.

There are three percentage problems, and each one is the same equation `part = rate × base` with a different unknown.

**By hand, every step.** Problem type 1, find the rate: 18 of 24 questions are correct. What percent is that?

1. Write the share as a fraction, part over base: `18/24`. (Definition of a share.)
2. Simplify. 6 divides both: `18 ÷ 6 = 3` and `24 ÷ 6 = 4`. So `18/24 = 3/4`. (Equivalent fractions.)
3. Reach the denominator 100. `4 × 25 = 100`, so multiply numerator and denominator by 25: `3 × 25 = 75`. So `3/4 = 75/100`. (Equivalent fractions.)
4. Read hundredths as percent: `75/100 = 75%`. (Definition of percent.)

Check by a different route: `75% of 24` should return the part. `0.75 × 24 = 3/4 × 24 = 72/4 = 18`. The check agrees.

Problem type 2, find the part: what is 25 percent of 80?

1. Write the percentage as a fraction: `25% = 25/100`. (Definition of percent.)
2. Multiply by the base: `25/100 × 80 = (25 × 80)/100 = 2000/100`. (Fraction times whole number, lesson 004.)
3. Divide: `2000 ÷ 100 = 20`. (Division.)

Check by a different route: `25/100` simplifies to `1/4`, and one quarter of 80 is `80 ÷ 4 = 20`. The check agrees.

Problem type 3, find the base: 20 is 25 percent of what number?

1. Write the equation `part = rate × base` with the known values: `20 = 0.25 × base`.
2. Divide both sides by the nonzero number 0.25: `base = 20 ÷ 0.25`. (Division undoes multiplication.)
3. Dividing by `1/4` is multiplying by its reciprocal 4 (lesson 004): `base = 20 × 4 = 80`.

Check: `25% of 80 = 20`, from problem type 2. The check agrees.

The general rule, in symbols: to turn a share `p` into a percentage, multiply by 100 and write `%`. To turn a percentage back into a share, divide by 100.

**In Python, line by line.**

<!-- run:005-04 -->
```python
from fractions import Fraction

correct, total = 18, 24
share = Fraction(correct, total)
print("share:", share)
print("percent:", share * 100)
print("as a float:", float(share))
print(f"formatted: {float(share):.1%}")

for part, base in [(3, 4), (18, 24), (750, 1000)]:
    print(f"{part} of {base} is {Fraction(part, base) * 100} percent")

rate = Fraction(25, 100)
print("25 percent of 80:", rate * 80)
print("20 is 25 percent of:", 20 / rate)
```
<!-- out:005-04 -->
```text
share: 3/4
percent: 75
as a float: 0.75
formatted: 75.0%
3 of 4 is 75 percent
18 of 24 is 75 percent
750 of 1000 is 75 percent
25 percent of 80: 20
20 is 25 percent of: 80
```

Line by line:

- `share = Fraction(correct, total)` holds the exact share `3/4`. Python simplifies `18/24` when it builds the fraction.
- `share * 100` prints `75`. This is the number in front of the percent sign.
- `float(share)` prints `0.75`, the decimal spelling.
- `f"{float(share):.1%}"` uses a **format specification** after the colon. `.1%` means "multiply by 100, show one digit after the point, and add a percent sign". Say: "format the share as a percentage with one decimal place".
- `for part, base in [(3, 4), (18, 24), (750, 1000)]:` loops over a **list** of three pairs. The square brackets make the list; each `(part, base)` in parentheses is a pair. On each pass, `part` and `base` take the two values of the next pair. All three lines print 75 percent: the percentage does not show the sample size.
- `rate * 80` prints 20 (problem type 2). `20 / rate` prints 80 (problem type 3). Dividing a whole number by a `Fraction` gives an exact `Fraction`.

**Picture.** Look at the left panel first: 24 squares, 18 of them hatched. That is the raw observation, 18 correct of 24. The right panel rescales the same share to a grid of exactly 100 squares; 75 are hatched. Hatching marks the correct answers in both panels, so the picture does not depend on colour. Conclude that "percent" answers the question "if there had been exactly one hundred, how many would it be?" and that the right panel alone cannot tell you there were only 24 questions.

![Left, 24 squares with 18 hatched; right, a ten by ten grid with 75 squares hatched, showing that 18 of 24 is 75 percent](../../figures/005_percent_grid.png)

**Before the moving picture.** First finish the next two sections, "Relative change and percentage points" and "Arithmetic means and weights". Then return to the hand questions in the paragraph below before opening the page. Those sections teach which baseline to divide by and how to pool batch counts.

**Moving picture.** [Percent, percentage points, and weighted means](../../viz/pages/005_percent_points_and_weighted_mean.html) It fills 75 of 100 cells for 18 correct out of 24, then compares a rise from 60% to 75%. Bars with widths 32, 32 and 6 show why the pooled accuracy can differ from the mean of batch accuracies, and why equal accuracies make them agree. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, sliders for the shaded percentage and the after accuracy, a switch for equal batch accuracies, 2 questions to answer before you look, and a Python program that prints the same numbers. By hand first, compute the percentage-point gap and the relative increase from 60% to 75%, then pool 24, 24 and 0 correct answers across batches of 32, 32 and 6.

**Common mistake.** Treating two percentages as if they had the same base. A value rises by 25 percent and then falls by 25 percent. The wrong move is to say it returns to the start.

In the program below, `start` names the starting value, `up` the value after the rise, and `down` the value after the following fall. **Relative change** means the change divided by the starting value. For the whole journey, use `(down - start)/start`. To undo only the rise, the fall starts at `up`, so divide the amount to remove, `up - start`, by `up`. The next section develops this rule. The factors `1 + 25/100` and `1 - 25/100` mean keep the whole current value and add or remove one quarter of that same value. Predict the last two results, then run it:

<!-- run:005-05 -->
```python
from fractions import Fraction

start = Fraction(100)
up = start * (1 + Fraction(25, 100))
down = up * (1 - Fraction(25, 100))
print("start:", start)
print("after +25 percent:", up)
print("after -25 percent:", down, "=", float(down))
print("net change:", (down - start) / start)
print("fall needed to return:", (up - start) / up)
```
<!-- out:005-05 -->
```text
start: 100
after +25 percent: 125
after -25 percent: 375/4 = 93.75
net change: -1/16
fall needed to return: 1/5
```

The rise is 25 percent of 100, which is 25. The fall is 25 percent of 125, which is 31.25. The bases differ, so the amounts differ, and the value ends at `375/4 = 93.75`, a net change of `-1/16`, or minus 6.25 percent. The last line shows that the fall needed to undo a 25 percent rise is `1/5`, 20 percent, because the fall is measured against the larger value. Notice this mistake by asking of every percentage "percent of what?" The repair is to convert each percentage to an amount using its own base before combining.

**Why a researcher cares.** Accuracy is a percentage: correct answers divided by questions asked. The main tutorial's [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) is titled "What are we measuring, and how uncertain is it?", and it treats an evaluation as one configured system observed on one set of items. The percentage is the estimate; its uncertainty depends on both the number of items and how they were sampled. Independent sampling means that knowing one selected item does not change how likely another item is to be selected. With independent items sampled in the same way, 75 percent on 24 questions and 75 percent on 24,000 questions have different uncertainty. Repeating the same questions does not supply the same evidence as adding independent ones. When a paper gives a percentage without its denominator and sampling method, the reader cannot judge whether a one-point difference between two models means anything.

## Relative change and percentage points

Suppose accuracy rises from 60 percent to 75 percent. The difference is fifteen **percentage points**. The relative increase uses the original accuracy as the denominator:

```text
relative increase = (new - old)/old = (0.75 - 0.60)/0.60 = 0.25
```

That is a 25 percent relative increase. These are two valid descriptions of different quantities. Do not describe the fifteen percentage point difference as a fifteen percent relative increase.

For a processing time that falls from 80 seconds to 60 seconds, the relative change is `(60 - 80)/80 = -0.25`, a 25 percent reduction. The **speedup factor** for the same work is `80/60 = 4/3`, approximately 1.333. Throughput has increased by approximately 33.3 percent. Time reduction and throughput increase use different denominators and need not have equal percentages.

Relative change from a zero baseline is undefined by this formula because it divides by zero. Report the absolute change or choose a justified alternative. Negative baselines require especially careful interpretation; the arithmetic may be defined without the phrase “percent improvement” being useful.

### Step by step: relative change and percentage points

#### Idea 1: two ways to compare an old value with a new value

**Say it aloud.** Read `(new - old)/old` symbol by symbol as "the quantity new minus old, divided by old". Say "the quantity" so the listener hears the parentheses: the subtraction happens first. By meaning: "the change, measured in units of the starting value." Read `(0.75 - 0.60)/0.60 = 0.25` as "the quantity zero point seven five minus zero point six zero, divided by zero point six zero, equals zero point two five". Say "fifteen percentage points" for `75% - 60%`. Do not say "fifteen percent" for that subtraction. "Percent" after a change means the change was divided by a base; "percentage points" means two percentages were subtracted and nothing was divided.

**How to think about it.**

1. *What question is being asked?* "How far apart are they?" is answered by subtracting: `new - old`. This is the **absolute change**. "How large is the change compared with where it started?" is answered by dividing the change by the start: `(new - old)/old`. This is the **relative change**.
2. *What are the units?* The absolute change keeps the unit of the values. For two accuracies in percent, that unit is percentage points. The relative change divides like by like, so it has no unit, and it is usually written as a percentage.
3. *Which value is the base?* The old value. The base is the denominator. Dividing by the new value answers a different question.
4. *What is fixed and what varies?* The two measurements are fixed. The description varies with the base chosen.
5. *What would break it?* An old value of zero: the relative change would divide by zero. An old value that is negative: the arithmetic works, but the sign of the result flips and "percent increase" stops meaning what a listener expects.
6. *What is it not saying?* A relative change does not reveal the size of the values. "A 25 percent relative increase" is true for 60 to 75 and for 0.4 to 0.5.

**By hand, every step.** Accuracy rises from 60 percent to 75 percent.

1. Absolute change: `75 - 60 = 15`. Both numbers are percentages of the same set of questions, so the result is 15 percentage points. (Subtraction of like quantities.)
2. Write the relative change with exact fractions: `(75/100 - 60/100) / (60/100)`. (Definition of relative change; percent means hundredths.)
3. Subtract in the numerator. The denominators are equal, so subtract the numerators: `75/100 - 60/100 = 15/100`. (Subtraction with a common denominator, lesson 004.)
4. Divide by `60/100` by multiplying by its reciprocal `100/60`: `15/100 × 100/60`. (Division by a fraction, lesson 004.)
5. Cancel the common factor 100: `15/60`. (Cancelling a common nonzero factor.)
6. Simplify. 15 divides both: `15 ÷ 15 = 1` and `60 ÷ 15 = 4`. The relative change is `1/4`. (Equivalent fractions.)
7. Write as a percentage: `1/4 = 25/100 = 25%`. A 25 percent relative increase.

Check by a different route: grow the old value by one quarter and see whether the new value appears. One quarter of 60 is 15, and `60 + 15 = 75`. The check agrees.

Now measure the same improvement from the side of the errors. An accuracy of 60 percent means an error rate of `100 - 60 = 40` percent. An accuracy of 75 percent means an error rate of `100 - 75 = 25` percent.

1. Absolute change in error: `25 - 40 = -15` percentage points. (Subtraction; the negative sign means a decrease.)
2. Relative change in error: `-15/40`. (Definition, with the old error rate 40 as the base.)
3. Simplify. 5 divides both: `-3/8`. (Equivalent fractions.)
4. As a decimal, `3/8 = 0.375` (from the long division earlier in this lesson), so the relative change is `-37.5%`: a 37.5 percent relative error reduction.

The same pair of experiments now has three true descriptions: "15 percentage points more accuracy", "25 percent relative increase in accuracy" and "37.5 percent relative reduction in error". None is wrong. They divide the same gap of 15 by different bases: by nothing, by 60 and by 40.

**Picture.** Look first at the two bars. Each bar is 100 percent of the questions, split into a dotted lower part (correct) and a cross-hatched upper part (wrong). The arrow between the dashed lines is the gap between the old and the new accuracy; its length is 15 on the vertical axis, read in percentage points. The first line gives the accuracy change in points. The second divides that change by the old accuracy (60). The third divides the error change, which has the opposite sign, by the old error (40). Its −37.5 percent relative change means a 37.5 percent error reduction. Conclude that a "percent improvement" has no meaning until the base is named.

![Two stacked bars for old and new results, split into correct and wrong, with the 15 point gap described three ways](../../figures/005_change_two_ways.png)

#### Idea 2: time, speedup and throughput

**Say it aloud.** Read `80/60 = 4/3` as "eighty divided by sixty equals four thirds". By meaning, with units: "eighty seconds divided by sixty seconds; the work that took eighty seconds now takes sixty, a speedup factor of four thirds." A **factor** here is a number you multiply by. Say "one point three three times as fast", not "one point three three percent faster".

**How to think about it.** There are two quantities, and one is the reciprocal of the other. Time for a fixed job is measured in seconds per job. **Throughput** is the amount of work done per unit of time, here jobs per second. If the time is multiplied by a factor, the throughput is divided by that factor. So a time reduction and a throughput increase are different percentages of different bases, and both are correct.

**By hand, every step.** The same work takes 80 seconds before a change and 60 seconds after.

1. Relative change in time: `(60 - 80)/80`. (Definition; the old time is the base.)
2. Subtract: `60 - 80 = -20`. So the relative change is `-20/80`. (Signed subtraction, lesson 003.)
3. Simplify. 20 divides both: `-1/4`. That is `-25%`: a 25 percent reduction in time.
4. Speedup factor: old time divided by new time, `80/60`. (Definition of speedup for the same work.) Simplify by 20: `4/3`.
5. Old throughput: 1 job per 80 seconds, `1/80` job per second. New throughput: `1/60` job per second. (Definition of a rate.)
6. Ratio of new to old throughput: `(1/60) ÷ (1/80) = 1/60 × 80/1 = 80/60 = 4/3`. (Division by a fraction.) The throughput ratio equals the speedup factor.
7. Start from the actual throughputs: `(1/60 - 1/80) ÷ (1/80)`. (Definition of relative change.)
8. Divide each term by the old throughput: `(1/60) ÷ (1/80) - (1/80) ÷ (1/80)`. (Distributive law for division by a nonzero number.)
9. Use step 6 for the first quotient and divide a nonzero number by itself for the second: `4/3 - 1 = 1/3`. The increase is approximately 33.3 percent, rounded to one decimal place.

In symbols, for `old ≠ 0`, `(new - old)/old = new/old - old/old = new/old - 1`. This is why the code subtracts one from a ratio. Check with a common denominator: `(1/60 - 1/80) ÷ (1/80) = (4/240 - 3/240) ÷ (3/240) = (1/240) × (240/3) = 1/3`.

Check by a different route: undo it. The new time should be the old time divided by the speedup: `80 ÷ (4/3) = 80 × 3/4 = 240/4 = 60`. The check agrees.

A 25 percent cut in time is approximately a 33.3 percent rise in throughput, rounded to one decimal place. For a fixed positive amount of work and a positive starting time, let `r` be the fraction of time removed, with `0 ≤ r < 1`. The new time is the old time multiplied by `1 - r`, so throughput is multiplied by `1/(1 - r)`. With `r = 1/4`, the factor is `1/(3/4) = 4/3`. At `r = 1` the new time is zero and the rate would divide by zero; `r > 1` would give negative time. If the amount of work changes too, this time ratio alone does not give the throughput ratio.

**In Python, line by line.**

<!-- run:005-06 -->
```python
from fractions import Fraction

def relative_change(old, new):
    return (Fraction(new) - Fraction(old)) / Fraction(old)

print("accuracy 60 -> 75, points:", 75 - 60)
print("accuracy 60 -> 75, relative:", relative_change(60, 75))
print("error 40 -> 25, relative:", relative_change(40, 25))
print("time 80 -> 60, relative:", relative_change(80, 60))
speedup = Fraction(80, 60)
print("speedup factor:", speedup, "≈", round(float(speedup), 3))
print("throughput, relative:", speedup - 1)
print("wrong base (divide by new):", Fraction(75 - 60, 75))

try:
    relative_change(0, 5)
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:005-06 -->
```text
accuracy 60 -> 75, points: 15
accuracy 60 -> 75, relative: 1/4
error 40 -> 25, relative: -3/8
time 80 -> 60, relative: -1/4
speedup factor: 4/3 ≈ 1.333
throughput, relative: 1/3
wrong base (divide by new): 1/5
ZeroDivisionError: Fraction(1, 0)
```

Line by line:

- `def relative_change(old, new):` defines the formula once so it can be reused. The body turns each input into a `Fraction` first. The integer inputs here give exact fractions; a float input would preserve that stored float, not necessarily the decimal value you intended.
- `return (Fraction(new) - Fraction(old)) / Fraction(old)` is the formula. The parentheses in the code are the parentheses in the mathematics: subtract first, then divide.
- The first four prints give `15`, `1/4`, `-3/8` and `-1/4`: the hand results.
- `speedup = Fraction(80, 60)` holds `4/3`. `round(float(speedup), 3)` shows the decimal approximation `1.333`.
- `speedup - 1` prints `1/3`: the relative throughput increase.
- `Fraction(75 - 60, 75)` divides the change by the new value. It prints `1/5`, 20 percent: a real number that answers a different question ("what share of the new value is the gain?").
- `try:` starts a block that Python attempts. `relative_change(0, 5)` divides by zero, and Python raises an **exception**, a signal that an operation could not be done. `except ZeroDivisionError as e:` catches that kind of exception and names it `e`. The print shows the kind of error and its message. Without `try` and `except`, the program would stop there with an error.

**Common mistake.** Reporting the subtraction with the word "percent": "accuracy improved by 15 percent" for a move from 60 percent to 75 percent. A listener hears a relative change and computes `60 × 1.15 = 69`, which is not the result. Notice the mistake by asking "was anything divided?" If two percentages were only subtracted, the word is "percentage points". The repair is to write "15 percentage points (from 60 percent to 75 percent)" and, when a relative figure is wanted, to give the base: "a 25 percent relative increase over 60 percent". A second version of the mistake is dividing by the new value: the run above shows `1/5` in place of `1/4`.

**Why a researcher cares.** Papers describe one result in whichever of these forms looks strongest. "Reduces error by 37.5 percent" and "improves accuracy by 15 points" can be the same experiment, as the calculation above shows. When accuracy is already high the forms diverge sharply: from 98 percent to 99 percent is 1 percentage point, about a 1 percent relative increase in accuracy, and a 50 percent relative reduction in error. To compare two papers you must convert both to the same form, and that needs the raw old and new values. The main tutorial states uncertainty in this vocabulary too: the "Check yourself" list at the end of [Chapter 42](../../../tutorial/42_evaluation.md) says that, under independent-item sampling, a 100-question result near 50 percent accuracy has an estimated standard error of "about five percentage points" (a standard error measures how much an estimate would move from one sample of questions to another; later statistics lessons define it). Question count alone does not establish that assumption. Speed claims have the same trap: "25 percent less time" and "about 33.3 percent more throughput" describe the same change for fixed work.

## Arithmetic means and weights

The **arithmetic mean** of n values is their sum divided by n, where n is a positive integer. The mean of an empty collection is undefined by this formula. For 4, 6, and 8, the mean is `(4 + 6 + 8)/3 = 6`. It preserves the total: replacing each value by six keeps the sum at eighteen.

When groups differ in size, averaging their rates equally does not generally give the pooled rate. Suppose group A has 9 correct out of 10, and group B has 30 correct out of 100. Their accuracies are 90 percent and 30 percent. The equal group average is `(0.90 + 0.30)/2 = 0.60`. The pooled record accuracy is:

```text
(9 + 30)/(10 + 100) = 39/110 ≈ 0.354545
```

This is also a **weighted mean** of group accuracies, using group sizes as weights:

```text
(10 × 0.90 + 100 × 0.30)/(10 + 100) = 39/110
```

In general, for values `x_i` and nonnegative weights `w_i` with positive total weight, the weighted mean is `Σ(w_i x_i)/Σw_i`. The sum symbol means to add each indexed term; [the notation guide](../../references/NOTATION.md) expands an example. Equal weighting is appropriate if the question gives each group equal importance. Record weighting is appropriate if the question gives each record equal importance. State the estimand, the quantity you intend to measure.

### Step by step: arithmetic means and weights

#### Idea 1: the arithmetic mean is the equal-share value

**Say it aloud.** Read `(4 + 6 + 8)/3 = 6` as "the quantity four plus six plus eight, divided by three, equals six". By meaning: "if the total of eighteen were shared equally among the three places, each place would hold six." "Mean" and "average" name the same thing in this lesson. Say "the mean of the values", not "the middle value": the middle value in sorted order is a different statistic.

**How to think about it.**

1. *What kind of object is this?* One number that summarises a list of numbers.
2. *What does it preserve?* The total. Replacing every value by the mean keeps the sum the same. That is the defining property.
3. *What are the inputs?* A list with at least one value. An empty list has `n = 0`, and the formula would divide by zero.
4. *What are the units?* The same as the values.
5. *What is it not saying?* The mean need not be one of the values, and it says nothing about how spread out they are. The lists `6, 6, 6` and `0, 6, 12` have the same mean.

**By hand, every step.** Mean of 4, 6 and 8.

1. Add the values: `4 + 6 = 10`, then `10 + 8 = 18`. (Addition.)
2. Count the values: `n = 3`. (Counting.)
3. Divide the sum by the count: `18 ÷ 3 = 6`. (Definition of the arithmetic mean.)

Check by a different route: the distances above and below the mean must cancel. `4 - 6 = -2`, `6 - 6 = 0`, `8 - 6 = 2`, and `-2 + 0 + 2 = 0`. The check agrees.

#### Idea 2: the pooled rate and the weighted mean

**Say it aloud.** Read `(9 + 30)/(10 + 100) = 39/110` as "the quantity nine plus thirty, divided by the quantity ten plus one hundred, equals thirty-nine over one hundred ten". By meaning: "all the correct answers divided by all the questions." Read `Σ(w_i x_i)/Σw_i` symbol by symbol as "the sum over i of w sub i times x sub i, divided by the sum over i of w sub i". By meaning: "multiply each value by its weight, add the products, and divide by the total weight." `Σ` is the capital Greek letter sigma and means "add up every term"; `x_i` is "x sub i", the value with label `i`; `w_i` is its weight.

**How to think about it.**

1. *What is being averaged over?* This is the first question, before any arithmetic. Records (every question counts once), or groups (every group counts once)? The answer is the choice of weights.
2. *What kind of object is a weight?* A nonnegative number that says how much one value counts. Only the relative sizes of the weights matter: weights `10, 100` and weights `1, 10` give the same weighted mean, because the common factor cancels in the division.
3. *What is the smallest example?* Equal weights. With `w_i = 1` for every `i`, the formula becomes the ordinary mean: the sum of the values divided by their count.
4. *What would break it?* A total weight of zero (division by zero). Negative weights (the result can leave the range of the values, and it no longer behaves like an average).
5. *Where must the answer lie?* With nonnegative weights, between the smallest and the largest value. This is a quick check on any weighted mean.
6. *What is it not saying?* The formula does not tell you which weights are right. That comes from the question you intend to answer, the **estimand** in the original text.

**By hand, every step.** Group A has 9 correct of 10. Group B has 30 correct of 100.

1. Group accuracies: `9/10 = 0.90` and `30/100 = 0.30`. (Share = part divided by base.)
2. Equal-group average: add the accuracies, `0.90 + 0.30 = 1.20`; divide by the number of groups, `1.20 ÷ 2 = 0.60`. (Arithmetic mean of two values.)
3. Pooled accuracy, numerator: all correct answers, `9 + 30 = 39`. (Addition of counts.)
4. Pooled accuracy, denominator: all questions, `10 + 100 = 110`. (Addition of counts.)
5. Pooled accuracy: `39/110`. The only factors of 39 are 1, 3, 13 and 39; 110 is `2 × 5 × 11`; they share no factor above 1, so the fraction is already simplified.
6. As a decimal by long division: `39 ÷ 110 = 0.354545...`. (The remainders 60 and 50 alternate, so the digits `54` repeat.) The pooled accuracy is approximately 35.45 percent.

Now the weighted mean, with group sizes as weights.

1. Weight times value for group A: `10 × 9/10 = 90/10 = 9`. (Fraction times whole number.) This is the count of correct answers in group A.
2. Weight times value for group B: `100 × 30/100 = 3000/100 = 30`. This is the count of correct answers in group B.
3. Add the products: `9 + 30 = 39`.
4. Add the weights: `10 + 100 = 110`.
5. Divide: `39/110`. The same number as the pooled accuracy.

Check by a different route: the bound. The exact result `39/110 ≈ 0.3545` (four decimal places) must lie between the smallest accuracy `0.30` and the largest `0.90`. It does, and it lies close to `0.30`, the accuracy of the group that holds 100 of the 110 records.

Why the two always agree, in symbols. Let group `i` have `c_i` correct answers out of `n_i` questions, with `n_i` positive. Its accuracy is `x_i = c_i/n_i`. Choose the weight `w_i = n_i`.

1. `w_i x_i = n_i × (c_i/n_i)`. (Substitute the definitions.)
2. `n_i × (c_i/n_i) = c_i`. (Cancel the common nonzero factor `n_i`. This is where the hypothesis "`n_i` is positive" is used.)
3. So `Σ(w_i x_i) = Σc_i`: the total count of correct answers. (Add step 2 over all groups.)
4. And `Σw_i = Σn_i`: the total count of questions. (Definition of the weights.)
5. So `Σ(w_i x_i)/Σw_i = Σc_i/Σn_i`: the pooled rate. (Divide step 3 by step 4.)

Multiplying a rate by its own denominator gives back the numerator. That is the whole reason a size-weighted mean of rates equals the pooled rate.

**Picture.** Look first at the horizontal line: it is the accuracy scale from 0 to 1. Each dotted block stands on the line at its group's accuracy, and the block's size shows the group's weight: the large block at 0.30 is group B with weight 100, and the small block at 0.90 is group A with weight 10. The triangle under the line is the point where a beam loaded with these two blocks would balance; it is at `39/110`, close to the heavy block. The square is the midpoint between the two blocks, 0.60, which is where the beam would balance only if the blocks weighed the same. The triangle and the square differ in shape as well as colour. Conclude that a weighted mean is a balance point, and that the equal-group average is the balance point for a different, equal-weight loading.

![A beam with a large block at accuracy 0.30 and a small block at 0.90; the balance point is at 39/110, approximately 0.3545 and the midpoint is at 0.60](../../figures/005_weighted_balance.png)

**In Python, line by line.** The first part is plain Python with exact fractions. The second part uses NumPy, the array library used throughout the rest of the course; its results are floats.

<!-- run:005-07 -->
```python
from fractions import Fraction

import numpy as np

correct = [9, 30]
count = [10, 100]

rates = []
for c, n in zip(correct, count):
    rates.append(Fraction(c, n))
print("group rates:", rates[0], rates[1])

equal_average = sum(rates) / len(rates)
pooled = Fraction(sum(correct), sum(count))
print("equal-group average:", equal_average)
print("pooled:", pooled, "≈", round(float(pooled), 6))

weighted_sum = Fraction(0)
total_weight = 0
for w, x in zip(count, rates):
    product = w * x
    weighted_sum = weighted_sum + product
    total_weight = total_weight + w
    print(f"  weight {w} times rate {x} = {product}; running sum {weighted_sum}; total weight {total_weight}")
print("weighted mean:", weighted_sum / total_weight)
print("same as pooled?", weighted_sum / total_weight == pooled)

x = np.array([0.90, 0.30])
w = np.array([10, 100])
print("NumPy equal average:", round(float(np.mean(x)), 6))
print("NumPy weighted mean:", round(float(np.average(x, weights=w)), 6))
print("weights 1 and 10 instead:", round(float(np.average(x, weights=[1, 10])), 6))
```
<!-- out:005-07 -->
```text
group rates: 9/10 3/10
equal-group average: 3/5
pooled: 39/110 ≈ 0.354545
  weight 10 times rate 9/10 = 9; running sum 9; total weight 10
  weight 100 times rate 3/10 = 30; running sum 39; total weight 110
weighted mean: 39/110
same as pooled? True
NumPy equal average: 0.6
NumPy weighted mean: 0.354545
weights 1 and 10 instead: 0.354545
```

Line by line:

- `import numpy as np` loads NumPy and gives it the short name `np`. Say: "import numpy as n p".
- `correct = [9, 30]` and `count = [10, 100]` are lists. Position 0 of each list belongs to group A and position 1 to group B.
- `rates = []` starts an empty list. `zip(correct, count)` pairs the lists position by position: first `(9, 10)`, then `(30, 100)`. In the loop, `c` and `n` take those values, and `rates.append(Fraction(c, n))` adds each exact rate to the end of `rates`. After the loop, `rates` holds `9/10` and `3/10`.
- `sum(rates)` adds the entries; `len(rates)` counts them (2). `equal_average` holds `3/5`, which is 0.60.
- `pooled = Fraction(sum(correct), sum(count))` is `Fraction(39, 110)`.
- The second loop is the weighted-mean formula spelled out. `weighted_sum` and `total_weight` start at zero. Each pass adds one product to the first and one weight to the second. The printed trace shows the products 9 and 30: the counts of correct answers, as the symbolic argument predicted.
- `weighted_sum / total_weight == pooled` compares the two exact fractions and prints `True`.
- `np.array([0.90, 0.30])` builds a NumPy array of floats. `np.mean(x)` is the equal-weight mean. `np.average(x, weights=w)` is the weighted mean; the name `weights=` says which argument is which. The outputs are rounded to six places because floats carry small binary errors.
- The last line uses weights 1 and 10. The result is the same as with 10 and 100: only the relative sizes of the weights matter.

**Common mistake.** Averaging per-batch averages when the batches have different sizes. A **batch** is a group of examples processed together. Suppose an evaluation set of 70 examples is processed in batches of 32, and the last batch holds the 6 examples left over.

<!-- run:005-08 -->
```python
from fractions import Fraction

batch_sizes = [32, 32, 6]
batch_correct = [24, 24, 0]

batch_accuracy = [Fraction(c, n) for c, n in zip(batch_correct, batch_sizes)]
mean_of_batches = sum(batch_accuracy) / len(batch_accuracy)
pooled = Fraction(sum(batch_correct), sum(batch_sizes))

print("per-batch accuracy:", [str(a) for a in batch_accuracy])
print("mean of batch accuracies:", mean_of_batches, "=", float(mean_of_batches))
print("pooled over examples:", pooled, "≈", round(float(pooled), 4))
print("difference in percentage points:", round(float((pooled - mean_of_batches) * 100), 2))

equal_rate_correct = [16, 16, 3]
equal_rates = [Fraction(c, n) for c, n in zip(equal_rate_correct, batch_sizes)]
print("equal-rate control, batch mean:", sum(equal_rates) / len(equal_rates))
print("equal-rate control, pooled:", Fraction(sum(equal_rate_correct), sum(batch_sizes)))
```
<!-- out:005-08 -->
```text
per-batch accuracy: ['3/4', '3/4', '0']
mean of batch accuracies: 1/2 = 0.5
pooled over examples: 24/35 ≈ 0.6857
difference in percentage points: 18.57
equal-rate control, batch mean: 1/2
equal-rate control, pooled: 1/2
```

`[Fraction(c, n) for c, n in zip(...)]` is a **list comprehension**: a one-line way to build a list by looping. The mean of the three batch accuracies is `1/2`, 50 percent. The accuracy over the 70 examples is `24/35`, about 68.57 percent. The small batch of 6 examples was counted as heavily as each batch of 32. If batch sizes differ, a mean of batch means is not guaranteed to equal the mean over examples. The last four lines check an exception: with correct counts `16, 16, 3`, all three rates are `1/2`, so both means are `1/2` despite unequal sizes. To compute accuracy over examples for any valid batch counts, accumulate two totals across batches, the sum of correct answers and the sum of examples, and divide once at the end.

**Why a researcher cares.** A training loss is a mean, and the code must choose what it is a mean over. In this repository's Transformer, the loss function ends with `return loss[keep].mean()` ([code/transformer.py](../../../code/transformer.py), line 349): `keep` selects the positions that are real tokens, not padding, so the mean is taken over real tokens, each counted once. A **token** is one unit of text that the model reads or predicts; padding is filler added so that sentences of different lengths fit one table. The main tutorial's [Chapter 42, section 42.2](../../../tutorial/42_evaluation.md), "Perplexity done right", names the wrong version directly as the misconception "Average the window perplexities and ignore tokenization", and its method is to sum the per-token costs and divide once by the number of scored tokens. That is a pooled rate. Getting the weighting wrong changes the reported number without any error message, as the batch example shows.

## Rates and their denominators

For a constant rate, `rate = quantity/time`. Processing 120 records in 30 seconds yields 4 records per second. But combining runs requires total records divided by total time. A run processing 10 records in one second and another processing 10 in nine seconds gives pooled throughput `20/10 = 2` records per second. The equal average of run throughputs is `(10 + 10/9)/2`, approximately 5.56 records per second, a different statistic.

If runs are sequential and the goal is total sustained throughput, use totals. If the goal is the average throughput of an equally sampled run, the equal run average may be relevant. Choosing a formula begins with choosing a question.

### Step by step: rates and their denominators

**Say it aloud.** Read `rate = quantity/time` as "rate equals quantity divided by time". Read `120 records / 30 s = 4 records/s` as "one hundred twenty records divided by thirty seconds equals four records per second". The word "per" is the spoken form of the division bar. By meaning: "in each second, four records are processed, when the pace is constant." Do not drop the unit and say "the rate is four".

**How to think about it.**

1. *What kind of object is this?* In this section, a rate divides quantities with different units, giving a compound unit such as records per second. Earlier sections also use "rate" for a share, such as an error rate or pooled success rate. Those divide counts of the same kind and have no unit. Read the denominator to tell which meaning is intended.
2. *Per what?* The denominator's unit is the "per" unit. `records/second` and `seconds/record` use the same two measurements and are reciprocals of each other: 4 records per second is `1/4` second per record.
3. *What is fixed and what varies?* The formula `quantity/time` assumes a constant rate, or else it gives the average rate over the whole period.
4. *What does combining mean?* When runs happen one after another, the combined rate is the total quantity divided by the total time. Each second counts once.
5. *What would break it?* A time of zero makes the rate undefined. Giving runs of different durations equal weight is not guaranteed to recover the pooled rate; equal rates are one case where it still agrees.
6. *What is it not saying?* A pooled rate of 2 records per second does not say any run went at 2 records per second.

**By hand, every step.** Run 1 processes 10 records in 1 second. Run 2 processes 10 records in 9 seconds.

1. Rate of run 1: `10 records ÷ 1 s = 10` records per second. (Definition of a rate.)
2. Rate of run 2: `10 records ÷ 9 s = 10/9` records per second. By long division, `10 ÷ 9 = 1.111...`. (Definition of a rate.)
3. Pooled, numerator: total records, `10 + 10 = 20`. (Addition of counts.)
4. Pooled, denominator: total time, `1 + 9 = 10` seconds. (Addition of durations.)
5. Pooled rate: `20 ÷ 10 = 2` records per second.
6. Equal average of the two run rates, numerator: `10 + 10/9`. Write 10 as `90/9`: `90/9 + 10/9 = 100/9`. (Common denominator.)
7. Divide by 2 runs: `100/9 ÷ 2 = 100/18 = 50/9`. (Dividing by 2 multiplies the denominator by 2; then simplify by 2.)
8. As a decimal: `50 ÷ 9 = 5.555...`, approximately 5.56 records per second.

Check the pooled rate by a different route: as a time-weighted mean of the run rates. Run 1 lasted 1 second at 10 records per second; run 2 lasted 9 seconds at `10/9`. Weight each rate by its duration: `(1 × 10 + 9 × 10/9)/(1 + 9) = (10 + 10)/10 = 20/10 = 2`. The check agrees. It is the rule from the previous section again: a rate multiplied by its own denominator (time) gives back its numerator (records).

Check it a third way, by turning the rates over. Run 1 took `1/10` second per record and run 2 took `9/10` second per record. Both runs processed the same number of records, so the plain mean of these is fair: `(1/10 + 9/10)/2 = (10/10)/2 = 1/2` second per record. The reciprocal of `1/2` second per record is 2 records per second. The check agrees again.

**Picture.** Look first at the horizontal axis: it is time, from 0 to 10 seconds. Each marker stands for one record. The drawing spaces the markers evenly within each run to show its average rate; these positions are illustrative, not measured completion times. Run 1 is the circles: ten of them crowded into the first second. Run 2 is the squares: ten of them spread over the next nine seconds. The two shaded bands show how long each run lasted. Conclude from the widths of the bands that the slow run fills nine tenths of the time, so the pooled rate (2 records per second) is near the slow run's rate (approximately 1.11) and far from the plain average of the two rates (approximately 5.56), both rounded to two decimal places.

![A ten second time axis with ten records in the first second and ten records spread over the next nine seconds](../../figures/005_rates_timeline.png)

**In Python, line by line.**

<!-- run:005-09 -->
```python
from fractions import Fraction

records = [10, 10]
seconds = [1, 9]

run_rates = [Fraction(r, s) for r, s in zip(records, seconds)]
print("run rates (records/s):", [str(x) for x in run_rates])

pooled = Fraction(sum(records), sum(seconds))
mean_of_rates = sum(run_rates) / len(run_rates)
print("pooled (records/s):", pooled)
print("mean of run rates:", mean_of_rates, "≈", round(float(mean_of_rates), 2))

time_weighted = sum(s * x for s, x in zip(seconds, run_rates)) / sum(seconds)
print("time-weighted mean of rates:", time_weighted)

seconds_per_record = [Fraction(s, r) for r, s in zip(records, seconds)]
mean_cost = sum(seconds_per_record) / len(seconds_per_record)
print("seconds per record:", [str(x) for x in seconds_per_record], "mean:", mean_cost)
print("reciprocal of mean cost (records/s):", 1 / mean_cost)
```
<!-- out:005-09 -->
```text
run rates (records/s): ['10', '10/9']
pooled (records/s): 2
mean of run rates: 50/9 ≈ 5.56
time-weighted mean of rates: 2
seconds per record: ['1/10', '9/10'] mean: 1/2
reciprocal of mean cost (records/s): 2
```

Line by line:

- `run_rates` is built by a list comprehension: for each pair of records and seconds, the exact quotient. It holds `10` and `10/9`. `[str(x) for x in run_rates]` turns each fraction into text so the list prints as `['10', '10/9']`.
- `pooled = Fraction(sum(records), sum(seconds))` is `Fraction(20, 10)`, which is 2.
- `mean_of_rates` is `50/9`, about 5.56.
- `s * x for s, x in zip(seconds, run_rates)` is a **generator expression**. It supplies one product at a time to `sum`, without first building a list with square brackets. Because it is the only argument of `sum`, no extra parentheses are needed around it.
- `sum(s * x for s, x in zip(seconds, run_rates))` multiplies each rate by its duration and adds the products: `1 × 10 + 9 × 10/9 = 20`. Dividing by the total time, 10, gives 2. Say: "the sum of s times x over the pairs, divided by the sum of the seconds".
- `seconds_per_record` turns each rate over: `1/10` and `9/10`. Their plain mean is `1/2`, and `1 / mean_cost` is 2 records per second.

**Common mistake.** Averaging the two run rates to get a "typical throughput" of 5.56 records per second, then using it to plan: "20 records at 5.56 per second will take `20/5.56 ≈ 3.6` seconds." The runs took 10 seconds. Notice the mistake with a check on totals: a combined rate multiplied by the total time must return the total quantity. `5.56 × 10 = 55.6` records, not 20. The repair is to divide total records by total time.

**Why a researcher cares.** Training speed is reported in tokens per second. The training script in this repository computes it as a pooled rate: `tps = tokens_per_step * (step + 1) / el` ([code/train_gpu.py](../../../code/train_gpu.py), line 214), where `el` is the elapsed time since the start. That line divides all tokens processed so far by all seconds elapsed so far. It does not average the speeds of individual steps. The pooled speed describes the elapsed part of the run. Using it to predict the remaining time assumes that the remaining work will have the same average throughput. Slow first steps while the system warms up can make that assumption false. For a completed run, total tokens divided by its final pooled speed recovers the measured duration.

## Unit conversion by cancellation

A **unit** is a reference quantity, such as a second or a meter. Converting units changes the numerical representation, not the underlying amount. Sixty seconds equals one minute, so `60 s / 1 min` is a conversion ratio representing equivalent quantities.

To convert 2.5 minutes into seconds:

```text
2.5 min × (60 s / 1 min) = 150 s
```

The minute units cancel, leaving seconds. To convert 150 seconds into minutes, use the reciprocal conversion ratio. A ratio with the wrong orientation would leave incompatible units.

For storage, one byte is eight bits. A decimal kilobyte is 1000 bytes; a kibibyte, written KiB, is 1024 bytes. A decimal megabyte, MB, is 1,000,000 bytes; a mebibyte, MiB, is 1,048,576 bytes. Prefix conventions matter when reporting memory. The [NIST binary prefix reference](https://physics.nist.gov/cuu/Units/binary.html) gives the binary and decimal distinction.

If ten thousand stored values each use four bytes, the raw values require 40,000 bytes, or 40 decimal kilobytes, approximately 39.0625 KiB. This counts only those values; file metadata, gradients, optimizer state, activations, and padding are separate quantities in later model memory calculations.

### Step by step: unit conversion by cancellation

**A correction to the text above.** The phrase "incompatible units" is too strong. Using the reciprocal ratio gives `2.5 min × (1 min / 60 s) = (1/24) min × min / s`. Both minutes and seconds measure time, and the ratio still equals one. Replacing each minute by `60 s` gives `(1/24) × 60 × 60 s = 150 s`. The expression remains a duration; the error would be to call its coefficient `1/24` a number of seconds before simplifying its units.

**A correction to the text above.** The text calls 40,000 bytes "approximately 39.0625 KiB". This conversion is exact: `40,000/1024 = 625/16 = 39.0625`, and `39.0625 × 1024 = 40,000`. No digits were rounded.

#### Idea 1: a conversion ratio is the number one, written with two units

**Say it aloud.** Read `2.5 min × (60 s / 1 min) = 150 s` as "two point five minutes, times sixty seconds per one minute, equals one hundred fifty seconds". By meaning: "the same duration, counted in a unit sixty times smaller, has a count sixty times larger." Say the units every time. "Two point five times sixty is one hundred fifty" drops the information that makes the step checkable.

**How to think about it.**

1. *What kind of object is this?* A quantity is a number together with a unit. `2.5 min` and `150 s` are the same quantity with two different numbers.
2. *What is the conversion ratio?* `60 s` and `1 min` are the same duration. A quotient whose numerator and denominator are the same quantity equals one. Multiplying by one does not change a quantity. So `60 s / 1 min` is the number one, written so that it changes the unit.
3. *How do units behave?* Like factors in a fraction. A unit in a numerator cancels the same unit in a denominator, exactly as a common factor does (lesson 004).
4. *Which way up?* Put the unit you want to remove on the opposite level from where it stands now. Minutes are in the numerator of `2.5 min`, so the ratio must have minutes in its denominator.
5. *What would break it?* A relation that is not a pure scaling. Temperature in degrees Celsius and degrees Fahrenheit differs by an added offset as well as a scale, so one multiplying ratio cannot convert it.
6. *What is the check?* For a positive quantity, a smaller unit needs a larger number. Seconds are smaller than minutes, so 2.5 minutes becomes 150 seconds. For a negative quantity the magnitude grows: −2.5 minutes becomes −150 seconds, a smaller signed number. Zero stays zero.

**By hand, every step.** Convert 2.5 minutes to seconds.

1. Write the quantity with its unit: `2.5 min`.
2. State the equivalence: `60 s = 1 min`. (Definition of the minute.)
3. Form the ratio with the unwanted unit in the denominator: `60 s / 1 min`. Its value is one. (Same quantity over itself.)
4. Multiply: `2.5 min × 60 s / 1 min`. (Multiplying by one keeps the quantity.)
5. Cancel `min` in the numerator against `min` in the denominator. Seconds remain: `2.5 × 60 s`. (Cancel a common factor.)
6. Multiply the numbers: `2.5 × 60 = 2 × 60 + 0.5 × 60 = 120 + 30 = 150`. (Distributive law, lesson 002.) The result is `150 s`.

Check by a different route: split the duration. 2 minutes are `2 × 60 = 120` seconds, and half a minute is 30 seconds; `120 + 30 = 150`. Check by size: 150 is larger than 2.5, as it must be for a smaller unit. Check by converting back: `150 s × (1 min / 60 s) = 150/60 min = 2.5 min`.

Now use the reciprocal ratio, which does not cancel minutes directly.

1. `2.5 min × (1 min / 60 s)`.
2. No identical unit symbols cancel yet: minutes appear twice in the numerator and seconds once in the denominator.
3. The numbers give `2.5/60 = 1/24`, and the unit is "minute times minute per second". This still measures time.
4. Replace both minutes by seconds: `(1/24) × (60 s) × (60 s) / s`. (Use `1 min = 60 s` twice.)
5. Cancel one factor of seconds and multiply: `(1/24) × 3600 s = 150 s`. The original duration is unchanged.

The units show that the coefficient `1/24` cannot yet be labelled seconds. Choose `60 s / 1 min` to reach seconds directly. Carrying units through every step distinguishes an unfinished conversion from an incorrect duration.

#### Idea 2: bytes, decimal prefixes and binary prefixes

**Say it aloud.** Read `kB` as "kilobyte" and `KiB` as "kibibyte" (kib-ee-bite). Read `MB` as "megabyte" and `MiB` as "mebibyte" (meb-ee-bite). Read `40,000 bytes ÷ 1024 bytes per KiB = 39.0625 KiB` as "forty thousand bytes divided by one thousand twenty-four bytes per kibibyte equals thirty-nine point zero six two five kibibytes".

**How to think about it.** A **bit** is one binary digit, a 0 or a 1. A **byte** is 8 bits. There are two families of prefixes, and the question to ask of every memory figure is "which family?" The decimal prefixes step by a factor of 1000: kilo, mega, giga, tera. The binary prefixes step by a factor of 1024: kibi, mebi, gibi, tebi. `GB` means gigabyte and `GiB` means gibibyte; the next pair is `TB`, terabyte, and `TiB`, tebibyte. Say "tera" for the decimal prefix and "tebi" for its binary counterpart. The two families start close together and drift apart, because the small gap is multiplied in at every step.

**By hand, every step.** Ten thousand values use four bytes each.

1. Total bytes: `10,000 values × 4 bytes/value = 40,000 bytes`. The unit "values" cancels. (Equal groups, with units.)
2. Decimal kilobytes: `40,000 bytes × (1 kB / 1000 bytes) = 40 kB`. Bytes cancel. (Conversion ratio.)
3. Kibibytes: `40,000 bytes × (1 KiB / 1024 bytes) = 40,000/1024 KiB`. (Conversion ratio.)
4. Simplify `40,000/1024`. Divide both by 8: `5000/128`. Divide both by 8 again: `625/16`. (Equivalent fractions.)
5. Divide: `16 × 39 = 624`, remainder 1. Then `1/16 = 0.0625`. So `625/16 = 39.0625` KiB.
6. Bits: `40,000 bytes × (8 bits / 1 byte) = 320,000 bits`.

Check by a different route: multiply back. `39.0625 × 1024 = 39 × 1024 + 0.0625 × 1024 = 39,936 + 64 = 40,000` bytes. The check agrees.

Now the size of each binary unit, by repeated multiplication (lesson 006 writes these as powers).

1. `1 KiB = 1024` bytes. `1 kB = 1000` bytes. Ratio `1024/1000 = 1.024`: the binary unit is 2.4 percent larger.
2. `1 MiB = 1024 × 1024 = 1,048,576` bytes. `1 MB = 1,000,000` bytes. Ratio `1.048576`: about 4.86 percent larger.
3. `1 GiB = 1024 × 1,048,576 = 1,073,741,824` bytes. `1 GB = 1,000,000,000` bytes. Ratio `1.073741824`: about 7.37 percent larger.
4. `1 TiB = 1024 × 1,073,741,824 = 1,099,511,627,776` bytes. `1 TB = 1000 × 1,000,000,000 = 1,000,000,000,000` bytes. The ratio is `1.099511627776`. Subtract one and multiply by 100: `0.099511627776 × 100 = 9.9511627776` percent, approximately 9.95 percent to two decimal places.

**Picture.** Look at the height of each bar: it is how much larger the binary unit is than the decimal unit with the similar name, in percent. The label under each bar says how many factors of `1024/1000` have been multiplied together. The reference amount is the decimal unit: a GiB is approximately 7.37 percent larger than a GB. With the GiB as reference instead, a GB is approximately 6.87 percent smaller. Both percentages are rounded to two decimal places. The byte difference is the same, `1,073,741,824 - 1,000,000,000 = 73,741,824`; dividing it by different reference amounts gives different relative errors.

![Four bars showing that the binary unit exceeds the decimal unit by 2.40, 4.86, 7.37 and 9.95 percent at the kilo, mega, giga and tera steps](../../figures/005_prefix_gap.png)

**In Python, line by line.**

<!-- run:005-10 -->
```python
from fractions import Fraction

SECONDS_PER_MINUTE = 60
BYTES_PER_KB = 1000
BYTES_PER_KIB = 1024

minutes = Fraction("2.5")
print("2.5 min in s:", minutes * SECONDS_PER_MINUTE)
print("150 s in min:", Fraction(150, SECONDS_PER_MINUTE), "=", float(Fraction(150, SECONDS_PER_MINUTE)))
reciprocal_coefficient = minutes / SECONDS_PER_MINUTE
print("reciprocal orientation (min * min / s):", reciprocal_coefficient)
print("same duration after simplifying to s:", reciprocal_coefficient * SECONDS_PER_MINUTE * SECONDS_PER_MINUTE)

values = 10_000
bytes_per_value = 4
total_bytes = values * bytes_per_value
print("bytes:", total_bytes)
print("kB:", Fraction(total_bytes, BYTES_PER_KB))
print("KiB:", Fraction(total_bytes, BYTES_PER_KIB), "=", float(Fraction(total_bytes, BYTES_PER_KIB)))
print("bits:", total_bytes * 8)

decimal_unit = 1
binary_unit = 1
for name in ["kilo/kibi", "mega/mebi", "giga/gibi", "tera/tebi"]:
    decimal_unit = decimal_unit * 1000
    binary_unit = binary_unit * 1024
    gap = Fraction(binary_unit, decimal_unit) - 1
    print(f"{name}: {binary_unit:,} against {decimal_unit:,} bytes; binary is {float(gap):.2%} larger")

gb = 1000 * 1000 * 1000
gib = 1024 * 1024 * 1024
print(f"GB smaller than GiB (GiB base): {Fraction(gib - gb, gib):.2%}")

spark_bytes = 130_661_138_432
print("GB:", round(spark_bytes / 1000 / 1000 / 1000, 2), " GiB:", round(spark_bytes / 1024 / 1024 / 1024, 2))
```
<!-- out:005-10 -->
```text
2.5 min in s: 150
150 s in min: 5/2 = 2.5
reciprocal orientation (min * min / s): 1/24
same duration after simplifying to s: 150
bytes: 40000
kB: 40
KiB: 625/16 = 39.0625
bits: 320000
kilo/kibi: 1,024 against 1,000 bytes; binary is 2.40% larger
mega/mebi: 1,048,576 against 1,000,000 bytes; binary is 4.86% larger
giga/gibi: 1,073,741,824 against 1,000,000,000 bytes; binary is 7.37% larger
tera/tebi: 1,099,511,627,776 against 1,000,000,000,000 bytes; binary is 9.95% larger
GB smaller than GiB (GiB base): 6.87%
GB: 130.66  GiB: 121.69
```

Line by line:

- The three names in capital letters hold conversion constants. Capital letters are a convention for values that do not change. Naming a constant `BYTES_PER_KIB` writes the unit into the code: "bytes per kibibyte".
- `minutes * SECONDS_PER_MINUTE` prints `150`. Read the names as units: minutes times seconds-per-minute leaves seconds.
- `Fraction(150, SECONDS_PER_MINUTE)` prints `5/2`, which is 2.5: seconds divided by seconds-per-minute leaves minutes.
- `reciprocal_coefficient = minutes / SECONDS_PER_MINUTE` holds `1/24`. The label keeps its unit, `min * min / s`. The next print replaces each minute by 60 seconds, multiplying the coefficient by 60 twice; it prints `150`. Python numbers carry no units, so we track them in names and labels.
- `values = 10_000` uses underscores inside a number. Python ignores them; they make long numbers readable. `total_bytes` holds 40000.
- `Fraction(total_bytes, BYTES_PER_KIB)` prints `625/16`, which is `39.0625`.
- The loop multiplies `decimal_unit` by 1000 and `binary_unit` by 1024 on each pass, so after three passes they hold the sizes of a gigabyte and a gibibyte, and after four passes a terabyte and a tebibyte. `gap` uses the earlier identity `(new - old)/old = new/old - 1`, with the decimal unit as the old base. `{binary_unit:,}` formats a number with commas between groups of three digits. `{float(gap):.2%}` formats the gap as a percentage with two decimal places.
- `gb` and `gib` hold the byte counts for one unit of each kind. `Fraction(gib - gb, gib)` measures the shortfall of a GB relative to a GiB. The `.2%` format shows `6.87%`, rounded to two decimal places.
- The last two lines use a real measurement recorded in the main tutorial: the memory total of the DGX Spark, 130,661,138,432 bytes. Dividing by 1000 three times gives 130.66 GB. Dividing by 1024 three times gives 121.69 GiB. One amount of memory, two numbers that differ by about 9.

**Common mistake.** Dividing the minute count by 60 and labelling the result seconds. The run above gives the coefficient `1/24`, but its unit is `min * min / s`, not `s`. Keeping that compound unit and simplifying gives the correct 150 seconds. Notice a falsely labelled answer with the size check: converting this positive duration to a smaller unit must make the number larger, and `1/24` is smaller than `2.5`. The repair is to write the units beside every number and simplify them before assigning the final unit. The second mistake is to compare a figure in GB with a figure in GiB as if they were the same unit. A requirement of 122 GB looks too large for a machine that reports 121.69 GiB. Converted to one unit, 122 GB is about 113.6 GiB, and it fits. In the other direction, a requirement of 125 GiB looks as if it fits in a machine sold as "130.66 GB"; it does not, because 125 GiB is about 134.2 GB. Convert both figures to bytes, or to one family, before comparing.

**Why a researcher cares.** Memory decides which experiments are possible. The main tutorial's [Chapter 22, section 22.2](../../../tutorial/22_scaling_and_systems.md), "Where the bytes go: weights, gradients, optimizer state", counts four bytes per parameter for each of several arrays of numbers kept during training, the calculation this section prepares. (A **parameter** is one adjustable number inside a model; training changes the parameters.) The code beside it fixes its unit in one line, `GB = 1e9` ([code/15_systems_memory_and_flops.py](../../../code/15_systems_memory_and_flops.py), line 41): decimal gigabytes (`1e9` is Python's way to write 1,000,000,000 as a float; lesson 006 explains the notation). [Chapter 28](../../../tutorial/28_dgx_spark_and_nvidia_platform.md) records the machine's memory as 130,661,138,432 bytes and reports it as both "121.69 GiB" and "130.66 GB (decimal)". A researcher who reads a memory estimate in one family and a machine limit in the other can overestimate bytes by about 7.37 percent when reading a GB count as GiB, or underestimate bytes by about 6.87 percent when reading a GiB count as GB, which is the difference between a run that fits and a run that stops with an out-of-memory error.

## Calculator experiment

```python
from fractions import Fraction

print(Fraction(18, 24) * 100)
print((Fraction(75, 100) - Fraction(60, 100)) / Fraction(60, 100))
print(Fraction(9 + 30, 10 + 100))
print(Fraction(10 + 10, 1 + 9))
print(Fraction(40000, 1024))
```

Outputs are 75, `1/4`, `39/110`, 2, and `625/16`. The last fraction is 39.0625. Exact fractions help separate mathematical rounding from measurement uncertainty: these examples use exact counts, while real timing measurements may have uncertainty.

### Step by step: the calculator experiment

**Say it aloud.** Read `Fraction(18, 24) * 100` as "the fraction eighteen over twenty-four, times one hundred". Read `(Fraction(75, 100) - Fraction(60, 100)) / Fraction(60, 100)` as "the quantity seventy-five hundredths minus sixty hundredths, divided by sixty hundredths". Read `Fraction(9 + 30, 10 + 100)` as "the fraction with numerator nine plus thirty and denominator ten plus one hundred".

**How to think about it.** Each line of the experiment is one calculation from an earlier section. Before running a line, ask three things. Which section does it come from? What is its numerator and what is its denominator, in words? What should it print? Predict, then run. The comma inside `Fraction(a, b)` is the division bar: everything before the comma is the numerator and everything after it is the denominator. Python computes `9 + 30` and `10 + 100` first, then builds the fraction.

**In Python, line by line.** The snippet is the original experiment with a label added to each line, so the output can be read without counting lines.

<!-- run:005-11 -->
```python
from fractions import Fraction

print("accuracy in percent:", Fraction(18, 24) * 100)
print("relative increase:", (Fraction(75, 100) - Fraction(60, 100)) / Fraction(60, 100))
print("pooled accuracy:", Fraction(9 + 30, 10 + 100))
print("pooled throughput:", Fraction(10 + 10, 1 + 9))
print("size in KiB:", Fraction(40000, 1024), "=", float(Fraction(40000, 1024)))
```
<!-- out:005-11 -->
```text
accuracy in percent: 75
relative increase: 1/4
pooled accuracy: 39/110
pooled throughput: 2
size in KiB: 625/16 = 39.0625
```

- Line 1 (`from fractions import Fraction`) makes `Fraction` available.
- Line 3 is the percentages section: 18 correct of 24, times 100. `Fraction(18, 24)` is stored as `3/4`; `3/4 × 100 = 300/4 = 75`. Python prints `75`, not `75/1`, because a fraction with denominator 1 prints as a whole number.
- Line 4 is the relative-change section: the numerator is `75/100 - 60/100 = 15/100`; dividing by `60/100` gives `15/60 = 1/4`.
- Line 5 is the pooled accuracy: total correct over total questions, `39/110`.
- Line 6 is the pooled throughput: total records over total seconds, `20/10 = 2`.
- Line 7 is the storage conversion: `40000/1024` simplifies to `625/16`, and `float(...)` shows `39.0625`.

What the experiment shows and does not show: the outputs are exact because the inputs are exact counts. A timing such as "9 seconds" in a real experiment is a measurement with its own uncertainty, and an exact fraction of two uncertain measurements is not an exact fact about the system.

## Worked example

You evaluate two disjoint sets. Set A has 16 correct responses out of 20 and set B has 54 out of 90. The observed set accuracies are 80 and 60 percent. The pooled record accuracy is `(16 + 54)/(20 + 90) = 70/110 = 7/11`, approximately 63.636 percent. The equal set average is 70 percent.

Both can be reported if clearly labeled. A misleading report would say “accuracy is 70 percent” without explaining equal set weighting, especially if the reader expects every question to have equal weight. Later statistics will add uncertainty estimates and address overlap or dependence between questions.

### Step by step: the worked example

**Say it aloud.** Read `(16 + 54)/(20 + 90) = 70/110 = 7/11` as "the quantity sixteen plus fifty-four, divided by the quantity twenty plus ninety, equals seventy over one hundred ten, equals seven elevenths". By meaning: "seventy correct responses out of one hundred ten questions." When you report it, say "the pooled accuracy over all 110 questions is about 63.6 percent" and "the average of the two set accuracies is 70 percent". Do not say "the accuracy is 70 percent" without the word that names the weighting.

**How to think about it.** Two sets are **disjoint** when no item belongs to both. Ask first whether pooling is allowed: it is, because disjoint sets can be combined without counting any question twice. Then ask which question the reader of your report has in mind. "How often is the system right on a question drawn from the combined pool?" is the pooled accuracy. "How well does the system do on a typical set, when each set matters equally?" is the equal-set average. Then predict the order before computing: the larger set B has the lower accuracy, so the pooled value must sit nearer to B's 60 percent than the midpoint does.

**By hand, every step.**

1. Set A accuracy: `16/20`. Divide both by 4: `4/5`. Multiply both by 20: `80/100 = 80%`. (Equivalent fractions; definition of percent.)
2. Set B accuracy: `54/90`. Divide both by 18: `3/5`. Multiply both by 20: `60/100 = 60%`.
3. Equal-set average: `(80 + 60)/2 = 140/2 = 70` percent. (Arithmetic mean.)
4. Pooled numerator: `16 + 54 = 70` correct. Pooled denominator: `20 + 90 = 110` questions.
5. Pooled accuracy: `70/110`. Divide both by 10: `7/11`. (Equivalent fractions.)
6. Long division of 7 by 11: 70 tenths give digit 6, remainder 4; 40 hundredths give digit 3, remainder 7. The remainder 7 is the starting value, so the digits `63` repeat: `7/11 = 0.636363...`, approximately 63.636 percent.

Check by a different route: the size-weighted mean of the set accuracies. `(20 × 80 + 90 × 60)/(20 + 90) = (1600 + 5400)/110 = 7000/110 = 63.636...` percent. The check agrees. Check the predicted order: 63.6 is between 60 and 70, nearer to set B's value. Convert the equal-set percentage back to a share: `70% = 70/100 = 7/10`, dividing numerator and denominator by 10. Keep the fractions for the gap: `(7/10 - 7/11) × 100 = (77/110 - 70/110) × 100 = 700/110 = 70/11` percentage points. Round once at the end: `70/11 ≈ 6.364` percentage points, to three decimal places.

**In Python, line by line.**

<!-- run:005-12 -->
```python
from fractions import Fraction

sets = {"A": (16, 20), "B": (54, 90)}

total_correct = 0
total_count = 0
accuracies = []
for name, (correct, count) in sets.items():
    accuracy = Fraction(correct, count)
    accuracies.append(accuracy)
    total_correct = total_correct + correct
    total_count = total_count + count
    print(f"set {name}: {correct}/{count} = {accuracy} = {float(accuracy):.1%}")

pooled = Fraction(total_correct, total_count)
equal = sum(accuracies) / len(accuracies)
print(f"pooled: {total_correct}/{total_count} = {pooled} ≈ {float(pooled):.3%}")
print(f"equal-set average: {equal} = {float(equal):.1%}")
print(f"gap: {float((equal - pooled) * 100):.3f} percentage points")
```
<!-- out:005-12 -->
```text
set A: 16/20 = 4/5 = 80.0%
set B: 54/90 = 3/5 = 60.0%
pooled: 70/110 = 7/11 ≈ 63.636%
equal-set average: 7/10 = 70.0%
gap: 6.364 percentage points
```

- `sets = {"A": (16, 20), "B": (54, 90)}` is a **dictionary**: a collection that pairs each label (the key, here `"A"` or `"B"`) with a value (here a pair of counts). The curly brackets make the dictionary.
- `for name, (correct, count) in sets.items():` visits each key with its value. On the first pass `name` is `"A"`, `correct` is 16 and `count` is 20.
- Inside the loop, the two running totals collect the pooled numerator and denominator, and `accuracies` collects the per-set rates.
- `pooled` holds `7/11`. `{float(pooled):.3%}` prints it as `63.636%`.
- `equal` holds `7/10`, printed as `70.0%`.
- The last line prints the gap between the two reports in percentage points.

## Mental model

A denominator defines the comparison base. A percentage, a rate, and a relative change each answer a question about a numerator relative to that base. Pooling counts asks about individual records; equally averaging groups asks about groups. Neither formula can decide which question you intended.

## Speaking the language

Read `records/seconds` as “records per second.” Read `seconds/records` as “seconds per record”; it measures a different quantity. Say “percentage points” for a subtraction of percentages and “percent relative increase” for a difference divided by its baseline. **Pooled** means combined using the relevant totals. **Weighted mean** names a mean with specified contributions rather than silently equal group weights.

## Translation practice

Translate “accuracy over every question in two disjoint sets” to `(correct_a + correct_b)/(count_a + count_b)`. Translate “average accuracy giving each set equal importance” to `(accuracy_a + accuracy_b)/2`. Repair “the accuracy is 60 percent” by stating the denominator, weighting, and observed set. State assumptions about overlapping examples before pooling them.

## Exercises

1. Convert `3/8` to a decimal and a percentage.
2. Convert 12.5 percent to a simplified fraction. Find 12.5 percent of 240.
3. Accuracy rises from 40 percent to 50 percent. Find the percentage point change and relative increase.
4. Group A has 8 successes in 10 trials and group B has 20 in 40. Find the pooled success rate and the equal group average.
5. Convert 3.25 minutes to seconds.
6. A file stores 500 values of two bytes each. Report raw size in bytes, decimal kilobytes, and KiB.
7. The same work takes 12 seconds before a change and 8 seconds afterward. Find the time reduction, speedup factor, and throughput increase.
8. Explain why a reported “90 percent improvement” is incomplete without a baseline and metric definition.
9. Two disjoint sets have 5 correct answers out of 10 and 54 out of 90. Translate “accuracy over every question” into an expression, then contrast it with equal set averaging. Give both values and speak their meaning precisely.

## Worked solutions

1. `3/8 = 0.375 = 37.5%`.
2. `12.5/100 = 0.125 = 1/8`. One eighth of 240 is 30.
3. The difference is ten percentage points. Relative increase is `(0.50 - 0.40)/0.40 = 0.25`, or 25 percent.
4. Pooled rate is `(8 + 20)/(10 + 40) = 28/50 = 56%`. Equal group average is `(80% + 50%)/2 = 65%`. The different group sizes cause the difference.
5. `3.25 min × 60 s/min = 195 s`.
6. `500 × 2 = 1000` bytes. This is 1 kB and `1000/1024 = 125/128 = 0.9765625` KiB. It excludes container or file overhead.
7. Time decreases by four seconds, or `4/12 = 1/3`, approximately 33.3 percent. Speedup is `12/8 = 1.5`. For fixed work, throughput increases by 50 percent.
8. The claim could describe reduced time, increased throughput, reduced error, or increased accuracy. Each has a different direction and denominator. It also needs measurement conditions and an explanation of relative versus absolute change.
9. Pooled accuracy is `(5 + 54)/(10 + 90) = 59/100 = 59%`. Equal set accuracy is `(1/2 + 3/5)/2 = 11/20 = 55%`. The first weights every supplied question equally; the second weights each supplied set equally. State that these are observed accuracies on those sets.

## Checkpoint

You combine 2 successes out of 2 with 40 successes out of 100. Explain why 70 percent is the equal group average but not the pooled success rate. Calculate the pooled rate exactly as `42/102 = 7/17`, approximately 41.176 percent. State which weighting answers a record level question, and convert a separate duration of 1.75 minutes into 105 seconds.

[Previous lesson](004_fractions.md) · [Next lesson](006_powers_roots_and_scale.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a ratio, a percentage, an average, a rate or a quantity with a unit appears in a paper, a log or your own code.

1. **What is the numerator, in words?** "Correct answers." "Tokens processed." "Bytes."
2. **What is the denominator, in words?** "Questions asked." "Seconds elapsed." "Bytes per kibibyte." If you cannot name it, you do not yet know what the number means.
3. **What is the unit of the result?** Divide the units as you divide the numbers. A share, such as a success rate, has no unit. A rate comparing different kinds of quantity has a "per" unit, such as records per second.
4. **Is this a difference or a quotient?** A subtraction of two percentages is in percentage points. A change divided by a base is a relative change, and the base must be named.
5. **If several groups were combined, what was each group's weight?** Records, groups, seconds, tokens? Does that weighting match the question being asked?
6. **Is the value exact or rounded?** If rounded, to how many places and by which rule? Could the difference you care about be smaller than the rounding?
7. **How many observations stand behind the number?** A percentage hides its sample size.
8. **Does a second route give the same answer?** Multiply back, convert back, or check that a weighted mean lies between the smallest and largest value.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **A mean over tokens, not over sentences or batches.** [code/transformer.py](../../../code/transformer.py), line 349: `return loss[keep].mean()`. The mask `keep = target != pad_idx` on the line above it removes padding positions, so every real token has weight one.
- **Throughput as total over total.** [code/train_gpu.py](../../../code/train_gpu.py), line 214: `tps = tokens_per_step * (step + 1) / el`. Tokens so far divided by seconds so far.
- **A unit fixed by name.** [code/15_systems_memory_and_flops.py](../../../code/15_systems_memory_and_flops.py), line 41: `GB = 1e9`. Every later `/ GB` in that file is a conversion to decimal gigabytes.
- **Bytes per parameter.** [Chapter 22, section 22.2](../../../tutorial/22_scaling_and_systems.md) of the main tutorial counts the bytes held for each parameter during training.
- **One memory, two unit families.** [Chapter 28](../../../tutorial/28_dgx_spark_and_nvidia_platform.md) records 130,661,138,432 bytes as 121.69 GiB and as 130.66 GB.
- **A percentage with its uncertainty.** [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) treats an accuracy as an estimate from a sample of items; section 42.2 divides a summed cost once by the number of scored tokens.
- **Stored values against typed decimals.** [Chapter 40, sections 40.1 and 40.2](../../../tutorial/40_numerics_and_mixed_precision.md).

### A small investigation

**Question.** How far apart can the equal-group average and the pooled rate be, and what controls the gap?

**Prediction, written before running.** Keep group A at 9 correct of 10 (90 percent) and keep group B's accuracy at 30 percent while B's size grows. The equal-group average stays at 60 percent because it ignores size. The pooled rate should move toward B's 30 percent as B grows, so the gap should grow toward 30 percentage points and never pass it. Two controls: with equal sizes the gap should be exactly zero, and with equal accuracies the gap should be exactly zero at every size.

**Method.** Compute both statistics with exact fractions for B sizes 10, 100, 1000 and 10000. Then repeat with B's accuracy set equal to A's.

**Criterion, decided before running.** The prediction is confirmed if (a) the gap is exactly 0 for equal sizes, (b) the gap increases at every step, (c) the gap at size 10000 is between 29 and 30 percentage points, and (d) the gap is exactly 0 in every row of the equal-accuracy control. Any one failure refutes it.

<!-- run:005-13 -->
```python
from fractions import Fraction

def both(groups):
    rates = [Fraction(c, n) for c, n in groups]
    equal = sum(rates) / len(rates)
    pooled = Fraction(sum(c for c, n in groups), sum(n for c, n in groups))
    return equal, pooled

print("B at 30 percent:")
for size_b in [10, 100, 1000, 10000]:
    correct_b = size_b * 3 // 10
    equal, pooled = both([(9, 10), (correct_b, size_b)])
    gap = (equal - pooled) * 100
    print(f"  B size {size_b:>5}: equal {float(equal):.4f}  pooled {float(pooled):.4f}  gap {float(gap):7.4f} points")

print("B at 90 percent (control):")
for size_b in [10, 100, 1000, 10000]:
    correct_b = size_b * 9 // 10
    equal, pooled = both([(9, 10), (correct_b, size_b)])
    print(f"  B size {size_b:>5}: gap {(equal - pooled) * 100} points")
```
<!-- out:005-13 -->
```text
B at 30 percent:
  B size    10: equal 0.6000  pooled 0.6000  gap  0.0000 points
  B size   100: equal 0.6000  pooled 0.3545  gap 24.5455 points
  B size  1000: equal 0.6000  pooled 0.3059  gap 29.4059 points
  B size 10000: equal 0.6000  pooled 0.3006  gap 29.9401 points
B at 90 percent (control):
  B size    10: gap 0 points
  B size   100: gap 0 points
  B size  1000: gap 0 points
  B size 10000: gap 0 points
```

`{size_b:>5}` means "right-align the size in a field at least five characters wide"; spaces fill the left side. `{float(gap):7.4f}` means "show a fixed-point decimal with four places in a field at least seven characters wide". The width includes the sign and decimal point and grows if needed. These options align the columns; they do not change the stored numbers.

**Result.** All four parts of the criterion hold. With equal sizes (first row) the pooled rate equals the equal-group average, 0.6000, and the gap is 0. The gap then rises at every step and reaches 29.94 points at size 10000, below the limit of 30. In the control, every gap is exactly 0. So the gap needs two things at once: unequal sizes and unequal rates.

**What would have changed my mind.** A nonzero gap in the control would have shown that size alone creates the difference, and the explanation "the heavy group pulls the balance point" would have been incomplete. A gap above 30 points would have contradicted the bound that a weighted mean lies between the smallest and largest value. What this investigation does not show: which statistic to report. That depends on the question, not on the arithmetic.

### Say it in one minute

"A percentage or a rate is a division, and the denominator tells you what it means. So I always name the numerator and the denominator in words and carry the units. Decimals, fractions and percentages are three spellings of one number; a rounded decimal is an approximation, and I write it with an approximately-equal sign. When a value changes, I can subtract, which gives percentage points for percentages, or I can divide the change by the old value, which gives a relative change. Those are different numbers, and a relative change is meaningless until its base is named. When I combine groups, I choose weights: pooling the counts weights every record equally, and averaging the group rates weights every group equally. A weighted mean with the group sizes as weights is the pooled rate, because a rate times its own denominator gives back its numerator. For rates over time, I divide total quantity by total time. For units, I multiply by a conversion ratio that equals one and let the unwanted unit cancel; if the target unit does not appear directly, I simplify the remaining units before reading the answer. And for memory I ask whether a figure is in decimal gigabytes or binary gibibytes, because a GiB is about 7.37 percent larger than a GB, using the GB as the base."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Convert `0.625` to a simplified fraction and to a percentage. Convert `7/20` to a decimal and to a percentage.

**Worked solution.**

1. `0.625` has three decimal places, so the denominator is 1000: `0.625 = 625/1000`. (Place value.)
2. Divide both by 5: `125/200`. Divide both by 5: `25/40`. Divide both by 5: `5/8`. (Equivalent fractions.)
3. 5 and 8 share no factor above 1, so `0.625 = 5/8`.
4. For the percentage, move from thousandths to hundredths: `625/1000 = 62.5/100 = 62.5%`. (Divide numerator and denominator by 10.)
5. For `7/20`, reach the denominator 100: `20 × 5 = 100`, so multiply both by 5: `7/20 = 35/100`. (Equivalent fractions.)
6. `35/100 = 0.35 = 35%`. (Place value; definition of percent.)

Check: `5/8 × 8 = 5` and `0.625 × 8 = 5.000`. `0.35 × 20 = 7`. Both agree.

### Problem 2 (by hand, long division with a repeat)

Write `5/12` as a decimal. State which digits repeat and why. Round to three decimal places.

**Worked solution.**

1. Ones: 0 rounds of 12 fit in 5. Digit 0, remainder 5.
2. Tenths: hold 50. `12 × 4 = 48` fits and `12 × 5 = 60` does not. Digit 4, remainder `50 - 48 = 2`.
3. Hundredths: hold 20. `12 × 1 = 12` fits and `12 × 2 = 24` does not. Digit 1, remainder `20 - 12 = 8`.
4. Thousandths: hold 80. `12 × 6 = 72` fits and `12 × 7 = 84` does not. Digit 6, remainder `80 - 72 = 8`.
5. The remainder 8 has returned. The next step will again hold 80, give digit 6 and leave 8. The digit 6 repeats without end: `5/12 = 0.41666...`.
6. Round to three places: the candidates are `0.416` and `0.417`, and the midpoint is `0.4165`. The value `0.41666...` is above the midpoint, so `5/12 ≈ 0.417`.

Note that the digits 4 and 1 do not repeat; only the 6 does. The repeat starts when a remainder returns, and the first remainders (5, then 2) never return.

Check: `0.417 × 12 = 5.004`, close to 5 and slightly above it, as expected after rounding up.

### Problem 3 (find and repair the error)

A report says: "The error rate fell from 8 percent to 6 percent, so the new model is 2 percent better." Find what is wrong and write a correct sentence.

**Worked solution.**

1. The calculation behind "2" is `8 - 6 = 2`. That is a subtraction of two percentages, so its unit is percentage points, not percent.
2. The relative change in error uses the old error as the base: `(6 - 8)/8 = -2/8 = -1/4`. That is a 25 percent relative reduction in error.
3. From the accuracy side: accuracy rose from `100 - 8 = 92` percent to `100 - 6 = 94` percent. The relative change is `(94 - 92)/92 = 2/92 = 1/46`, approximately 2.17 percent.
4. "2 percent better" matches none of these exactly, and a reader cannot tell which was meant.

A correct sentence: "The error rate fell from 8 percent to 6 percent: a drop of 2 percentage points, which is a 25 percent relative reduction in error." Give the two raw values first; every other form can be computed from them.

### Problem 4 (explain aloud)

Here a **class** is a category of examples, such as red or blue. Each example in this problem belongs to exactly one class. A class's **per-class accuracy** is the number of correct predictions on examples in that class divided by the number of examples in that class; each class here has at least one example. For a class with 9 correct out of 10, this is `9/10 = 90%`. The class is the group in the earlier weighted-mean calculation, and its example count supplies the weight for pooling.

Without writing, explain to a colleague why the average of per-class accuracies can differ from the overall accuracy. Speak for about thirty seconds. Then compare with the model answer.

**Model answer.** "Overall accuracy is total correct divided by total examples, so every example counts once. The average of per-class accuracies first computes one rate per class and then gives each class the same weight, however many examples it has. Those are two weighted means of the same class rates with different weights: class sizes in the first, equal weights in the second. They agree when the classes have the same size or the same accuracy. If a small class has a very different accuracy from a large one, the equal-class average moves toward the small class's rate much more than the overall accuracy does. Neither number is the wrong one. Overall accuracy answers 'how often is the model right on an example drawn from this dataset?' The class average answers 'how well does the model do on a typical class?' I should say which one I am reporting."

Check your spoken answer against four points: it named both denominators; it named the weights; it said when the two agree; it did not call one of them wrong.

### Problem 5 (coding)

Use `int` or `Fraction` entries in both lists; express decimal inputs as `Fraction("0.1")`, for example. Under this exact-input contract, write a function `weighted_mean(values, weights)` that returns the exact weighted mean and refuses these bad inputs: lists of different lengths, an empty list, a negative weight, or a total weight of zero. Show it on the lesson's example and on each bad input.

**Worked solution.**

<!-- run:005-14 -->
```python
from fractions import Fraction

def weighted_mean(values, weights):
    if len(values) != len(weights):
        raise ValueError("values and weights must have the same length")
    if len(values) == 0:
        raise ValueError("the weighted mean of an empty collection is undefined")
    for w in weights:
        if w < 0:
            raise ValueError("weights must be nonnegative")
    total_weight = sum(weights)
    if total_weight == 0:
        raise ValueError("the total weight must be positive")
    weighted_sum = sum(w * x for w, x in zip(weights, values))
    return Fraction(weighted_sum) / total_weight

rates = [Fraction(9, 10), Fraction(3, 10)]
print(weighted_mean(rates, [10, 100]))
print(weighted_mean(rates, [1, 1]))
print(weighted_mean(rates, [1, 0]))

bad_inputs = [(rates, [10]), ([], []), (rates, [10, -1]), (rates, [0, 0])]
for values, weights in bad_inputs:
    try:
        weighted_mean(values, weights)
    except ValueError as e:
        print(type(e).__name__ + ":", e)
```
<!-- out:005-14 -->
```text
39/110
3/5
9/10
ValueError: values and weights must have the same length
ValueError: the weighted mean of an empty collection is undefined
ValueError: weights must be nonnegative
ValueError: the total weight must be positive
```

Step by step:

1. The four `if` checks come first and each one `raise`s a `ValueError` with a message that names the problem. `raise` stops the function and signals the error to the caller.
2. `total_weight = sum(weights)` is the denominator `Σw_i`.
3. `sum(w * x for w, x in zip(weights, values))` is the numerator `Σ(w_i x_i)`.
4. `Fraction(weighted_sum) / total_weight` divides exactly because every value and weight is an `int` or `Fraction`, so both sums stay exact. This function does not check types. A float weight would break that guarantee: `Fraction(1, 2) / 2.0` returns the float `0.25`, whereas division by the integer `2` returns the exact fraction `1/4`. Convert decimal text to `Fraction` before forming products or sums; converting an already rounded sum cannot recover its lost digits.
5. The three good calls print `39/110` (size weights: the pooled rate), `3/5` (equal weights: the ordinary mean) and `9/10` (all the weight on the first value: the result is that value).
6. The loop over `bad_inputs` shows each refusal. A function that returned a number for these inputs would hide a mistake.

### Problem 6 (connects to machine learning)

An **array** here is a collection of stored numbers, one for each parameter. A **gradient value** gives the local rate at which the loss, the number training tries to reduce, changes per unit change of one parameter, with the others fixed; [lesson 003](003_signed_numbers_and_order.md) introduced its sign. An **optimizer** is the rule that uses these gradients to update the parameters. In this example it keeps two extra numbers per parameter: a running average of recent gradients and a running average of their squares (each gradient multiplied by itself). These summaries help choose updates. This is the Adam-style storage counted in [Chapter 22, section 22.2](../../../tutorial/22_scaling_and_systems.md); other optimizers can keep different amounts. Assume all four arrays use four bytes per entry. Only their counts matter for the arithmetic below.

A model has 124,000,000 parameters, each stored in 4 bytes. (a) Find the storage for the parameters in bytes, in MB and in MiB. (b) Training keeps four arrays of that size: the parameters, one gradient value per parameter and two optimizer values per parameter. Find the total in GB and in GiB. (c) The training data has 1,200,000 tokens and the system processes 4,000 tokens per second. How many minutes does one pass over the data take?

**Worked solution.**

(a)

1. Bytes: `124,000,000 parameters × 4 bytes/parameter = 496,000,000 bytes`. Parameters cancel.
2. MB: `496,000,000 bytes × (1 MB / 1,000,000 bytes) = 496 MB`. Bytes cancel.
3. MiB: `496,000,000 bytes × (1 MiB / 1,048,576 bytes) = 484,375/1024 MiB = 473.0224609375 MiB ≈ 473.02 MiB`, rounded to two decimal places.

(b)

1. Four arrays: `4 × 496,000,000 = 1,984,000,000` bytes.
2. GB: divide by 1,000,000,000: `1.984 GB`.
3. GiB: divide by 1,073,741,824: about `1.848 GiB`.

(c)

1. Time in seconds: `1,200,000 tokens ÷ 4,000 tokens/second`. Dividing by a rate is multiplying by its reciprocal: `1,200,000 tokens × (1 second / 4,000 tokens) = 300 seconds`. Tokens cancel.
2. Minutes: `300 s × (1 min / 60 s) = 5 min`. Seconds cancel.

<!-- run:005-15 -->
```python
parameters = 124_000_000
bytes_per_parameter = 4

parameter_bytes = parameters * bytes_per_parameter
print("parameter bytes:", f"{parameter_bytes:,}")
print("MB:", parameter_bytes / 1000 / 1000)
print("MiB:", round(parameter_bytes / 1024 / 1024, 2))

training_bytes = 4 * parameter_bytes
print("training bytes:", f"{training_bytes:,}")
print("GB:", training_bytes / 1000 / 1000 / 1000)
print("GiB:", round(training_bytes / 1024 / 1024 / 1024, 3))

tokens = 1_200_000
tokens_per_second = 4_000
seconds = tokens / tokens_per_second
print("seconds:", seconds, " minutes:", seconds / 60)
```
<!-- out:005-15 -->
```text
parameter bytes: 496,000,000
MB: 496.0
MiB: 473.02
training bytes: 1,984,000,000
GB: 1.984
GiB: 1.848
seconds: 300.0  minutes: 5.0
```

The estimate in (b) counts four arrays only. The original lesson's warning applies: activations, temporary arrays and framework overhead are separate quantities. Report "1.98 GB for parameters, gradients and two optimizer arrays", not "the model needs 1.98 GB".

### Problem 7 (hard: a reversal)

Model X answers 9 of 10 easy questions and 30 of 100 hard questions. Model Y answers 80 of 100 easy questions and 2 of 10 hard questions. (a) Which model has the higher accuracy on easy questions? On hard questions? (b) Which has the higher pooled accuracy? (c) Explain how both answers can be true, and say what a fair comparison needs.

**Worked solution.**

(a)

1. Easy: X has `9/10 = 90%`. Y has `80/100 = 80%`. X is higher.
2. Hard: X has `30/100 = 30%`. Y has `2/10 = 20%`. X is higher.

(b)

1. X pooled: `(9 + 30)/(10 + 100) = 39/110`, approximately 35.5 percent.
2. Y pooled: `(80 + 2)/(100 + 10) = 82/110 = 41/55`, approximately 74.5 percent. Y is higher, by a wide margin.

(c) Each pooled accuracy is a weighted mean of that model's two rates, with the model's own question counts as weights. X's weights are 10 easy and 100 hard, so X's pooled rate sits near its hard-question rate, 30 percent. Y's weights are 100 easy and 10 hard, so Y's pooled rate sits near its easy-question rate, 80 percent. The pooled numbers compare the models on different mixtures of questions. The reversal comes from the weights, not from the models. A fair comparison uses the same questions for both models, or at least the same weights: with equal weights on the two kinds, X scores `(90 + 30)/2 = 60` percent and Y scores `(80 + 20)/2 = 50` percent, and X leads, in agreement with part (a).

<!-- run:005-16 -->
```python
from fractions import Fraction

results = {"X": {"easy": (9, 10), "hard": (30, 100)},
           "Y": {"easy": (80, 100), "hard": (2, 10)}}

for model, groups in results.items():
    easy = Fraction(*groups["easy"])
    hard = Fraction(*groups["hard"])
    pooled = Fraction(groups["easy"][0] + groups["hard"][0], groups["easy"][1] + groups["hard"][1])
    same_weights = (easy + hard) / 2
    print(f"{model}: easy {float(easy):.0%}  hard {float(hard):.0%}  "
          f"pooled {pooled} ≈ {float(pooled):.1%}  equal weights {float(same_weights):.0%}")
```
<!-- out:005-16 -->
```text
X: easy 90%  hard 30%  pooled 39/110 ≈ 35.5%  equal weights 60%
Y: easy 80%  hard 20%  pooled 41/55 ≈ 74.5%  equal weights 50%
```

`results` is a **nested dictionary**: its outer keys are model names, and each outer value is another dictionary whose keys are `"easy"` and `"hard"`. For model X, `results["X"]` gives that inner dictionary. In `for model, groups in results.items()`, the first pass binds `model` to `"X"` and `groups` to its inner dictionary. `groups["easy"]` then gives the pair `(9, 10)`; `[0]` selects its first entry, 9.

In the code, `Fraction(*groups["easy"])` unpacks the pair `(9, 10)` into the two arguments of `Fraction`; the star means "spread this pair out". `groups["easy"][0]` is the first entry of the pair (the correct count) and `groups["easy"][1]` is the second (the question count). A reversal of this kind, where every group favours one side and the pooled total favours the other, is known as Simpson's paradox; the secondary sources below point to a longer treatment.

## Notebook

The companion notebook is [pq005_ratios_percentages_and_units.ipynb](../../../notebooks/prereq_steps/pq005_ratios_percentages_and_units.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the fraction for long division, the old and new values of a change, the group counts for a weighted mean, the run records and times, and a byte count. The notebook draws this lesson's figures live from your numbers and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq005_ratios_percentages_and_units.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. National Institute of Standards and Technology, "Definitions of the SI units: The binary prefixes", <https://physics.nist.gov/cuu/Units/binary.html>, accessed 2026-12-08. States the binary prefixes kibi, mebi, gibi and tebi, the examples "1 MB = 10^6 B = 1 000 000 B" and "1 MiB = 2^20 B = 1 048 576 B", and "1 GiB = 2^30 B = 1 073 741 824 B". Used in "Unit conversion by cancellation" and its step-by-step part, and in Problem 6.
2. Bureau International des Poids et Mesures, "SI prefixes", <https://www.bipm.org/en/measurement-units/si-prefixes>, accessed 2026-12-08. Lists kilo (10^3), mega (10^6), giga (10^9) and tera (10^12) as decimal multiples. Used for the decimal prefixes.
3. Python Software Foundation, "Built-in Functions: `round`", Python 3.13 documentation, <https://docs.python.org/3.13/library/functions.html#round>, accessed 2026-12-08. States that when two multiples are equally close "rounding is done toward the even choice", and gives the note that `round(2.675, 2)` gives `2.67`. Used in "Step by step: decimal place value", snippet 005-02.
4. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. States that "most decimal fractions cannot be represented exactly as binary fractions". Used for the definition of a float in snippet 005-02.
5. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States the `Fraction(numerator, denominator)` constructor and that a zero denominator raises `ZeroDivisionError`. The string-input rule requires a string that "represents a finite value and is accepted by the `float` constructor". Decimal and scientific-notation strings meeting that condition are accepted; the special strings `'inf'` (infinity) and `'nan'` (not a number) are rejected. Used in every snippet that builds a `Fraction`, and for the error shown in snippet 005-06.
6. Python Software Foundation, "`decimal` — Decimal fixed-point and floating-point arithmetic", Python 3.13 documentation, <https://docs.python.org/3.13/library/decimal.html>, accessed 2026-12-08. Defines `ROUND_HALF_EVEN` ("ties going to nearest even integer"), `ROUND_HALF_UP` ("ties going away from zero") and `quantize`. Used in snippet 005-02.
7. NumPy Developers, "`numpy.average`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.average.html>, accessed 2026-12-08. Gives the calculation `avg = sum(a * weights) / sum(weights)`. Used in snippet 005-07.

8. Python Software Foundation, "Expressions: Generator expressions", Python 3.13 documentation, <https://docs.python.org/3.13/reference/expressions.html#generator-expressions>, accessed 2026-12-08. States: "The parentheses can be omitted on calls with only one argument." Used for the generator passed to `sum` in snippet 005-09.
9. Python Software Foundation, "Format Specification Mini-Language", Python 3.13 documentation, <https://docs.python.org/3.13/library/string.html#format-specification-mini-language>, accessed 2026-12-08. Defines alignment, minimum field width and decimal precision. Used for `:>5` and `:7.4f` in snippet 005-13.

**Secondary sources to expand with**

- OpenStax, *Prealgebra 2e*, section 5.1 "Decimals", <https://openstax.org/books/prealgebra-2e/pages/5-1-decimals>: more practice at naming, comparing and rounding decimals, and the word-name reading ("fifteen and sixty-eight hundredths") that this lesson's "ones, tenths, hundredths" reading comes from.
- OpenStax, *Prealgebra 2e*, section 6.1 "Understand Percent", <https://openstax.org/books/prealgebra-2e/pages/6-1-understand-percent>: defines a percent as "a ratio whose denominator is 100" and drills conversion among percents, fractions and decimals.
- Wikipedia, "Percentage point", <https://en.wikipedia.org/wiki/Percentage_point>: a short reference for the difference between a percentage point and a percent, with the example of 40 percent rising to 44 percent.
- Wikipedia, "Simpson's paradox", <https://en.wikipedia.org/wiki/Simpson%27s_paradox>: the reversal in Problem 7 in general form, with the 1973 Berkeley admissions data and the kidney-stone treatment example.

**Unverified**

- Nothing in this lesson's added text rests on an unopened source. The added text cites the Python 3.13 documentation pages, which match the Python installed here.

[Previous lesson](004_fractions.md) · [Next lesson](006_powers_roots_and_scale.md)
