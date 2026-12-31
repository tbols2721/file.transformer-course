# Powers roots and scientific notation

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The Python words used here (`for`, `def`, `print(f"...")`, `try` and `except`, lists) were explained at first use in the step-by-step parts of [lesson 005](005_ratios_percentages_and_units.md); each gets a one-line reminder here when it returns.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

Powers express repeated multiplication compactly. They describe squared error, dimensional scaling, exponentially growing possibilities, and the very large or small quantities used in AI. Roots undo powers under stated domain restrictions.

## Prerequisites

[Lesson 005](005_ratios_percentages_and_units.md). You should understand fractions, signed arithmetic, decimal notation, and units.

## Learning goals

Interpret integer powers, derive exponent rules, use zero and negative exponents with appropriate restrictions, calculate square roots, convert scientific notation, and compare linear, quadratic, and exponential growth.

## Bases and exponents

In `2^4`, two is the **base** and four is the **exponent**. For a positive integer exponent, a power repeats the base as a factor:

```text
2^4 = 2 × 2 × 2 × 2 = 16
```

`a^2` is read “a squared” and `a^3` is read “a cubed.” The names come from area and volume. A square with side length a has area `a × a`; a cube has volume `a × a × a`. If a is measured in meters, area is measured in square meters and volume in cubic meters. Units also get raised to powers.

Repeated addition and repeated multiplication differ. Four groups of two give `4 × 2 = 8`; four factors of two give `2^4 = 16`. A growth model repeatedly doubling a quantity uses powers, not a multiplier equal to the number of doublings.

### Step by step: bases and exponents

#### Idea 1: a power counts how many times the base is used as a factor

**Say it aloud.** Read `2^4` symbol by symbol as "two to the fourth power", "two to the fourth" or "two to the power four". All three are standard. By meaning: "four factors of two multiplied together." A **factor** is a number that is being multiplied. Do not read `2^4` as "two times four": that is `2 × 4 = 8`, a different number. Read `2^4 = 2 × 2 × 2 × 2 = 16` as "two to the fourth equals two times two times two times two, which equals sixteen". The small raised number is the **exponent**; the number it sits on is the **base**; the whole expression, and also its value, is called a **power**.

**How to think about it.**

1. *What kind of object is this?* `2^4` is one number, 16. The notation is an instruction for computing it.
2. *What are the two inputs, and are they interchangeable?* The base says which number is multiplied. The exponent says how many copies are multiplied. They play different roles, and swapping them usually changes the value: `2^3 = 8` and `3^2 = 9`.
3. *What kind of number is the exponent here?* In this section, a positive integer: 1, 2, 3 and so on. It is a count of factors. Later sections extend the meaning to zero and to negative integers.
4. *What is the smallest example?* `a^1` is one factor of `a`, so `a^1 = a`. For example `7^1 = 7`.
5. *How many multiplications are done?* One fewer than the exponent. Four factors need three multiplication signs between them.
6. *What is it not saying?* A power is not repeated addition. `4 × 2` adds four twos; `2^4` multiplies four twos.

**By hand, every step.** Evaluate `2^4`.

1. Write out the factors: `2^4 = 2 × 2 × 2 × 2`. (Definition of a positive integer power: four factors.)
2. Multiply the first two factors: `2 × 2 = 4`. Now the product is `4 × 2 × 2`.
3. Multiply by the third factor: `4 × 2 = 8`. Now the product is `8 × 2`.
4. Multiply by the fourth factor: `8 × 2 = 16`.

Check by a different route: group the four factors into two pairs. `(2 × 2) × (2 × 2) = 4 × 4 = 16`. Grouping does not change a product (the associative law of multiplication). The check agrees.

Evaluate `3^4` the same way: `3 × 3 = 9`, `9 × 3 = 27`, `27 × 3 = 81`. Check by pairs: `9 × 9 = 81`.

Evaluate `10^3`: `10 × 10 = 100`, `100 × 10 = 1000`. A power of ten with a positive integer exponent is a one followed by that many zeros. This fact drives the scientific notation section.

**In Python, line by line.** Python writes a power with two stars. This snippet first computes `2^4` with a loop, one multiplication per pass, and then with the built-in operator.

<!-- run:006-01 -->
```python
base = 2
exponent = 4

product = 1
for count in range(1, exponent + 1):
    product = product * base
    print(f"after {count} factor(s) of {base}: {product}")

print("with the operator:", base ** exponent)
print("3 ** 4 =", 3 ** 4, "  10 ** 3 =", 10 ** 3, "  7 ** 1 =", 7 ** 1)
print("2 ** 3 =", 2 ** 3, " but 3 ** 2 =", 3 ** 2)
print("the caret is a different operator: 2 ^ 4 =", 2 ^ 4)
```
<!-- out:006-01 -->
```text
after 1 factor(s) of 2: 2
after 2 factor(s) of 2: 4
after 3 factor(s) of 2: 8
after 4 factor(s) of 2: 16
with the operator: 16
3 ** 4 = 81   10 ** 3 = 1000   7 ** 1 = 7
2 ** 3 = 8  but 3 ** 2 = 9
the caret is a different operator: 2 ^ 4 = 6
```

Line by line:

- `base = 2` and `exponent = 4` attach names to the two inputs. A single `=` is assignment: "base gets two".
- `product = 1` starts the running product at one. One is the right start because multiplying by one changes nothing; a start of zero would keep the product at zero for ever.
- `for count in range(1, exponent + 1):` runs the indented lines once for each `count` from 1 to 4. (`range(1, 5)` produces 1, 2, 3, 4.)
- `product = product * base` multiplies the running product by one more factor and stores the result under the same name. Say: "product gets product times base". After the four passes, `product` holds 2, 4, 8, 16 in turn, as the printed lines show.
- `base ** exponent` is the built-in power. Say: "base to the power exponent" or "base star star exponent". It prints 16, the same as the loop.
- The next two lines print more powers. `2 ** 3` is 8 and `3 ** 2` is 9: base and exponent are not interchangeable.
- The last line shows a trap. In written mathematics this course types a power as `2^4`. In Python the caret `^` is a different operator (it compares the binary digits of two integers), and `2 ^ 4` prints `6`. No error is raised.

**Common mistake.** Typing the mathematical `^` in Python. The run above shows `2 ^ 4` giving `6` where `2 ** 4` gives `16`. Python does not complain, so the wrong number flows on into later lines. Notice it by testing a power whose value you know (`10 ^ 2` gives `8`, not `100`). The repair is to write `**` for every power in Python.

#### Idea 2: squared and cubed, and what happens to units

**Say it aloud.** Read `a^2` as "a squared" and `a^3` as "a cubed". By meaning: "a times a" and "a times a times a". Read `9 m^2` as "nine square metres", not "nine metres squared": nine metres squared would be `(9 m)^2 = 81 m^2`.

**How to think about it.** A unit is multiplied along with its number. A length times a length is an area, and its unit is the length unit times itself. So an exponent on a unit records how many length measurements were multiplied. Ask of any power "does the base carry a unit?" If it does, the result carries that unit raised to the same exponent.

**By hand, every step.** A square has side 3 m. Find its area. Then express the area in square centimetres.

1. Area of a square: side times side, `3 m × 3 m`. (Definition of area for a square.)
2. Multiply the numbers: `3 × 3 = 9`. Multiply the units: `m × m = m^2`. The area is `9 m^2`.
3. To convert, use `1 m = 100 cm` once for each factor of metres: `1 m^2 = 1 m × 1 m = 100 cm × 100 cm`. (Unit conversion by cancellation, lesson 005, applied to both factors.)
4. Multiply: `100 × 100 = 10,000`, so `1 m^2 = 10,000 cm^2`.
5. So `9 m^2 = 9 × 10,000 cm^2 = 90,000 cm^2`.

Check by a different route: convert the side first. 3 m is 300 cm. The area is `300 cm × 300 cm = 90,000 cm^2`. The check agrees. The tempting wrong answer is `900 cm^2`, from converting with a single factor of 100; the conversion ratio must be applied as many times as the unit's exponent.

**Picture.** Look at the four squares from left to right. Each is cut into unit squares, one unit on each side. The square of side 2 holds 4 unit squares, side 3 holds 9 and side 4 holds 16. Count the cells in one of them to confirm the label above it. Conclude that "a squared" is not a figure of speech: `a^2` counts the unit squares in a square of side `a`, and that is why the unit of area is the length unit squared.

![Four squares with sides one, two, three and four, cut into one, four, nine and sixteen unit squares](../../figures/006_squares.png)

#### Idea 3: repeated addition against repeated multiplication

**Say it aloud.** Read `4 × 2 = 8` as "four times two equals eight"; by meaning, "four twos added". Read `2^4 = 16` as "two to the fourth equals sixteen"; by meaning, "four twos multiplied". For a quantity that doubles `n` times, say "multiplied by two to the n", not "multiplied by two n".

**How to think about it.** Ask what one more step does, and name the starting value `s`. Adding 2 at each step gives `s + 2n` after `n` steps: the start plus the total added. Multiplying by 2 at each step gives `s × 2^n`: the start times the multiplication factor. Thus `2n` alone is the total only when the addition starts at 0; `2^n` alone is the total only when the doubling starts at 1. The amounts `2n` and `2^n` agree at `n = 1` and `n = 2`, then separate.

**By hand, every step.** A quantity starts at 1 and doubles four times.

1. After the first doubling: `1 × 2 = 2`.
2. After the second: `2 × 2 = 4`.
3. After the third: `4 × 2 = 8`.
4. After the fourth: `8 × 2 = 16`. The quantity has been multiplied by `2 × 2 × 2 × 2 = 2^4 = 16`.

The wrong model "four doublings multiply by `4 × 2 = 8`" predicts 8. The gap grows: after ten doublings the factor is `2^10 = 1024`, while `10 × 2 = 20`.

<!-- run:006-02 -->
```python
print(" n   n*2   2**n")
for n in range(1, 11):
    print(f"{n:2d}  {n * 2:4d}  {2 ** n:5d}")

print("add 2, starting at 1:", [1 + 2 * n for n in range(1, 5)])
print("double, starting at 3:", [3 * 2 ** n for n in range(1, 5)])
```
<!-- out:006-02 -->
```text
 n   n*2   2**n
 1     2      2
 2     4      4
 3     6      8
 4     8     16
 5    10     32
 6    12     64
 7    14    128
 8    16    256
 9    18    512
10    20   1024
add 2, starting at 1: [3, 5, 7, 9]
double, starting at 3: [6, 12, 24, 48]
```

In the f-string, `{n:2d}` prints the whole number `n` in a space two characters wide (`d` stands for a decimal whole number), which lines the columns up. The middle column grows by 2 on each row. The right column doubles on each row. They are equal on the rows `n = 1` and `n = 2`; at `n = 10` they are 20 and 1024.

The last two lines use a **list comprehension**, a short loop that builds a list. Read `[1 + 2 * n for n in range(1, 5)]` as "for each n from one through four, compute one plus two times n and collect the results in order". Starting at 1 and adding 2 gives 3, 5, 7, 9: the final total is `1 + 4 × 2 = 9`. Starting at 3 and doubling gives 6, 12, 24, 48: the final total is `3 × 2^4 = 48`. The start must remain in both calculations.

**Why a researcher cares.** Counts in machine learning are powers. A table of numbers with `d` rows and `d` columns holds `d^2` entries; the main tutorial's [Chapter 8, section 8.12](../../../tutorial/08_math_deep_dive.md), "Counting parameters exactly", counts `4(d^2 + d)` parameters for one multi-head attention block, with `d = 512` in the base model. With `n` binary digits there are `2^n` patterns; [Math Foundations 1D, unit L.9](../../../tutorial/00_math_foundations_1d_exponents_and_logarithms.md), "Powers of two and bits", builds on that. A researcher who confuses `2n` with `2^n` or `n^2` misjudges memory and running time by factors of thousands, not by a few percent.

## Deriving exponent rules

Multiplying powers with the same base joins their factors:

```text
2^3 × 2^2 = (2 × 2 × 2) × (2 × 2) = 2^5
a^m × a^n = a^(m+n)
```

For positive integer m and n this follows directly from counting the factors. Taking a power of a power repeats a whole group of factors:

```text
(2^3)^2 = (2 × 2 × 2) × (2 × 2 × 2) = 2^6
(a^m)^n = a^(mn)
```

Dividing powers cancels shared factors when the base is nonzero:

```text
2^5 / 2^3 = (2 × 2 × 2 × 2 × 2)/(2 × 2 × 2) = 2^2
a^m / a^n = a^(m-n), for a ≠ 0
```

These rules are about multiplying or dividing powers. There is no rule saying `a^m + a^n = a^(m+n)`: `2^2 + 2^3 = 4 + 8 = 12`, whereas `2^5 = 32`.

### Step by step: deriving the exponent rules

Each rule below is proved by counting factors. Throughout this section, `m` and `n` are positive integers, because so far a power is defined only as "that many factors". The next section removes that limit.

#### Rule 1: the product rule, `a^m × a^n = a^(m+n)`

**Say it aloud.** Read `a^m × a^n = a^(m+n)` as "a to the m, times a to the n, equals a to the quantity m plus n". By meaning: "m factors of a followed by n more factors of a make m plus n factors of a." The short form to remember: same base, multiply the powers, add the exponents. Do not say "multiply the exponents" here.

**How to think about it.**

1. *What kind of statement is this?* An identity: it holds for every allowed `a`, `m` and `n`, not for one chosen case.
2. *What is required?* The same base on both powers. `2^3 × 5^2` has two different bases, and the rule says nothing about it.
3. *What is fixed and what varies?* The base stays the same. The exponents combine.
4. *What is it not saying?* It is a rule about multiplying powers. It does not apply to adding them.

**By hand, every step.** First with numbers: simplify `2^3 × 2^2`.

1. Expand the first power: `2^3 = 2 × 2 × 2`. (Definition: three factors.)
2. Expand the second power: `2^2 = 2 × 2`. (Definition: two factors.)
3. Write the product: `(2 × 2 × 2) × (2 × 2)`.
4. Remove the parentheses: `2 × 2 × 2 × 2 × 2`. (Associative law: grouping does not change a product.)
5. Count the factors: `3 + 2 = 5`. So the product is `2^5`. (Definition of a power, read from right to left.)

Check by a different route: compute the values. `2^3 = 8` and `2^2 = 4`, and `8 × 4 = 32`. Separately `2^5 = 2 × 2 × 2 × 2 × 2 = 32`. The check agrees.

Now with symbols. What is to be shown: `a^m × a^n = a^(m+n)`. What may be assumed: `m` and `n` are positive integers, and a power with a positive integer exponent means that many factors.

1. `a^m` is a product of `m` factors of `a`. (Definition; uses "m is a positive integer".)
2. `a^n` is a product of `n` factors of `a`. (Definition; uses "n is a positive integer".)
3. `a^m × a^n` is the first product times the second. Writing them side by side gives a single product of factors of `a`. (Associative law.)
4. The number of factors is `m + n`. (Counting: `m` things followed by `n` more things.)
5. A product of `m + n` factors of `a` is `a^(m+n)`. (Definition, since `m + n` is a positive integer.)

Nothing was assumed about `a`: it can be any number, including zero or a negative number.

#### Rule 2: the power rule, `(a^m)^n = a^(mn)`

**Say it aloud.** Read `(a^m)^n = a^(mn)` as "the quantity a to the m, all to the n, equals a to the quantity m times n". By meaning: "n copies of a group of m factors make m times n factors." Short form: a power of a power, multiply the exponents.

**How to think about it.** The outer exponent counts groups. The inner exponent counts factors in each group. Equal groups call for multiplication (lesson 002). Ask "where are the parentheses?": `(2^3)^2` and `2^(3^2)` are different. The first is `8^2 = 64`. The second is `2^9 = 512`.

**By hand, every step.** Simplify `(2^3)^2`.

1. The outer exponent 2 says: two factors of the base, and the base is the whole group `2^3`. So `(2^3)^2 = 2^3 × 2^3`. (Definition of a power.)
2. Expand each group: `(2 × 2 × 2) × (2 × 2 × 2)`. (Definition.)
3. Count: 2 groups of 3 factors is `2 × 3 = 6` factors. (Equal groups.)
4. So `(2^3)^2 = 2^6`.

Check by a different route: values. `2^3 = 8`, and `8^2 = 64`. Separately `2^6 = 64`. The check agrees. A second check: step 1 with the product rule gives `2^3 × 2^3 = 2^(3+3) = 2^6`.

With symbols: `(a^m)^n` is `n` factors of `a^m` (definition). Each factor `a^m` is `m` factors of `a` (definition). `n` groups of `m` factors is `m × n` factors (equal groups). So `(a^m)^n = a^(mn)`.

#### Rule 3: the quotient rule, `a^m / a^n = a^(m-n)` for `a ≠ 0`

**Say it aloud.** Read `a^m / a^n = a^(m-n), for a ≠ 0` as "a to the m divided by a to the n equals a to the quantity m minus n, for a not equal to zero". By meaning: "each factor below the bar cancels one factor above it." Say the condition aloud every time.

**How to think about it.** Ask "what makes cancelling legal?" Cancelling a common factor divides the numerator and the denominator by that factor (lesson 004), and division by zero is not defined. So the base must be nonzero. In this section take `m` larger than `n`, so that `m - n` is still a positive integer and the result is still "that many factors". The next section asks what to do when `m = n` or `m < n`.

**By hand, every step.** Simplify `2^5 / 2^3`.

1. Expand the numerator: `2 × 2 × 2 × 2 × 2`. (Definition: five factors.)
2. Expand the denominator: `2 × 2 × 2`. (Definition: three factors.)
3. Cancel one factor of 2 above against one below. Do this three times. (Cancelling a common nonzero factor; allowed because `2 ≠ 0`.)
4. Above the bar `5 - 3 = 2` factors remain; below the bar the product is 1. So the quotient is `2 × 2 = 2^2`.

Check by a different route: values. `2^5 = 32` and `2^3 = 8`, and `32 ÷ 8 = 4 = 2^2`. The check agrees. A second check: multiply back with the product rule. `2^2 × 2^3 = 2^(2+3) = 2^5`.

Where the hypothesis is used: step 3. With `a = 0` the denominator `0^n` is 0, and the quotient is not defined at all.

**Picture.** Look at the three rows from top to bottom. Every small box is one factor of 2. In the top row, a group of three striped boxes is multiplied by a group of two dotted boxes; put together they are five boxes, so the exponents add. In the middle row, a group of three boxes appears twice, in two rows; two rows of three is six boxes, so the exponents multiply. In the bottom row, five boxes sit above a division bar and three below; each box below crosses out one box above, leaving two, so the exponents subtract. Conclude that each rule is a statement about counting boxes, and that the addition rule people wish for has no such picture.

![Three rows of boxes, one box per factor of two, showing the product rule as joining groups, the power rule as rows of groups, and the quotient rule as cancelling](../../figures/006_exponent_rules.png)

**Moving picture.** [Powers count factors and move the decimal](../../viz/pages/006_powers_and_exponent_rules.html) It joins the factors in 2³ × 2² = 2⁵, cancels the factors in 2⁵ ÷ 2³ = 2², and continues the divide-by-two pattern to 2⁻³ = 1/8. It then places the lesson’s positive quantities on a powers-of-ten strip and moves the decimal in 45000 = 4.5 × 10⁴ and 0.00072 = 7.2 × 10⁻⁴. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for the base, ladder exponent and decimal shift, a switch between the two decimal examples, 2 questions to answer before you look, and a Python program that prints the same numbers. First write out the factors of 2⁵ ÷ 2³ and convert 0.00072 by hand.

#### Adding powers does not mean adding exponents

**Say it aloud.** Read `2^2 + 2^3 = 12` as "two squared plus two cubed equals twelve". Say: "when adding powers, I cannot in general combine them by adding their exponents; I can sometimes simplify by factoring."

**How to think about it.** A single counterexample disproves a claimed identity. The claim "`a^m + a^n = a^(m+n)` for all values" fails for `a = 2`, `m = 2`, `n = 3`. One failure is enough.

**By hand, every step.**

1. `2^2 = 2 × 2 = 4`. (Definition.)
2. `2^3 = 2 × 2 × 2 = 8`. (Definition.)
3. `2^2 + 2^3 = 4 + 8 = 12`. (Addition.)
4. `2^(2+3) = 2^5 = 32`. (Definition.)
5. `12 ≠ 32`. The claimed rule is false.

What can be done with a sum of powers: factor out the smaller power. `2^2 + 2^3 = 2^2 + 2^2 × 2 = 2^2 × (1 + 2) = 4 × 3 = 12`. (Product rule read backwards, then the distributive law.)

**In Python, line by line.** The snippet tests each rule on every combination of a few bases and exponents. A test of many cases is evidence. The proofs above are what make the rules true for all cases.

<!-- run:006-03 -->
```python
bases = [2, 3, -5, 10]
exponents = [1, 2, 3, 4, 5]

checked = 0
for a in bases:
    for m in exponents:
        for n in exponents:
            assert a ** m * a ** n == a ** (m + n)
            assert (a ** m) ** n == a ** (m * n)
            if m > n:
                assert a ** m // a ** n == a ** (m - n)
            checked = checked + 1
print("combinations checked:", checked)

print("2**3 * 2**2 =", 2 ** 3 * 2 ** 2, " 2**5 =", 2 ** 5)
print("(2**3)**2 =", (2 ** 3) ** 2, " 2**6 =", 2 ** 6)
print("2**5 // 2**3 =", 2 ** 5 // 2 ** 3, " 2**2 =", 2 ** 2)
print("2**2 + 2**3 =", 2 ** 2 + 2 ** 3, " 2**5 =", 2 ** 5)
print("2**3**2 =", 2 ** 3 ** 2, " (2**3)**2 =", (2 ** 3) ** 2)
print("2**3 * 3**2 =", 2 ** 3 * 3 ** 2, " 6**5 =", 6 ** 5)
```
<!-- out:006-03 -->
```text
combinations checked: 100
2**3 * 2**2 = 32  2**5 = 32
(2**3)**2 = 64  2**6 = 64
2**5 // 2**3 = 4  2**2 = 4
2**2 + 2**3 = 12  2**5 = 32
2**3**2 = 512  (2**3)**2 = 64
2**3 * 3**2 = 72  6**5 = 7776
```

Line by line:

- `bases` and `exponents` are lists of values to try. The base `-5` is included because none of the proofs requires a positive base. The quotient rule requires a nonzero base, which is why `0` is absent from the list.
- The three `for` lines are **nested loops**: for each base, for each `m`, for each `n`. There are `4 × 5 × 5 = 100` combinations.
- `assert` followed by a comparison checks that the comparison is true. If it is false, the program stops with an `AssertionError`. If it is true, nothing is printed. Say: "assert that a to the m times a to the n equals a to the m plus n".
- In `a ** m * a ** n`, Python computes the powers before the multiplication (powers come before multiplication in the operation order, lesson 003).
- `if m > n:` limits the quotient check to the case proved in this section. `//` is floor division (lesson 002). Here its result equals the exact quotient because the denominator divides the numerator.
- `checked` counts the combinations, and the program prints 100: all assertions passed.
- The next four prints show the lesson's own examples: 32 and 32; 64 and 64; 4 and 4; then 12 against 32 for the false rule that adds exponents in a sum.
- `2 ** 3 ** 2` prints 512. Python reads a tower of powers from the right: it computes `3 ** 2 = 9` first and then `2 ** 9`. With parentheses, `(2 ** 3) ** 2` is 64.
- The last line multiplies powers with different bases: `2^3 × 3^2 = 8 × 9 = 72`. Multiplying the bases and adding the exponents would give `6^5 = 7776`.

**Common mistake.** Applying the product rule to a sum, or to different bases. The run shows `2**2 + 2**3` is 12, not 32, and `2**3 * 3**2` is 72, not 7776. A second mistake is to drop the parentheses in a power of a power: `2**3**2` is 512, not 64. Notice each one by substituting small numbers and computing both sides. The repair: before using a rule, say its condition aloud ("same base, multiplying"), and write parentheses around a power that is itself raised to a power.

**Why a researcher cares.** Scaling arguments are exponent-rule arithmetic. "If the sequence is twice as long, how many more attention scores are there?" is `(2n)^2 = 2^2 × n^2 = 4n^2`, four times as many (the growth section below does this step by step). Unit prefixes combine the same way: a million values times a thousand bytes each is `10^6 × 10^3 = 10^9` bytes. The main tutorial's [Chapter 8, section 8.13](../../../tutorial/08_math_deep_dive.md) compares the costs `n^2 d` and `n d^2`; reading that table needs these rules and nothing more. A wrong exponent in such an estimate is not a rounding error: it changes the answer by a factor that grows with the size of the problem.

## Zero and negative exponents

For nonzero a, `a^m/a^m = 1`. The quotient rule gives `a^(m-m) = a^0`, so define `a^0 = 1` for `a ≠ 0` to preserve the rule.

For a negative exponent, dividing one by a positive power gives:

```text
a^(-n) = 1/a^n, for a ≠ 0 and positive integer n
2^(-3) = 1/8
10^(-2) = 1/100 = 0.01
```

A negative exponent does not make the value negative; it takes a reciprocal. A negative base is a separate matter. `(-2)^3 = -8` but `(-2)^4 = 16`, because an odd number of negative factors leaves a negative sign while an even number pairs them off.

Zero to a positive integer power is zero. Zero to a negative power would require division by zero and is undefined. `0^0` is context dependent; elementary real exponent laws here leave it unspecified. Python evaluates `0 ** 0` as one, which is a language convention rather than permission to apply every limiting argument to `0^0`.

### Step by step: zero and negative exponents

#### Idea 1: `a^0 = 1` is a definition chosen to keep the quotient rule true

**Say it aloud.** Read `a^0 = 1 for a ≠ 0` as "a to the zero equals one, for a not equal to zero". Other standard readings are "a to the power zero" and "a to the zeroth power". By meaning: "no factors of a at all; the product that has not been multiplied by anything, which is one." Do not say "a to the zero is zero".

**How to think about it.**

1. *What kind of statement is this?* A definition, not a theorem. "Zero factors" was not covered by the original meaning of a power, so a value has to be chosen.
2. *What guides the choice?* The wish that the rules already proved keep working. This is how mathematics extends an idea: choose the new meaning so that the old laws survive.
3. *What does the pattern say?* Going down one exponent divides by the base: `2^3 = 8`, `2^2 = 4`, `2^1 = 2`. One more step down divides 2 by 2 and gives 1.
4. *What would break it?* `a = 0`. The argument divides by `a^m`, and that is zero when `a` is zero.
5. *What is it not saying?* It does not say anything about `0^0`.

**By hand, every step.** What is to be shown: if the quotient rule is to hold when the two exponents are equal, then `a^0` must be 1. What may be assumed: `a ≠ 0` and `m` is a positive integer.

1. `a^m` is not zero. (A product of nonzero numbers is nonzero. This uses `a ≠ 0`.)
2. `a^m / a^m = 1`. (Any nonzero number divided by itself is one. This uses step 1.)
3. If the quotient rule applied with `n = m`, it would give `a^m / a^m = a^(m-m)`. (The rule, used outside the case where it was proved.)
4. `m - m = 0`, so that would read `a^m / a^m = a^0`. (Subtraction.)
5. Steps 2 and 4 describe the same quotient. For them to agree, `a^0` must equal 1. So define `a^0 = 1` for `a ≠ 0`. (Definition.)

With numbers: `2^3 / 2^3 = 8/8 = 1`, and the rule would call it `2^(3-3) = 2^0`. So `2^0 = 1`.

Check by a different route: the product rule should also survive. `2^3 × 2^0` should equal `2^(3+0) = 2^3 = 8`. With the definition, `2^3 × 2^0 = 8 × 1 = 8`. The check agrees. Any value for `2^0` other than 1 would break it.

#### Idea 2: `a^(-n) = 1/a^n` is the same kind of definition

**Say it aloud.** Read `a^(-n) = 1/a^n` as "a to the negative n equals one over a to the n". By meaning: "the reciprocal of n factors of a", or "divide by a, n times". Read `2^(-3) = 1/8` as "two to the negative three equals one eighth". Do not say "two to the minus three is minus eight": the negative sign is in the exponent, and it does not make the value negative.

**How to think about it.** Ask where the minus sign is. A minus sign in the exponent means "reciprocal". A minus sign on the base means "the base is a negative number". They are separate, and both can be present: `(-2)^(-3)` has a negative base and a negative exponent. Ask also what the smallest example is: `a^(-1) = 1/a`, the reciprocal of `a`.

**By hand, every step.** What is to be shown: if the quotient rule is to hold when the lower exponent is larger, then `a^(-n)` must be `1/a^n`. Assume `a ≠ 0` and `n` is a positive integer.

1. Consider the quotient `a^0 / a^n`. (A quotient of two powers of the same base; the denominator is nonzero because `a ≠ 0`.)
2. `a^0 = 1`, so the quotient is `1/a^n`. (Definition from Idea 1.)
3. If the quotient rule applied, it would give `a^0 / a^n = a^(0-n) = a^(-n)`. (The rule, extended; `0 - n = -n`.)
4. For steps 2 and 3 to agree, define `a^(-n) = 1/a^n`. (Definition.)

With numbers: evaluate `2^(-3)`.

1. `2^(-3) = 1/2^3`. (Definition of a negative exponent.)
2. `2^3 = 2 × 2 × 2 = 8`. (Definition of a positive power.)
3. `2^(-3) = 1/8`.
4. As a decimal: `1 ÷ 8 = 0.125`. (Long division, lesson 005.)

Evaluate `10^(-2)`: `1/10^2 = 1/100 = 0.01`. A negative power of ten is a one in that decimal place: `10^(-1)` is one tenth, `10^(-2)` is one hundredth.

Check by a different route: a power and its negative-exponent partner should multiply to one. By the product rule `2^3 × 2^(-3) = 2^(3-3) = 2^0 = 1`. By values `8 × 1/8 = 1`. The check agrees.

Evaluate `(1/2)^(-3)`, a fraction base: `1/(1/2)^3 = 1/(1/8) = 8`. A negative integer exponent `-n` on a nonzero fraction turns the fraction over **and raises it to the positive exponent `n`**: `(p/q)^(-n) = (q/p)^n`, for nonzero `p` and `q` and positive integer `n`. Here `(1/2)^(-3) = 2^3 = 8`. For another check, `(2/3)^(-2) = (3/2)^2 = 9/4`. A zero fraction has no reciprocal.

**Picture.** Look at the row of boxes from right to left. Each box holds a power of 2, with the power written above it and its value inside. Start at `2^4 = 16` on the right. Each step left divides by 2: 16, 8, 4, 2. The striped boxes are the positive exponents. Keep stepping left past `2^1 = 2`: the next value is 1, in the plain box, labelled `2^0`. Keep going: one half, one quarter, one eighth, in the dotted boxes labelled with negative exponents. Conclude two things. The definitions `2^0 = 1` and `2^(-n) = 1/2^n` are what the divide-by-two pattern produces on its own. And every value in the row is positive: a negative exponent never made a negative number.

![A row of eight boxes holding the powers of two from one eighth to sixteen, with arrows showing that a step right multiplies by two and a step left divides by two](../../figures/006_power_ladder.png)

#### Idea 3: negative bases, and the base zero

**Say it aloud.** Read `(-2)^3 = -8` as "negative two, cubed, equals negative eight", or "the cube of negative two". Read `-2^4` as "the negative of two to the fourth"; it equals negative sixteen. Read `(-2)^4` as "negative two, to the fourth"; it equals positive sixteen. Read `0^0` as "zero to the zero".

**How to think about it.** For a negative base, count the negative factors. Each pair of negative factors multiplies to a positive number (lesson 003). An even exponent leaves no factor unpaired, so the result is positive. An odd exponent leaves one unpaired, so the result is negative. For the base zero, ask what each rule would need: `0^n` for positive `n` is a product of zeros, which is zero. `0^(-n)` would be `1/0^n = 1/0`, a division by zero, so it is undefined. `0^0` is left unspecified by the argument in Idea 1, because that argument divided by `a^m`.

**By hand, every step.**

1. `(-2)^3 = (-2) × (-2) × (-2)`. (Definition.)
2. `(-2) × (-2) = 4`. (A negative times a negative is positive.)
3. `4 × (-2) = -8`. (A positive times a negative is negative.) So `(-2)^3 = -8`.
4. `(-2)^4 = (-2)^3 × (-2) = -8 × (-2) = 16`. (Product rule, then negative times negative.)
5. `-2^4` without parentheses: the power is computed first, `2^4 = 16`, then the negative is applied: `-16`. (Operation order, lesson 003: powers before the negative sign.)
6. `(-2)^(-3) = 1/(-2)^3 = 1/(-8) = -1/8`. (Definition of a negative exponent, then step 3.) The value is negative because the base is negative and the exponent is odd, not because the exponent is negative.

Check by a different route: `(-2)^4 = ((-2)^2)^2 = 4^2 = 16`. (Power rule.) The check agrees.

**In Python, line by line.**

<!-- run:006-04 -->
```python
from fractions import Fraction

print("exact ladder for base 2:")
for k in range(4, -4, -1):
    print(f"  2^{k:2d} = {Fraction(2) ** k}")

print("int with a negative exponent gives a float:", 2 ** -3, 10 ** -2)
print("Fraction keeps it exact:", Fraction(2) ** -3, Fraction(10) ** -2, Fraction(1, 2) ** -3)
print("product rule across zero:", Fraction(2) ** 3 * Fraction(2) ** -3)

print("(-2)**3 =", (-2) ** 3, "  (-2)**4 =", (-2) ** 4, "  -2**4 =", -2 ** 4)
print("(-2)**-3 exactly:", Fraction(-2) ** -3)

print("0**3 =", 0 ** 3, "  0**0 =", 0 ** 0)
try:
    0 ** -1
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:006-04 -->
```text
exact ladder for base 2:
  2^ 4 = 16
  2^ 3 = 8
  2^ 2 = 4
  2^ 1 = 2
  2^ 0 = 1
  2^-1 = 1/2
  2^-2 = 1/4
  2^-3 = 1/8
int with a negative exponent gives a float: 0.125 0.01
Fraction keeps it exact: 1/8 1/100 8
product rule across zero: 1
(-2)**3 = -8   (-2)**4 = 16   -2**4 = -16
(-2)**-3 exactly: -1/8
0**3 = 0   0**0 = 1
ZeroDivisionError: 0.0 cannot be raised to a negative power
```

Line by line:

- `range(4, -4, -1)` counts downward: 4, 3, 2, 1, 0, -1, -2, -3. The third number is the step, and the end value -4 is not included.
- `Fraction(2) ** k` raises the exact fraction `2/1` to the power `k`. For negative `k` the result is an exact fraction such as `1/8`. The printed ladder matches the picture.
- `2 ** -3` with a plain integer base prints `0.125`, and `10 ** -2` prints `0.01`. Python's rule: a nonzero integer raised to a negative integer gives a float.
- With `Fraction` the same two powers print `1/8` and `1/100`. The extra expression `Fraction(1, 2) ** -3` prints `8`: turn `1/2` over, then cube it.
- `Fraction(2) ** 3 * Fraction(2) ** -3` prints `1`: the check from Idea 2.
- `(-2) ** 3` is `-8` and `(-2) ** 4` is `16`. `-2 ** 4` prints `-16`: Python, like written mathematics, applies the power before the negative sign.
- `Fraction(-2) ** -3` prints `-1/8`.
- `0 ** 3` is 0. `0 ** 0` prints 1: Python's documentation states that it defines `0 ** 0` to be 1. That is a convention of the language. The mathematics in this lesson leaves `0^0` unspecified.
- `0 ** -1` raises `ZeroDivisionError`. The message names `0.0` because Python converts the integers to floats when the exponent is negative. The `try` and `except` lines catch the error and print its name and message, so the program finishes normally.

**Common mistake.** Reading the minus sign in the exponent as a minus sign on the value: writing `2^(-3) = -8` or `2^(-3) = -6`. Run the check:

<!-- run:006-05 -->
```python
from fractions import Fraction

value = Fraction(2) ** -3
print("2^(-3) =", value)
print("is it negative?", value < 0)
print("is it -8?", value == -8, "  is it -6?", value == -6)
print("times 2^3 gives:", value * 2 ** 3)
```
<!-- out:006-05 -->
```text
2^(-3) = 1/8
is it negative? False
is it -8? False   is it -6? False
times 2^3 gives: 1
```

The value is `1/8`, a positive number smaller than one. Notice the mistake with the multiply-back check: `2^(-3) × 2^3` must be `2^0 = 1`, and `-8 × 8 = -64` is not 1. The repair is to read a negative exponent aloud as "one over": "two to the negative three is one over two cubed".

**Why a researcher cares.** Small quantities in training are written with negative exponents. The original Transformer paper sets the optimizer's small constant to `ε = 10^(-9)`, and this repository's code writes the same number as `eps=1e-9` ([code/transformer.py](../../../code/transformer.py), line 327; the notation `1e-9` is explained in the scientific notation section below). The main tutorial's [Chapter 10, section 10.4](../../../tutorial/10_training_and_inference.md) carries `ε = 10^(-9)` in its heading. A reader who takes `10^(-9)` for a negative number, or for a large one, cannot follow why that constant is added to a denominator: it is a tiny positive number, one billionth, there to keep a division away from zero.

## Square roots

**Real numbers** are the points on the continuous number line, including integers, fractions, and irrational values. For real `a ≥ 0`, the **square root** `√a` is the nonnegative number whose square is a. Thus `√9 = 3`, even though both positive three and negative three have square nine. The equation `x^2 = 9` has two solutions, `x = 3` and `x = -3`; the symbol `√9` selects the nonnegative one.

For any real x, `√(x^2) = |x|`, not always x. If `x = -4`, its square is 16 and the square root is positive four. A negative real number has no real square root because the square of a real number is nonnegative. Later, complex numbers will extend the setting.

Perfect squares include 0, 1, 4, 9, 16, 25, and 36. For a nonperfect square such as two, the square root lies between one and two. More tightly, `1.4^2 = 1.96` and `1.5^2 = 2.25`, so `1.4 < √2 < 1.5`. It is irrational: it cannot be represented exactly as a ratio of integers. Later proof lessons will prove that claim rather than simply use it.

For nonnegative real a and b, `√(ab) = √a × √b`. But square roots do not distribute over addition: `√(9 + 16) = 5`, while `√9 + √16 = 7`.

### Step by step: square roots

#### Idea 1: the square root symbol names one number, and the equation `x^2 = a` can have two solutions

**Say it aloud.** Read `√9 = 3` as "the square root of nine equals three", or "root nine is three". By meaning: "the nonnegative number whose square is nine is three." Read `x^2 = 9` as "x squared equals nine"; its solutions are "x equals three or x equals negative three". Do not say "the square root of nine is plus or minus three": the symbol `√` always names the nonnegative choice. The full name for that choice is the **principal square root**.

**How to think about it.**

1. *What kind of object is `√a`?* One number. It answers the question "which nonnegative number, multiplied by itself, gives `a`?"
2. *What inputs are allowed?* In the real numbers, `a ≥ 0`. A real number times itself is never negative (positive times positive is positive, negative times negative is positive, zero times zero is zero), so no real number squares to a negative `a`.
3. *What outputs can appear?* Only nonnegative numbers. `√a ≥ 0` always. The **domain** is the set of allowed inputs, here `a ≥ 0`. A **branch** chooses which inverse solution to return; the square-root symbol chooses the nonnegative, principal branch. At input zero the two sign choices coincide: both give zero.
4. *What is the difference between the symbol and the equation?* The equation `x^2 = 9` asks for every number that works; there are two. The symbol `√9` is defined to mean one of them, so that it can be used as a number in a calculation.
5. *What is the smallest example?* `√0 = 0` and `√1 = 1`.
6. *What is it not saying?* `√` does not "cancel" a square in every case. `√(x^2)` is `x` only when `x` is nonnegative.

**By hand, every step.** Find `√9`, and solve `x^2 = 9`.

1. Try nonnegative whole numbers and square each: `0^2 = 0`, `1^2 = 1`, `2^2 = 4`, `3^2 = 9`. (Definition of a square.)
2. `3` is nonnegative and `3^2 = 9`, so `√9 = 3`. (Definition of the square root.)
3. For the equation, `3` is a solution by step 2.
4. Test `-3`: `(-3)^2 = (-3) × (-3) = 9`. (Negative times negative is positive.) So `-3` is also a solution.
5. No other real number works: a positive number other than 3 has a square other than 9 (a larger side gives a larger square, a smaller side a smaller one), and the same holds for the negatives by step 4's sign rule. The solutions are `3` and `-3`.

Check by a different route: substitute both solutions back. `3 × 3 = 9` and `(-3) × (-3) = 9`. Both agree.

#### Idea 2: `√(x^2) = |x|`

**Say it aloud.** Read `√(x^2) = |x|` as "the square root of x squared equals the absolute value of x". By meaning: "squaring forgets the sign, and the square root returns the nonnegative size." Do not say "the root and the square cancel".

**By hand, every step.** With a number first: `x = -4`.

1. Square: `(-4)^2 = 16`. (Negative times negative.)
2. Take the root: `√16 = 4`, because `4 ≥ 0` and `4^2 = 16`. (Definition.)
3. Compare with `x`: `4 ≠ -4`. Compare with `|x|`: `|-4| = 4`. (Absolute value, lesson 003: distance from zero.) So `√((-4)^2) = |-4|`.

Now the proof for every real `x`. What is to be shown: `√(x^2) = |x|`. The definition of `√` says: `√a` is the number that (i) is nonnegative and (ii) has square `a`. So it is enough to show that `|x|` has both properties for `a = x^2`.

1. Case `x ≥ 0`. Then `|x| = x`. (Definition of absolute value.) It is nonnegative by the case assumption, and its square is `x^2`. Both properties hold.
2. Case `x < 0`. Then `|x| = -x`, which is positive. (Definition of absolute value; the negative of a negative number is positive.) Its square is `(-x) × (-x) = x × x = x^2`. (Negative times negative.) Both properties hold.
3. Every real `x` is in one of the two cases. So `|x|` is the nonnegative number whose square is `x^2`, which is the definition of `√(x^2)`.

Where the definition's word "nonnegative" was used: in both cases, to pick `|x|` and not `-|x|`, whose square is also `x^2`.

**Picture.** A **graph** shows a rule as a curve: each point's left-right position is an input `x`, and its height is the output for that input ([lesson 008](008_functions_coordinates_and_lines.md) treats graphs fully). Look first at the left panel. The curve is the rule "square the input"; it has the same height at `x` and at `-x`, so it is a symmetric bowl. The dashed horizontal line is at height 9. It crosses the curve twice, at the round marker (`x = 3`) and at the square marker (`x = -3`): those are the two solutions of `x^2 = 9`. The symbol `√9` names the round one. Now the right panel. The solid line is the rule "square the input, then take the square root"; the dashed line is the rule "return the input unchanged". For inputs to the right of zero the two lines lie on top of each other. For inputs to the left of zero the solid line rises while the dashed line falls. The marked point shows input `-4` giving output `4`. Conclude that `√(x^2)` is the V-shaped absolute value, and that it equals `x` only on the right half.

![Left, the curve of x squared crossed twice by the line at height nine; right, the V-shaped graph of the square root of x squared compared with the straight line y equals x](../../figures/006_sqrt_graph.png)

#### Idea 3: trapping a root that is not a whole number

**Say it aloud.** Read `1.4 < √2 < 1.5` as "one point four is less than root two, which is less than one point five". By meaning: "root two lies between one point four and one point five." Read `1.4^2 = 1.96` as "one point four squared equals one point nine six".

**How to think about it.** The fact that drives this method: for nonnegative numbers, a larger number has a larger square (a longer side gives a bigger square; [lesson 007](007_expressions_equations_and_inequalities.md) treats inequalities). So to compare a candidate `c` with `√2`, compare `c^2` with 2. If `c^2 < 2`, then `c < √2`. If `c^2 > 2`, then `c > √2`. Each comparison traps the root between two candidates, and each new decimal place tightens the trap. An **irrational** number is one that cannot be written as a fraction of two integers; `√2` is irrational ([lesson 010](../02_algebra/010_proofs_and_counterexamples.md) proves it), so its decimal digits neither stop nor repeat, and the trap can be tightened without end but never closed.

**By hand, every step.**

1. `1^2 = 1 < 2` and `2^2 = 4 > 2`. So `1 < √2 < 2`.
2. Try tenths. `1.4^2 = 1.4 × 1.4`. Compute `14 × 14 = 196` and place two decimal places: `1.96`. `1.96 < 2`, so `1.4 < √2`.
3. `1.5^2`: `15 × 15 = 225`, so `2.25`. `2.25 > 2`, so `√2 < 1.5`. Now `1.4 < √2 < 1.5`.
4. Try hundredths. `1.41^2`: `141 × 141 = 19881`, four decimal places: `1.9881 < 2`. So `1.41 < √2`.
5. `1.42^2`: `142 × 142 = 20164`, so `2.0164 > 2`. So `√2 < 1.42`. Now `1.41 < √2 < 1.42`.

Check by a different route: the known decimal value begins `1.41421356`, which lies between `1.41` and `1.42`.

**In Python, line by line.** The first snippet uses the `math` module. `math.sqrt` works with floats, so its results are approximations for roots that are not exact.

Read Python's `e` notation before running: `e` means "times ten to the power". Thus `1e-9` means `1 × 10^(-9)`, one billionth, and `1e-15` means `1 × 10^(-15)`, one quadrillionth. The output `5.551115123125783e-17` means `5.551115123125783 × 10^(-17)`. These are positive numbers; the negative sign belongs to the exponent. The scientific-notation section below develops this spelling.

<!-- run:006-06 -->
```python
import math

print(math.sqrt(9), math.sqrt(16), math.sqrt(0))
print("isqrt(17) =", math.isqrt(17), " isqrt(16) =", math.isqrt(16))

print("  x  x**2  sqrt(x**2)  abs(x)")
for x in [3, -3, 4, -4, 0]:
    print(f"{x:3d}  {x ** 2:4d}  {math.sqrt(x ** 2):10.1f}  {abs(x):6d}")

root_two = math.sqrt(2)
print("sqrt(2) =", root_two)
print("sqrt(2) squared =", root_two ** 2, " equal to 2?", root_two ** 2 == 2)
print("close to 2?", math.isclose(root_two ** 2, 2))

residual = 0.1 + 0.2 - 0.3
print("rounding residual:", residual)
print("close to zero by default?", math.isclose(residual, 0))
print("close with abs_tol=1e-15?", math.isclose(residual, 0, abs_tol=1e-15))

try:
    math.sqrt(-9)
except ValueError as e:
    print(type(e).__name__ + ":", e)

print("9 ** 0.5 =", 9 ** 0.5, "  4 ** -0.5 =", 4 ** -0.5)
```
<!-- out:006-06 -->
```text
3.0 4.0 0.0
isqrt(17) = 4  isqrt(16) = 4
  x  x**2  sqrt(x**2)  abs(x)
  3     9         3.0       3
 -3     9         3.0       3
  4    16         4.0       4
 -4    16         4.0       4
  0     0         0.0       0
sqrt(2) = 1.4142135623730951
sqrt(2) squared = 2.0000000000000004  equal to 2? False
close to 2? True
rounding residual: 5.551115123125783e-17
close to zero by default? False
close with abs_tol=1e-15? True
ValueError: math domain error
9 ** 0.5 = 3.0   4 ** -0.5 = 0.5
```

Line by line:

- `import math` makes the module available; its functions are then written `math.sqrt(...)`. Say: "math dot s q r t of nine" or "the square root of nine".
- `math.sqrt(9)` prints `3.0`, a float, even though the answer is a whole number. `math.sqrt` always returns a float.
- `math.isqrt(17)` is the **integer square root**: the largest whole number whose square is at most 17. `4^2 = 16 ≤ 17` and `5^2 = 25 > 17`, so it prints 4. It works on exact nonnegative integers (`n ≥ 0`) and returns an exact integer. A negative integer raises `ValueError`.
- The loop prints a small table. In the rows for `-3` and `-4`, the third column is positive: `sqrt(x**2)` matches `abs(x)`, not `x`. The format `{...:10.1f}` prints a float in a space ten characters wide with one digit after the point.
- `root_two` holds the float nearest to `√2`, printed as `1.4142135623730951`.
- `root_two ** 2` prints `2.0000000000000004`, and the comparison with 2 prints `False`. The float is not `√2`; it is a nearby number, and its square misses 2 by a tiny amount.
- `math.isclose(a, b)` checks approximate equality using tolerances you choose for the calculation. A **relative tolerance** limits the difference as a fraction of the larger absolute input; an **absolute tolerance** limits it in the inputs' own units. The function accepts a difference within either limit. The defaults are `rel_tol=1e-9` and `abs_tol=0.0`; the square-root check prints `True`. Use `==` when exact equality of the stored values is the question.
- `residual` is the rounding remainder in `0.1 + 0.2 - 0.3`. It prints `5.551115123125783e-17`, a tiny positive number rather than zero. The scientific-notation section below explains the `e-17` spelling. The default comparison with zero prints `False`: a nonzero difference cannot be at most one billionth of itself. Here `abs_tol=1e-15` allows a difference of one quadrillionth and prints `True`. This tolerance is a choice for this example, not a universal setting; a calculation that must distinguish smaller values needs a smaller limit.
- `math.sqrt(-9)` raises `ValueError` with the message `math domain error`: negative nine is outside the **domain** (the set of allowed inputs) of the real square root.
- The last line previews a later idea. For real `a ≥ 0`, define `a^(1/2)` to be the nonnegative number `√a`. Thus `9 ** 0.5` prints `3.0`. The power rule motivates requiring `(a^(1/2))^2 = a^(1/2 × 2) = a^1 = a`, but this equation alone does not choose a sign: both 3 and -3 square to 9. The definition chooses the nonnegative solution, as the square-root symbol does. For `a > 0`, `a^(-1/2) = 1/√a`; zero is excluded because the reciprocal would divide by zero. Thus `4 ** -0.5` prints `0.5`. [Lesson 014](../02_algebra/014_exponentials_and_logarithms.md) develops fractional exponents further.

The second snippet traps `√2` with exact fractions, first by decimal places as in the hand steps, then by **bisection**: cut the interval in half and keep the half that still contains the root.

**By hand, every step.** Trace the first two bisection passes. Write `[lo, hi]` for every number from `lo` to `hi`, including the endpoints; these square brackets describe an interval.

1. Start with `[1, 2]`. Its midpoint is `(1 + 2)/2 = 3/2`. (Add the ends, then divide by two.)
2. Square it: `(3/2)^2 = 9/4 > 2`. The midpoint is above the positive root, so keep `[1, 3/2]`.
3. Add the new ends: `1 + 3/2 = 2/2 + 3/2 = 5/2`. (Common denominator.)
4. Divide by two: `(5/2)/2 = 5/4`. This is the new midpoint.
5. Square it: `(5/4)^2 = 25/16 < 32/16 = 2`. It is below the root, so keep `[5/4, 3/2]`.
6. Check the new width: `3/2 - 5/4 = 6/4 - 5/4 = 1/4`. The previous width was `3/2 - 1 = 1/2`; it has halved. Check containment independently: the endpoint squares are `25/16 < 2 < 9/4`.

<!-- run:006-07 -->
```python
from fractions import Fraction

for text in ["1.4", "1.5", "1.41", "1.42", "1.414", "1.415"]:
    c = Fraction(text)
    square = c * c
    side = "below" if square < 2 else "above"
    print(f"{text}^2 = {float(square)}  so {text} is {side} sqrt(2)")

lo, hi = Fraction(1), Fraction(2)
for step in range(1, 9):
    mid = (lo + hi) / 2
    if mid * mid <= 2:
        lo = mid
    else:
        hi = mid
    print(f"step {step}: [{lo}, {hi}]  width {hi - lo}  about [{float(lo):.5f}, {float(hi):.5f}]")
```
<!-- out:006-07 -->
```text
1.4^2 = 1.96  so 1.4 is below sqrt(2)
1.5^2 = 2.25  so 1.5 is above sqrt(2)
1.41^2 = 1.9881  so 1.41 is below sqrt(2)
1.42^2 = 2.0164  so 1.42 is above sqrt(2)
1.414^2 = 1.999396  so 1.414 is below sqrt(2)
1.415^2 = 2.002225  so 1.415 is above sqrt(2)
step 1: [1, 3/2]  width 1/2  about [1.00000, 1.50000]
step 2: [5/4, 3/2]  width 1/4  about [1.25000, 1.50000]
step 3: [11/8, 3/2]  width 1/8  about [1.37500, 1.50000]
step 4: [11/8, 23/16]  width 1/16  about [1.37500, 1.43750]
step 5: [45/32, 23/16]  width 1/32  about [1.40625, 1.43750]
step 6: [45/32, 91/64]  width 1/64  about [1.40625, 1.42188]
step 7: [181/128, 91/64]  width 1/128  about [1.41406, 1.42188]
step 8: [181/128, 363/256]  width 1/256  about [1.41406, 1.41797]
```

Line by line:

- `Fraction(text)` builds the exact decimal from text, so `c * c` is the exact square. Only the printing converts to a float.
- `side = "below" if square < 2 else "above"` is a **conditional expression**: it picks one of two values according to a test. Say: "side gets below if square is less than two, else above".
- The six printed lines repeat the hand squeeze and add one more decimal place: `1.414^2 = 1.999396` is below 2 and `1.415^2 = 2.002225` is above.
- `lo, hi = Fraction(1), Fraction(2)` starts with the interval from 1 to 2, which contains the root by step 1 of the hand work.
- `mid = (lo + hi) / 2` is the midpoint. `if mid * mid <= 2:` tests which side of the root the midpoint is on. If its square is at most 2, the midpoint is not above the root, so it becomes the new lower end. Otherwise it becomes the new upper end.
- Each pass prints the exact interval, its exact width and a decimal view. The width halves on every step: `1/2`, `1/4`, `1/8`, down to `1/256` after eight steps.

**Picture.** Look at the left panel first. Each horizontal bar is the interval that is known to contain `√2` after that step, with step 0 (the starting interval from 1 to 2) at the top. The dashed vertical line is the root. Every bar crosses the dashed line, and each bar is half as long as the one above it. In the right panel the horizontal axis is the step number and the vertical axis is the width of the interval on a **logarithmic scale**: equal distances up the axis multiply the value by the same factor, here by ten per labelled line. The points fall on a straight line going down. Conclude that halving at every step is a repeated multiplication by one half, a power `(1/2)^k`, and that a logarithmic axis draws a power of a fixed base as a straight line.

![Left, intervals that halve at every step and always contain the square root of two; right, the interval width against step number on a logarithmic axis, a straight falling line](../../figures/006_sqrt_bisection.png)

#### Idea 4: roots multiply, and roots do not add

**Say it aloud.** Read `√(ab) = √a × √b` as "the square root of the quantity a times b equals the square root of a, times the square root of b". Say the condition: "for nonnegative a and b". Read `√(9 + 16) = 5` as "the square root of the quantity nine plus sixteen equals five".

**How to think about it.** Ask the same question as for `√(x^2)`: to prove that some number is `√(ab)`, show that it is nonnegative and that its square is `ab`. Then ask what fails for a sum: one counterexample settles it.

**By hand, every step.** What is to be shown: `√a × √b` is the square root of `ab`, for `a ≥ 0` and `b ≥ 0`.

1. `√a` and `√b` exist and are nonnegative. (Definition of the square root; this uses `a ≥ 0` and `b ≥ 0`.)
2. Their product `√a × √b` is nonnegative. (A product of two nonnegative numbers is nonnegative.)
3. Square the product: `(√a × √b) × (√a × √b)`. (Definition of a square.)
4. Reorder the factors: `(√a × √a) × (√b × √b)`. (Multiplication can be reordered and regrouped: the commutative and associative laws.)
5. `√a × √a = a` and `√b × √b = b`. (Definition of the square root.) So the square is `ab`.
6. By steps 2 and 5, `√a × √b` is the nonnegative number whose square is `ab`. That is `√(ab)`.

With numbers: `√36 = √(4 × 9) = √4 × √9 = 2 × 3 = 6`, and `6^2 = 36`. A use of the rule: `√72 = √(36 × 2) = √36 × √2 = 6√2`, approximately `6 × 1.4142 = 8.4852` when `√2` is rounded to four decimal places. Thus `√72 ≈ 8.485` to three decimal places. The approximation sign belongs at the rounded step; the multiplication of the displayed decimals is exact.

The sum, by counterexample:

1. `√(9 + 16) = √25 = 5`. (Add first, then `5^2 = 25`.)
2. `√9 + √16 = 3 + 4 = 7`.
3. `5 ≠ 7`. So `√(a + b) = √a + √b` is false as a general rule.

Check by a different route: if `√(9 + 16)` were 7, its square would be 49, not 25.

<!-- run:006-08 -->
```python
import math

import numpy as np

print("product:", math.sqrt(4 * 9), math.sqrt(4) * math.sqrt(9))
print("sum:    ", math.sqrt(9 + 16), math.sqrt(9) + math.sqrt(16))
print("sqrt(72) =", math.sqrt(72), "  6 * sqrt(2) =", 6 * math.sqrt(2))

values = np.array([0.0, 1.0, 4.0, 9.0, 2.0])
print("NumPy, a whole array at once:", np.sqrt(values))

x = -4
print("math.sqrt(x ** 2) for x = -4:", math.sqrt(x ** 2), " recovered x?", math.sqrt(x ** 2) == x)
```
<!-- out:006-08 -->
```text
product: 6.0 6.0
sum:     5.0 7.0
sqrt(72) = 8.48528137423857   6 * sqrt(2) = 8.485281374238571
NumPy, a whole array at once: [0.         1.         2.         3.         1.41421356]
math.sqrt(x ** 2) for x = -4: 4.0  recovered x? False
```

- The first line prints `6.0 6.0`: the product rule on an example.
- The second prints `5.0 7.0`: no such rule for sums.
- The third shows `√72` and `6√2` agreeing to about fifteen digits and differing in the last one. Both are float approximations of the same real number, reached by different operations.
- `np.array([...])` builds a NumPy array, and `np.sqrt(values)` takes the square root of every entry in one call. A plain Python loop over the values would do the same work one entry at a time.
- The last line is the common mistake below, run.

**Common mistake.** Three versions of one error, each of which treats `√` as if it undid everything. (1) "Distributing" the root over a sum: `√(9 + 16) = 3 + 4 = 7`. The run prints 5.0 against 7.0. (2) Solving `x^2 = 9` by "taking the root of both sides" and writing only `x = 3`: the solution `x = -3` is lost. (3) Assuming `√(x^2)` returns `x`: the last line of the run shows that for `x = -4` the code returns `4.0`, and the comparison with `x` is `False`. Notice each by substituting numbers, including a negative one. The repairs: add before taking the root; write `x = 3 or x = -3`; write `|x|`.

**Why a researcher cares.** The square root appears in the central formula of the Transformer. Here is a preview of the notation. A **subscript** is a label written below the main symbol, typed after an underscore here. Read `d_k` as "d sub k"; it counts the numbers in each key, a list used to compare sequence positions. It is not `d` raised to a power. The paper's attention divides its scores by `√d_k`. This repository's code has the same division: `scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)` ([code/transformer.py](../../../code/transformer.py), line 57). The objects `q` and `k` hold tables of query and key numbers. `transpose(-2, -1)` swaps the last two dimensions, exchanging rows and columns in each table. The `@` operator multiplies those tables: each resulting score adds products of matching query and key entries. The final `/ math.sqrt(d_k)` divides each score by the square root of the entry count.

The main tutorial's [Chapter 8, section 8.2](../../../tutorial/08_math_deep_dive.md), "Why divide by `√d_k`?", derives the scaling under the paper's assumptions. A **draw** is one sampled value. Independent terms mean that knowing some terms does not change the chances of values for the others. Mean zero means the average over repeated draws is zero. Variance measures the average squared distance from that mean; its square root, the standard deviation, measures spread in the original units. Under the assumption of independent terms with mean zero and variance one, a sum of 64 terms has variance 64 and standard deviation `√64 = 8`. Dividing the sum by 8 restores its standard deviation to one. This previews the later derivation; the exponent rules alone do not prove the variance statement.

The same file multiplies embeddings, lists of numbers representing tokens, by `math.sqrt(self.d_model)` (line 222). Read `d_model` as "d sub model": the number of entries in each embedding. It sets the learning rate with `step ** -0.5` (line 321), which by snippet 006-06 means one over the square root of the step number. For independent, zero-mean terms with the same finite positive variance, the standard deviation of the sum grows in proportion to `√n`. This is a statement about spread under those assumptions, not a rule for taking the root of a sum. If each term instead has a nonzero mean `μ`, read "mu", the sum has mean `nμ`, meaning `n × μ`. The mean of the sum then grows in proportion to `n`.

## Scientific notation

Scientific notation writes a nonzero number as `c × 10^k`, with `1 ≤ |c| < 10` and integer k. The coefficient c shows the leading size; k counts decimal scale.

```text
45000 = 4.5 × 10^4
0.00072 = 7.2 × 10^(-4)
-1200000 = -1.2 × 10^6
```

A positive exponent moves the decimal point right when expanding; a negative exponent moves it left. Python accepts `4.5e4` for `4.5 × 10^4` and `7.2e-4` for `7.2 × 10^(-4)`.

To multiply in scientific notation, multiply the coefficients and add the powers of ten. `(3 × 10^5) × (2 × 10^(-3)) = 6 × 10^2 = 600`. For addition, first align exponents: `3 × 10^5 + 2 × 10^4 = (3 + 0.2) × 10^5 = 3.2 × 10^5`.

An **order of magnitude** is a factor of ten in scale. Quantities of 300 and 3000 differ by one order of magnitude. Use this to check scale before fine details, while keeping exact definitions clear when comparisons are borderline.

### Step by step: scientific notation

**A correction to the text above.** The instruction "add the powers of ten" should say "add the exponents of ten". Multiply the powers: `10^5 × 10^(-3) = 10^(5 + (-3)) = 10^2`. Multiply the coefficients: `3 × 2 = 6`. Together they give `6 × 10^2 = 600`, as the worked example says. Adding the powers themselves would give `100000 + 0.001 = 100000.001`, a different operation.

#### Idea 1: one number, written as a coefficient times a power of ten

**Say it aloud.** Read `4.5 × 10^4` as "four point five times ten to the fourth". By meaning: "four point five, with the decimal point moved four places to the right." Read `7.2 × 10^(-4)` as "seven point two times ten to the negative fourth"; by meaning, "seven point two ten-thousandths." In Python, read `4.5e4` as "four point five e four"; the letter `e` stands for "times ten to the power". Do not read `e` here as the mathematical constant e, and do not read `1e3` as "one to the third".

**How to think about it.**

1. *What kind of object is this?* The same number as before, in a different spelling. `45000` and `4.5 × 10^4` are equal.
2. *What are the two parts?* The **coefficient** `c` carries the digits. The exponent `k` carries the scale: which place the first digit is in.
3. *What is the rule that makes the form unique?* `1 ≤ |c| < 10`: exactly one nonzero digit before the point. Without that rule, `45 × 10^3` and `0.45 × 10^5` would also be allowed spellings.
4. *What does multiplying by ten do to a decimal?* It moves every digit one place to the left, which looks like the point moving one place to the right (lesson 005: each place is ten times the place to its right).
5. *What would break it?* Zero. No power of ten times a coefficient with `1 ≤ |c| < 10` gives zero, so zero has no scientific notation in this strict form.
6. *What is it not saying?* The exponent is not the number of zeros in general. `4.5 × 10^4 = 45000` has three zeros.

**By hand, every step.** Write `45000` in scientific notation.

1. Find the first nonzero digit: 4. The coefficient must have the point directly after it: `4.5`. (The rule `1 ≤ |c| < 10`.)
2. Count how many places the point moves to get from `45000.` to `4.5000`: from after the last zero to after the 4 is 4 places to the left. (Counting.)
3. Each move of the point one place left divides the number by 10. Four moves divide by `10 × 10 × 10 × 10 = 10^4`. To keep the value, multiply by `10^4`. (Multiplying and dividing by the same nonzero number.)
4. So `45000 = 4.5 × 10^4`.

Check by a different route: expand. `4.5 × 10^4 = 4.5 × 10,000 = 45,000`.

Write `0.00072` in scientific notation.

1. The first nonzero digit is 7. The coefficient is `7.2`.
2. The point moves from `0.00072` to `7.2`: 4 places to the right.
3. Each move right multiplies by 10; four moves multiply by `10^4`. To keep the value, divide by `10^4`, which is multiplying by `10^(-4)`. (Definition of a negative exponent.)
4. So `0.00072 = 7.2 × 10^(-4)`.

Check: `7.2 × 10^(-4) = 7.2/10,000 = 0.00072`.

Write `-1200000`: the sign stays with the coefficient. `1200000 = 1.2 × 10^6` (the point moves 6 places left), so `-1200000 = -1.2 × 10^6`.

A rule of thumb that follows: a number of size 10 or more has a positive exponent; a nonzero number of size below 1 has a negative exponent; a number of size at least 1 but less than 10 has exponent 0, since `10^0 = 1`. Size means absolute value, so the rule also covers `-0.5 = -5 × 10^(-1)` and `-5 = -5 × 10^0`.

#### Idea 2: arithmetic in scientific notation

**Say it aloud.** Read `(3 × 10^5) × (2 × 10^(-3)) = 6 × 10^2` as "three times ten to the fifth, times two times ten to the negative third, equals six times ten squared".

**How to think about it.** For multiplication, the factors can be reordered: put the coefficients together and the powers of ten together, then use the product rule on the powers. Afterwards ask "does the coefficient still satisfy `1 ≤ |c| < 10`?" If not, move one factor of ten between the coefficient and the power. For addition, ask "are the powers of ten the same?" Only like places can be added, as in column addition.

**By hand, every step.** Multiply `(3 × 10^5) × (2 × 10^(-3))`.

1. Reorder the four factors: `(3 × 2) × (10^5 × 10^(-3))`. (Commutative and associative laws.)
2. Multiply the coefficients: `3 × 2 = 6`.
3. Add the exponents: `10^5 × 10^(-3) = 10^(5 + (-3)) = 10^2`. (Product rule.)
4. Result: `6 × 10^2 = 600`. The coefficient 6 satisfies `1 ≤ |c| < 10`, so the form is already standard.

Check by a different route: ordinary numbers. `300,000 × 0.002 = 600`.

Multiply `(4 × 10^3) × (5 × 10^2)`, where the coefficient overflows.

1. Coefficients: `4 × 5 = 20`. Exponents: `10^(3+2) = 10^5`. So far `20 × 10^5`.
2. `20` is not below 10. Write `20 = 2 × 10^1`. (Scientific notation of the coefficient itself.)
3. `2 × 10^1 × 10^5 = 2 × 10^6`. (Product rule.)

Check: `4000 × 500 = 2,000,000 = 2 × 10^6`.

Divide `(4 × 10^6)/(2 × 10^2)`: coefficients `4/2 = 2`; powers `10^(6-2) = 10^4` (quotient rule); result `2 × 10^4 = 20,000`.

Add `3 × 10^5 + 2 × 10^4`.

1. The powers differ. Rewrite the smaller term with the larger power: `2 × 10^4 = 0.2 × 10^5`. (Move one factor of ten: `2 = 0.2 × 10`.)
2. Now both terms count the same unit, `10^5`: `3 × 10^5 + 0.2 × 10^5 = (3 + 0.2) × 10^5`. (Distributive law.)
3. `3 + 0.2 = 3.2`. Result: `3.2 × 10^5`.

Check: `300,000 + 20,000 = 320,000 = 3.2 × 10^5`.

#### Idea 3: orders of magnitude

**Say it aloud.** "Three hundred and three thousand differ by one order of magnitude", meaning "by a factor of ten". "Two orders of magnitude" is a factor of `10^2 = 100`.

**How to think about it.** Compare the exponents first and the coefficients second. `7.2 × 10^(-4)` and `4.5 × 10^4` differ by eight orders of magnitude before the coefficients are looked at. This is the fastest check on any calculation: is the answer the right power of ten?

**Picture.** Look at the horizontal line. Each tick is an exponent `k`, and the position `k` stands for the number `10^k`: position 0 is the number 1, position 3 is 1000, position -3 is 0.001. Moving one tick to the right multiplies by ten. The round markers place numbers from this lesson by their power of ten: `1e-9` at the far left, `0.00072` between ticks -4 and -3, close to tick -3, the number 1 at tick 0, `600` between ticks 2 and 3, `45000` between ticks 4 and 5, and so on. The arrow under the line shows the length of one order of magnitude. Conclude that scientific notation is a way to say where a number sits on this line (the exponent) and then how far along it is toward the next tick (the coefficient).

![A line marked with exponents from minus nine to nine, with numbers from the lesson placed at their powers of ten](../../figures/006_scientific_scale.png)

**By hand, every step.** Find the number halfway between the ticks for 1 and 10 on this logarithmic line.

1. Equal distances must give equal multiplication factors. Call the halfway number `h`, with `h > 0`.
2. The factor from 1 to `h` is `h/1 = h`. The factor from `h` to 10 is `10/h`. So require `h = 10/h`.
3. Multiply by the nonzero `h`: `h^2 = 10`. Choose the positive root: `h = √10 ≈ 3.1623`, rounded to four decimal places.
4. Check the factors without rounding: `√10/1 = √10` and `10/√10 = √10`, because `√10 × √10 = 10`. They agree.
5. The arithmetic midpoint `5.5` does not work here: its factors are `11/2` and `20/11`, which differ. Equal additions locate an ordinary midpoint; equal factors locate a logarithmic midpoint.

Between the ticks for `10^k` and `10^(k+1)`, the halfway value is therefore `√10 × 10^k`. A coefficient between 1 and `√10` puts a positive number in the first half; a coefficient between `√10` and 10 puts it in the second half. For `0.00072 = 7.2 × 10^(-4)`, the coefficient 7.2 is above `√10`, so the marker lies in the second half of the interval from tick -4 to tick -3. This explains the placement without treating the coefficient as a linear fraction of the gap.

**In Python, line by line.**

<!-- run:006-09 -->
```python
from decimal import Decimal

print(4.5e4, 7.2e-4, -1.2e6)
print(type(4.5e4).__name__, type(45000).__name__, 4.5e4 == 45000)
print(f"{45000:.1e}  {0.00072:.1e}  {-1200000:.1e}")
print("three exponent digits:", f"{10 ** 100:.1e}")

print("multiply:", 3e5 * 2e-3, " and", f"{4e3 * 5e2:.1e}")
print("divide:", 4e6 / 2e2)
print("add:", 3e5 + 2e4, "=", f"{3e5 + 2e4:.1e}")

for text in ["45000", "0.00072", "-1200000", "600", "9.9999999999999999999999999999"]:
    d = Decimal(text)
    k = d.adjusted()
    sign, digits, exponent = d.as_tuple()
    c = Decimal((sign, digits, exponent - k))
    print(f"{text} = {c} x 10^{k}")

print("10e4 is", 10e4, " but 1e4 is", 1e4)
print("exact integer:", 10 ** 23, " float:", int(1e23))
```
<!-- out:006-09 -->
```text
45000.0 0.00072 -1200000.0
float int True
4.5e+04  7.2e-04  -1.2e+06
three exponent digits: 1.0e+100
multiply: 600.0  and 2.0e+06
divide: 20000.0
add: 320000.0 = 3.2e+05
45000 = 4.5000 x 10^4
0.00072 = 7.2 x 10^-4
-1200000 = -1.200000 x 10^6
600 = 6.00 x 10^2
9.9999999999999999999999999999 = 9.9999999999999999999999999999 x 10^0
10e4 is 100000.0  but 1e4 is 10000.0
exact integer: 100000000000000000000000  float: 99999999999999991611392
```

Line by line:

- `4.5e4` is a float **literal**, a value typed directly into the code. Python prints it as `45000.0`. `7.2e-4` prints as `0.00072`, and `-1.2e6` as `-1200000.0`.
- `type(4.5e4).__name__` prints `float`; `type(45000).__name__` prints `int`. A number typed with `e` is always a float, even when its value is a whole number. `4.5e4 == 45000` is `True`: the float and the integer have the same value.
- `f"{45000:.1e}"` formats a number in scientific notation with one digit after the point: `4.5e+04`. For these integer inputs, formatting first converts to a float. The exponent is printed with a sign and at least two digits. The added line for `10 ** 100` prints `1.0e+100`, with three exponent digits. The minimum of two is the float-format rule; `Decimal` has its own formatting rules.
- `3e5 * 2e-3` prints `600.0`. `4e3 * 5e2`, formatted, prints `2.0e+06`: Python has moved the factor of ten for you.
- `4e6 / 2e2` prints `20000.0`. `3e5 + 2e4` prints `320000.0`, formatted as `3.2e+05`.
- The loop converts finite, nonzero decimal text exactly. `Decimal(text)` stores every input digit. `d.adjusted()` returns the scientific exponent `k`, the place of the first nonzero digit.
- `sign, digits, exponent = d.as_tuple()` unpacks three parts of the stored decimal: its sign (0 for positive, 1 for negative), a tuple of digits, and their decimal exponent. A **tuple** is an ordered group of values; here it records digits without changing them. For `45000`, the parts are `0`, `(4, 5, 0, 0, 0)` and `0`, meaning positive `45000 × 10^0`.
- `Decimal((sign, digits, exponent - k))` constructs the coefficient from those same digits with a shifted exponent. Say: "keep the sign and digits; subtract k from their exponent." For `45000`, `k = 4`, so the new exponent is `0 - 4 = -4`: `45000 × 10^(-4) = 4.5000`. The trailing zeros change no value. Multiplying this coefficient by `10^4` reconstructs the original number.
- `10e4` prints `100000.0`. It is "ten times ten to the fourth", which is `10^5`, not `10^4`. To write `10^4` use `1e4`.
- **Significant digits** are the digits retained from the first nonzero digit onwards. Leading zeros locate the decimal point and do not count. In `0.00070`, the `7` and final `0` are the two significant digits; `7.0 × 10^(-4)` makes that choice clear. To round to a given number of significant digits, locate the last digit to keep and apply the rounding rule from lesson 005 to the digits after it. For example, values strictly between `0.000695` and `0.000705` round to `0.00070` to two significant digits. At an exact halfway value, use the stated tie rule.
- The `Decimal((sign, digits, exponent - k))` construction does not round. Decimal arithmetic uses a **context**, settings that include a precision limit, initially 28 significant digits. A **method** is an operation called through an object: `d.scaleb(-k)` shifts the decimal exponent by `-k`, and `.normalize()` removes trailing zeros after rounding. Both can round to the context's precision. For the last, 29-digit input, `d.scaleb(-k).normalize()` would give `1E+1`, meaning `1 × 10^1 = 10` in Decimal's scientific display, while `k` remains 0. That changes the value and violates the coefficient range. The tuple construction keeps `9.9999999999999999999999999999` exactly, below 10. Exact storage does not imply every later arithmetic operation is exact.
- The last line compares an exact integer with a float. `10 ** 23` is exact. `int(1e23)` prints `99999999999999991611392`: the float nearest to `10^23` is not `10^23`. A float carries 53 binary digits of precision. `2^53` is 9,007,199,254,740,992, a sixteen-digit number, so beyond about sixteen significant decimal digits a float cannot hold every whole number. Python integers are exact at any size.

**Common mistake.** Writing `10e4` (or `10e-4`) when `10^4` (or `10^(-4)`) is meant. The run shows `10e4` is `100000.0`, ten times too large. The error passes silently and shifts a setting by one order of magnitude. Notice it by reading the literal aloud: "ten e four" is "ten times ten to the fourth". The repair: the coefficient of a pure power of ten is 1, so write `1e4`. A second mistake is to count zeros: `4.5 × 10^4` is not "45 followed by four zeros"; move the point four places.

**Why a researcher cares.** Training settings span many orders of magnitude, and they are written in this notation. The Transformer paper's optimizer constant is `ε = 10^(-9)`, typed as `eps=1e-9` in [code/transformer.py](../../../code/transformer.py), line 327. The main tutorial's [Chapter 10, section 10.5](../../../tutorial/10_training_and_inference.md) computes the paper's peak learning rate as approximately `7.0 × 10^(-4)`. Model sizes are quoted the same way: `2 × 10^7` parameters in this lesson's worked example. A learning rate that is wrong by one order of magnitude usually makes training fail or crawl, so reading `1e-3` against `1e-4` correctly is not a detail. The float-versus-integer line above matters too: counts (tokens, parameters, bytes) should be Python integers, because a float silently stops being exact beyond about sixteen digits.

## Growth and model resources

Suppose a table has n rows and one stored value per row. Doubling n doubles the number of values: this is **linear growth**. If a square matrix has n rows and n columns, it contains `n^2` values. Doubling its side from n to 2n gives `(2n)^2 = 4n^2`: four times as many values. This is **quadratic growth**.

If there are n independent yes or no choices, there are `2^n` possible combined choice sequences. Doubling n gives `2^(2n) = (2^n)^2`, which can be a much larger increase. This is **exponential growth** in n.

Later Transformer attention has a matrix involving pairs of sequence positions. The pair count is quadratic in sequence length. This observation predicts a size relationship for that matrix; it does not by itself account for every component of training time or memory.

### Step by step: growth and model resources

**Say it aloud.** Read `n` as "n", `n^2` as "n squared" and `2^n` as "two to the n". By meaning: "n values", "n rows of n values", and "n choices of two options each". Read `(2n)^2 = 4n^2` as "the quantity two n, squared, equals four n squared". Say "the count grows quadratically with n" for `n^2` and "exponentially with n" for `2^n`. Exponential growth means that each increase of 1 in `n` multiplies the quantity by the same fixed factor greater than 1. Its form is `C × b^n`, with fixed `C > 0` and `b > 1`. Do not use "exponentially" to mean only "fast" or "the variable occurs somewhere in an exponent".

**How to think about it.**

1. *What does one input step do?* In `n^2` the exponent is fixed. In `2^n` the base is fixed and each increase of 1 in `n` doubles the count. Test that fixed-factor property. Merely seeing `n` inside an exponent is insufficient: `2^(n^2)` gives 2, 16, 512 at `n = 1, 2, 3`, with successive factors `16/2 = 8` and `512/16 = 32`. Its factor changes, so it is not of the form `C × b^n` in `n`.
2. *What does doubling the input do for these examples?* For `n`, the count doubles. For `n^2`, it is multiplied by four. For `2^n`, it is squared, so the multiplier itself depends on `n`. These are the exact counts being compared, with no extra coefficient.
3. *What does adding one to the input do?* For `n`, it adds 1. For `n^2`, it adds `2n + 1`. For `2^n`, it doubles the count. Those numbers depend on the formula: `3n^2` adds `3(2n + 1)`, and `10^n` multiplies by 10.
4. *What is being counted, exactly?* Stored values, not time and not total memory. The original text is careful about this, and the estimate is only as good as the list of things counted.
5. *What is it not saying?* A quadratic count can be smaller than a linear one with a large constant, for small `n`. Growth rate describes what happens as `n` increases, not which count is larger at a particular `n`.

**By hand, every step.** First derive the increase from `n^2` to `(n + 1)^2`.

1. Write the square as a product: `(n + 1)^2 = (n + 1)(n + 1)`.
2. Distribute over the second sum: `(n + 1)n + (n + 1)`.
3. Distribute again: `n^2 + n + n + 1 = n^2 + 2n + 1`.
4. Subtract the old count `n^2`. The increase is `2n + 1`. For `n = 3`, the squares go from 9 to 16, an increase of `7 = 2 × 3 + 1`.

Now double the side of a square table.

1. A table with `n` rows and `n` columns has `n × n = n^2` values. (Equal groups: `n` rows of `n`.)
2. Double the side: the new table has `2n` rows and `2n` columns, so `(2n)^2` values. (Same rule, with `2n` in place of `n`.)
3. `(2n)^2 = (2n) × (2n)`. (Definition of a square.)
4. Reorder the factors: `2 × 2 × n × n`. (Commutative and associative laws.)
5. `2 × 2 = 4` and `n × n = n^2`. So `(2n)^2 = 4n^2`. (Definition of a power.)
6. The ratio of new to old is `4n^2 / n^2 = 4`, for any nonzero `n`. (Cancel the common nonzero factor `n^2`.)

With numbers: `n = 128`. Old count `128^2 = 16,384`. New count `256^2 = 65,536`. Ratio `65,536/16,384 = 4`.

Doubling the number of yes-or-no choices.

1. One choice has 2 outcomes. A second independent choice doubles the list (each earlier outcome can be followed by yes or by no): 4. A third doubles it again: 8. So `n` choices give `2^n` outcomes. (One doubling per choice.)
2. With `2n` choices: `2^(2n)` outcomes.
3. `2^(2n) = 2^(n+n) = 2^n × 2^n`. (Product rule, read from right to left.)
4. `2^n × 2^n = (2^n)^2`. (Definition of a square.) The new count is the old count squared.

With numbers: `n = 10`. Old count `2^10 = 1024`. New count `2^20 = 1024 × 1024 = 1,048,576`. The ratio is 1024, and for `n = 20` it would be 1,048,576: the multiplier grows.

Check by a different route: build `2^20` by doubling `2^10` ten times: 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576. The check agrees.

**Picture.** Both panels plot the same three counts against `n`: the solid line with circles is `n`, the dashed line with squares is `n^2`, and the dotted line with triangles is `2^n`. Look at the left panel first. Its vertical axis is ordinary, and it is cut off near 1000. The dotted line reaches the top of the picture at `n = 10`, where `2^10 = 1024`, and leaves it after `n = 10`, the dashed line bends upward, and the solid line is almost flat at this scale. Now the right panel, with a logarithmic vertical axis (each labelled line is ten times the one below). The dotted line `2^n` is straight: equal steps in `n` multiply the count by the same factor. The other two curve over and flatten. Notice also that near `n = 2` to `n = 4` the dashed and dotted lines touch and cross: `2^n` is not larger than `n^2` at every `n`. Conclude that the three kinds of growth are told apart by their shape on these two kinds of axis, and that exponential growth is the one that is a straight line on the logarithmic axis.

![Two panels plotting n, n squared and two to the n for n from one to sixteen, on an ordinary axis and on a logarithmic axis](../../figures/006_growth.png)

**In Python, line by line.** The first half is plain Python with exact integers. The second half does the same with NumPy arrays, and shows a limit of NumPy's integers.

<!-- run:006-10 -->
```python
import numpy as np

print("   n   n^2          2^n")
for n in [1, 2, 4, 8, 16, 32]:
    print(f"{n:4d}  {n ** 2:4d}  {2 ** n:11d}")

print("doubling n = 128:")
n = 128
print("  linear:     ", (2 * n) // n)
print("  quadratic:  ", (2 * n) ** 2 // n ** 2)
print("  exponential:", 2 ** (2 * n) // 2 ** n == 2 ** n)

sizes = np.array([1, 2, 4, 8, 16, 32])
print("NumPy n^2:", sizes ** 2)
print("NumPy 2^n:", 2 ** sizes)
print("ratio of n^2 when n doubles:", (sizes[1:] ** 2) // (sizes[:-1] ** 2))

print("NumPy 2^62, 2^63, 2^64:", 2 ** np.array([62, 63, 64]))
print("Python 2^64:", 2 ** 64)
```
<!-- out:006-10 -->
```text
   n   n^2          2^n
   1     1            2
   2     4            4
   4    16           16
   8    64          256
  16   256        65536
  32  1024   4294967296
doubling n = 128:
  linear:      2
  quadratic:   4
  exponential: True
NumPy n^2: [   1    4   16   64  256 1024]
NumPy 2^n: [         2          4         16        256      65536 4294967296]
ratio of n^2 when n doubles: [4 4 4 4 4]
NumPy 2^62, 2^63, 2^64: [ 4611686018427387904 -9223372036854775808                    0]
Python 2^64: 18446744073709551616
```

Line by line:

- The first loop prints a table for inputs that double on each row. The middle column is multiplied by 4 from row to row. The right column is squared from row to row: 2, 4, 16, 256, 65536, 4294967296.
- `(2 * n) // n` is the growth factor for a linear count: 2.
- `(2 * n) ** 2 // n ** 2` is the factor for a quadratic count: 4.
- `2 ** (2 * n) // 2 ** n == 2 ** n` checks that the factor for an exponential count is `2^n` itself, here `2^128`, a number with 39 digits. It prints `True`. Python integers have no size limit, so this is exact.
- `sizes = np.array([1, 2, 4, 8, 16, 32])` is a NumPy array of integers. `sizes ** 2` squares every entry in one operation; `2 ** sizes` raises 2 to every entry.
- `sizes[1:]` is the array without its first entry, and `sizes[:-1]` is the array without its last entry. Dividing one by the other compares each entry with the one before it. The ratios of `n^2` are all 4.
- The last two lines are a warning. NumPy's default integer type on this machine, `int64`, stores each integer in a fixed 64 bits, which can hold values up to `2^63 - 1`. `2^62` fits. `2^63` does not: NumPy prints `-9223372036854775808`, a wrong, negative number, with no error. `2^64` prints `0`. Plain Python prints the correct `18446744073709551616`.

**Common mistake.** Calling quadratic growth "exponential" because it is fast, and then expecting the wrong behaviour. Compare the two directly:

<!-- run:006-11 -->
```python
print(" n    n^2        2^n   which is larger")
for n in [1, 2, 3, 4, 5, 10, 20, 30]:
    square, power = n ** 2, 2 ** n
    if square > power:
        larger = "n^2"
    elif square == power:
        larger = "equal"
    else:
        larger = "2^n"
    print(f"{n:2d}  {square:5d}  {power:10d}   {larger}")

print("n=1000: n^2 units:", 1000 ** 2)
print("n=1000: 3n^2 units:", 3 * 1000 ** 2)
print("n=1000: digits in 2^n:", len(str(2 ** 1000)))
print("2^(n^2) at n=1,2,3:", [2 ** (n ** 2) for n in [1, 2, 3]])
```
<!-- out:006-11 -->
```text
 n    n^2        2^n   which is larger
 1      1           2   2^n
 2      4           4   equal
 3      9           8   n^2
 4     16          16   equal
 5     25          32   2^n
10    100        1024   2^n
20    400     1048576   2^n
30    900  1073741824   2^n
n=1000: n^2 units: 1000000
n=1000: 3n^2 units: 3000000
n=1000: digits in 2^n: 302
2^(n^2) at n=1,2,3: [2, 16, 512]
```

`elif` means "otherwise, if": it is tried only when the `if` above it was false. At `n = 3` the square is larger (9 against 8), and at `n = 2` and `n = 4` the two are equal. From `n = 5` on, `2^n` is larger and the gap widens without limit: at `n = 30` it is 900 against more than a billion. For the illustrative exact work counts `n^2` and `2^n`, setting `n = 1000` gives 1,000,000 units and a 302-digit number of units. The added prints check those counts; `len(str(...))` counts the decimal digits of the positive integer. A quadratic count of `3n^2` instead gives 3,000,000 units. To infer elapsed time, specify what one unit does and how quickly the machine performs it. The final list checks the `2^(n^2)` counterexample above. To identify exponential growth, ask whether equal input steps multiply the count by a fixed factor greater than 1. For `n^2`, say "quadratically".

**Why a researcher cares.** Attention compares every position of a sequence with every position, so its table of scores has one entry per pair. In this repository's code the scores carry the shape comment `(B, H, Tq, Tk)` ([code/transformer.py](../../../code/transformer.py), line 57): for self-attention the last two sizes are both the sequence length, so the number of scores grows with its square. The main tutorial's [Chapter 8, section 8.13](../../../tutorial/08_math_deep_dive.md) counts the attention-specific work as `O(n^2 d)`, read "big O of n squared times d"; the paper's Table 1 gives the same entry. Big O is an eventual upper bound: for sufficiently large inputs, the nonnegative cost is at most a fixed positive constant times `n^2 × d`. It does not assert exact proportionality. For example, `n ≤ n^2` for every integer `n ≥ 1`, so a cost of `n` is also `O(n^2)`, although the ratio `n/n^2 = 1/n` changes with `n`. Chapter 8 separately counts `2n^2 d` multiply-adds for the two attention products; that particular count is proportional to `n^2 d`. That section also shows the limit the original text warns about: the quadratic part dominates only for long sequences (it gives `n > 6d`), so "attention is quadratic" predicts the size of one table, not the whole cost. For this score table, keep the batch size, head count and bytes per score fixed. Write `M(T)` for score memory at length `T`, and let `T₀` be the original length. Then `M(T) = C × T^2`, with constant `C > 0`. If a researcher plans length `2T₀` but budgets only `2M(T₀)`, the budget requires `T^2 = 2T₀^2`. Taking the nonnegative root gives `T = √2 × T₀ ≈ 1.414 × T₀`. Compared with the planned length, that is `√2/2 = 1/√2 ≈ 0.707`, or about 71%. The budget is half the required score memory; it allows about 71% of the planned length. The full model's memory limit also depends on the other components.

## Calculator experiment

`math.sqrt` calculates an approximate square root for nonnegative real inputs; importing `math` makes that operation available. See the [official mathematical functions reference](https://docs.python.org/3.12/library/math.html#math.sqrt).

```python
import math
from fractions import Fraction

print(2 ** 4)
print(Fraction(2, 1) ** -3)
print(math.sqrt(16))
print(math.sqrt((-4) ** 2))
print(4.5e4)
print((2 * 128) ** 2 / 128 ** 2)
```

The results are 16, `1/8`, 4.0, 4.0, 45000.0, and 4.0. The matrix ratio does not depend on choosing 128: the algebra already established it for nonzero n.

### Step by step: the calculator experiment

**Say it aloud.** Read `2 ** 4` as "two to the power four". Read `Fraction(2, 1) ** -3` as "the fraction two over one, to the power negative three". Read `math.sqrt((-4) ** 2)` from the inside out: "negative four, squared; then the square root of that". Read `(2 * 128) ** 2 / 128 ** 2` as "the quantity two times one hundred twenty-eight, squared, divided by one hundred twenty-eight squared".

**How to think about it.** Each line of the experiment tests one claim from the sections above. For each line ask: which section? What type will the result have (an integer, a fraction or a float)? What value? Predict all three, then run. Type matters here: `2 ** 4` is an integer, a `Fraction` raised to an integer exponent remains a `Fraction`, and `math.sqrt` returns a float. The `/` operator returns a float for integer or float operands, but dividing a `Fraction` by an integer keeps a `Fraction`. A fractional exponent can instead turn a `Fraction` result into a float.

**In Python, line by line.** The snippet labels each original expression and its type, then checks two extra expressions that show why the operand types and the exponent matter.

<!-- run:006-12 -->
```python
import math
from fractions import Fraction

results = [
    ("2 ** 4", 2 ** 4),
    ("Fraction(2, 1) ** -3", Fraction(2, 1) ** -3),
    ("math.sqrt(16)", math.sqrt(16)),
    ("math.sqrt((-4) ** 2)", math.sqrt((-4) ** 2)),
    ("4.5e4", 4.5e4),
    ("(2 * 128) ** 2 / 128 ** 2", (2 * 128) ** 2 / 128 ** 2),
    ("(Fraction(1) + Fraction(2))/2", (Fraction(1) + Fraction(2)) / 2),
    ("Fraction(4) ** Fraction(1, 2)", Fraction(4) ** Fraction(1, 2)),
]
for text, value in results:
    print(f"{text:28s} -> {str(value):8s} {type(value).__name__}")
```
<!-- out:006-12 -->
```text
2 ** 4                       -> 16       int
Fraction(2, 1) ** -3         -> 1/8      Fraction
math.sqrt(16)                -> 4.0      float
math.sqrt((-4) ** 2)         -> 4.0      float
4.5e4                        -> 45000.0  float
(2 * 128) ** 2 / 128 ** 2    -> 4.0      float
(Fraction(1) + Fraction(2))/2 -> 3/2      Fraction
Fraction(4) ** Fraction(1, 2) -> 2.0      float
```

- `results` is a list of pairs: the text of each expression, and the value Python computes for it.
- The loop prints each pair with the name of the value's type. `{text:28s}` pads the text to 28 characters so the arrows line up.
- `2 ** 4` is the integer 16: four factors of two.
- `Fraction(2, 1) ** -3` is the exact fraction `1/8`: one over two cubed. With the plain integer `2` in place of the `Fraction`, the result would be the float `0.125`.
- `math.sqrt(16)` is the float `4.0`.
- `math.sqrt((-4) ** 2)` is also `4.0`: the square is 16, and the root is the nonnegative 4, not the original `-4`. The parentheses around `-4` matter; `-4 ** 2` would be `-16`, and its square root would raise an error.
- `4.5e4` is the float `45000.0`.
- The matrix-ratio line is `256^2 / 128^2 = 65536/16384 = 4.0`. The single slash is ordinary division; with integer operands it gives a float. The value 4 does not depend on the choice of 128: by the growth section, `(2n)^2 / n^2 = 4` for any nonzero `n`.
- The last two lines contrast fraction operations. The midpoint calculation keeps the exact fraction `3/2`, as in the bisection loop. The exponent `Fraction(1, 2)` asks for a root; here Python returns the float `2.0`.

## Worked example

A hypothetical model stores `2 × 10^7` parameters, each occupying four bytes. Raw parameter storage is `(2 × 10^7) × 4 = 8 × 10^7` bytes, or 80 decimal MB. If training also stores one four byte gradient per parameter and two four byte optimizer quantities per parameter, those four arrays total `4 × 80 = 320` MB.

This simplified estimate excludes activations, temporary arrays, framework overhead, padding, and other representations. It illustrates why a parameter size alone is not a complete training memory requirement. The actual optimizer and precision choices must be stated before extending the calculation.

### Step by step: the worked example

**Say it aloud.** Read `(2 × 10^7) × 4 = 8 × 10^7` as "two times ten to the seventh, times four, equals eight times ten to the seventh". With units: "twenty million parameters times four bytes per parameter equals eighty million bytes." Say "eighty megabytes for the parameters alone", so the listener hears what was counted.

**How to think about it.** A **parameter** is one adjustable number stored in a model. A **gradient** holds, for each parameter, one number that says how the training error changes when that parameter changes. An **optimizer** is the procedure that updates the parameters; the one in this example keeps two more numbers per parameter. So training holds four arrays of the same length. Ask in order: how many values per array? How many bytes per value? How many arrays? Which unit family, decimal MB or binary MiB (lesson 005)? And last: what is not in this count?

**By hand, every step.**

1. Bytes for the parameters: `(2 × 10^7) parameters × 4 bytes/parameter`. The unit "parameters" cancels. (Units, lesson 005.)
2. Reorder: `(2 × 4) × 10^7 = 8 × 10^7` bytes. (Commutative and associative laws.) In ordinary notation, 80,000,000 bytes.
3. Convert to decimal megabytes. `1 MB = 10^6` bytes, so divide by `10^6`: `(8 × 10^7)/10^6 = 8 × 10^(7-6) = 8 × 10^1 = 80` MB. (Quotient rule.)
4. Count the arrays: parameters, gradients, and two optimizer quantities: `1 + 1 + 2 = 4` arrays, each of 80 MB.
5. Total: `4 × 80 = 320` MB. In scientific notation, `3.2 × 10^8` bytes.

Check by a different route: count bytes per parameter first. Each parameter has `4 arrays × 4 bytes = 16` bytes in total. `16 × (2 × 10^7) = 32 × 10^7 = 3.2 × 10^8` bytes, which is 320 MB. The check agrees.

In binary units the same storage is smaller in number: `3.2 × 10^8` bytes divided by `1,048,576` bytes per MiB is about 305.18 MiB.

**In Python, line by line.**

<!-- run:006-13 -->
```python
parameters = 2 * 10 ** 7
bytes_per_value = 4
arrays = ["parameters", "gradients", "optimizer quantity 1", "optimizer quantity 2"]

one_array = parameters * bytes_per_value
print(f"one array: {one_array:,} bytes = {one_array:.0e} bytes = {one_array // 10 ** 6} MB")

total = 0
for name in arrays:
    total = total + one_array
    print(f"  after {name}: {total // 10 ** 6} MB")

print(f"total: {total:,} bytes = {total / 10 ** 6:.0f} MB ≈ {total / 2 ** 20:.2f} MiB")
print("bytes per parameter:", total // parameters)
```
<!-- out:006-13 -->
```text
one array: 80,000,000 bytes = 8e+07 bytes = 80 MB
  after parameters: 80 MB
  after gradients: 160 MB
  after optimizer quantity 1: 240 MB
  after optimizer quantity 2: 320 MB
total: 320,000,000 bytes = 320 MB ≈ 305.18 MiB
bytes per parameter: 16
```

- `parameters = 2 * 10 ** 7` computes the power first, then the product: the integer 20000000. Writing `2e7` would make a float; a count is kept as an integer here.
- `one_array` holds 80000000. The f-string prints it three ways: with commas, in scientific notation (`{one_array:.0e}` gives `8e+07`), and in MB by integer division by `10 ** 6`.
- The loop adds one array per pass and prints the running total: 80, 160, 240, 320 MB.
- The total line divides by `10 ** 6` for MB and by `2 ** 20` for MiB. `2 ** 20` is `1,048,576`, the number of bytes in a mebibyte. The MiB value is rounded to two decimal places, so it follows `≈`.
- The last line prints 16: bytes held per parameter across the four arrays.

What this estimate leaves out, as the original text says: the values computed inside the model while it runs (activations), temporary arrays, the software's own overhead and any padding. The main tutorial's [Chapter 22](../../../tutorial/22_scaling_and_systems.md) counts the per-parameter bytes in section 22.2 and derives and measures activation memory in section 22.3.

## Mental model

For a positive integer exponent, a power represents repeated factors, not repeated terms. Zero and negative exponents extend the rules under their stated assumptions. A root reverses a power only with its domain and branch specified. Resource estimates are counts of stored values multiplied by bytes per value; they become trustworthy only for the components actually counted.

## Speaking the language

Read `a^n` as “a to the nth power,” naming a as the base and n as the exponent. Read `a^(-n)` as “a to the negative nth power”; for nonzero a and positive integer n it means a reciprocal, not necessarily a negative value. Read `4.5 × 10^4` as “four point five times ten to the fourth.” Say “principal nonnegative square root” when the branch matters.

## Translation practice

For a square table with one value per cell, let `side` be its number of rows and also its number of columns, not a physical length. Translate “square the side count, then multiply by bytes per value” to `side ** 2 * bytes_per_value` in Python. Repair “doubling the side doubles the matrix”: doubling both dimensions multiplies the value count by four. State whether you are discussing one dimension, the whole value count, raw storage, or the complete memory requirement.

## Exercises

1. Simplify `3^2 × 3^4` and calculate its value.
2. Simplify `5^7/5^3` and `(2^3)^4`.
3. Calculate `10^0`, `10^(-3)`, and `(-3)^3`.
4. Solve `x^2 = 25` over the real numbers. Separately give `√25`.
5. Put 0.000045 and 7,200,000 in scientific notation.
6. Calculate `(4 × 10^6)/(2 × 10^2)`.
7. A square matrix grows from side 100 to side 300. How much does its value count increase?
8. Ten million values use two bytes each. Report raw storage in bytes and decimal MB, and state what the estimate omits.
9. A square table has 64 rows and 64 columns, one value per cell, and two bytes per value. Translate the storage calculation into words and Python, distinguishing counts from physical lengths.

## Worked solutions

1. `3^(2+4) = 3^6 = 729`.
2. `5^(7-3) = 5^4 = 625`. `(2^3)^4 = 2^12 = 4096`.
3. `10^0 = 1`, `10^(-3) = 1/1000 = 0.001`, and `(-3)^3 = -27`.
4. The solutions are positive five and negative five. The principal square root `√25` is positive five.
5. `0.000045 = 4.5 × 10^(-5)`; `7,200,000 = 7.2 × 10^6`.
6. Divide coefficients and subtract exponents: `2 × 10^4 = 20000`.
7. The side triples, so the count grows by `3^2 = 9`. It changes from 10,000 to 90,000 values, an increase of 80,000 values or 800 percent relative to the original.
8. `10^7 × 2 = 2 × 10^7` bytes, or 20 MB. The estimate counts only the stored values, not metadata or other arrays needed by a computation.
9. “Multiply the row count by the column count to get 4096 values, then multiply by two bytes per value.” Python is `64 ** 2 * 2`, giving 8192 raw bytes. The squared count counts cells; it does not describe square meters or another physical area unit.

## Checkpoint

Explain why `√(x^2)` is absolute value, derive the negative exponent rule from division, and estimate raw storage for a 1000 by 1000 matrix of four byte values. The matrix has one million values and occupies four million bytes, or 4 decimal MB. Doubling both dimensions raises that estimate to 16 MB.

[Previous lesson](005_ratios_percentages_and_units.md) · [Next lesson](007_expressions_equations_and_inequalities.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a power, a root or a number in scientific notation appears.

1. **What is the base and what is the exponent?** Say both aloud. Which one is the variable?
2. **What kind of number is the exponent?** A positive integer (count the factors), zero (the value is 1 for a nonzero base), a negative integer (take a reciprocal), or a fraction such as one half (a root)?
3. **Is the base allowed?** Zero with a zero or negative exponent is a problem. A negative number under a square root has no real value.
4. **Where are the parentheses?** `-3^2` against `(-3)^2`; `(2^3)^2` against `2^(3^2)`; `(2n)^2` against `2n^2`.
5. **Which rule applies, and is its condition met?** Same base and multiplying: add exponents. Power of a power: multiply exponents. Adding powers does not in general allow adding exponents; look for a common factor instead.
6. **For a root: which number is meant?** The symbol `√` is the nonnegative one; an equation `x^2 = a` may have two solutions; `√(x^2)` is `|x|`.
7. **What is the order of magnitude?** Write the number as `c × 10^k` and check `k` before the digits of `c`.
8. **When the input doubles, what happens to the count?** For the exact counts `n`, `n^2` and `2^n`, the answers are doubles, quadruples and squares. If a formula has a coefficient, carry that coefficient through the calculation.
9. **Integer or float?** Exact counts are integers. A float has about sixteen significant decimal digits. The default NumPy integer array in this run uses 64 bits; NumPy also provides other widths.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **A square root that sets the scale of attention.** [code/transformer.py](../../../code/transformer.py), line 57: `scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)`. Explained in [Chapter 8, section 8.2](../../../tutorial/08_math_deep_dive.md).
- **A square root on the embeddings.** [code/transformer.py](../../../code/transformer.py), line 222: `return self.lut(x) * math.sqrt(self.d_model)`.
- **Negative and fractional exponents in the learning-rate rule.** [code/transformer.py](../../../code/transformer.py), line 321: `return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)`. Explained in [Chapter 10, section 10.5](../../../tutorial/10_training_and_inference.md).
- **Scientific notation in a setting.** [code/transformer.py](../../../code/transformer.py), line 327: `eps=1e-9`. See [Chapter 10, section 10.4](../../../tutorial/10_training_and_inference.md).
- **Quadratic growth of attention.** [Chapter 8, section 8.13](../../../tutorial/08_math_deep_dive.md): the attention-specific cost `n^2 d` against the rest, `n d^2`.
- **Squares in parameter counts.** [Chapter 8, section 8.12](../../../tutorial/08_math_deep_dive.md).
- **Bytes for weights, gradients and optimizer state.** [Chapter 22, section 22.2](../../../tutorial/22_scaling_and_systems.md); section 22.3 derives and measures activation memory.
- **A longer, slower treatment of exponents.** [Math Foundations 1D](../../../tutorial/00_math_foundations_1d_exponents_and_logarithms.md), units L.1 to L.10.

### A small investigation

**Question.** `n^2` is larger than `2^n` at `n = 3`. A higher fixed power, such as `n^10`, stays ahead of `2^n` for longer. Does `2^n` overtake every fixed power `n^k` in the end, and where?

**Prediction, written before running.** Yes. Each time `n` goes up by one, `2^n` doubles. `n^k` is multiplied by `((n+1)/n)^k`, a factor that shrinks toward 1 as `n` grows, so eventually it stays at most `3/2`. From then on the ratio `2^n/n^k` grows by at least `2/(3/2) = 4/3` per step. Repeated growth by that fixed factor can overcome any finite starting deficit; the steps below explain why. The last `n` at which `n^k` is at least `2^n` should increase with `k`.

**By hand, every step.** Here `k` is a fixed positive integer and `n ≥ 1`.

First take a concrete case, `k = 2`. The one-step multiplier of `n^2` is `(n + 1)^2/n^2 = ((n + 1)/n)^2`: pair each numerator factor with a denominator factor. Split the fraction using division over addition: `(n + 1)/n = n/n + 1/n = 1 + 1/n`. This uses `n ≥ 1`, so `n` is nonzero. Now expand `(1 + 1/n)^2` using the distributive law already used in the growth section.

1. Write the two factors: `(1 + 1/n)^2 = (1 + 1/n)(1 + 1/n)`.
2. Distribute over the second factor: `(1 + 1/n) × 1 + (1 + 1/n) × (1/n)`.
3. Distribute inside each product: `1 + 1/n + 1/n + 1/n^2`.
4. Combine the two identical terms: `1 + 2/n + 1/n^2`. The extra terms `2/n` and `1/n^2` both shrink toward zero as `n` grows.
5. Check at `n = 4` by two routes: `(1 + 1/4)^2 = (5/4)^2 = 25/16`; the expansion gives `1 + 2/4 + 1/16 = 16/16 + 8/16 + 1/16 = 25/16`. At `n = 5`, the multiplier is `36/25`, already below `3/2`.

Now return to any fixed positive integer `k`.

1. The multiplier of `n^k` is `((n + 1)/n)^k = (1 + 1/n)^k`. Expanding means choosing either 1 or `1/n` from each factor, multiplying the choices, and adding all those products. Choosing only ones gives 1. Every other product has at least one `1/n`, so it shrinks toward zero. Because `k` stays fixed, the number of products is finite and does not grow with `n`. Their sum shrinks toward zero too. Thus the whole multiplier approaches 1, and there is some integer `N` after which it stays at most `3/2`.
2. Name the ratio `R_n = 2^n/n^k`, read "R sub n: two to the n divided by n to the k". The subscript names the input step; it is not an exponent. The ratio is positive. Substitute the definitions to compare consecutive steps:

   ```text
   R_(n+1)/R_n = (2^(n+1)/(n+1)^k) / (2^n/n^k)       substitute both ratios
               = (2^(n+1)/(n+1)^k) × (n^k/2^n)       divide by multiplying by the reciprocal
               = (2^(n+1)/2^n) × (n^k/(n+1)^k)       regroup the factors
               = 2 × (n/(n+1))^k                     cancel common factors of two; pair the k factors
               = 2 / ((n+1)/n)^k                     write the reciprocal power
   ```

   Each denominator is positive because `n ≥ 1`. The paired-factor step uses `n^k/(n+1)^k = (n/(n+1))^k`: there are `k` copies of `n/(n+1)`. At `n = 4`, `k = 2`, check directly: `R_4 = 16/16 = 1`, `R_5 = 32/25`, so the multiplier is `32/25`. The simplified formula gives `2/(5/4)^2 = 2/(25/16) = 32/25` too.

3. For `n ≥ N`, the denominator is at most `3/2`, so the ratio grows by at least `2/(3/2) = 2 × 2/3 = 4/3` each step. After `t` more steps, `R_(N+t) ≥ R_N × (4/3)^t`.
4. Why does that overcome any deficit? Expand `(4/3)^t = (1 + 1/3)^t` for a positive integer `t`. With three factors, choosing no thirds gives 1, choosing one third gives three copies of `1/3`, choosing two gives three copies of `1/9`, and choosing all three gives `1/27`. Their sum is `1 + 1 + 1/3 + 1/27 = 64/27`. With `t` factors, there are `t` ways to choose exactly one third, giving `t/3`. All remaining terms are nonnegative, so `(4/3)^t ≥ 1 + t/3`. This lower bound grows beyond every fixed number as `t` increases. Since `R_N > 0`, some finite `t` makes `R_N × (1 + t/3) > 1`.
5. At that point `R_(N+t) > 1`, meaning `2^(N+t) > (N+t)^k`. Each later step increases the ratio again, so the fixed power cannot retake the lead. This argument proves eventual overtaking; the computation below finds crossings only for its stated inputs.

**Method.** For `k` = 2, 3, 5 and 10, use exact integers to find the largest `n` below 200 with `n^k ≥ 2^n`, and then check that `2^n > n^k` for every `n` from there up to 2000. Also print the one-step growth factor of `n^k` at that point.

**Criterion, decided before running.** The prediction is confirmed for the tested range if, for every `k`, a last crossing below 200 exists, no later `n` up to 2000 reverses it, and the last crossing is later for larger `k`. A reversal anywhere up to 2000 refutes it.

<!-- run:006-14 -->
```python
from fractions import Fraction

for k in [2, 3, 5, 10]:
    last = max(n for n in range(2, 200) if n ** k >= 2 ** n)
    stays_ahead = all(2 ** n > n ** k for n in range(last + 1, 2001))
    step_factor = Fraction(last + 1, last) ** k
    print(f"k = {k:2d}: last n with n^k >= 2^n is {last:2d};  2^n ahead for all later n up to 2000: {stays_ahead};"
          f"  growth factor of n^k there: {float(step_factor):.3f}")

n = 59
print("at n = 59:", 2 ** n, "against", n ** 10)
```
<!-- out:006-14 -->
```text
k =  2: last n with n^k >= 2^n is  4;  2^n ahead for all later n up to 2000: True;  growth factor of n^k there: 1.562
k =  3: last n with n^k >= 2^n is  9;  2^n ahead for all later n up to 2000: True;  growth factor of n^k there: 1.372
k =  5: last n with n^k >= 2^n is 22;  2^n ahead for all later n up to 2000: True;  growth factor of n^k there: 1.249
k = 10: last n with n^k >= 2^n is 58;  2^n ahead for all later n up to 2000: True;  growth factor of n^k there: 1.186
at n = 59: 576460752303423488 against 511116753300641401
```

`max(... for n in range(2, 200) if ...)` takes the largest `n` that passes the test. `all(...)` is true when every item passes. The search starts at 2 because at `n = 1` every power `n^k` is 1.

**Result.** All parts of the criterion hold. The last crossings are at `n` = 4, 9, 22 and 58 for `k` = 2, 3, 5 and 10, later for larger `k`, and `2^n` stays ahead for every later `n` tested. At each crossing the one-step growth factor of `n^k` is already below 2, which is the mechanism predicted: doubling beats it from there on. The last line shows how close the race is at `n = 59` for `k = 10`: two eighteen-digit numbers, with `2^59` slightly ahead.

**What would have changed my mind.** A later `n` at which `n^k` moved ahead again would have refuted the prediction. What this investigation does not show: it is a check up to 2000, not a proof for all `n`. The separate ratio argument above proves eventual overtaking for each fixed positive integer power; [lesson 020](../02_algebra/020_graphs_and_growth_of_algorithms.md) returns to growth rates. It also shows that "exponential eventually wins" says nothing about small inputs: for `k = 10` the fixed power is ahead from `n = 2` through `n = 58`, although it is behind at `n = 1`.

### Say it in one minute

"For a positive integer exponent, a power is repeated multiplication: the base is the factor and the exponent counts the factors. Because the exponent is a count, the rules are counting: multiplying powers of the same base adds the counts, a power of a power multiplies them, and dividing cancels factors, which needs a nonzero base. Adding powers does not in general let me add their exponents; I can look for a common factor. Zero and negative exponents are definitions chosen so those rules keep working: a nonzero number to the zero is one, and a negative exponent means a reciprocal; the sign also depends on the base. The square root symbol means the nonnegative number whose square is the input, so the root of x squared is the absolute value of x, and an equation like x squared equals nine has two solutions. Roots multiply but do not add. Scientific notation writes a number as a coefficient whose absolute value is at least one and less than ten, times a power of ten; I check the power of ten first, because an order-of-magnitude error is the costly kind. For the exact count n squared, doubling the input quadruples the count. For two to the n, each input step doubles the count: that fixed factor is what makes the growth exponential. Doubling the input squares this particular count. An attention table has one entry per pair of positions, so it is the n squared kind."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Simplify and evaluate `3^4 × 3^2 / 3^3`. Then simplify and evaluate `(5^2)^3`.

**Worked solution.**

1. Numerator: `3^4 × 3^2 = 3^(4+2) = 3^6`. (Product rule: same base, multiplying.)
2. Quotient: `3^6 / 3^3 = 3^(6-3) = 3^3`. (Quotient rule; allowed because `3 ≠ 0`.)
3. Evaluate: `3 × 3 = 9`, `9 × 3 = 27`. So the value is 27.
4. `(5^2)^3 = 5^(2×3) = 5^6`. (Power rule.)
5. Evaluate: `5^2 = 25`; `5^3 = 125`; `5^6 = 5^3 × 5^3 = 125 × 125 = 15,625`. (Product rule read backwards; then `125 × 125 = 125 × 100 + 125 × 25 = 12,500 + 3,125`.)

Check by values: `3^4 = 81`, `3^2 = 9`, `81 × 9 = 729`, and `729 ÷ 27 = 27`. For the second, `25^3 = 25 × 25 × 25 = 625 × 25 = 15,625`. Both agree.

### Problem 2 (by hand: signs and reciprocals)

Evaluate each exactly: `4^(-2)`, `(2/3)^(-2)`, `(-3)^(-2)`, `-3^(-2)`, `7^0`, `(-7)^0`, `-7^0`.

**Worked solution.**

1. `4^(-2) = 1/4^2 = 1/16`. (Negative exponent: reciprocal.)
2. `(2/3)^(-2) = 1/(2/3)^2 = 1/(4/9) = 9/4`. (Reciprocal of the square; dividing by a fraction multiplies by its reciprocal.)
3. `(-3)^(-2) = 1/(-3)^2 = 1/9`. (The base is `-3`; its square is positive 9.)
4. `-3^(-2)`: no parentheses, so the power is computed first on the base 3: `3^(-2) = 1/9`. Then the negative: `-1/9`. (Operation order.)
5. `7^0 = 1`. (Zero exponent, nonzero base.)
6. `(-7)^0 = 1`. (The base `-7` is nonzero.)
7. `-7^0`: the power first, `7^0 = 1`, then the negative: `-1`.

The four signs worth saying aloud: items 3 and 4 differ only by parentheses, and so do items 6 and 7.

Check: multiply each by its positive-exponent partner. `1/16 × 4^2 = 1`. `9/4 × (2/3)^2 = 9/4 × 4/9 = 1`. `1/9 × (-3)^2 = 1`.

### Problem 3 (find and repair the error)

A derivation contains the line `√(x^2 + 9) = x + 3`. Find a value of `x` that shows the line is false, say which false rule produced it, and write a true statement of a similar shape.

**Worked solution.**

1. Try `x = 4`. Left side: `√(4^2 + 9) = √(16 + 9) = √25 = 5`. Right side: `4 + 3 = 7`. `5 ≠ 7`. One counterexample is enough: the line is false as a general statement.
2. The false rule is "the root of a sum is the sum of the roots", applied as `√(x^2 + 9) = √(x^2) + √9`. A second error is hidden inside: even `√(x^2)` is `|x|`, not `x`.
3. A true statement of similar shape uses a product: `√(x^2 × 9) = √(x^2) × √9 = 3|x|`. (Product rule for roots, valid because `x^2 ≥ 0` and `9 ≥ 0`.) Test with `x = -4`: `√(16 × 9) = √144 = 12`, and `3 × |-4| = 12`.
4. The expression `√(x^2 + 9)` cannot be simplified further. Leave it as it is.

(The line happens to be true for `x = 0`: `√9 = 3`. One agreeing case does not make an identity.)

### Problem 4 (explain aloud)

Explain to a colleague, in about thirty seconds and without writing, why `a^0 = 1` for nonzero `a`, and why it is not 0. Then compare with the model answer.

**Model answer.** "An exponent counts factors, and going down by one in the exponent divides by the base: a cubed, a squared, a. One more step down divides a by a, which gives one, so a to the zero is one. Said with the rules: a to the m divided by a to the m is one, because it is a nonzero number over itself, and the quotient rule would call that a to the m minus m, which is a to the zero. So one is the only value that keeps the quotient rule true. It is not zero, because a product with no factors has to leave other products unchanged when it is multiplied in: a cubed times a to the zero must still be a cubed, and only one does that. The argument divides by a power of a, so it needs a to be nonzero; it says nothing about zero to the zero."

Check your spoken answer against four points: it used either the pattern or the quotient rule; it said why 0 fails; it stated the condition `a ≠ 0`; it called the result a definition that preserves a rule.

### Problem 5 (coding)

Write a function `to_scientific(text)` that takes a nonzero decimal number as text and returns the exact coefficient and exponent of its scientific notation, by moving a factor of ten at a time. Then write `multiply(x, y)` for two numbers in that form, with the coefficient brought back to `1 ≤ |c| < 10`. Test on the lesson's examples.

**Worked solution.**

<!-- run:006-15 -->
```python
from fractions import Fraction

def normalize(c, k):
    if c == 0:
        raise ValueError("zero has no scientific notation of this form")
    while abs(c) >= 10:
        c = c / 10
        k = k + 1
    while abs(c) < 1:
        c = c * 10
        k = k - 1
    return c, k

def to_scientific(text):
    return normalize(Fraction(text), 0)

def multiply(x, y):
    return normalize(x[0] * y[0], x[1] + y[1])

def show(pair):
    c, k = pair
    return f"{c} x 10^{k}"

for text in ["45000", "0.00072", "-1200000", "7"]:
    print(text, "=", show(to_scientific(text)))

print("product 1:", show(multiply(to_scientific("300000"), to_scientific("0.002"))))
print("product 2:", show(multiply(to_scientific("4000"), to_scientific("500"))))

c, k = to_scientific("0.00072")
print("exact check:", c * Fraction(10) ** k == Fraction("0.00072"))

try:
    to_scientific("0")
except ValueError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:006-15 -->
```text
45000 = 9/2 x 10^4
0.00072 = 36/5 x 10^-4
-1200000 = -6/5 x 10^6
7 = 7 x 10^0
product 1: 6 x 10^2
product 2: 2 x 10^6
exact check: True
ValueError: zero has no scientific notation of this form
```

Step by step:

1. `normalize(c, k)` holds the pair "coefficient, exponent" and keeps the value `c × 10^k` unchanged while it moves factors of ten. A `while` loop repeats its indented block for as long as its test is true.
2. The first loop handles a coefficient that is too large: dividing `c` by 10 and adding 1 to `k` leaves `c × 10^k` the same, because `(c/10) × 10^(k+1) = c × 10^k` (product rule).
3. The second loop handles a coefficient that is too small: multiply `c` by 10 and subtract 1 from `k`.
4. `abs(c)` is the absolute value, so negative numbers work: `-1200000` prints as `-6/5 × 10^6`. The coefficient `-6/5 = -12/10 = -1.2`, so this equals `-1.2 × 10^6`.
5. Zero is refused first. Without that check the second loop would never end, because `0 × 10` is still below 1.
6. `to_scientific` starts from the exact fraction and exponent 0.
7. `multiply` multiplies the coefficients and adds the exponents, then normalizes. `x[0]` is the first entry of the pair `x` (its coefficient) and `x[1]` is the second (its exponent). Product 1 is the lesson's `6 × 10^2`. Product 2 starts as `20 × 10^5` and is normalized to `2 × 10^6`.
8. The exact check multiplies the coefficient by `10^k` with fractions and compares with the original: `True`.

`show` keeps the coefficient as an exact fraction: `9/2 × 10^4` means `4.5 × 10^4`, and `36/5 × 10^(-4)` means `7.2 × 10^(-4)`. A scientific coefficient may be a fraction; its absolute value must still lie from 1 inclusive to 10 exclusive. Converting it to a float only for display could round a long coefficient to 10 even though the returned fraction is below 10. Keeping the fraction makes the printed equality exact as well.

### Problem 6 (connects to machine learning)

A model has 12 layers with 12 attention heads each. For one input sequence of `T = 1024` tokens, each head in each layer computes a table of scores with `T` rows and `T` columns, 4 bytes per score. (a) How many scores are there in total, and how many MiB do they occupy? (b) The sequence length doubles to 2048. What is the new figure? (c) State what this estimate leaves out.

**Worked solution.**

(a)

1. Scores in one table: `T × T = T^2 = 1024^2`. Since `1024 = 2^10`, `1024^2 = (2^10)^2 = 2^20 = 1,048,576`. (Power rule.)
2. Tables: `12 layers × 12 heads per layer = 144`.
3. Scores in total: `144 × 2^20 = 150,994,944`.
4. Bytes: `4 × 144 × 2^20 = 576 × 2^20` bytes.
5. One MiB is `2^20` bytes, so the scores occupy `576 × 2^20 / 2^20 = 576` MiB. (Cancel the common nonzero factor `2^20`.)

(b)

1. `T` doubles, so `T^2` is multiplied by `2^2 = 4`. (From the growth section: `(2T)^2 = 4T^2`.)
2. New figure: `4 × 576 = 2304` MiB, which is `2304/1024 = 2.25` GiB.

(c) It counts one kind of intermediate value (the score tables) for one sequence. It leaves out the other values kept during the computation, the parameters, the gradients, and the batch: with `B` sequences processed together, multiply by `B`. It also assumes all tables are held at the same time, which depends on the software.

<!-- run:006-16 -->
```python
layers, heads, bytes_per_score = 12, 12, 4

for tokens in [1024, 2048, 4096]:
    scores = layers * heads * tokens ** 2
    mib = scores * bytes_per_score / 2 ** 20
    print(f"T = {tokens}: {scores:,} scores = {mib:,.0f} MiB ≈ {mib / 1024:.2f} GiB")
```
<!-- out:006-16 -->
```text
T = 1024: 150,994,944 scores = 576 MiB ≈ 0.56 GiB
T = 2048: 603,979,776 scores = 2,304 MiB ≈ 2.25 GiB
T = 4096: 2,415,919,104 scores = 9,216 MiB ≈ 9.00 GiB
```

The GiB column is rounded to two decimal places; `576/1024 = 0.5625` GiB before rounding. Each doubling of `T` multiplies the figure by four: 576, 2304, 9216 MiB. The sequence grew by a factor of 4 from the first row to the last, and the memory by a factor of 16.

### Problem 7 (hard: a root by hand, checked against the main tutorial)

The Transformer's learning-rate rule reaches its peak value `(d × w)^(-1/2)`, with `d = 512` and `w = 4000`. Using the preview in snippet 006-06, the exponent `-1/2` means "one over the square root". Find the peak value by hand to two significant digits and write it in scientific notation.

**Worked solution.**

1. Multiply: `512 × 4000 = 2,048,000`. (`512 × 4 = 2048`, then three zeros.)
2. Split into factors with known roots. `2,048,000 = 2048 × 1000`. `2048 = 2^11` (double 1024 once). `1000 = 10^3 = (2 × 5)^3 = 2^3 × 5^3` (a product of three tens is three twos and three fives). So `2,048,000 = 2^11 × 2^3 × 5^3 = 2^14 × 5^3`. (Product rule.)
3. Take the root of each factor. `√(2^14) = 2^7 = 128`, because `(2^7)^2 = 2^14`. (Power rule.) `√(5^3) = √(5^2 × 5) = 5 × √5`. (Product rule for roots.)
4. Trap `√5`: `2.2^2 = 4.84 < 5` and `2.3^2 = 5.29 > 5`; `2.23^2 = 4.9729 < 5` and `2.24^2 = 5.0176 > 5`; `2.236^2 = 4.999696 < 5` and `2.237^2 = 5.004169 > 5`. So `2.236 < √5 < 2.237`. Use the lower bound `2.236` as a hand approximation, keeping both bounds for the rounding check.
5. Combine: `√2,048,000 ≈ 128 × 5 × 2.236 = 640 × 2.236`. `640 × 2 = 1280`; `640 × 0.236 = 151.04`; sum `1431.04`.
6. Bound the true root. Multiply the bounds in step 4 by 640: `1431.04 < √2,048,000 < 1431.68`.
7. Test the lower rounding boundary with the upper root bound: `1431.68 × 0.000695 = 0.99501760 < 1`. The true root is smaller, so its product with `0.000695` is also below 1. Thus the true reciprocal is greater than `0.000695`.
8. Test an upper bound with the lower root bound: `1431.04 × 0.000700 = 1.001728 > 1`. The true root is larger, so its product with `0.000700` is also above 1. Thus the true reciprocal is less than `0.000700`.
9. Combine: `0.000695 < 1/√2,048,000 < 0.000700`. Every value in that interval rounds to `0.00070` to two significant digits: the retained digits are `7` and the final `0`.
10. Scientific notation: `7.0 × 10^(-4)`.

Check by a different route: the main tutorial's Chapter 10, section 10.5 states the same peak as approximately `7.0 × 10^(-4)`, and Python gives:

<!-- run:006-17 -->
```python
import math
from decimal import Decimal

d, w = 512, 4000
print("d * w =", d * w, " = 2**14 * 5**3?", d * w == 2 ** 14 * 5 ** 3)
root = math.sqrt(d * w)
hand = Decimal(128) * 5 * Decimal("2.236")
print("square root:", root, " by hand:", hand)
print("four significant digits:", f"{root:.4g}", f"{hand:.4g}")
print("five significant digits:", f"{root:.5g}", f"{hand:.5g}")
print("lower rounding check:", Decimal("1431.68") * Decimal("0.000695"))
print("upper rounding check:", Decimal("1431.04") * Decimal("0.000700"))
peak = (d * w) ** -0.5
print("peak:", peak, "≈", f"{peak:.1e}")
```
<!-- out:006-17 -->
```text
d * w = 2048000  = 2**14 * 5**3? True
square root: 1431.0835055998655  by hand: 1431.040
four significant digits: 1431 1431
five significant digits: 1431.1 1431.0
lower rounding check: 0.99501760
upper rounding check: 1.00172800
peak: 0.0006987712429686843 ≈ 7.0e-04
```

The hand value 1431.04 agrees with the computed root to four significant digits: both round to `1431`. At five significant digits they differ: `1431.0` by hand against `1431.1` from the computed root. The `.4g` and `.5g` formats retain four and five significant digits. The peak is rounded to two significant digits as `7.0e-04`.

## Notebook

The companion notebook is [pq006_powers_roots_and_scale.ipynb](../../../notebooks/prereq_steps/pq006_powers_roots_and_scale.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the base and exponent of a power, the exponents in each rule, the base of the ladder of powers, the number whose square root is trapped and the number of bisection steps, numbers to put in scientific notation, and the largest `n` in the growth plot. The notebook draws this lesson's figures live from your numbers and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq006_powers_roots_and_scale.py`.

Follow each cell's input conditions. In Steps 1 and 3, try a base of `0.5` as well as whole numbers; Step 3 converts its base to `Fraction` before calculating. In Step 9, try decimal text with more than 28 significant digits. Its coefficient keeps all the digits, while the separate float display is rounded.

## Sources

Sources 1–9 retain the original checks dated 2026-12-08. Sources 10–12 were opened for the second review, dated 2026-12-08; the supporting phrases are recorded in its disposition.

For the third review, the Python 3.13 [`decimal`](https://docs.python.org/3.13/library/decimal.html), [`fractions`](https://docs.python.org/3.13/library/fractions.html) and [bitwise-operator](https://docs.python.org/3.13/reference/expressions.html#binary-bitwise-operations) pages were opened again on **2026-12-09**. The decimal documentation distinguishes exact digit storage from normalization, which can round before removing trailing zeros. This supports the construction used in 006-09 and notebook Step 9. The fractions documentation restricts the two-argument constructor to rational-type inputs; the bitwise reference restricts the built-in caret operation to integers. These support the editable-base repairs in notebook Steps 1 and 3.

For the check after the third repair, opened on **2026-12-09**: the Python 3.13 [`decimal`](https://docs.python.org/3.13/library/decimal.html) page says "rounding is applied before reducing to simplest form" for `normalize`; the [floating-point literal grammar](https://docs.python.org/3.13/reference/lexical_analysis.html#floating-point-literals) says exponent parts use "radix 10". These support the method definitions and early `e`-notation preview. The [paper's attention footnote](https://arxiv.org/html/1706.03762v7) assumes "independent random variables with mean 0 and variance 1"; the expanded researcher paragraph retains those assumptions. The [`fractions`](https://docs.python.org/3.13/library/fractions.html) page requires two-argument inputs to be "instances of numbers.Rational", supporting the notebook's integer input conditions. These checks supplement the dated sources below.

**Primary sources**

1. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser and Polosukhin, "Attention Is All You Need", arXiv:1706.03762, submitted 12 June 2017, <https://arxiv.org/abs/1706.03762> (text read at <https://arxiv.org/html/1706.03762v7>), accessed 2026-12-08. States the division of attention scores by `√d_k` and its reason, the multiplication of embedding weights by `√d_model`, the per-layer complexity `O(n^2 · d)` for self-attention in Table 1, the Adam setting `ε = 10^(-9)`, and the learning-rate formula with exponents `-0.5` and `-1.5`. Used in the "Why a researcher cares" parts of the square-root, scientific-notation, zero-and-negative-exponent and growth sections, and in Problem 7.
2. Python Software Foundation, "Expressions: the power operator", Python 3.13 language reference, <https://docs.python.org/3.13/reference/expressions.html#the-power-operator>, accessed 2026-12-08. States that `-1**2` results in `-1`, that `10**-2` returns `0.01` (a float result for a negative integer exponent), and that raising `0.0` to a negative power results in a `ZeroDivisionError`. Used in snippets 006-03 and 006-04.
3. Python Software Foundation, "Built-in Types: numeric types", Python 3.13 documentation, <https://docs.python.org/3.13/library/stdtypes.html#numeric-types-int-float-complex>, accessed 2026-12-08. States "Python defines `pow(0, 0)` and `0 ** 0` to be `1`, as is common for programming languages" and "Integers have unlimited precision". Used in snippets 006-04, 006-09 and 006-10.
4. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. Defines `math.sqrt` and `math.isqrt` ("the greatest integer a such that a² ≤ n") and states that the implementation raises `ValueError` for invalid operations like `sqrt(-1.0)`. Used in snippets 006-06 and 006-08.
5. Python Software Foundation, "Lexical analysis: floating-point literals", Python 3.13 language reference, <https://docs.python.org/3.13/reference/lexical_analysis.html#floating-point-literals>, accessed 2026-12-08. Gives the grammar of literals with an exponent part (`e` or `E`, an optional sign, digits) and the examples `1e100` and `3.14e-10`. Used in the scientific-notation section and snippet 006-09.
6. NumPy Developers, "Data types: overflow errors", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.types.html>, accessed 2026-12-08. States that "the fixed size of NumPy numeric types may cause overflow errors" and that, unlike NumPy, "Python integers may expand to accommodate any integer and will not overflow". Used in snippet 006-10.
7. NumPy Developers, "`numpy.sqrt`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html>, accessed 2026-12-08. "Return the non-negative square-root of an array, element-wise." Used in snippet 006-08.
8. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. States that "IEEE 754 binary64 values contain 53 bits of precision". Used for the float-against-integer remark after snippet 006-09 and for the inexact square of `math.sqrt(2)` in snippet 006-06.
9. Python Software Foundation, "`decimal`" and "`fractions`", Python 3.13 documentation, <https://docs.python.org/3.13/library/decimal.html> and <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. Exact decimal and rational arithmetic, used in snippets 006-04, 006-07, 006-09 and 006-15.

10. Paul E. Black, "big-O notation", NIST *Dictionary of Algorithms and Data Structures*, <https://xlinux.nist.gov/dads/HTML/bigOnotation.html>, accessed 2026-12-08 for the second review. Names big O an "asymptotic upper bound" and gives `0 ≤ f(n) ≤ c g(n)` beyond a fixed threshold. Supports the growth section's distinction between an upper bound and proportionality.
11. Python Software Foundation, "Format Specification Mini-Language", Python 3.13 documentation, <https://docs.python.org/3.13/library/string.html#format-specification-mini-language>, accessed 2026-12-08 for the second review. For float scientific notation, "the exponent always contains at least two digits". Supports the explanation of snippet 006-09.
12. Python Software Foundation, [`math.isclose`](https://docs.python.org/3.13/library/math.html#math.isclose), Python 3.13 documentation, accessed 2026-12-08 for the second review. Advises: "add an appropriate positive abs_tol argument" for comparison with zero. Supports the tolerance example in snippet 006-06.

**Secondary sources to expand with**

- OpenStax, *Elementary Algebra 2e*, section 6.2 "Use Multiplication Properties of Exponents", <https://openstax.org/books/elementary-algebra-2e/pages/6-2-use-multiplication-properties-of-exponents>: the product and power properties stated formally, with many graded exercises.
- OpenStax, *Elementary Algebra 2e*, section 6.7 "Integer Exponents and Scientific Notation", <https://openstax.org/books/elementary-algebra-2e/pages/6-7-integer-exponents-and-scientific-notation>: the definition `a^(-n) = 1/a^n` for `a ≠ 0` and the definition of scientific notation with `1 ≤ |a| < 10`, with drills in both directions.
- Wikipedia, "Zero to the power of zero", <https://en.wikipedia.org/wiki/Zero_to_the_power_of_zero>: why `0^0` is defined as 1 in algebra and combinatorics and treated as an indeterminate form in analysis; background for the original text's "context dependent".
- Wikipedia, "Square root of 2", <https://en.wikipedia.org/wiki/Square_root_of_2>: the decimal expansion `1.41421356237309...` and several proofs of irrationality, ahead of this course's own proof in lesson 010.
- This repository's [Math Foundations 1D](../../../tutorial/00_math_foundations_1d_exponents_and_logarithms.md): the same topics at the pace of one idea per unit, continuing to logarithms.

**Unverified**

- The error message `math domain error` for `math.sqrt(-9)` is the output of the Python 3.13.5 installed here; the documentation page states only that a `ValueError` is raised, so the wording of the message may differ in other versions.
- The original text links the Python 3.12 `math` page; it was left unchanged. The added text cites the 3.13 pages.

[Previous lesson](005_ratios_percentages_and_units.md) · [Next lesson](007_expressions_equations_and_inequalities.md)
