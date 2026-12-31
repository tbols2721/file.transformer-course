# 011 Polynomials, factoring, and rational domains

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows the section down: how to say each formula aloud, how to think about it, the arithmetic by hand with one operation per step, the same thing in Python line by line, and a picture. Run every snippet yourself and compare your output with the output printed here.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lessons 009 and 010. You need distributivity, exponent laws, equivalent equations, and set notation for domains. Work over real numbers unless a different domain is stated.

## Learning goals

Recognize polynomial terms, coefficients, and degree. Add and multiply polynomials. Factor common factors and standard quadratic forms. Use the zero-product property. Simplify rational expressions while retaining exclusions, and explain why equivalent formulas need not define functions with the same domain.

## Expressions have structure

A **polynomial in x** is a finite sum of terms `a_k x^k`, with real constant coefficients `a_k` and nonnegative integer exponents k. For example, `3x² - 5x + 2` is a polynomial. A **term** is one summand; its **coefficient** is the constant multiplier. In `-5x`, the coefficient is negative five. The constant term two can be viewed as `2x⁰ = 2`, including at x=0 by interpreting the constant directly.

For a nonzero polynomial, its **degree** is the greatest exponent with a nonzero coefficient. `3x² - 5x + 2` has degree two and is called **quadratic**. A nonzero constant has degree zero; `5x - 1` has degree one. The zero polynomial has no degree under our convention. Some texts use special conventions for its degree; do not silently apply the nonzero definition to it.

The expressions `1/x`, `√x`, and `2^x` are not polynomials in x: their variable occurs in a denominator, a fractional power, or an exponent. A polynomial with real coefficients is defined for every real x. A formula involving division may have a smaller domain even when it simplifies to a polynomial.

**Like terms** have the same variable power. Combine coefficients of like terms:

```text
(3x² - 5x + 2) + (x² + 2x - 7)
= (3+1)x² + (-5+2)x + (2-7)
= 4x² - 3x - 5.
```

Do not combine `x² + x` into `2x²`; the powers differ. Subtraction affects every term in the subtracted polynomial:

```text
(3x² - 5x + 2) - (x² + 2x - 7)
= 3x² - 5x + 2 - x² - 2x + 7
= 2x² - 7x + 9.
```

### Step by step: reading a polynomial term by term

This part uses three ideas from earlier lessons. The **distributive law** (lesson 007) says `a(b + c) = ab + ac` for all real numbers. A **list** in Python (lesson 009) is an ordered row of values in square brackets. A **function** (lesson 008) is a rule that gives exactly one output for each allowed input, and its **domain** is the set of allowed inputs.

#### The definition, one word at a time

The **leading coefficient** is the coefficient of the highest power with a nonzero coefficient. In `3x² - 5x + 2` it is 3. In a lowest-power-first coefficient list, find the last nonzero entry; trailing zeros do not count. A **binomial** is a polynomial with two nonzero terms after like terms are combined, such as `x + 3`. A **root**, also called a **zero**, of a polynomial is an input that makes its value zero: 1 is a root of `x - 1` because `1 - 1 = 0`.

A **real linear factor** is a factor of degree one with real coefficients: `ax + b`, where a and b are real and `a ≠ 0`. For example, `2x - 3` has `a = 2`, `b = -3` and degree one. The condition `a ≠ 0` keeps an x term; without it the expression is constant.

**Say it aloud.** Read `3x² - 5x + 2` symbol by symbol: "three x squared, minus five x, plus two." Read it by meaning: "take the input, square it and multiply by three; take the input and multiply by negative five; take the number two; add the three results." Read `a_k x^k` as "a sub k times x to the power k": `a_k` is the coefficient that belongs to the power k, and the small k is a label, as in lesson 002's `x_i`. Do not read `3x²` as "three x, squared". That sentence describes `(3x)²`, which equals `9x²`. The exponent applies only to the x, because powers are done before multiplication (lesson 003).

**How to think about it.** Ask these questions in this order.

1. *What kind of object is it?* An expression: a recipe that turns one input number x into one output number. It is not an equation, because it has no `=` sign and makes no claim.
2. *What is fixed and what varies?* The coefficients 3, −5 and 2 are fixed. The input x varies.
3. *What are the pieces?* Rewrite every subtraction as addition of a negative: `3x² - 5x + 2 = 3x² + (-5)x + 2`. Now the expression is a sum of three **terms**: `3x²`, `(-5)x` and `2`. The minus sign belongs to the coefficient. The coefficient of x is −5, not 5.
4. *What is the degree?* Look at the exponents that carry a nonzero coefficient: 2, 1 and 0. The greatest is 2.
5. *What would break the definition?* An exponent that is negative (`x⁻¹`), an exponent that is not an integer (such as `1/2` in `x^(1/2)`, which is `√x`), a variable in the exponent (`2^x`), or a sum that never ends. Each example is a legitimate expression, but not a polynomial in x. Check the value of an exponent, not how it is written: `4/2 = 2`, so `x^(4/2)` is `x²`, a polynomial.
6. *What is the smallest example?* A single nonzero constant such as `7`. It has one term, coefficient 7, degree 0.
7. *What is it not saying?* The word "polynomial" describes the form of the recipe. It says nothing about whether the output is ever zero.

**By hand, every step.** Evaluate `3x² - 5x + 2` at the input x = 4. Each step does one operation.

1. Write the expression as a sum of terms: `3x² + (-5)x + 2`. (Subtraction is addition of the opposite, lesson 003.)
2. Replace x by 4 in every place: `3·4² + (-5)·4 + 2`. (Substitution.)
3. Compute the power: `4² = 16`. The expression is `3·16 + (-5)·4 + 2`. (Powers come before multiplication.)
4. Compute the first product: `3·16 = 48`. The expression is `48 + (-5)·4 + 2`.
5. Compute the second product: `(-5)·4 = -20`. The expression is `48 + (-20) + 2`.
6. Add from left to right: `48 + (-20) = 28`.
7. Add the last term: `28 + 2 = 30`.

Check by a different route. By the distributive law, `(3x - 5)x + 2` equals `3x·x - 5·x + 2`, which is the same polynomial. At x = 4 the bracket is `3·4 - 5 = 7`, then `7·4 = 28`, then `28 + 2 = 30`. The two routes agree.

Now find the degree of `-2x³ + 4x - 7` by the same care.

1. List every power from 0 up to the greatest one written, including powers that are missing: x⁰, x¹, x², x³.
2. Write the coefficient of each: constant −7, x¹ coefficient 4, x² coefficient 0 (no x² term is written, so its coefficient is 0), x³ coefficient −2.
3. Find the greatest power whose coefficient is not 0: x³, with coefficient −2.
4. The degree is 3.

**In Python, line by line.** The program stores a polynomial as a list of coefficients. Position 0 of the list holds the constant term, position 1 the coefficient of x, position 2 the coefficient of x². This is plain Python with no library.

<!-- run:011-01 -->
```python
coeffs = [2, -5, 3]
x = 4
total = 0
for k in [0, 1, 2]:
    term = coeffs[k] * x**k
    print("k =", k, "| coefficient", coeffs[k], "| x**k =", x**k, "| term =", term)
    total = total + term
print("sum of the terms:", total)
print("typed directly:  ", 3 * x**2 - 5 * x + 2)

coeffs = [-7, 4, 0, -2, 0]
degree = None
for k in [0, 1, 2, 3, 4]:
    if coeffs[k] != 0:
        degree = k
print("degree of -2x^3 + 4x - 7:", degree)
```
<!-- out:011-01 -->
```text
k = 0 | coefficient 2 | x**k = 1 | term = 2
k = 1 | coefficient -5 | x**k = 4 | term = -20
k = 2 | coefficient 3 | x**k = 16 | term = 48
sum of the terms: 30
typed directly:   30
degree of -2x^3 + 4x - 7: 3
```

- `coeffs = [2, -5, 3]` makes a list of three integers and gives it the name `coeffs`. Say: "coeffs is the list two, negative five, three." The order is lowest power first, so the list reads backwards compared with `3x² - 5x + 2`.
- `x = 4` gives the name `x` the value 4. Say: "x is assigned four." The single `=` assigns. It does not claim equality.
- `total = 0` starts a running sum at zero.
- `for k in [0, 1, 2]:` is a **loop**. Python runs the indented lines below it three times: first with `k` holding 0, then 1, then 2. Say: "for each k in the list zero, one, two."
- `term = coeffs[k] * x**k` reads the entry at position `k` of the list (`coeffs[0]` is 2, `coeffs[1]` is −5, `coeffs[2]` is 3) and multiplies it by x to the power k. Say: "term is coefficient k times x to the k." When k is 0, `x**0` is 1, so the term is the constant 2.
- The `print` line shows the four values of this pass. The output has one line per pass: terms 2, −20 and 48.
- `total = total + term` computes the right side first and then rebinds the name `total` to the result. After the three passes `total` holds 2, then −18, then 30.
- The two final prints of the first half show 30 twice: the loop and the typed formula agree with the hand calculation.
- The second half stores `-2x³ + 4x - 7` with one extra zero at the end, as if someone had written `0x⁴`. `degree = None` records "no degree found yet"; `None` is Python's value for "nothing here".
- `if coeffs[k] != 0:` runs its indented line only when the coefficient is not zero. `!=` is read "is not equal to". Each time the test passes, `degree` is overwritten by the current `k`, so after the loop it holds the greatest such k: 3. The padded zero did not raise the degree. If every coefficient were zero the name would still hold `None`, which matches the lesson's convention that the zero polynomial has no degree.

#### Like terms: adding and subtracting

**Say it aloud.** Read `(3x² - 5x + 2) + (x² + 2x - 7) = 4x² - 3x - 5` as "the sum of three x squared minus five x plus two, and x squared plus two x minus seven, equals four x squared minus three x minus five." By meaning: "to add two polynomials, add the two x-squared coefficients, add the two x coefficients, and add the two constants." Say "like terms" for terms with the same power of x.

**How to think about it.** Why may coefficients be added? Because of the distributive law read from right to left: `3x² + 1x² = (3 + 1)x²`. Both terms contain the same factor `x²`, so it can be taken out. `x² + x` has different powers, so its terms cannot combine into one constant coefficient times one power of x. They do share a factor x: `x² + x = x(x + 1)`. This factors the sum into a product; it does not turn it into one term of the form `a_k x^k`. What is fixed? The powers. What changes? Only the coefficients. A term with no visible coefficient has coefficient 1: `x²` means `1x²`. The object you get is again a polynomial, so the operation can be repeated.

**By hand, every step.** Add `(3x² - 5x + 2) + (x² + 2x - 7)`.

1. Write every term with its sign and its coefficient: `3x² + (-5)x + 2 + 1x² + 2x + (-7)`. (Subtraction is addition of the opposite; `x²` is `1x²`.)
2. Reorder so that like terms are neighbours: `3x² + 1x² + (-5)x + 2x + 2 + (-7)`. (Addition may be done in any order and any grouping: the commutative and associative laws, lesson 002.)
3. Take out `x²` from the first pair: `(3 + 1)x²`. (Distributive law, right to left.)
4. Take out `x` from the second pair: `(-5 + 2)x`. (Distributive law.)
5. Compute `3 + 1 = 4`.
6. Compute `-5 + 2 = -3`.
7. Compute `2 + (-7) = -5`.
8. Result: `4x² - 3x - 5`.

Subtract `(3x² - 5x + 2) - (x² + 2x - 7)`.

1. Subtracting a bracket is adding −1 times the bracket: `3x² - 5x + 2 + (-1)(x² + 2x - 7)`.
2. Distribute the −1 over all three terms: `(-1)(x²) = -x²`, `(-1)(2x) = -2x`, `(-1)(-7) = +7`. (Distributive law; a negative times a negative is positive.)
3. The expression is `3x² - 5x + 2 - x² - 2x + 7`.
4. x² coefficients: `3 - 1 = 2`.
5. x coefficients: `-5 - 2 = -7`.
6. Constants: `2 + 7 = 9`.
7. Result: `2x² - 7x + 9`.

Check both by a different route: evaluate at x = 10, where the place values make the arithmetic visible. `3x² - 5x + 2` gives `300 - 50 + 2 = 252`. `x² + 2x - 7` gives `100 + 20 - 7 = 113`. The sum must be `252 + 113 = 365`, and `4x² - 3x - 5` gives `400 - 30 - 5 = 365`. The difference must be `252 - 113 = 139`, and `2x² - 7x + 9` gives `200 - 70 + 9 = 139`. One agreeing input is a check, not a proof; the proof is the list of laws used in the steps.

**In Python, line by line.** First plain Python lists, then the same with NumPy. **NumPy** is a library for arrays of numbers; an **array** is a row of numbers that supports arithmetic on all entries at once.

<!-- run:011-02 -->
```python
p = [2, -5, 3]
q = [-7, 2, 1]
total = []
difference = []
for k in [0, 1, 2]:
    total.append(p[k] + q[k])
    difference.append(p[k] - q[k])
print("p + q coefficients, lowest power first:", total)
print("p - q coefficients, lowest power first:", difference)

x = 10
p_value = p[0] + p[1] * x + p[2] * x**2
q_value = q[0] + q[1] * x + q[2] * x**2
print("p(10), q(10):", p_value, q_value)
print("sum check:", p_value + q_value, total[0] + total[1] * x + total[2] * x**2)
print("difference check:", p_value - q_value, difference[0] + difference[1] * x + difference[2] * x**2)

import numpy as np
print("NumPy sum:", np.array(p) + np.array(q))
print("NumPy difference:", np.array(p) - np.array(q))
```
<!-- out:011-02 -->
```text
p + q coefficients, lowest power first: [-5, -3, 4]
p - q coefficients, lowest power first: [9, -7, 2]
p(10), q(10): 252 113
sum check: 365 365
difference check: 139 139
NumPy sum: [-5 -3  4]
NumPy difference: [ 9 -7  2]
```

- `p = [2, -5, 3]` is `3x² - 5x + 2` and `q = [-7, 2, 1]` is `x² + 2x - 7`, both lowest power first.
- `total = []` and `difference = []` make two empty lists.
- Inside the loop, `total.append(p[k] + q[k])` adds the two coefficients at position `k` and puts the result at the end of `total`. Say: "append p k plus q k to total." After the loop `total` is `[-5, -3, 4]`, which is `4x² - 3x - 5` read from the right.
- `difference.append(p[k] - q[k])` does the same with subtraction and gives `[9, -7, 2]`, which is `2x² - 7x + 9`.
- `p_value = p[0] + p[1] * x + p[2] * x**2` evaluates p at x = 10 and gives 252; `q_value` is 113.
- The two check lines print each number twice, once from the values and once from the new coefficient list: 365 and 365, 139 and 139.
- `import numpy as np` loads NumPy under the short name `np`. `np.array(p)` turns the list into an array. The `+` between two arrays adds entry by entry, so no loop is written. Between two plain lists `+` does something else: it joins them end to end (`[2, -5, 3] + [-7, 2, 1]` is a list of six entries). That difference is the reason to convert first.

**Picture.**

![Grouped bar chart of the coefficients of p, q and p plus q for the constant term, the x term and the x squared term](../../figures/011_like_terms.png)

Look first at the three groups along the horizontal axis: one group for each power of x. The vertical axis is the coefficient. In each group the striped blue bar is the coefficient in `p`, the dotted orange bar is the coefficient in `q`, and the plain green bar is the coefficient in `p + q`. Inside each group the green height is the sum of the other two heights: `2 + (-7) = -5`, `-5 + 2 = -3`, `3 + 1 = 4`. No bar in one group is ever added to a bar in another group. That is the whole rule for like terms.

**Common mistake.** Two wrong moves happen often: joining unlike terms (`x² + x` written as `2x²`), and changing only the first sign when subtracting a bracket.

<!-- run:011-03 -->
```python
print("x | x**2 + x | 2*x**2 | equal?")
for x in [0, 1, 2, 3]:
    print(x, "|", x**2 + x, "|", 2 * x**2, "|", x**2 + x == 2 * x**2)

x = 1
correct = (3 * x**2 - 5 * x + 2) - (x**2 + 2 * x - 7)
only_first_sign = 3 * x**2 - 5 * x + 2 - x**2 + 2 * x - 7
print("correct subtraction at x = 1:", correct)
print("only the first sign changed: ", only_first_sign)
```
<!-- out:011-03 -->
```text
x | x**2 + x | 2*x**2 | equal?
0 | 0 | 0 | True
1 | 2 | 2 | True
2 | 6 | 8 | False
3 | 12 | 18 | False
correct subtraction at x = 1: 4
only the first sign changed:  -6
```

The table shows that `x² + x` and `2x²` agree at x = 0 and x = 1 and disagree at 2 and 3. Two agreeing inputs can make a false identity look true, so test more than two inputs, and include one that is not 0 or 1. The second half shows the sign error: the correct difference at x = 1 is 4, and the version that negated only `x²` gives −6. How to notice: evaluate both the original and your result at one input such as x = 2 or x = 10. The repair is step 1 of the subtraction above: write `(-1)` in front of the bracket and distribute it over every term.

**Why a researcher cares.** Counting the trainable numbers of a network produces polynomials in the layer sizes. The main tutorial counts the feed-forward block of the Transformer in [The Transformer, line by line 4, section 4.6](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md): `2·D·d_ff + d_ff + D` numbers, where D is the model width and d_ff the hidden width. With the paper's choice `d_ff = 4D` this becomes `8D² + 5D`, a polynomial of degree 2 in D. The degree tells you how cost grows: doubling D roughly quadruples the count, because the `D²` term dominates. A researcher who reads `8D² + 5D` as "about linear in D" will underestimate the memory of a wider model by a large factor. The section "More practice" works this out with numbers.

## Multiplication distributes every term

Multiply each term in one factor by each term in the other, then collect like terms:

```text
(2x - 3)(x + 4)
= 2x·x + 2x·4 - 3·x - 3·4
= 2x² + 8x - 3x - 12
= 2x² + 5x - 12.
```

The rule is repeated distributivity. Memorizing a four-letter mnemonic for two binomials does not teach how to multiply three terms by four; the distributive rule does.

Two useful identities follow:

```text
(u + v)² = u² + 2uv + v²
(u - v)² = u² - 2uv + v²
(u - v)(u + v) = u² - v².
```

They hold for all real u and v. In the third, the two cross terms cancel. In the first two, they add. Thus `(x+3)² = x²+6x+9`, not `x²+9`. An **identity** holds for every allowed input, whereas an equation you solve may hold at only selected inputs.

### Step by step: multiplying polynomials with the distributive law

**A correction to the text above.** "Two useful identities follow" introduces three identities: the square of a sum, the square of a difference, and a difference times a sum.

#### Every term times every term

**Say it aloud.** Read `(2x - 3)(x + 4)` symbol by symbol: "the quantity two x minus three, times the quantity x plus four." The word "quantity" tells the listener where a bracket opens. By meaning: "compute two x minus three, compute x plus four, and multiply the two results." Two brackets written side by side mean multiplication. Do not read it as "two x minus three x plus four": that sentence loses both brackets and describes `2x - 3x + 4`, a different expression.

**How to think about it.** What kind of object is `(2x - 3)(x + 4)`? A product of two **binomials**; a binomial is a polynomial with two terms. What is the plan? Treat the whole second bracket as one number and distribute it over the first bracket; then distribute again. How many products will appear? Each of the 2 terms of the first factor meets each of the 2 terms of the second, so `2 × 2 = 4` products. For 3 terms times 4 terms the count is `3 × 4 = 12`. What degree will the result have? The highest powers multiply: `x¹ · x¹ = x²`, so the degree is `1 + 1 = 2` (add exponents, lesson 006). What would break the method? Nothing: the distributive law holds for all real numbers, so the result is an identity, true at every x.

**By hand, every step.** Expand `(2x - 3)(x + 4)`.

1. Write the first factor as a sum: `(2x + (-3))(x + 4)`. (Subtraction is addition of the opposite.)
2. Treat `(x + 4)` as one number and distribute it over the first factor: `2x·(x + 4) + (-3)·(x + 4)`. (Distributive law, `(a + b)c = ac + bc`.)
3. Distribute `2x` over `(x + 4)`: `2x·x + 2x·4`. (Distributive law.)
4. Distribute `-3` over `(x + 4)`: `(-3)·x + (-3)·4`. (Distributive law.)
5. Compute `2x·x = 2x²`. (`x·x = x²`: add exponents, `1 + 1 = 2`.)
6. Compute `2x·4 = 8x`. (Multiply the numbers `2·4 = 8`; multiplication may be reordered.)
7. Compute `(-3)·x = -3x`.
8. Compute `(-3)·4 = -12`.
9. The four products are `2x² + 8x - 3x - 12`.
10. Combine the like terms `8x - 3x = (8 - 3)x = 5x`. (Distributive law, right to left.)
11. Result: `2x² + 5x - 12`.

Check by a different route: substitute x = 3 in both forms. Factors: `2·3 - 3 = 3` and `3 + 4 = 7`, product `21`. Expanded: `2·9 + 5·3 - 12 = 18 + 15 - 12 = 21`. A second input, x = 0: factors give `(-3)(4) = -12`, expanded gives `-12`.

**In Python, line by line.** With coefficient lists (lowest power first), the term at position `i` of one factor times the term at position `j` of the other has power `i + j`, because exponents add. The program builds the product with two loops, one inside the other, and then asks NumPy for the same product.

<!-- run:011-04 -->
```python
first = [-3, 2]
second = [4, 1]
product = [0, 0, 0]
for i in [0, 1]:
    for j in [0, 1]:
        piece = first[i] * second[j]
        product[i + j] = product[i + j] + piece
        print("x^" + str(i), "term", first[i], "times x^" + str(j), "term", second[j],
              "gives", piece, "at x^" + str(i + j), "| product so far:", product)
print("coefficients of the product, lowest power first:", product)

x = 3
print("check at x = 3:", (2 * x - 3) * (x + 4), product[0] + product[1] * x + product[2] * x**2)

from numpy.polynomial import polynomial as P
print("NumPy polymul:", P.polymul(first, second))
```
<!-- out:011-04 -->
```text
x^0 term -3 times x^0 term 4 gives -12 at x^0 | product so far: [-12, 0, 0]
x^0 term -3 times x^1 term 1 gives -3 at x^1 | product so far: [-12, -3, 0]
x^1 term 2 times x^0 term 4 gives 8 at x^1 | product so far: [-12, 5, 0]
x^1 term 2 times x^1 term 1 gives 2 at x^2 | product so far: [-12, 5, 2]
coefficients of the product, lowest power first: [-12, 5, 2]
check at x = 3: 21 21
NumPy polymul: [-12.   5.   2.]
```

- `first = [-3, 2]` is `2x - 3` and `second = [4, 1]` is `x + 4`, lowest power first.
- `product = [0, 0, 0]` holds three zeros: one place each for x⁰, x¹ and x². A product of two degree-1 polynomials has degree 2, so it needs `2 + 1 = 3` places.
- `for i in [0, 1]:` picks a term of the first factor. The inner `for j in [0, 1]:` runs completely for each `i`, so the indented body runs `2 × 2 = 4` times. Say: "for each i, for each j."
- `piece = first[i] * second[j]` multiplies two coefficients. This is one cell of the table in the picture below.
- `product[i + j] = product[i + j] + piece` adds the piece into the place for the power `i + j`. Say: "add piece into position i plus j." Two different pairs, `(0, 1)` and `(1, 0)`, both land in position 1. That is the collection of like terms: `-3 + 8 = 5`.
- The print inside the loop shows the list after each of the four pieces: `[-12, 0, 0]`, `[-12, -3, 0]`, `[-12, 5, 0]`, `[-12, 5, 2]`. `str(i)` turns the number into text so that `+` can join it to `"x^"`.
- The final list `[-12, 5, 2]` reads as `2x² + 5x - 12`.
- The check line prints 21 twice.
- `from numpy.polynomial import polynomial as P` loads NumPy's polynomial module under the name `P`. `P.polymul(first, second)` multiplies two coefficient lists given lowest power first and returns a NumPy array of floats, printed as `[-12.   5.   2.]`. The dots mark floats; the values are the same.

**Picture.**

For the left-hand area drawing, assume `x > 0`. At `x = 0` the pieces with a side of length x collapse to zero area. The identity `(x + 3)² = x² + 6x + 9` holds for every real x by distributivity. For negative x this literal construction does not apply: at `x = -1`, each proposed `3x` rectangle would have area −3, while the algebra still gives `(−1 + 3)² = 1 - 6 + 9 = 4`.

![Left: for positive x, a square of side x plus 3 cut into four rectangles with areas x squared, 3x, 3x and 9. Right: a two by two table of the four products of 2x minus 3 times x plus 4](../../figures/011_area_model.png)

Look at the left panel first. A square has side length `x + 3`, cut at distance x along each side. Its area is `(x + 3)²`. The cut makes four pieces: a plain blue square of area `x²`, two striped orange rectangles of area `3x` each, and a dotted green square of area `9`. The total is `x² + 6x + 9`. The two striped rectangles are the `6x` that the wrong answer `x² + 9` leaves out. The right panel is a table, not a drawing to scale, because a length cannot be −3. Its rows are the terms of `2x - 3`, its columns are the terms of `x + 4`, and each cell holds one product. The two striped cells are like terms and combine to `5x`. The conclusion: the number of cells is (number of terms) × (number of terms), and no cell may be skipped.

#### The three identities

**Say it aloud.** `(u + v)² = u² + 2uv + v²`: "the quantity u plus v, squared, equals u squared plus two u v plus v squared." By meaning: "the square of a sum is the sum of the squares plus twice the product." `(u - v)(u + v) = u² - v²`: "the quantity u minus v, times the quantity u plus v, equals u squared minus v squared," or "the difference and the sum of the same two numbers multiply to the difference of their squares." Do not say "u plus v squared" for `(u + v)²`: without the pause that sentence means `u + v²`.

Read `(u - v)² = u² - 2uv + v²` as "the quantity u minus v, squared, equals u squared minus two u v plus v squared." By meaning: "the square of a difference is the sum of the two squares minus twice the product."

**How to think about it.** What kind of statement is each line? An **identity**: an equation that is true for every allowed value of its letters. Here every real u and v is allowed. The letters u and v are placeholders for any expression: put `u = x` and `v = 3` and the first identity reads `(x + 3)² = x² + 6x + 9`. What is the smallest test? `u = 1, v = 1`: `(1 + 1)² = 4` and `1 + 2 + 1 = 4`. What is it not saying? It does not say `(u + v)² = u² + v²`. That equation is true only when `2uv = 0`, that is, when u or v is 0.

**By hand, every step.** Derive `(u + v)² = u² + 2uv + v²`.

1. `(u + v)²` means `(u + v)(u + v)`. (Definition of squaring.)
2. Distribute the second bracket over the first: `u(u + v) + v(u + v)`. (Distributive law.)
3. Distribute u: `u·u + u·v`. (Distributive law.)
4. Distribute v: `v·u + v·v`. (Distributive law.)
5. Write `u·u = u²` and `v·v = v²`.
6. Write `v·u = u·v`. (Multiplication is commutative.)
7. The expression is `u² + uv + uv + v²`.
8. Combine the like terms: `uv + uv = 2uv`.
9. Result: `u² + 2uv + v²`.

Derive `(u - v)² = u² - 2uv + v²` from the sum identity.

1. Rewrite subtraction: `(u - v)² = (u + (-v))²`. (Subtracting v means adding its opposite.)
2. Apply the sum identity with `-v` as its second input: `(u + (-v))² = u² + 2u(-v) + (-v)²`.
3. The middle term is `2u(-v) = -2uv`. (Multiplying by the opposite changes the sign.)
4. The last term is `(-v)² = (-v)(-v) = v²`. (The two minus signs cancel in multiplication.)
5. Substitute both results: `(u - v)² = u² - 2uv + v²`. The last term stays positive in the formula.

Check with `u = 5`, `v = 2`: `(5 - 2)² = 3² = 9`, and `5² - 2·5·2 + 2² = 25 - 20 + 4 = 9`. Check by a second symbolic route: distributing `(u - v)(u - v)` gives `u² - uv - vu + v²`; since `vu = uv`, the middle terms combine to `-2uv`.

Derive `(u - v)(u + v) = u² - v²`.

1. Distribute: `u(u + v) + (-v)(u + v)`. (Distributive law, with `u - v = u + (-v)`.)
2. `u·u + u·v = u² + uv`.
3. `(-v)·u + (-v)·v = -uv - v²`. (Commutative law for `vu = uv`.)
4. The expression is `u² + uv - uv - v²`.
5. `uv - uv = 0`. (A number minus itself is zero.)
6. Result: `u² - v²`.

Use the first identity with numbers: `(x + 3)²` with `u = x`, `v = 3` gives `x² + 2·x·3 + 3² = x² + 6x + 9`. Check at x = 2: `(2 + 3)² = 25` and `4 + 12 + 9 = 25`. Use the third to do mental arithmetic: `19 × 21 = (20 - 1)(20 + 1) = 20² - 1² = 400 - 1 = 399`.

**Common mistake.** Writing `(x + 3)² = x² + 9`, as if the exponent could be handed to each term. An exponent distributes over a product, because `(ab)² = ab·ab = a·a·b·b = a²b²` by reordering the factors. It does not distribute over a sum.

<!-- run:011-05 -->
```python
print(" x | (x+3)**2 | x**2 + 9 | x**2 + 6*x + 9 | missing amount")
for x in [-2, -1, 0, 1, 2]:
    square = (x + 3) ** 2
    wrong = x**2 + 9
    right = x**2 + 6 * x + 9
    print(f"{x:2d} | {square:8d} | {wrong:8d} | {right:14d} | {square - wrong:6d}")
print("19 * 21 =", 19 * 21, "and 20**2 - 1 =", 20**2 - 1)

u, v = 5, 2
print("square of a difference:", (u - v)**2, "| expansion:", u**2 - 2*u*v + v**2)
print("last term (-v)**2:", (-v)**2, "| v**2:", v**2)
```
<!-- out:011-05 -->
```text
 x | (x+3)**2 | x**2 + 9 | x**2 + 6*x + 9 | missing amount
-2 |        1 |       13 |              1 |    -12
-1 |        4 |       10 |              4 |     -6
 0 |        9 |        9 |              9 |      0
 1 |       16 |       10 |             16 |      6
 2 |       25 |       13 |             25 |     12
19 * 21 = 399 and 20**2 - 1 = 399
square of a difference: 9 | expansion: 9
last term (-v)**2: 4 | v**2: 4
```

Each row of the table is one input. The column `x**2 + 9` matches `(x+3)**2` only in the row x = 0. The last column is what the wrong formula leaves out; it is `6x` in every row (−12, −6, 0, 6, 12). How to notice the mistake: test an input other than 0. The repair: write the square as two brackets and distribute. In the print line, `f"{x:2d} | ..."` is an **f-string**: text in which each `{name}` is replaced by the value of that name, and `:8d` means "an integer, right-aligned in 8 columns". It only arranges the table.

The final assignment `u, v = 5, 2` gives u the value 5 and v the value 2. The next print evaluates the square of their difference and its expansion: both give 9. The last print compares `(-v)**2` with `v**2`: both give 4. It checks the positive last term of the difference identity.

## Factoring reverses distribution

To **factor** an expression is to write it as a product. A **factor** is a quantity being multiplied. First look for a common factor:

```text
6x² - 9x = 3x(2x - 3).
```

Expanding the answer recovers the original expression. This is a reversible rewriting identity, valid even when x=0. Rewriting as a product does not itself divide by that product.

For a polynomial of the form `x² + bx + c`, try `(x+r)(x+s)`. Expanding shows that the coefficients must satisfy `r+s=b` and `rs=c`. For `x²+5x+6`, choose r=2 and s=3. For `x²-x-6`, choose r=-3 and s=2.

If the leading coefficient is not one, you must account for it. For example:

```text
2x² + 7x + 3
= 2x² + 6x + x + 3
= 2x(x+3) + 1(x+3)
= (2x+1)(x+3).
```

The middle term was split into coefficients six and one: they sum to seven and multiply to the leading coefficient times the constant, 2×3=6. This permits grouping with a shared factor. For a fresh example, split the middle coefficient of 3x²+10x+8 into six and four because 6×4=3×8: grouping 3x(x+2)+4(x+2) gives (3x+4)(x+2). Verify by expansion rather than trusting a guess. Not every quadratic factors into real linear factors; the next quadratic lesson supplies a general classification and formula. “I could not find integer factors” is weaker still: some real roots are not integers.

### Step by step: factoring as distribution run backwards

#### Taking out a common factor

**Say it aloud.** Read `6x² - 9x = 3x(2x - 3)` symbol by symbol: "six x squared minus nine x equals three x times the quantity two x minus three." By meaning: "both terms on the left contain the factor three x; written once in front, what remains is two x minus three." Say "factor" for a thing being multiplied and "term" for a thing being added. `3x` and `(2x - 3)` are factors of the right side; `6x²` and `-9x` are terms of the left side. Mixing the two words is the start of most cancellation errors.

**How to think about it.** What kind of statement is `6x² - 9x = 3x(2x - 3)`? An identity: both sides give the same output at every real x, including x = 0, where both sides are 0. What changed? Only the form: a sum became a product. Was anything divided? No. To find the bracket you ask "three x times what gives six x squared?", which is a multiplication question, so no input is excluded. How do you find the common factor? For the numbers, take the greatest common divisor of the coefficients (lesson 004): the greatest whole number dividing both 6 and 9 is 3. For the variable, take the lowest power present in every term: `x²` and `x¹` share `x¹`. What is the test of any factorization? Expand it and compare with the original.

**By hand, every step.** Factor `6x² - 9x`.

1. List the coefficients: 6 and −9.
2. Find the greatest common divisor of 6 and 9. Divisors of 6: 1, 2, 3, 6. Divisors of 9: 1, 3, 9. The greatest shared one is 3.
3. List the powers of x: `x²` and `x¹`. The lowest is `x¹`. Every term contains at least one x.
4. The common factor is `3x`.
5. Rewrite the first term as a product with `3x`: `6x² = 3x · 2x`. (Because `3·2 = 6` and `x·x = x²`.)
6. Rewrite the second term: `-9x = 3x · (-3)`. (Because `3·(-3) = -9`.)
7. The expression is `3x·2x + 3x·(-3)`.
8. Take the shared factor out: `3x(2x + (-3)) = 3x(2x - 3)`. (Distributive law, right to left.)

Check by expanding: `3x·2x = 6x²` and `3x·(-3) = -9x`, so the product is `6x² - 9x`. Check with a number, x = 2: `6·4 - 9·2 = 24 - 18 = 6` and `3·2·(2·2 - 3) = 6·1 = 6`.

#### Factoring x² + bx + c

**Say it aloud.** "x squared plus b x plus c equals the quantity x plus r times the quantity x plus s, when r plus s is b and r times s is c." By meaning: "find two numbers whose sum is the middle coefficient and whose product is the constant term."

**How to think about it.** Where do the two conditions come from? Expand the target form and compare. What is known and what is unknown? b and c are known numbers read from the polynomial; r and s are the unknowns. Which condition narrows the search faster? The product: a nonzero integer c has finitely many pairs of integer factors, so list those pairs and then test each sum. If c is zero, one factor is zero: choose r = 0 and s = b, giving `x(x + b)`. What do the signs tell you? If c is positive, r and s have the same sign, and that sign is the sign of b. If c is negative, r and s have opposite signs. What if no integer pair works? Then there is no factorization with integer r and s. That alone does not tell you whether real r and s exist; lesson 013 gives the test.

**By hand, every step.** First the general expansion, to see where the conditions come from.

1. `(x + r)(x + s) = x(x + s) + r(x + s)`. (Distributive law.)
2. `= x·x + x·s + r·x + r·s`. (Distributive law twice.)
3. `= x² + sx + rx + rs`. (Reorder each product.)
4. `= x² + (r + s)x + rs`. (Combine the two x terms.)
5. Compare with `x² + bx + c`, power by power: the x coefficient gives `r + s = b`; the constant gives `rs = c`.

Now `x² + 5x + 6`, with `b = 5`, `c = 6`.

1. c is positive and b is positive, so both numbers are positive.
2. List the pairs of positive integers with product 6: `1·6` and `2·3`.
3. Test the sums: `1 + 6 = 7`, not 5. `2 + 3 = 5`. Yes.
4. So `r = 2`, `s = 3`: `x² + 5x + 6 = (x + 2)(x + 3)`.
5. Check by expanding: `x² + 3x + 2x + 6 = x² + 5x + 6`.

Now `x² - x - 6`, with `b = -1` (the coefficient of `-x` is −1) and `c = -6`.

1. c is negative, so one number is positive and one is negative.
2. List the integer pairs with product −6: `1·(-6)`, `(-1)·6`, `2·(-3)`, `(-2)·3`.
3. Test the sums: `1 + (-6) = -5`; `-1 + 6 = 5`; `2 + (-3) = -1`. Yes. (The fourth, `-2 + 3 = 1`, is not −1.)
4. So `r = 2`, `s = -3`: `x² - x - 6 = (x + 2)(x - 3)`. The lesson writes the same pair in the other order, `r = -3`, `s = 2`.
5. Check by expanding: `x² - 3x + 2x - 6 = x² - x - 6`.

#### A leading coefficient other than one: split the middle term

Write a quadratic as `ax² + bx + c`, with `a ≠ 0`. Here a is the coefficient of x², b is the coefficient of x, and c is the constant term. For `2x² + 7x + 3`, these are 2, 7 and 3.

**Say it aloud.** "Two x squared plus seven x plus three equals the quantity two x plus one times the quantity x plus three." For the method: "split the middle coefficient seven into two numbers whose sum is seven and whose product is the leading coefficient times the constant, two times three, which is six."

**How to think about it.** Why the product `a·c`? Expand a general product `(px + q)(mx + n) = pm·x² + (pn + qm)x + qn`. The middle coefficient is the sum of the two numbers `pn` and `qm`. Their product is `pn·qm = (pm)(qn)`, which is the leading coefficient times the constant. So the two numbers you look for have sum `b` and product `a·c`. After the split, the four terms are grouped two and two, and each pair is factored as in the first part. Why must the brackets match? Call the two chosen numbers r and s, with `r + s = b` and `rs = ac`.

1. Because `a ≠ 0`, divide `rs = ac` by a: `c = rs/a`.
2. Substitute the split and that constant: `ax² + bx + c = ax² + rx + sx + rs/a`.
3. Factor the first pair: `ax² + rx = ax(x + r/a)`.
4. Factor the second pair: `sx + rs/a = s(x + r/a)`.
5. The bracket matches, so the sum is `(ax + s)(x + r/a)`.

Only the nonzero constant a was divided out; x may still be zero. The argument also works when c is zero. Swapping r and s gives `(ax + r)(x + s/a)`, another factorization of the same polynomial. The order can change how tidy the coefficients look. For this example, r = 6 and s = 1 give `(2x + 1)(x + 3)`. The reverse order gives `(2x + 6)(x + 1/2)`: take 2 out of the first factor and put it into the second to obtain `(x + 3)(2x + 1)` again.

**By hand, every step.** Factor `2x² + 7x + 3`.

1. Read off `a = 2`, `b = 7`, `c = 3`.
2. Compute `a·c = 2·3 = 6`.
3. Find two integers with product 6 and sum 7. Pairs with product 6: `1·6`, `2·3`. Sums: `1 + 6 = 7`. Yes.
4. Split the middle term with those numbers: `7x = 6x + 1x`. The expression is `2x² + 6x + x + 3`.
5. Group the first two terms and the last two: `(2x² + 6x) + (x + 3)`. (Associative law.)
6. Factor the first group: `2x² + 6x = 2x(x + 3)`. (Common factor `2x`.)
7. Factor the second group: `x + 3 = 1(x + 3)`. (Common factor 1, written to make the pattern visible.)
8. The expression is `2x(x + 3) + 1(x + 3)`. Both terms contain the factor `(x + 3)`.
9. Take out `(x + 3)`: `(2x + 1)(x + 3)`. (Distributive law, right to left, with the bracket as the shared factor.)

Check by expanding: `2x·x + 2x·3 + 1·x + 1·3 = 2x² + 6x + x + 3 = 2x² + 7x + 3`. Check with a number, x = 1: `2 + 7 + 3 = 12` and `(2 + 1)(1 + 3) = 3·4 = 12`.

The lesson's second example goes the same way: for `3x² + 10x + 8`, `a·c = 24`; pairs with product 24 are `1·24`, `2·12`, `3·8`, `4·6`; the sums are 25, 14, 11, 10; so split `10x = 6x + 4x`, group `3x(x + 2) + 4(x + 2)`, and take out `(x + 2)` to get `(3x + 4)(x + 2)`.

**In Python, line by line.** A search by loop does the listing of pairs for you. The last lines ask **SymPy**, a library for algebra with symbols, to factor and to expand. In SymPy a **symbol** is a name that stands for an unknown number and is never replaced by a value unless you ask.

<!-- run:011-06 -->
```python
for b, c in [(5, 6), (-1, -6), (1, 1)]:
    found = []
    for r in range(-10, 11):
        for s in range(r, 11):
            if r + s == b and r * s == c:
                found.append((r, s))
    print("x^2 +", b, "x +", c, ": pairs (r, s) with sum b and product c:", found)

a, b, c = 2, 7, 3
for m in range(-10, 11):
    for n in range(m, 11):
        if m + n == b and m * n == a * c:
            print("split the middle coefficient", b, "as", m, "+", n, "(product", m * n, "= a*c)")

import sympy
x = sympy.symbols("x")
print(sympy.factor(x**2 + 5*x + 6))
print(sympy.factor(x**2 - x - 6))
print(sympy.factor(2*x**2 + 7*x + 3))
print(sympy.factor(x**2 + x + 1))
print(sympy.expand((2*x + 1) * (x + 3)))
```
<!-- out:011-06 -->
```text
x^2 + 5 x + 6 : pairs (r, s) with sum b and product c: [(2, 3)]
x^2 + -1 x + -6 : pairs (r, s) with sum b and product c: [(-3, 2)]
x^2 + 1 x + 1 : pairs (r, s) with sum b and product c: []
split the middle coefficient 7 as 1 + 6 (product 6 = a*c)
(x + 2)*(x + 3)
(x - 3)*(x + 2)
(x + 3)*(2*x + 1)
x**2 + x + 1
2*x**2 + 7*x + 3
```

- `for b, c in [(5, 6), (-1, -6), (1, 1)]:` runs the body three times. Each item of the list is a pair, and `b, c` unpacks it: first `b = 5, c = 6`, then `b = -1, c = -6`, then `b = 1, c = 1`.
- `found = []` starts an empty list for this polynomial.
- `range(-10, 11)` produces the integers from −10 up to 10; the stop value 11 is not included (lesson 010 used `range` the same way). `for s in range(r, 11)` starts s at r, so each pair is listed once, with `r ≤ s`.
- `if r + s == b and r * s == c:` tests both conditions; `and` requires both to be true (lesson 009). `==` compares; it does not assign.
- `found.append((r, s))` stores the pair. The output shows `[(2, 3)]` for `x² + 5x + 6`, `[(-3, 2)]` for `x² - x - 6`, and `[]` for `x² + x + 1`.
- The empty list for `x² + x + 1` means: no integer pair between −10 and 10 works. It does not prove that no real pair exists. The search has a scope, and the conclusion must not be wider than the scope.
- The second block does the split for `2x² + 7x + 3` and prints the pair 1 and 6.
- `x = sympy.symbols("x")` makes a symbol. From here `x**2 + 5*x + 6` is not a number; it is an expression object that SymPy can rewrite.
- `sympy.factor(...)` returns a factored form. SymPy prints `(x + 2)*(x + 3)`, `(x - 3)*(x + 2)` and `(x + 3)*(2*x + 1)`: the same factors as by hand, in SymPy's own order.
- `sympy.factor(x**2 + x + 1)` returns the polynomial unchanged. For SymPy that means "no factorization with rational coefficients".
- `sympy.expand(...)` multiplies out and prints `2*x**2 + 7*x + 3`, the check by expansion.

**Common mistake.** Getting the signs of r and s the wrong way round. For `x² - x - 6` a tempting guess is `(x - 2)(x + 3)`, because 2 and 3 multiply to 6.

<!-- run:011-07 -->
```python
from numpy.polynomial import polynomial as P

guess = P.polymul([-2, 1], [3, 1])
right = P.polymul([-3, 1], [2, 1])
print("(x - 2)(x + 3) has coefficients, lowest power first:", guess)
print("(x - 3)(x + 2) has coefficients, lowest power first:", right)
print("target x^2 - x - 6 is                               [-6, -1, 1]")
x = 1
print("at x = 1: target", x**2 - x - 6, "| guess", (x - 2) * (x + 3), "| right", (x - 3) * (x + 2))
```
<!-- out:011-07 -->
```text
(x - 2)(x + 3) has coefficients, lowest power first: [-6.  1.  1.]
(x - 3)(x + 2) has coefficients, lowest power first: [-6. -1.  1.]
target x^2 - x - 6 is                               [-6, -1, 1]
at x = 1: target -6 | guess -4 | right -6
```

The guess expands to `x² + x - 6`: the constant is right and the middle coefficient has the wrong sign, because `-2 + 3 = +1` and the target needs −1. At x = 1 the target and the guess happen to give −6 and −4; one test input is enough to expose the error. How to notice: always expand the answer, or at least add r and s and compare with b, signs included. The repair: when c is negative and b is nonzero, the number with the larger absolute value takes the sign of b. If b is zero, the two numbers have equal absolute values and opposite signs: for `x² - 9`, they are −3 and 3. Here b is negative, so the 3 is the negative one: `(x - 3)(x + 2)`.

**Why a researcher cares.** Factored form shows where an expression is zero and what it is built from; expanded form shows the coefficients. Derivations in machine learning switch between the two all the time. A squared-error loss `(w - 3)²` is in factored form, and it shows at a glance that the loss is zero only at `w = 3`; its expanded form `w² - 6w + 9` shows the three coefficients, which is the form needed when two losses are added term by term. The main tutorial introduces this pair of views in [Math foundations 1, unit 18, "Polynomials, factoring and domains"](../../../tutorial/00_math_foundations_1_numbers_algebra_functions.md#polynomials). The habit "verify by expansion" is the same habit as checking a derived gradient against a numerical one: never trust a rewriting you have not multiplied back.

## The zero-product property solves factored equations

For real numbers u and v, `uv=0` if and only if `u=0 or v=0`. If u is nonzero, dividing `uv=0` by u proves v=0; if either factor is zero, the product is zero. This is the **zero-product property**. It relies on the arithmetic of real numbers, and later algebraic structures may require different rules.

Solve `x² + 5x + 6 = 0` by factoring:

```text
(x+2)(x+3) = 0
x+2 = 0 or x+3 = 0
x = -2 or x = -3.
```

Both values check in the original equation. Do not apply the rule to a nonzero right side: `(x+2)(x+3)=6` does not imply either factor equals six. Instead move all terms to one side: `x²+5x=0`, factor as `x(x+5)=0`, and obtain x=0 or x=-5.

When solving `x(x-3)=0`, dividing by x would discard the solution zero. The correct solution set is `{0, 3}`. If you choose to divide by a variable, split the zero and nonzero cases explicitly.

### Step by step: the zero-product property and what it does not say

#### The property and its proof

**Say it aloud.** Read `uv = 0 if and only if u = 0 or v = 0` as "u times v equals zero if and only if u equals zero or v equals zero." By meaning: "a product of two real numbers is zero exactly when at least one of the two numbers is zero." The "or" is the inclusive or of lesson 009: both may be zero. Do not say "if the product is zero then both factors are zero"; one zero factor is enough.

**How to think about it.** What kind of statement is this? A theorem about every pair of real numbers u and v, with two directions ("if and only if" joins an implication and its converse, lesson 009). What is assumed? Only that u and v are real numbers. Where is that used? In the proof below, at the step that divides by a nonzero number: every nonzero real number can be divided by. What is special about zero? The property works for the right side 0 and for no other number: `uv = 6` allows `1·6`, `2·3`, `12·(1/2)` and infinitely many more, so it does not determine either factor's exact value. It does require both factors to be nonzero: if u or v were zero, their product would be zero, contradicting `uv = 6`. What is the smallest example? `u = 0, v = 5`: the product is 0. What would break it? A number system in which nonzero numbers can multiply to zero. Two are shown in the snippet: remainders after division by 6, and floats so small that the product is rounded to zero.

**By hand, every step.** The proof, slowed down. To show: for real u and v, `uv = 0` if and only if (`u = 0` or `v = 0`). There are two directions.

Direction 1: if `u = 0` or `v = 0`, then `uv = 0`.

1. Case `u = 0`: `uv = 0·v = 0`. (Zero times any number is zero.)
2. Case `v = 0`: `uv = u·0 = 0`. (Same fact.)
3. In both cases `uv = 0`. The assumption "u = 0 or v = 0" guarantees at least one case applies.

Direction 2: if `uv = 0`, then `u = 0` or `v = 0`.

1. Assume `uv = 0`. (This is the hypothesis of direction 2.)
2. Either `u = 0` or `u ≠ 0`. (Every number is zero or not zero.)
3. If `u = 0`, the conclusion "u = 0 or v = 0" is true, and this case is finished.
4. If `u ≠ 0`, divide both sides of `uv = 0` by u: `(uv)/u = 0/u`. (Division by a nonzero real number is allowed; this is where "real numbers" and "u ≠ 0" are used.)
5. Left side: `(uv)/u = v`. (Dividing by u undoes multiplying by u.)
6. Right side: `0/u = 0`. (Zero divided by a nonzero number is zero.)
7. So `v = 0`, and the conclusion "u = 0 or v = 0" is true.
8. Both cases end with the conclusion, so direction 2 holds.

Now solve `x² + 5x + 6 = 0`.

1. Factor the left side: `(x + 2)(x + 3) = 0`. (From the previous part; an identity, so the equation has the same solutions.)
2. The left side is a product, the right side is zero. Apply the property with `u = x + 2`, `v = x + 3`: `x + 2 = 0` or `x + 3 = 0`.
3. Solve the first: subtract 2 from both sides, `x = -2`.
4. Solve the second: subtract 3 from both sides, `x = -3`.
5. Solution set: `{-3, -2}`.

Check in the original equation, not in the factored one. At `x = -2`: `(-2)² + 5·(-2) + 6 = 4 - 10 + 6 = 0`. At `x = -3`: `9 - 15 + 6 = 0`.

Solve `(x + 2)(x + 3) = 6`, where the right side is not zero.

1. The property does not apply yet. Expand the left side: `x² + 5x + 6 = 6`.
2. Subtract 6 from both sides: `x² + 5x = 0`. (Reversible step; the solution set is unchanged.)
3. Factor: `x(x + 5) = 0`. (Common factor x.)
4. Now the right side is zero. Apply the property: `x = 0` or `x + 5 = 0`.
5. So `x = 0` or `x = -5`.

Check: at x = 0, `(2)(3) = 6`. At x = −5, `(-3)(-2) = 6`.

Solve `x(x - 3) = 0` with the division handled correctly.

1. Case `x = 0`: the left side is `0·(0 - 3) = 0`, so 0 is a solution.
2. Case `x ≠ 0`: divide both sides by x, which is allowed in this case: `x - 3 = 0`, so `x = 3`. Since `3 ≠ 0`, it belongs to this case.
3. Solution set: `{0, 3}`. The zero-product property gives the same set in one step, without any division.

**In Python, line by line.** The program scans integer inputs, tests the property on a grid of integer pairs, and then shows two number systems where the property fails. `%` is the remainder operator of lesson 002.

<!-- run:011-08 -->
```python
roots = []
for x in range(-6, 7):
    if x**2 + 5 * x + 6 == 0:
        roots.append(x)
print("integers from -6 to 6 with x^2 + 5x + 6 == 0:", roots)

agree = True
for u in range(-3, 4):
    for v in range(-3, 4):
        if (u * v == 0) != (u == 0 or v == 0):
            agree = False
print("property holds on all 49 integer pairs:", agree)

print("remainders mod 6: (2 * 3) % 6 =", (2 * 3) % 6, "although 2 % 6 =", 2 % 6, "and 3 % 6 =", 3 % 6)

u = 1e-200
v = 1e-200
print("floats: u =", u, " v =", v, " u * v =", u * v)
print("u == 0:", u == 0, "| v == 0:", v == 0, "| u * v == 0:", u * v == 0)
```
<!-- out:011-08 -->
```text
integers from -6 to 6 with x^2 + 5x + 6 == 0: [-3, -2]
property holds on all 49 integer pairs: True
remainders mod 6: (2 * 3) % 6 = 0 although 2 % 6 = 2 and 3 % 6 = 3
floats: u = 1e-200  v = 1e-200  u * v = 0.0
u == 0: False | v == 0: False | u * v == 0: True
```

- `roots = []` starts an empty list. The loop tries each integer from −6 to 6 and keeps those where the polynomial is exactly 0. The result `[-3, -2]` agrees with the solution by factoring. The scan covers only 13 integers; the factoring argument covers every real number.
- `agree = True` is a flag. The double loop visits all `7 × 7 = 49` pairs `(u, v)` with entries from −3 to 3.
- `(u * v == 0) != (u == 0 or v == 0)` compares two truth values. The left bracket is "the product is zero"; the right bracket is "at least one factor is zero". `!=` between two truth values is true when they differ. If they ever differ, the flag is set to `False`. It stays `True`: on these 49 pairs the two statements are true together and false together, which is what "if and only if" means.
- The third print shows arithmetic of remainders after division by 6. `(2 * 3) % 6` is `6 % 6`, which is 0, although neither 2 nor 3 has remainder 0. In that number system two nonzero things multiply to zero, so the zero-product property is false there. This is the kind of "later algebraic structure" the lesson warns about.
- `u = 1e-200` is the float `10⁻²⁰⁰` (lesson 006's scientific notation). The true product `10⁻⁴⁰⁰` is smaller than the smallest positive float Python can store, so the result is rounded to `0.0`. This is called **underflow**.
- The last line prints `False`, `False`, `True`: neither factor is zero and the computed product is zero. In float arithmetic the zero-product property can fail.

**Picture.**

The graph of a quadratic function is called a **parabola**. Here `(x + 2)(x + 3) = x² + 5x + 6` has degree two, so its graph is a parabola: the curved blue line below.

![Graph of the parabola y equals x plus 2 times x plus 3 together with the two lines y equals x plus 2 and y equals x plus 3; the parabola crosses zero where a line crosses zero](../../figures/011_roots_graph.png)

Look first at the two red dots on the horizontal axis, at x = −3 and x = −2. The horizontal axis is the input x and the vertical axis is the output. The solid blue curve is the product `(x + 2)(x + 3)`. The dashed orange line is the factor `x + 2` and the dotted green line is the factor `x + 3`. At each red dot one of the two lines crosses the horizontal axis, and the blue curve crosses there too. At every other input, for example x = −2.5 in the lower label, both lines are away from zero and so is the curve. Conclude: the zeros of the product are the zeros of the factors, together, and nothing else.

**Common mistake.** Applying the property with a nonzero right side, or dividing an equation by a variable.

<!-- run:011-09 -->
```python
print("wrong rule for (x+2)(x+3) = 6: set a factor equal to 6")
for x in [4, 3]:
    print("  candidate x =", x, "gives (x+2)*(x+3) =", (x + 2) * (x + 3))
print("correct: move 6 to the left, then factor x*(x+5) = 0")
for x in [0, -5]:
    print("  x =", x, "gives (x+2)*(x+3) =", (x + 2) * (x + 3))

kept = []
for x in range(-5, 6):
    if x * (x - 3) == 0:
        kept.append(x)
print("solutions of x*(x-3) = 0 among integers -5..5:", kept)
print("after dividing by x the equation is x - 3 = 0, with the single solution 3")
```
<!-- out:011-09 -->
```text
wrong rule for (x+2)(x+3) = 6: set a factor equal to 6
  candidate x = 4 gives (x+2)*(x+3) = 42
  candidate x = 3 gives (x+2)*(x+3) = 30
correct: move 6 to the left, then factor x*(x+5) = 0
  x = 0 gives (x+2)*(x+3) = 6
  x = -5 gives (x+2)*(x+3) = 6
solutions of x*(x-3) = 0 among integers -5..5: [0, 3]
after dividing by x the equation is x - 3 = 0, with the single solution 3
```

Setting `x + 2 = 6` gives x = 4 and setting `x + 3 = 6` gives x = 3. Substituting them back gives 42 and 30, not 6, so neither is a solution. The correct solutions 0 and −5 both give 6. The second half shows that `x(x - 3) = 0` has the solutions 0 and 3, while the divided equation keeps only 3. How to notice: count the solutions before and after a step, and substitute every candidate into the original equation. The repair: get zero on one side before using the property, and never divide by an expression that can be zero without treating that case separately.

**Why a researcher cares.** The float example is not a curiosity. The main tutorial shows the same rounding inside the Transformer's loss in [The Transformer, line by line 6, section 6.3, "Why the code uses log-softmax"](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md): a probability that is positive in exact mathematics is rounded to exactly `0.0` in floats, its logarithm (lesson 014) becomes minus infinity, and a loss of infinity stops training. Products of many small numbers meet the same wall, as the snippet shows with two factors. A researcher who reasons "the computed product is zero, so some factor must be zero" will hunt for a zero that is not there. The property is a theorem about real numbers, and floats are not the real numbers.

## Rational expressions carry exclusions

A **rational expression** is a quotient of polynomials `p(x)/q(x)`, where q is not the zero polynomial. Its real domain excludes every x at which `q(x)=0`. Record those exclusions before canceling factors.

Consider:

```text
(x² - 9)/(x² - x - 6)
= (x-3)(x+3)/[(x-3)(x+2)]
= (x+3)/(x+2), with x ≠ 3 and x ≠ -2.
```

Cancellation divides numerator and denominator by the same nonzero factor. It is valid here only where `x-3 ≠ 0`. The simplified formula still cannot be used to restore x=3 to the original domain. At x=3 the new formula would give 6/5, but the original is undefined. At x=-2 even the new denominator vanishes.

Two functions are equal only if their domains agree and their outputs agree for every input in that domain. The simplified expression with both exclusions defines the same function as the original. The expression `(x+3)/(x+2)` with its unrestricted natural domain defines a different function because it accepts an additional input.

Cancellation works on factors, not isolated summands. `(x+3)/x` is `1 + 3/x` for x≠0, not three and not `1+3`. Distributing the division across a sum is legitimate; pretending an x is a factor of the entire numerator is not.

### Step by step: a quotient of polynomials and the inputs it refuses

#### Domain first, then cancel

**Say it aloud.** Read `(x² - 9)/(x² - x - 6)` symbol by symbol: "the quantity x squared minus nine, over the quantity x squared minus x minus six." By meaning: "the output of the top polynomial divided by the output of the bottom polynomial, at every input where the bottom output is not zero." Read the result as "the quantity x plus three, over the quantity x plus two, for x not equal to three and x not equal to negative two." The condition is part of the sentence. Do not say "the x squareds cancel" or "cross out the nines": `x²` and `9` are terms of sums, and only factors of the whole numerator and the whole denominator can be cancelled.

**How to think about it.** Ask in this order.

1. *What kind of object is it?* A function of x given by a formula with a division. Its **natural domain** is the set of all real inputs at which the formula can be computed.
2. *What would break it?* Division by zero. So the first job, before any simplification, is to find every x with denominator 0. That is an equation to solve: `x² - x - 6 = 0`.
3. *What may be cancelled?* A factor shared by the entire numerator and the entire denominator, and only at inputs where that factor is not zero, because cancelling is dividing top and bottom by it.
4. *What is the result?* A shorter formula together with the list of excluded inputs. The pair (formula, domain) is the function. The formula alone is not.
5. *Are the two excluded inputs alike?* No. At x = 3 the original is `0/0`: the shorter formula has a value there (6/5), and the original has none. At x = −2 the original is `-5/0`, and the shorter formula is `1/0`: both refuse.
6. *What is it not saying?* It does not say the original function "equals 6/5 at 3". It says nothing at 3. Lesson 038 on limits gives the language for what happens near 3.

**By hand, every step.** Simplify `(x² - 9)/(x² - x - 6)`.

1. Factor the denominator. Find r and s with sum −1 and product −6: 2 and −3. So `x² - x - 6 = (x + 2)(x - 3)`. (Previous part.)
2. Find where the denominator is zero: `(x + 2)(x - 3) = 0` gives `x = -2` or `x = 3`. (Zero-product property.)
3. Record the domain now: all real x except −2 and 3.
4. Factor the numerator: `x² - 9 = x² - 3² = (x - 3)(x + 3)`. (Difference of squares with `u = x`, `v = 3`.)
5. Write the quotient with both factored: `(x - 3)(x + 3) / [(x - 3)(x + 2)]`.
6. On the recorded domain `x ≠ 3`, so `x - 3 ≠ 0`. Divide numerator and denominator by the nonzero number `x - 3`: `(x + 3)/(x + 2)`. (A fraction keeps its value when top and bottom are divided by the same nonzero number, lesson 004.)
7. State the result with its domain: `(x + 3)/(x + 2)` for `x ≠ 3` and `x ≠ -2`.

Check with a number in the domain, x = 1, using exact fractions. Original: numerator `1 - 9 = -8`; denominator `1 - 1 - 6 = -6`; quotient `(-8)/(-6) = 8/6 = 4/3`. Simplified: `(1 + 3)/(1 + 2) = 4/3`. They agree. Now the excluded inputs. At x = 3: numerator `9 - 9 = 0`, denominator `9 - 3 - 6 = 0`; `0/0` is undefined. At x = −2: numerator `4 - 9 = -5`, denominator `4 + 2 - 6 = 0`; `-5/0` is undefined.

**In Python, line by line.** The program evaluates both formulas at the integers from −3 to 4 with exact fractions. Division by zero raises an error in Python, so the program catches the error and prints its name; that is what `try` and `except` do.

<!-- run:011-10 -->
```python
from fractions import Fraction

print(" x | original (x^2-9)/(x^2-x-6) | simplified (x+3)/(x+2)")
for n in range(-3, 5):
    x = Fraction(n)
    try:
        original = str((x**2 - 9) / (x**2 - x - 6))
    except ZeroDivisionError as error:
        original = type(error).__name__
    try:
        simplified = str((x + 3) / (x + 2))
    except ZeroDivisionError as error:
        simplified = type(error).__name__
    print(f"{n:2d} | {original:>27} | {simplified}")
```
<!-- out:011-10 -->
```text
 x | original (x^2-9)/(x^2-x-6) | simplified (x+3)/(x+2)
-3 |                           0 | 0
-2 |           ZeroDivisionError | ZeroDivisionError
-1 |                           2 | 2
 0 |                         3/2 | 3/2
 1 |                         4/3 | 4/3
 2 |                         5/4 | 5/4
 3 |           ZeroDivisionError | 6/5
 4 |                         7/6 | 7/6
```

- `from fractions import Fraction` loads exact fractions (lesson 004).
- `for n in range(-3, 5):` runs with `n` equal to −3, −2, …, 4.
- `x = Fraction(n)` turns the integer into the exact fraction `n/1`, so that `/` below produces exact fractions and not floats.
- `try:` starts a block that Python attempts. If the block runs without error, the `except` block is skipped.
- `original = str((x**2 - 9) / (x**2 - x - 6))` computes the quotient and turns it into text with `str`. Say: "original is the text of x squared minus nine, over x squared minus x minus six."
- `except ZeroDivisionError as error:` runs only if the `try` block raised that error. `type(error).__name__` is the name of the error as text, `ZeroDivisionError`. The program stores that text instead of a value and continues.
- The second `try` does the same for the simplified formula.
- The print uses an f-string; `:>27` right-aligns the text in 27 columns.
- Read the table row by row. At −3 both formulas give 0. At −2 both raise the error. At 3 the original raises the error and the simplified formula prints `6/5`. That row is the whole point: the two formulas are different functions unless the exclusion `x ≠ 3` is kept with the simplified one. In every other row the two columns are equal.

**Picture.**

![Graph of the rational expression with a dashed vertical line at x equals negative 2, an open circle at the point with x equals 3, and a square marker at the root x equals negative 3](../../figures/011_hole_and_asymptote.png)

**Moving picture.** [Roots reveal factors and cancellation keeps exclusions](../../viz/pages/011_roots_factors_and_refused_inputs.html) It moves the roots of (x + 2)(x + 3) = x² + 5x + 6 and shows the signs of each factor and the product. For (x² − 9)/(x² − x − 6), it keeps the hole at x = 3, where the shorter formula would give 6/5, and shows unbounded values near x = −2. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for both roots, the quotient’s test input and the distance from −2, 2 questions to answer before you look, and a Python program that prints the same numbers. First factor the denominator and record both excluded inputs by hand.

Look first at the open circle on the right, at x = 3. The horizontal axis is the input, the vertical axis is the output, and the solid blue curve is the original expression. The curve passes through the neighbourhood of the point `(3, 6/5)` and the point itself is missing: an open circle is the standard way to draw "no value here". Next look at the dashed red vertical line at x = −2. Near it the curve leaves the picture upward on one side and downward on the other; the outputs grow without bound, and there is no value at −2. The green square at x = −3 marks the only input where the output is 0. Conclude: both exclusions come from a zero denominator, and they look different. The first can be hidden by cancelling; the second cannot.

**Common mistake.** Cancelling a summand. In `(x + 3)/x` the x on top is a term of a sum, not a factor of the whole numerator.

<!-- run:011-11 -->
```python
from fractions import Fraction

print("x | (x+3)/x | 'cancel the x' gives 3 | 1 + 3/x")
for n in [1, 2, 3, 6]:
    x = Fraction(n)
    print(n, "|", (x + 3) / x, "|", 3, "|", 1 + 3 / x)

import sympy
x = sympy.symbols("x")
original = (x**2 - 9) / (x**2 - x - 6)
shorter = sympy.cancel(original)
print("sympy.cancel returns:", shorter)
print("original at x = 3:", original.subs(x, 3))
print("shorter at x = 3: ", shorter.subs(x, 3))

import numpy as np
inputs = np.array([3.0, -2.0, 1.0])
with np.errstate(divide="ignore", invalid="ignore"):
    values = (inputs**2 - 9) / (inputs**2 - inputs - 6)
print("NumPy floats at 3, -2, 1:", values)
print("add 1 to each entry:", values + 1)
print("1.0 divided by the -inf entry:", 1.0 / values[1])
```
<!-- out:011-11 -->
```text
x | (x+3)/x | 'cancel the x' gives 3 | 1 + 3/x
1 | 4 | 3 | 4
2 | 5/2 | 3 | 5/2
3 | 2 | 3 | 2
6 | 3/2 | 3 | 3/2
sympy.cancel returns: (x + 3)/(x + 2)
original at x = 3: nan
shorter at x = 3:  6/5
NumPy floats at 3, -2, 1: [       nan       -inf 1.33333333]
add 1 to each entry: [       nan       -inf 2.33333333]
1.0 divided by the -inf entry: -0.0
```

The first table shows that `(x + 3)/x` is 4, 5/2, 2 and 3/2 at the four inputs. The value 3 from "cancelling the x" matches none of them, and `1 + 3/x` matches all of them. The correct rewriting divides each term of the numerator by x: `(x + 3)/x = x/x + 3/x = 1 + 3/x`, for `x ≠ 0`. How to notice the error: put in a number.

The second part shows a quieter version of the same mistake: trusting a tool to keep the domain. `sympy.cancel` returns `(x + 3)/(x + 2)` and does not print any exclusion. `original.subs(x, 3)` substitutes 3 for x in the original and gives `nan`, which stands for "not a number": SymPy's answer for `0/0`. The shorter formula gives `6/5` at the same input. The tool did correct algebra and dropped the condition; keeping the condition is your job. The NumPy part shows what floats do with the excluded inputs: with warnings switched off by `np.errstate`, it does not stop. It returns `nan` for `0/0` and `-inf` (negative infinity) for `-5/0`, and the program continues with those values inside the array.

The last two lines test what happens next. `values + 1` adds one to each entry separately: the third entry stays finite, printing `2.33333333`, while the first two remain `nan` and `-inf`. `values[1]` selects the second entry, `-inf`; `1.0 / values[1]` prints `-0.0`, a finite signed zero in floating-point arithmetic. An infinity can therefore be used by an operation that returns a finite value. It is not an ordinary real input; this is a rule of the float representation.

**Why a researcher cares.** For every division in a model, check whether its denominator can be zero at an allowed input. If it can, the code must handle those inputs. A division need not exclude any real input: `1/(x² + 1)` is defined for every real x because `x² ≥ 0` gives `x² + 1 ≥ 1 > 0`.

Two places in this repository's Transformer show how code avoids a zero denominator. The learning-rate schedule contains `step ** -0.5`, which is `1/√step` and is undefined at step 0; the code avoids evaluating that power at 0 by clamping every input below 1 up to 1 with `step = max(step, 1)` in [`code/transformer.py`, line 320](../../../code/transformer.py), explained in [The Transformer, line by line 6, section 6.8](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md). The function accepts step 0 and returns the step-1 value; it does not reject the input. Layer normalisation divides by `√(σ² + ε)`. Here σ² ("sigma squared") is the variance: find the mean of the inputs, square each input's difference from that mean, and average those squares. For inputs 4, 4 and 4, the mean is 4; the differences and their squares are all 0, so σ² is 0. Without the small positive ε ("epsilon"), the denominator would then be `√0 = 0`; with it, the denominator is the positive number `√ε`, as [The Transformer, line by line 4, section 4.8](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md) states. More generally, variance is nonnegative because it averages squares. With `ε > 0`, we have `σ² + ε ≥ ε > 0`, so `√(σ² + ε) > 0` in real arithmetic for every nonnegative variance.

With the NumPy error settings used above, division by zero returns `nan` or an infinity and the run continues. These values can propagate through later calculations that use them, depending on the operation. A loss that prints `nan` is a reason to inspect the operations and inputs that produced it.

## Add rational expressions by a common denominator

For `1/x + 1/(x+1)`, require `x≠0` and `x≠-1`. Use the product denominator:

```text
1/x + 1/(x+1)
= (x+1)/[x(x+1)] + x/[x(x+1)]
= (2x+1)/[x(x+1)].
```

Every step holds on the recorded domain. To solve this sum equal to zero, the denominator is already nonzero there, so the numerator must be zero: `2x+1=0`, giving `x=-1/2`. The candidate is in the domain and substitution confirms it.

Multiplying an equation by a denominator can produce candidates at excluded inputs if you forget the original restriction. For `(x²-1)/(x-1)=0`, the domain excludes one. Multiplying gives `x²-1=0` and candidates ±1, but only negative one is allowed. Candidate generation and solution verification are distinct operations.

### Step by step: adding rational expressions and solving with them

**Say it aloud.** Read `1/x + 1/(x + 1) = (2x + 1)/[x(x + 1)]` as "one over x, plus one over the quantity x plus one, equals the quantity two x plus one, over x times the quantity x plus one." By meaning: "rewrite both fractions with the same denominator, then add the numerators." Say the domain with it: "for x not zero and x not negative one."

**How to think about it.** This is fraction addition from lesson 004, with polynomials in place of integers. In `1/2 + 1/3` you rewrite both with denominator 6. Here the denominators are `x` and `x + 1`; they share no factor, so the common denominator is their product `x(x + 1)`. What is the domain? Each original fraction must be defined, so `x ≠ 0` and `x + 1 ≠ 0`. Record it before starting. What is allowed during the work? Multiplying top and bottom of a fraction by the same nonzero expression. Is `x + 1` nonzero? Yes, on the recorded domain. When solving "fraction = 0": a fraction is zero exactly when its numerator is zero and its denominator is not. So solve "numerator = 0" and then test each candidate against the domain. Those are two separate jobs.

**By hand, every step.** Add `1/x + 1/(x + 1)`.

1. Domain: `x ≠ 0` (first denominator) and `x ≠ -1` (second denominator).
2. Common denominator: `x(x + 1)`.
3. First fraction: multiply top and bottom by `(x + 1)`: `1/x = (x + 1)/[x(x + 1)]`. (Allowed because `x + 1 ≠ 0` on the domain.)
4. Second fraction: multiply top and bottom by `x`: `1/(x + 1) = x/[x(x + 1)]`. (Allowed because `x ≠ 0` on the domain.)
5. Add the numerators over the common denominator: `[(x + 1) + x]/[x(x + 1)]`. (Rule for adding fractions with equal denominators.)
6. Combine like terms in the numerator: `x + 1 + x = 2x + 1`.
7. Result: `(2x + 1)/[x(x + 1)]`, for `x ≠ 0` and `x ≠ -1`.

Check at x = 1: `1/1 + 1/2 = 3/2`, and `(2 + 1)/(1·2) = 3/2`. Check at x = 2: `1/2 + 1/3 = 5/6`, and `(4 + 1)/(2·3) = 5/6`.

What if the right side is not zero? Solve `1/x = 1`.

1. Record the original domain: `x ≠ 0`.
2. Subtract 1 from both sides: `1/x - 1 = 0`. (Subtracting the same number preserves the solution set.)
3. On the domain, write `1 = x/x`. Combine the fractions: `(1 - x)/x = 0`.
4. The denominator is nonzero, so multiply both sides by x: `1 - x = 0`.
5. Add x to both sides: `1 = x`, so the candidate is `x = 1`.
6. The candidate is allowed, and substitution gives `1/1 = 1`. The solution set is `{1}`.

The numerator to solve is `1 - x`, from the combined fraction equal to zero. Setting the original numerator 1 equal to zero would miss the solution.

Solve `1/x + 1/(x + 1) = 0`.

1. Replace the left side by the single fraction: `(2x + 1)/[x(x + 1)] = 0`, on the domain.
2. On the domain the denominator is a nonzero number. Multiply both sides by it: `2x + 1 = 0`. (Multiplying by a nonzero number is reversible.)
3. Subtract 1: `2x = -1`.
4. Divide by 2: `x = -1/2`.
5. Test the candidate against the domain: `-1/2 ≠ 0` and `-1/2 ≠ -1`. It is allowed.
6. Substitute in the original: `1/(-1/2) + 1/(-1/2 + 1) = -2 + 1/(1/2) = -2 + 2 = 0`. It is a solution.

Solve `(x² - 1)/(x - 1) = 0`.

1. Domain: `x - 1 ≠ 0`, so `x ≠ 1`.
2. Numerator equal to zero: `x² - 1 = 0`.
3. Factor: `(x - 1)(x + 1) = 0`. (Difference of squares.)
4. Candidates: `x = 1` or `x = -1`. (Zero-product property.)
5. Test against the domain: `x = 1` is excluded. `x = -1` is allowed.
6. Substitute `x = -1` in the original: `(1 - 1)/(-1 - 1) = 0/(-2) = 0`. It is a solution.
7. Solution set: `{-1}`.

The candidate 1 came from step 2, which looks only at the numerator. It is called an **extraneous candidate**: a value produced by the algebra that is not a solution of the original equation.

**In Python, line by line.** Exact fractions check the identity at several inputs and test the candidates. SymPy does the addition symbolically.

<!-- run:011-12 -->
```python
from fractions import Fraction

for n in [1, 2, 5, -3]:
    x = Fraction(n)
    left = 1 / x + 1 / (x + 1)
    right = (2 * x + 1) / (x * (x + 1))
    print("x =", n, "| 1/x + 1/(x+1) =", left, "| (2x+1)/(x(x+1)) =", right, "| equal:", left == right)

x = Fraction(-1, 2)
print("at x = -1/2 the sum is", 1 / x + 1 / (x + 1))

for candidate in [1, -1]:
    x = Fraction(candidate)
    try:
        print("candidate", candidate, "gives", (x**2 - 1) / (x - 1))
    except ZeroDivisionError as error:
        print("candidate", candidate, "raises", type(error).__name__, "- not in the domain")

import sympy
t = sympy.symbols("t")
print(sympy.together(1 / t + 1 / (t + 1)))
print("1/x = 1 becomes:", sympy.together(1 / t - 1), "= 0")
x = Fraction(1)
print("candidate x = 1: original 1/x =", 1 / x, "| (1-x)/x =", (1 - x) / x)
```
<!-- out:011-12 -->
```text
x = 1 | 1/x + 1/(x+1) = 3/2 | (2x+1)/(x(x+1)) = 3/2 | equal: True
x = 2 | 1/x + 1/(x+1) = 5/6 | (2x+1)/(x(x+1)) = 5/6 | equal: True
x = 5 | 1/x + 1/(x+1) = 11/30 | (2x+1)/(x(x+1)) = 11/30 | equal: True
x = -3 | 1/x + 1/(x+1) = -5/6 | (2x+1)/(x(x+1)) = -5/6 | equal: True
at x = -1/2 the sum is 0
candidate 1 raises ZeroDivisionError - not in the domain
candidate -1 gives 0
(2*t + 1)/(t*(t + 1))
1/x = 1 becomes: (1 - t)/t = 0
candidate x = 1: original 1/x = 1 | (1-x)/x = 0
```

- The first loop takes four inputs from the domain. `left` is the sum of the two fractions as written; `right` is the single fraction. The printed values are equal in every row: 3/2, 5/6, 11/30 and −5/6. Four inputs are a check. The seven steps above are the proof.
- `x = Fraction(-1, 2)` is the exact number −1/2. The sum printed is 0, so −1/2 solves the equation.
- The second loop tests the two candidates of `(x² - 1)/(x - 1) = 0`. For 1 the division raises `ZeroDivisionError`, and the `except` block reports that the candidate is outside the domain. For −1 the value is 0.
- `t = sympy.symbols("t")` makes a symbol named t (a new name, because `x` holds a fraction at this point). `sympy.together` writes a sum of fractions over one common denominator and prints `(2*t + 1)/(t*(t + 1))`.
- The last two prints check the nonzero-right-side example: `sympy.together(1 / t - 1)` gives `(1 - t)/t`; at the allowed candidate 1, the original left side is 1 and the transformed left side is 0.

**Common mistake.** Reporting every root of the numerator as a solution. For `(x² - 1)/(x - 1) = 0`, that gives the "solution" x = 1, where the original expression has no value at all. The Python output above shows the error message that results when you try. How to notice: the last step of every equation with a variable in a denominator is "test each candidate against the recorded domain". The repair: write the domain as step 1, before any algebra, so the test at the end has something to test against.

**Why a researcher cares.** "Generate candidates, then verify them against the original problem" is the working pattern for every derivation that uses a step which is not reversible. The same pattern appears when a formula derived on paper is checked against a direct numerical computation before it is trusted in code. The main tutorial's unit on this lesson's topic lists "restoring a removed denominator zero" among its common mistakes: [Math foundations 1, unit 18](../../../tutorial/00_math_foundations_1_numbers_algebra_functions.md#polynomials).

## A polynomial can be evaluated in different forms

For `p(x)=2x²+5x-12`, the expanded form, factored form `(2x-3)(x+4)`, and nested form `(2x+5)x-12` agree. The nested form uses distributivity to reduce repeated multiplication. At x=3 all give 21. This is a small example of choosing a representation to expose a property or reduce computation.

Predict each output before running. Explain one result aloud afterward, then change an input to a boundary case and predict again.

```python
from fractions import Fraction

x = 3
expanded = 2 * x**2 + 5 * x - 12
factored = (2 * x - 3) * (x + 4)
nested = (2 * x + 5) * x - 12
print(expanded)
print(expanded == factored == nested)
x = Fraction(1, 1)
print((x**2 - 9) / (x**2 - x - 6))
print((x + 3) / (x + 2))
```

Expect `21`, `True`, `4/3`, `4/3`. The last two evaluations use the allowed input one and exact rational arithmetic. Changing x to three in the original quotient would raise division by zero, even though the simplified formula alone gives a value. Equality at these chosen inputs is a check; the algebraic derivation establishes equality over the stated domain.

### Step by step: three forms of one polynomial, and the code block above

**Say it aloud.** Expanded form `2x² + 5x - 12`: "two x squared plus five x minus twelve." Factored form `(2x - 3)(x + 4)`: "the quantity two x minus three times the quantity x plus four." Nested form `(2x + 5)x - 12`: "the quantity two x plus five, times x, minus twelve." By meaning: "three recipes with the same output at every input." The nested form is also called **Horner's form**; the name is the standard one for this way of writing a polynomial.

**How to think about it.** What kind of statement is "the three forms agree"? An identity over all real x, so it needs a derivation, and one test input is only a check. What does each form make easy? Expanded: reading coefficients and the degree, adding two polynomials. Factored: reading the roots (`x = 3/2` and `x = -4`). Nested: computing a value with few multiplications. How many multiplications does each use? Count them in the by-hand part. What is the smallest example? A degree-1 polynomial `5x - 12`, where expanded and nested forms are the same thing. What is it not saying? Fewer operations in exact arithmetic says nothing by itself about rounding error in floats; lesson 063 treats that.

**By hand, every step.** First derive the nested form from the expanded form.

1. Start: `2x² + 5x - 12`.
2. The first two terms share the factor x: `2x² + 5x = (2x + 5)x`. (Distributive law, right to left.)
3. So `2x² + 5x - 12 = (2x + 5)x - 12`.

Evaluate each form at x = 3 and count the multiplications.

Expanded form:

1. `x² = 3·3 = 9`. (1 multiplication.)
2. `2·9 = 18`. (1 multiplication.)
3. `5·3 = 15`. (1 multiplication.)
4. `18 + 15 = 33`.
5. `33 - 12 = 21`. Total: 3 multiplications.

Factored form:

1. `2·3 = 6`. (1 multiplication.)
2. `6 - 3 = 3`.
3. `3 + 4 = 7`.
4. `3·7 = 21`. (1 multiplication.) Total: 2 multiplications.

Nested form:

1. `2·3 = 6`. (1 multiplication.)
2. `6 + 5 = 11`.
3. `11·3 = 33`. (1 multiplication.)
4. `33 - 12 = 21`. Total: 2 multiplications.

All three give 21. For a polynomial of degree n the nested form uses n multiplications. The expanded form, computed term by term with each power built by repeated multiplication, uses `1 + 2 + … + n` of them (k − 1 multiplications for `x^k` when k is at least 2, plus one for the coefficient). This counts the specific naive loop below: it rebuilds each power from scratch and still multiplies terms whose coefficient is zero, including `0·x²`. A loop that reuses the previous power or skips zero terms has a different count. This is not a lower bound for all ways to evaluate expanded form. The snippet counts this loop and the nested loop for degree 5.

The nested form for a general degree works from the highest coefficient down. For `a₃x³ + a₂x² + a₁x + a₀`: start with `a₃`; multiply by x and add `a₂`; multiply by x and add `a₁`; multiply by x and add `a₀`. Written out: `((a₃x + a₂)x + a₁)x + a₀`. Expanding the brackets from the inside by the distributive law returns the original four terms.

**In Python, line by line.** First the lesson's own code block, one line at a time; then a loop that does the nested evaluation for any coefficient list and counts multiplications.

The lesson's block:

- `from fractions import Fraction` loads exact fractions.
- `x = 3` assigns the integer 3.
- `expanded = 2 * x**2 + 5 * x - 12` computes `2·9 + 15 - 12` and stores 21.
- `factored = (2 * x - 3) * (x + 4)` computes `3·7` and stores 21.
- `nested = (2 * x + 5) * x - 12` computes `11·3 - 12` and stores 21.
- `print(expanded)` shows `21`.
- `print(expanded == factored == nested)` uses a chained comparison: it is true when `expanded == factored` and `factored == nested`. It shows `True`.
- `x = Fraction(1, 1)` rebinds the name `x` to the exact fraction 1. The earlier three names keep their values; they were computed from the old x and do not change.
- `print((x**2 - 9) / (x**2 - x - 6))` computes `(-8)/(-6)` exactly and shows `4/3`.
- `print((x + 3) / (x + 2))` shows `4/3` too: at the allowed input 1 the original and the simplified quotient agree.

<!-- run:011-13 -->
```python
coeffs = [-12, 5, 2]
x = 3
result = coeffs[2]
print("start with the leading coefficient:", result)
for k in [1, 0]:
    result = result * x + coeffs[k]
    print("multiply by x, add the coefficient of x^" + str(k), "->", result)
print("nested value:", result, "| expanded:", 2 * x**2 + 5 * x - 12, "| factored:", (2 * x - 3) * (x + 4))

coeffs = [7, -1, 0, 4, -2, 3]
x = 2
nested_mults = 0
result = coeffs[5]
for k in [4, 3, 2, 1, 0]:
    result = result * x + coeffs[k]
    nested_mults = nested_mults + 1

term_mults = 0
total = coeffs[0]
for k in [1, 2, 3, 4, 5]:
    power = x
    for repeat in range(k - 1):
        power = power * x
        term_mults = term_mults + 1
    total = total + coeffs[k] * power
    term_mults = term_mults + 1
print("degree 5 at x = 2: nested", result, "with", nested_mults, "multiplications;",
      "term by term", total, "with", term_mults, "multiplications")

from numpy.polynomial import polynomial as P
print("NumPy polyval:", P.polyval(2, coeffs))
```
<!-- out:011-13 -->
```text
start with the leading coefficient: 2
multiply by x, add the coefficient of x^1 -> 11
multiply by x, add the coefficient of x^0 -> 21
nested value: 21 | expanded: 21 | factored: 21
degree 5 at x = 2: nested 101 with 5 multiplications; term by term 101 with 15 multiplications
NumPy polyval: 101.0
```

- `coeffs = [-12, 5, 2]` is `2x² + 5x - 12`, lowest power first.
- `result = coeffs[2]` starts with the leading coefficient 2.
- `for k in [1, 0]:` walks down the remaining positions. `result = result * x + coeffs[k]` is one nested step. Say: "result becomes result times x plus coefficient k." First pass: `2·3 + 5 = 11`. Second pass: `11·3 + (-12) = 21`. These are the numbers of the by-hand nested evaluation.
- The print after the loop shows 21 three times.
- The second half uses `3x⁵ - 2x⁴ + 4x³ - x + 7` (the x² coefficient is 0) at x = 2. The nested loop runs 5 times and counts 5 multiplications.
- The term-by-term loop builds each power by repeated multiplication: `power = x`, then `k - 1` more multiplications by x in the inner loop (`range(k - 1)` runs `k - 1` times; for k = 1 it runs zero times), then one multiplication by the coefficient. The count is `1 + 2 + 3 + 4 + 5 = 15`.
- Both methods print the same value, 101, with 5 and 15 multiplications.
- `P.polyval(2, coeffs)` is NumPy's evaluation of a coefficient list (lowest power first) at the input 2. It returns the float `101.0`. NumPy's documentation states that this function uses Horner's method.

**Picture.** The figure for this part is the investigation plot in the section "Thinking like a researcher" below: it compares two forms of one rational expression in float arithmetic. The lesson's statement "choosing a representation to expose a property or reduce computation" has a third use there: choosing a representation to keep digits.

**Common mistake.** Changing `x` in the lesson's code block and expecting `expanded`, `factored` and `nested` to follow. An assignment computes its right side once, with the values the names hold at that moment.

<!-- run:011-14 -->
```python
x = 3
expanded = 2 * x**2 + 5 * x - 12
x = 10
print("x is now", x, "but expanded is still", expanded)
print("recomputed with the new x:", 2 * x**2 + 5 * x - 12)

from fractions import Fraction
x = Fraction(3, 1)
try:
    print((x**2 - 9) / (x**2 - x - 6))
except ZeroDivisionError as error:
    print(type(error).__name__ + ":", error)
print("simplified formula alone at 3:", (x + 3) / (x + 2))
```
<!-- out:011-14 -->
```text
x is now 10 but expanded is still 21
recomputed with the new x: 238
ZeroDivisionError: Fraction(1, 0)
simplified formula alone at 3: 6/5
```

After `x = 10` the name `expanded` still holds 21, the value for x = 3. The formula has to be evaluated again to get 238. How to notice: print the value after changing an input and compare with a hand value. The second half is the boundary case the lesson asks you to predict: with x equal to 3 the original quotient raises `ZeroDivisionError`, and the message printed after the colon is Python's own text for a zero `Fraction` denominator. Why does it say `Fraction(1, 0)` when the substituted expression is `0/0`? A zero fraction is stored as `0/1`. In this Python version, division first checks the divisor and reports its invalid reciprocal `1/0`. The 1 comes from that divisor's stored denominator, not from the original numerator. Both `Fraction(0) / Fraction(0)` and `Fraction(1) / Fraction(0)` produce this message. It does not turn the mathematical `0/0` into `1/0`. The simplified formula alone returns 6/5 at the same input. Both lines are correct behaviour; they evaluate different functions.

**Why a researcher cares.** Rewriting an expression into an equivalent form that is cheaper or more accurate to compute is a daily activity in numerical code. The Transformer's loss uses `log_softmax` in place of `log(softmax(...))` for this reason: the two are equal on paper and differ in floats ([The Transformer, line by line 6, section 6.3](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md)). The investigation below measures the same effect with this lesson's rational expression.

## Mental model

Think of expanded, factored, and nested forms as different views of the same polynomial: coefficients, zeros, or evaluation steps become easier to see. For quotients, carry the original domain as part of the object. The “erase matching pieces” picture fails because cancellation requires whole nonzero factors and cannot repair an undefined original input.

## Speaking the language

Read `3x²-5x+2` as “three x squared minus five x plus two,” then identify coefficient three, degree two, and constant term two. Say “factor the expression” when rewriting; say “solve the equation” when finding inputs. A **root** or **zero** of a polynomial p is an input r with `p(r)=0`; the zero polynomial is instead the function with output zero at every input. Say “equivalent on the domain excluding three and negative two,” rather than leaving cancellation's condition unstated.

## Translation practice

“x is a zero of `x²-x-6`” becomes `x²-x-6=0`, or Python `x**2 - x - 6 == 0` for a supplied value x. “Evaluate the factored expression” becomes `(x - 3) * (x + 2)`. Repair “cancel the x in `(x+2)/x`”: the numerator is a sum, not a product with a common factor x; valid rewriting is `1 + 2/x`, restricted to x≠0.

## Exercises

1. State the degree and coefficients of `-2x³ + 4x - 7`, including the missing x² coefficient. Is `x^(-1)+2` a polynomial?
2. Expand `(3x-2)(x+5)` and evaluate it at x=-1 in both forms.
3. Factor `8x²-12x` and `x²-7x+12`. Verify by expansion.
4. Solve `2x²+7x+3=0` over the reals.
5. Simplify `(x²-4)/(x²+3x+2)` with its complete original real domain. What happens at x=-2?
6. Solve `(x²-4)/(x-2)=0`, checking candidates against the domain.
7. Add `2/x + 3/(x-1)` and state the domain. Solve the sum equal to zero.
8. Refute `(x+1)² = x²+1` with one real counterexample, then give the correct identity.
9. Explain aloud the difference between factoring `x²-9` and solving `x²-9=0`. Translate the factored expression and a root check at x=3 into Python. Repair “all roots survive dividing by a variable.”

## Worked solutions

1. Degree three; coefficients of x³, x², x, and the constant are -2, 0, 4, -7. The second expression is not a polynomial because the exponent -1 is negative.
2. `3x²+15x-2x-10 = 3x²+13x-10`. At x=-1 it gives `3-13-10=-20`; factors give `(-5)(4)=-20`.
3. `4x(2x-3)` expands to `8x²-12x`. `(x-3)(x-4)` expands to `x²-7x+12`.
4. `(2x+1)(x+3)=0`, hence `x=-1/2` or `x=-3`. Each is an allowed real input and makes a factor zero.
5. Factor to `(x-2)(x+2)/[(x+1)(x+2)]`, so the expression is `(x-2)/(x+1)` with x≠-1,-2. At -2 the original is undefined; the new formula alone would give four, which cannot restore that excluded input.
6. Domain x≠2. The numerator factors into `(x-2)(x+2)`, with candidates two and negative two. Only negative two is allowed; substitution gives zero there.
7. `[2(x-1)+3x]/[x(x-1)] = (5x-2)/[x(x-1)]` for x≠0,1. Setting the numerator to zero gives x=2/5, which is allowed. Substitution yields five plus negative five, zero.
8. At x=1, the left is four and the right two. The correct identity is `(x+1)²=x²+2x+1` for every real x.
9. Factoring gives the identity `x²-9=(x-3)(x+3)` without selecting x. Solving gives the input set `{3,-3}`. Python expression `(x - 3) * (x + 3)`; with `x = 3`, root check `x**2 - 9 == 0` is true. Division by a variable can discard its zero case, so handle that case before dividing.

## Checkpoint

Simplify `(x²-x-6)/(x²-9)` and give its complete original domain. Solve the original expression equal to zero. Factoring gives `(x-3)(x+2)/[(x-3)(x+3)]`, hence `(x+2)/(x+3)` with x≠3,-3. The only allowed zero is x=-2. Explain why x=3 is neither a root nor a permitted input even though a factor disappeared.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a polynomial or a quotient of polynomials appears.

1. **Expression or equation?** An expression is rewritten (expanded, factored, simplified). An equation is solved. "Factor `x² - 9`" and "solve `x² - 9 = 0`" have different kinds of answers: an identity, and a set of inputs.
2. **Terms or factors?** Name the outermost operation. If it is addition, the pieces are terms. If it is multiplication, the pieces are factors. Only factors cancel and only a product equal to zero splits into cases.
3. **What is the domain?** Before any rewriting, find every input that makes a denominator zero and write the exclusions down.
4. **Is each step reversible?** Adding a number or multiplying by a nonzero number keeps the solution set. Dividing by an expression that can be zero, or looking only at a numerator, can lose or add solutions.
5. **Is the right side zero?** The zero-product property needs zero on one side. For a rational equation, record the domain, move all terms to one side, and combine them into one fraction equal to zero before solving its numerator equal to zero.
6. **Did I multiply back?** Expand every factorization. Substitute every root into the original. Test a rewritten expression at two or three inputs, not only 0 and 1.
7. **Which form helps?** Expanded for coefficients and degree, factored for roots, nested for evaluation, and (in floats) the form that avoids subtracting nearly equal numbers.
8. **Real numbers or floats?** A theorem about real numbers (zero-product, exact cancellation) may fail in float arithmetic. Say which arithmetic a claim is about.

### Where this lives in real systems

- **Parameter counts are polynomials in the layer sizes.** The feed-forward block has `2·D·d_ff + d_ff + D` trainable numbers: [The Transformer, line by line 4, section 4.6](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md). With `d_ff = 4D` that is `8D² + 5D`, degree 2 in D.
- **Excluded inputs are handled in code, one line each.** `step = max(step, 1)` at [`code/transformer.py`, line 320](../../../code/transformer.py) clamps inputs below 1 to 1 before evaluating `step ** -0.5`, so input 0 returns the step-1 value; the text is [The Transformer, line by line 6, section 6.8](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md). The ε in layer normalisation keeps a denominator away from zero: [line by line 4, section 4.8](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md).
- **Equal on paper, different in floats.** `log_softmax` against `log(softmax(...))`: [line by line 6, section 6.3](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md).
- **The same topic in the main tutorial**, shorter and with NumPy: [Math foundations 1, unit 18](../../../tutorial/00_math_foundations_1_numbers_algebra_functions.md#polynomials).

### A small investigation

**Question.** On its domain, `(x² - 9)/(x² - x - 6)` equals `(x + 3)/(x + 2)`. In exact arithmetic the two formulas give the same number at every allowed input. Do they give the same number in float arithmetic when the input is close to the cancelled zero, x = 3?

**Prediction, written before running.** (a) No. Close to 3 the original formula subtracts nearly equal numbers (`x·x` is close to 9), so the small rounding error of `x·x` becomes a large fraction of the small result. The original form will be much less accurate than the simplified form. (b) The error of the original form will grow steadily as x approaches 3.

**Method.** Take `x = 3 + 10⁻ᵏ` for k = 1, …, 16, stored as a float. Compute both formulas in floats. Compute the exact value of `(x + 3)/(x + 2)` for the stored float x with `Fraction` (a float is an exact rational number, and `Fraction(x)` recovers it). The error of a float result is its distance from that exact value.

**Criterion, decided before running.** Prediction (a) is confirmed if, for every k from 3 to 14, the error of the original form is at least 100 times the error of the simplified form. Prediction (b) is confirmed if the error of the original form is larger at every k than at k − 1, for k from 2 to 14.

<!-- run:011-15 -->
```python
from fractions import Fraction

print(" k | float original       | float simplified     | error original | error simplified | ratio")
for k in range(1, 17):
    x = 3.0 + 10.0**-k
    if x == 3.0:
        print(f"{k:2d} | x is stored as exactly 3.0, so the original raises ZeroDivisionError")
        continue
    original = (x * x - 9.0) / (x * x - x - 6.0)
    simplified = (x + 3.0) / (x + 2.0)
    exact_x = Fraction(x)
    exact = (exact_x + 3) / (exact_x + 2)
    error_original = abs(float(Fraction(original) - exact))
    error_simplified = abs(float(Fraction(simplified) - exact))
    ratio = error_original / error_simplified if error_simplified > 0 else float("inf")
    print(f"{k:2d} | {original!r:20} | {simplified!r:20} | {error_original:14.2e} | {error_simplified:16.2e} | {ratio:9.1e}")
```
<!-- out:011-15 -->
```text
 k | float original       | float simplified     | error original | error simplified | ratio
 1 | 1.1960784313725477   | 1.196078431372549    |       1.36e-15 |         2.71e-17 |   5.0e+01
 2 | 1.1996007984031944   | 1.1996007984031936   |       8.25e-16 |         6.34e-17 |   1.3e+01
 3 | 1.1999600079982882   | 1.1999600079984003   |       1.12e-13 |         2.23e-17 |   5.0e+03
 4 | 1.199996000078957    | 1.1999960000799985   |       1.04e-12 |         1.23e-16 |   8.4e+03
 5 | 1.1999995999936615   | 1.1999996000008      |       7.14e-12 |         2.50e-17 |   2.9e+05
 6 | 1.199999959996452    | 1.199999960000008    |       3.56e-12 |         2.42e-17 |   1.5e+05
 7 | 1.199999995026201    | 1.199999996          |       9.74e-10 |         1.78e-17 |   5.5e+07
 8 | 1.2                  | 1.1999999996         |       4.00e-10 |         8.07e-17 |   5.0e+06
 9 | 1.2                  | 1.19999999996        |       4.00e-11 |         4.44e-17 |   9.0e+05
10 | 1.2                  | 1.199999999996       |       4.00e-12 |         4.44e-17 |   9.0e+04
11 | 1.2                  | 1.1999999999996      |       4.00e-13 |         5.33e-17 |   7.5e+03
12 | 1.2                  | 1.19999999999996     |       4.00e-14 |         8.88e-18 |   4.5e+03
13 | 1.198581560283688    | 1.199999999999996    |       1.42e-03 |         4.44e-17 |   3.2e+13
14 | 1.206896551724138    | 1.1999999999999995   |       6.90e-03 |         7.99e-17 |   8.6e+13
15 | 1.2                  | 1.2                  |       8.88e-18 |         8.88e-18 |   1.0e+00
16 | x is stored as exactly 3.0, so the original raises ZeroDivisionError
```

New pieces of Python in this snippet: `10.0**-k` is the float `10⁻ᵏ`; `continue` skips the rest of the loop body and goes to the next k; `Fraction(x)` with a float argument returns the exact rational value stored in that float; `{original!r:20}` first applies `repr`, giving the shortest decimal text that rounds back to the same float, then left-aligns that string in a field at least 20 characters wide; `:14.2e` prints a number in scientific notation with two digits after the point. The line `ratio = A if condition else B` gives `ratio` the value A when the condition is true and B otherwise; `float("inf")` is the float for positive infinity, used only if the simplified error is exactly zero, so that the program never divides by zero.

**Result.** Prediction (a) is confirmed: for every k from 3 to 14 the ratio column is at least `4.5e+03`, far above 100. The simplified form is accurate to about one unit of float rounding (errors near `1e-16` or below) at every k. The original form has absolute errors of about `1.42e-03` and `6.90e-03` at k = 13 and k = 14. Its results round to 1.1986 and 1.2069; the exact reference values both round to 1.2000 at four decimal places.

Prediction (b) is **not** confirmed. The error of the original form does not grow steadily: it rises to about `1e-9` at k = 7, then falls from k = 8 to k = 12, jumps to about `1e-3` at k = 13 and 14, and is tiny at k = 15. The table shows a useful clue: from k = 8 to 12 the original result prints as `1.2`. This float is close to, but not exactly, `6/5`, the simplified formula's exact value at 3. To find the exact value near 3, write `x = 3 + h` and subtract with a common denominator:

1. `(x + 3)/(x + 2) - 6/5 = (6 + h)/(5 + h) - 6/5`.
2. Combine the fractions: `[5(6 + h) - 6(5 + h)] / [5(5 + h)]`.
3. Expand the numerator: `30 + 5h - 30 - 6h = -h`.
4. The exact difference is `-h / [5(5 + h)]`.
5. For positive h much smaller than 5, the denominator is close to 25. The difference is therefore approximately `-h/25 = -0.04·h`.

This explains the error's scale when the original result prints `1.2`. With exact `h = 10⁻⁸`, the difference is `-1/2500000005`, approximately `-4.00e-10` to three significant digits. The table measures error for the stored float input, so its actual offset from 3 can differ from the requested `10⁻ᵏ`. It also includes the small gap between the float `1.2` and `6/5`. At k = 15 both forms print 1.2. At k = 16 the float `3.0 + 1e-16` is stored as exactly 3.0, the denominator is exactly zero, and the original formula cannot be evaluated at all.

**What would have changed my mind.** If the ratio had been near 1 for most k, prediction (a) would have been wrong and the form of the expression would not matter for accuracy. The failed prediction (b) is the more useful result: the error of a cancelling formula is not a smooth function of the input, so one lucky test point (k = 15 here) says nothing about its neighbours. A test of a numerical formula needs many inputs.

**Picture.**

![Log-log plot of the float error of the original form and of the simplified form against the distance h from 3; the original form's error is several powers of ten larger and irregular](../../figures/011_cancellation_error.png)

Look first at the two curves and how far apart they are. The horizontal axis shows the requested offset `h = 10⁻ᵏ` from 3. Equal steps to the right divide h by the same factor: each labelled vertical gridline is 1/100 of the one to its left. The vertical axis shows absolute error. Equal steps upward multiply the error by the same factor: each horizontal gridline is 100 times the one below. Scales based on equal factors are called **logarithmic scales**; lesson 014 develops the idea. The stored float input can have a slightly different offset from 3. Errors below `1e-17` are drawn at `1e-17` so they remain visible; the table keeps their measured values. The solid red line with circles is the original form; the dashed blue line with squares is the simplified form. The dotted grey line marks `2.2e-16`, the gap between 1.0 and the next larger float (`sys.float_info.epsilon` in Python). The blue line stays below the grey line everywhere. The red line is above the blue line at every h except the last one, by factors from about ten to nearly one hundred trillion (up to `8.6e+13` in the ratio column of the table), and its shape is irregular. Conclude: cancelling the common factor on paper, and keeping the exclusion, also removes a numerical hazard near the excluded input.

### Say it in one minute

"A polynomial is a finite sum of terms, each a constant coefficient times a nonnegative whole-number power of x. Its degree is the highest power with a nonzero coefficient. I add polynomials by adding coefficients of like powers, and I multiply them by the distributive law: every term of one times every term of the other. Factoring is the same law run backwards, and I always check a factorization by expanding it. If a product of real numbers is zero, at least one factor is zero; that turns a factored equation into simple ones, and it only works with zero on one side. A rational expression is a quotient of polynomials. Its domain excludes every zero of the denominator, and I write those exclusions down before I cancel anything. Cancelling a common factor gives a shorter formula that agrees with the original on the original domain; it does not give the original a value where it had none. When I solve a rational equation, I record its original domain, move all terms to one side, and combine them into one fraction equal to zero. I then solve for the zeros of that numerator and check each candidate against the original domain and equation. Expanded, factored and nested forms are three views of one polynomial: coefficients, roots, cheap evaluation. In floats, equivalent forms can differ in accuracy, so the choice of form is part of the computation."

## More practice, fully worked

**Problem 1 (by hand, routine).** Expand `(3x - 4)(2x + 5)` and evaluate both forms at x = 2.

*Solution.*

1. Distribute the second bracket over the first: `3x(2x + 5) + (-4)(2x + 5)`.
2. `3x·2x = 6x²`.
3. `3x·5 = 15x`.
4. `(-4)·2x = -8x`.
5. `(-4)·5 = -20`.
6. Sum of the four products: `6x² + 15x - 8x - 20`.
7. Combine like terms: `15x - 8x = 7x`.
8. Result: `6x² + 7x - 20`.

At x = 2: the factors are `3·2 - 4 = 2` and `2·2 + 5 = 9`, product 18. Expanded: `6·4 + 7·2 - 20 = 24 + 14 - 20 = 18`. They agree.

**Problem 2 (by hand).** Factor `6x² - 7x - 3` and solve `6x² - 7x - 3 = 0`.

*Solution.*

1. `a = 6`, `b = -7`, `c = -3`, so `a·c = -18`.
2. Find two integers with product −18 and sum −7. The product is negative, so the signs differ; the sum is negative, so the number with the larger absolute value is negative. Pairs: `1·(-18)` with sum −17; `2·(-9)` with sum −7. Yes.
3. Split the middle term: `-7x = -9x + 2x`. The expression is `6x² - 9x + 2x - 3`.
4. Group: `(6x² - 9x) + (2x - 3)`.
5. Factor the first group: `3x(2x - 3)`.
6. Factor the second group: `1(2x - 3)`.
7. Take out `(2x - 3)`: `(3x + 1)(2x - 3)`.
8. Check by expanding: `6x² - 9x + 2x - 3 = 6x² - 7x - 3`.
9. Solve: `(3x + 1)(2x - 3) = 0` gives `3x + 1 = 0` or `2x - 3 = 0`. (Zero-product property.)
10. `3x = -1`, so `x = -1/3`. `2x = 3`, so `x = 3/2`.
11. Check `x = 3/2` in the original: `6·(9/4) - 7·(3/2) - 3 = 27/2 - 21/2 - 3 = 6/2 - 3 = 0`.
12. Check `x = -1/3`: `6·(1/9) - 7·(-1/3) - 3 = 2/3 + 7/3 - 3 = 9/3 - 3 = 0`.

Solution set: `{-1/3, 3/2}`.

**Problem 3 (find and repair the error).** A solution reads: "Simplify `(x² + 2x)/(x² - 4)`. Cancel the `x²` on top and bottom: `2x/(-4) = -x/2`." Find the error, show that the answer is wrong with one number, and give the correct simplification with its domain.

*Solution.* The error: `x²` is a term of the numerator `x² + 2x` and a term of the denominator `x² - 4`. It is not a factor of either. Only a factor of the whole numerator and the whole denominator can be cancelled. Test at x = 1: the original is `(1 + 2)/(1 - 4) = 3/(-3) = -1`. The claimed answer is `-1/2`. They differ, so the claimed identity is false.

Repair:

1. Factor the denominator and find the domain: `x² - 4 = (x - 2)(x + 2)`, zero at 2 and −2. Domain: `x ≠ 2`, `x ≠ -2`.
2. Factor the numerator: `x² + 2x = x(x + 2)`. (Common factor x.)
3. The quotient is `x(x + 2)/[(x - 2)(x + 2)]`.
4. On the domain `x + 2 ≠ 0`; divide top and bottom by it: `x/(x - 2)`.
5. Result: `x/(x - 2)` for `x ≠ 2` and `x ≠ -2`.

Check at x = 1: `1/(1 - 2) = -1`, the same as the original.

**Problem 4 (explain aloud).** Explain to a colleague why `(x + 1)/(x + 1)` and the constant `1` are not the same function, and name one situation where the difference matters.

*Model answer.* "A function is a rule together with its domain. The expression the quantity x plus one, over the quantity x plus one can be computed at every real input except negative one, where it is zero over zero and has no value. At every input in that domain its value is one. The constant function one accepts every real input, including negative one. So the two functions agree wherever both are defined, and their domains differ by one point. They are equal as functions only if I restrict the constant to the same domain, that is, if I say 'one, for x not equal to negative one'. The difference matters when a program evaluates the first formula at negative one: with exact fractions it raises a division-by-zero error, and with NumPy floats it returns nan and keeps running. If I had simplified on paper and forgotten the exclusion, I would not know where the nan came from."

**Problem 5 (coding).** Write a program that multiplies coefficient lists with two loops and use it to expand `(x + 1)⁵` by repeated multiplication. Check the result at x = 1.

*Solution.* `(x + 1)⁵` is `(x + 1)` multiplied by itself five times. Start from the constant polynomial 1, stored as `[1]`, and multiply by `[1, 1]` five times. Each multiplication is the double loop of this lesson. A product of a polynomial with `len(current)` coefficients and one with 2 coefficients has `len(current) + 1` coefficients.

<!-- run:011-16 -->
```python
factor = [1, 1]
current = [1]
for step in range(1, 6):
    product = [0] * (len(current) + len(factor) - 1)
    for i in range(len(current)):
        for j in range(len(factor)):
            product[i + j] = product[i + j] + current[i] * factor[j]
    current = product
    print("(x + 1)^" + str(step), "has coefficients", current)

x = 1
value = 0
for k in range(len(current)):
    value = value + current[k] * x**k
print("value of the expansion at x = 1:", value, "| (1 + 1)**5 =", (1 + 1) ** 5)
```
<!-- out:011-16 -->
```text
(x + 1)^1 has coefficients [1, 1]
(x + 1)^2 has coefficients [1, 2, 1]
(x + 1)^3 has coefficients [1, 3, 3, 1]
(x + 1)^4 has coefficients [1, 4, 6, 4, 1]
(x + 1)^5 has coefficients [1, 5, 10, 10, 5, 1]
value of the expansion at x = 1: 32 | (1 + 1)**5 = 32
```

Line by line: `factor = [1, 1]` is `x + 1`. `current = [1]` is the constant 1. `for step in range(1, 6)` runs five times. `[0] * n` makes a list of n zeros, and `len(list)` is the number of entries of a list, so `product` gets one place for each power of the result. `range(len(current))` produces the positions 0, 1, … of `current`. The inner two loops are the every-term-times-every-term rule. `current = product` makes the result the starting point of the next pass. The last printed list, `[1, 5, 10, 10, 5, 1]`, means `(x + 1)⁵ = x⁵ + 5x⁴ + 10x³ + 10x² + 5x + 1`. At x = 1 every power is 1, so the value is the sum of the coefficients, 32, and `(1 + 1)⁵ = 2⁵ = 32`. The list is the same from both ends because `x + 1` is; lesson 019 on counting explains these numbers.

**Problem 6 (connects to machine learning).** One feed-forward block of a Transformer has `2·D·d_ff + d_ff + D` trainable numbers, where D is the model width and `d_ff` the hidden width (main tutorial, line by line 4, section 4.6). The paper's base and big models use `d_ff = 4D`. (a) Write the count as a polynomial in D and state its degree. (b) Factor it. (c) Compute it for D = 512 and D = 1024. (d) A colleague says "doubling the width doubles the parameters." Repair the sentence.

*Solution.*

(a)

1. Substitute `d_ff = 4D`: `2·D·(4D) + 4D + D`.
2. `2·D·4D = 8D²`. (Multiply the numbers `2·4 = 8`; `D·D = D²`.)
3. `4D + D = 5D`. (Like terms.)
4. The count is `8D² + 5D`. The highest power with a nonzero coefficient is `D²`, so the degree is 2. The constant term is 0.

(b) Both terms contain the factor D: `8D² + 5D = D(8D + 5)`. Check by expanding: `D·8D + D·5 = 8D² + 5D`.

(c) and (d) by program:

<!-- run:011-17 -->
```python
from fractions import Fraction

for D in [512, 1024, 2048]:
    count = 8 * D**2 + 5 * D
    factored = D * (8 * D + 5)
    direct = 2 * D * (4 * D) + 4 * D + D
    print("D =", D, "| 8D^2 + 5D =", count, "| D(8D + 5) =", factored, "| 2*D*d_ff + d_ff + D =", direct)

small = 8 * 512**2 + 5 * 512
large = 8 * 1024**2 + 5 * 1024
print("ratio when D doubles from 512 to 1024:", Fraction(large, small), "=", large / small)
print("share of the count that is the D^2 term at D = 512:", 8 * 512**2 / small)
```
<!-- out:011-17 -->
```text
D = 512 | 8D^2 + 5D = 2099712 | D(8D + 5) = 2099712 | 2*D*d_ff + d_ff + D = 2099712
D = 1024 | 8D^2 + 5D = 8393728 | D(8D + 5) = 8393728 | 2*D*d_ff + d_ff + D = 8393728
D = 2048 | 8D^2 + 5D = 33564672 | D(8D + 5) = 33564672 | 2*D*d_ff + d_ff + D = 33564672
ratio when D doubles from 512 to 1024: 16394/4101 = 3.9975615703486955
share of the count that is the D^2 term at D = 512: 0.9987807851743478
```

For D = 512 the count is 2,099,712, the number the main tutorial reports for the base model. For D = 1024 it is 8,393,728. The ratio is about 3.9976, not 2. The repaired sentence: "With `d_ff = 4D`, the feed-forward parameter count is `8D² + 5D`; doubling the width multiplies it by almost four, because the degree-2 term carries more than 99.8 percent of the count at these widths." The general reason: replacing D by 2D turns `8D²` into `8(2D)² = 32D²`, four times as much, and turns `5D` into `10D`, twice as much.

**Problem 7 (hard).** Solve `x/(x - 2) + 1/(x + 2) = 8/(x² - 4)` over the real numbers.

*Solution.*

1. Factor the third denominator: `x² - 4 = (x - 2)(x + 2)`.
2. Domain: the denominators `x - 2`, `x + 2` and `(x - 2)(x + 2)` must be nonzero, so `x ≠ 2` and `x ≠ -2`.
3. On the domain, multiply both sides by the nonzero number `(x - 2)(x + 2)`. First term: `x/(x - 2) · (x - 2)(x + 2) = x(x + 2)`.
4. Second term: `1/(x + 2) · (x - 2)(x + 2) = x - 2`.
5. Right side: `8/[(x - 2)(x + 2)] · (x - 2)(x + 2) = 8`.
6. The equation is `x(x + 2) + (x - 2) = 8`.
7. Expand: `x² + 2x + x - 2 = 8`.
8. Combine like terms: `x² + 3x - 2 = 8`.
9. Subtract 8 from both sides: `x² + 3x - 10 = 0`.
10. Factor: two numbers with product −10 and sum 3 are 5 and −2. `(x + 5)(x - 2) = 0`.
11. Candidates: `x = -5` or `x = 2`. (Zero-product property.)
12. Test against the domain: `x = 2` is excluded. `x = -5` is allowed.
13. Substitute `x = -5` in the original. Left: `(-5)/(-7) + 1/(-3) = 5/7 - 1/3 = 15/21 - 7/21 = 8/21`. Right: `8/(25 - 4) = 8/21`. Equal.

Solution set: `{-5}`. The candidate 2 is extraneous: it solves the multiplied equation of step 6 and makes two denominators of the original equation zero.

## Notebook

The companion notebook is [pq011_polynomials_factoring_and_domains.ipynb](../../../notebooks/prereq_steps/pq011_polynomials_factoring_and_domains.ipynb) (source: `notebooks/prereq_steps/pq011_polynomials_factoring_and_domains.py`). It follows this lesson in order: coefficient lists, adding and multiplying with loops, the factor search, the zero-product scan, the table of the rational expression with its two refused inputs, and the float investigation. Before each code cell it gives a "Say it aloud" line and a "Predict first" prompt; values marked `# <- edit me` are meant to be changed. It draws this lesson's five figures and adds a plot of any quadratic `(x + r)(x + s)` you choose, with its roots marked. It ends with five "Try it" exercises with worked answers.

## Sources

**Primary sources**

1. *College Algebra 2e*, Jay Abramson and contributing authors, OpenStax (Rice University). Section 1.4 "Polynomials": <https://openstax.org/books/college-algebra-2e/pages/1-4-polynomials>. Accessed 2026-12-08. Definitions of polynomial, term, coefficient, degree and leading coefficient; the perfect-square and difference-of-squares formulas. Used by "Expressions have structure" and "Multiplication distributes every term".
2. The same book, section 1.5 "Factoring Polynomials": <https://openstax.org/books/college-algebra-2e/pages/1-5-factoring-polynomials>. Accessed 2026-12-08. Greatest common factor; factoring `x² + bx + c` by two numbers with product c and sum b; factoring `ax² + bx + c` by grouping with two numbers of product `ac` and sum b. Used by "Factoring reverses distribution".
3. The same book, section 1.6 "Rational Expressions": <https://openstax.org/books/college-algebra-2e/pages/1-6-rational-expressions>. Accessed 2026-12-08. Definition of a rational expression, cancelling common factors, adding over a common denominator. Used by the two sections on rational expressions.
4. The same book, section 2.5 "Quadratic Equations": <https://openstax.org/books/college-algebra-2e/pages/2-5-quadratic-equations>. Accessed 2026-12-08. Statement of the zero-product property. Used by "The zero-product property solves factored equations". (The book states one direction; the proof of both directions in this lesson is the lesson's own and is written out step by step.)
5. Python 3.13 documentation, `fractions`: <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. `Fraction(numerator, denominator)`, the `ZeroDivisionError` for a zero denominator, and the fact that `Fraction(float)` has exactly the float's value. Used by every snippet with `Fraction` and by the investigation.
6. Python 3.13 tutorial, "Errors and Exceptions": <https://docs.python.org/3.13/tutorial/errors.html>. Accessed 2026-12-08. How `try` and `except` run. Used by snippets 011-10, 011-12 and 011-14.
7. Python 3.13 tutorial, "Floating-Point Arithmetic: Issues and Limitations": <https://docs.python.org/3.13/tutorial/floatingpoint.html>, and `sys.float_info` in <https://docs.python.org/3.13/library/sys.html>. Accessed 2026-12-08. Floats are binary fractions with 53 bits of precision; the smallest positive floats. Used by the underflow example (011-08) and the investigation (011-15).
8. NumPy v2.5 manual, `numpy.polynomial.polynomial.polymul`: <https://numpy.org/doc/stable/reference/generated/numpy.polynomial.polynomial.polymul.html>, and `polyval`: <https://numpy.org/doc/stable/reference/generated/numpy.polynomial.polynomial.polyval.html>. Accessed 2026-12-08. Coefficients run from the lowest-order term to the highest; "The evaluation uses Horner's method." Used by snippets 011-04, 011-07 and 011-13.
9. NumPy v2.5 manual, "Constants" (`numpy.nan`, `numpy.inf`): <https://numpy.org/doc/stable/reference/constants.html>, and `numpy.errstate`: <https://numpy.org/doc/stable/reference/generated/numpy.errstate.html>. Accessed 2026-12-08. Meaning of `nan` and `inf`; the context manager that sets how float errors are handled. Used by snippet 011-11.
10. SymPy documentation, introductory tutorial, "Simplification": <https://docs.sympy.org/latest/tutorials/intro-tutorial/simplification.html>, and the polynomial reference <https://docs.sympy.org/latest/modules/polys/reference.html>. Accessed 2026-12-08. `factor` ("irreducible factors over the rational numbers"), `expand`, `cancel`. `sympy.together` was read from the docstring of the installed SymPy 1.14 (`help(sympy.together)`), because the online reference page was too long to read to that entry. Used by snippets 011-06, 011-11 and 011-12.
11. This repository, opened and checked on 2026-12-08: `tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md` sections 4.6 and 4.8; `tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md` sections 6.3 and 6.8; `code/transformer.py` line 320; `tutorial/00_math_foundations_1_numbers_algebra_functions.md` unit 18. Used by every "Why a researcher cares" block and by practice problem 6.

12. OpenStax, *College Algebra 2e*, section 5.1 "Quadratic Functions": <https://openstax.org/books/college-algebra-2e/pages/5-1-quadratic-functions>. Opened 2026-12-08 for the second review. "The graph of a quadratic function is a U-shaped curve called a parabola." Used to define parabola before the zero-product picture.
13. NumPy v2.5 manual, `numpy.add`: <https://numpy.org/doc/2.5/reference/generated/numpy.add.html>, and `numpy.divide`: <https://numpy.org/doc/2.5/reference/generated/numpy.divide.html>. Opened 2026-12-08 for the second review. "Add arguments element-wise"; "Divide arguments element-wise." Used by the propagation check in snippet 011-11.

Every number and every output in the step-by-step layer was checked with Python on 2026-12-08. The snippet outputs come from isolated runs with Python 3.13, NumPy 2.5.4 and SymPy 1.14.0. The second review's additional calculations and verdicts are recorded in 011_disposition.md (local/historical artifact omitted).

**Secondary sources to expand with**

- David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic", *Computing Surveys*, March 1991; reprint at <https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html> (opened 2026-12-08). Explains catastrophic cancellation and gives the example that `x² - y²` is more accurately computed as `(x - y)(x + y)`: the factored form of this lesson, used for accuracy. Read it after lesson 063.
- *College Algebra 2e* (source 1 above), chapters 1 and 2 in full: several hundred further exercises on expanding, factoring and rational expressions, with answers to the odd-numbered ones.
- The SymPy tutorial (source 10 above), read from its start: how a computer algebra system represents and rewrites the expressions that this lesson rewrites by hand.

**Unverified**

- The investigation explains the error scale when the result prints as 1.2. It does not analyse why the rounding errors of numerator and denominator produce that float for k = 8 to 12.

[Previous lesson](010_proofs_and_counterexamples.md) · [Next lesson](012_simultaneous_equations.md) · [Course map](../../COURSE_MAP.md)
