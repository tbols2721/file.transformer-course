# 014 Exponential functions and logarithms

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer, added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step skipped, the same calculation in Python explained line by line, and a picture. Every snippet marked as runnable was run to produce the output shown under it. Run each one yourself, and predict its output first.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lesson 013. You need integer powers, roots, functions and inverses, domains, scientific notation, inequalities, and algebraic manipulation. Revisit lesson 006 if the difference between `2^3` and `2×3` is uncertain.

## Learning goals

Distinguish exponential growth from polynomial growth. Extend positive-base powers beyond integers. Define logarithms as inverse functions with correct domains. Derive and apply logarithm laws, solve exponential equations and thresholds, and read mathematical exponent notation into Python accurately.

## The input can be an exponent

The functions `x²` and `2^x` put the input in different roles. In x² the input is the base and the exponent is fixed. In 2^x the base is fixed and the input is the exponent. An **exponential function** of this form uses a positive constant base b, usually with b≠1.

For integer exponents, the earlier rules already apply. To extend them to rational exponents for b>0, define `b^(p/q)` as the positive q-th root of `b^p`, where p is an integer and q is a positive integer. A **q-th root** of a positive number is its positive value r with `r^q` equal to that number. The square root is the case q=2. For example:

```text
8^(2/3) = (cube root of 8)² = 2² = 4.
4^(-1/2) = 1/√4 = 1/2.
```

Equivalent fractions for p/q give the same positive value, preserving the exponent laws. Positive bases let us extend to all real exponents consistently and continuously: nearby exponents give nearby outputs, with the rational values approximating the real-exponent value. Calculus and real analysis will later justify this extension precisely. Repeated multiplication explains positive integer powers; it is not a literal instruction to multiply a fractional or irrational number of factors.

For a positive base, `b^(u+v)=b^u b^v` and `(b^u)^v=b^(uv)` hold for real exponents. Negative bases do not have a real-valued power at every real exponent; do not transfer this domain claim to `(-2)^x`. Zero also requires separate conventions and cannot be the base of a logarithm.

### Step by step: the input as an exponent, and exponents that are not whole numbers

This part takes the section's three ideas one at a time: the two roles a symbol can play in a power, what a fractional exponent means, and which laws hold for which bases.

#### Idea 1: base and exponent are different roles

**Say it aloud.** Read `2^x` as "two to the power x" or "two to the x." Read `x²` as "x squared" or "x to the power two." In `b^x`, b is the **base** and x is the **exponent**. Read by meaning: `x²` is "the input multiplied by itself"; `2^x` is "two multiplied by itself, the input says how many times" (for a positive whole x).

How not to say it: `2^x` is not "two x" and not "two times x." With x=10, `2x` is 20, `x²` is 100 and `2^x` is 1024. Three different numbers from the same two symbols.

**How to think about it.** Ask in order.

1. *Which symbol is fixed and which varies?* In `x²` the exponent 2 is fixed and the base varies. In `2^x` the base 2 is fixed and the exponent varies. A function with the variable in the exponent is an **exponential function**. A function with the variable in the base and a fixed exponent is a **power function** (and a sum of such terms with whole-number exponents is a polynomial, lesson 011).
2. *What does one more unit of input do?* For `2^x`: `2^(x+1) = 2^x · 2`. Adding 1 to the input *multiplies* the output by the base. For `x²`: `(x+1)² = x² + 2x + 1`. Adding 1 to the input *adds* `2x+1` to the output. This is the whole difference, and the next section builds on it.
3. *What bases are allowed?* For an exponential function with real inputs, the base must be positive. The section explains why below. The base 1 is allowed but useless: `1^x=1` for every x.
4. *What is the smallest example?* `2^0=1`, `2^1=2`, `2^2=4`, `2^3=8`. Each output is twice the one before.
5. *What is it not saying?* "Exponential" is a statement about the *form* `b^x`, not about speed. `x¹⁰⁰` grows very fast for small x and is not exponential. `1.0001^x` grows very slowly at first and is exponential.

**By hand, every step.** Fill in both rules for x = 0, 1, 2, 3, 4, 5.

1. `x²`: `0·0=0`, `1·1=1`, `2·2=4`, `3·3=9`, `4·4=16`, `5·5=25`.
2. `2^x`: start with `2^0=1` (lesson 006: any nonzero base to the power zero is 1).
3. Multiply by 2 for each next input: `2^1=2`, `2^2=4`, `2^3=8`, `2^4=16`, `2^5=32`.
4. Compare. They are equal at x=2 (both 4) and at x=4 (both 16). At x=3 the square is larger (9 against 8). From x=5 on the exponential is larger (32 against 25) and stays larger.
5. Check the last claim one step further by a different route: `2^6 = 2^5·2 = 64` and `6² = 36`.

**In Python, line by line.** Plain Python, no imports. `**` is the power operator.

<!-- run:014-01 -->
```python
print(" x   x**2   2**x")
for x in range(0, 11):
    print(f"{x:2d}  {x**2:5d}  {2**x:5d}")
```
<!-- out:014-01 -->
```text
 x   x**2   2**x
 0      0      1
 1      1      2
 2      4      4
 3      9      8
 4     16     16
 5     25     32
 6     36     64
 7     49    128
 8     64    256
 9     81    512
10    100   1024
```

- `print(" x   x**2   2**x")` prints a heading line. The text inside the quotation marks is shown as it is.
- `for x in range(0, 11):` runs the indented line with x = 0, 1, …, 10. The stop value 11 is not included.
- `print(f"{x:2d}  {x**2:5d}  {2**x:5d}")` prints one table row. The `f` before the quotation mark makes an **f-string**: each `{...}` is replaced by the value of the expression inside it. `:2d` and `:5d` are format instructions: print a whole number in a field 2 or 5 characters wide, so the columns line up. Say the two expressions as "x to the power two" and "two to the power x."

Read down the columns. The middle column rises by 1, 3, 5, 7, …: the *differences* grow steadily. The right column doubles on every line: the *ratio* of each entry to the one above is always 2. At x=10 the square is 100 and the exponential is 1024.

**Picture.** Look first at the two markers at the right edge, x=10: the round one at height 100 and the square one at height 1024. The horizontal axis is the input x and the vertical axis is the output. The solid blue curve with round markers is `x²`; the dashed red curve with square markers is `2^x`. Near the left the two curves cannot be told apart at this scale; the arrow marks x=4, the last input where they are equal. Conclude: an exponential with base above 1 starts slowly and then outruns the square. (It outruns every power function eventually. That general fact is not proved in this lesson.)

![Two curves on ordinary axes from x equals 0 to 10: a solid curve with round markers for x squared reaching 100, and a dashed curve with square markers for 2 to the x reaching 1024, equal at x equals 2 and 4](../../figures/014_power_vs_exponential.png)

#### Idea 2: what `b^(p/q)` means

**Say it aloud.** Read `8^(2/3)` as "eight to the power two thirds" or "eight to the two-thirds." By meaning: "the cube root of eight, squared." Read `4^(-1/2)` as "four to the power negative one half": "one over the square root of four." The denominator of the exponent names a root. The numerator names a whole-number power. A minus sign means "take the reciprocal."

How not to say it: `8^(2/3)` is not "eight times two thirds" (that is `16/3`), and it is not "two thirds of the way through multiplying eight by itself." The original text is exact on this: repeated multiplication "is not a literal instruction to multiply a fractional or irrational number of factors."

**How to think about it.** The definition is forced by one demand: the old law `(b^u)^v = b^(uv)` must keep working.

1. *What must `b^(1/q)` be?* If the law holds, `(b^(1/q))^q = b^(q/q) = b^1 = b`. So `b^(1/q)` is a number whose q-th power is b. For b>0 there is exactly one positive such number: the positive **q-th root** of b.
2. *What must `b^(p/q)` be?* By the same law, `b^(p/q) = (b^(1/q))^p`: the root, raised to the power p. The original text states it the other way round, as the q-th root of `b^p`; for positive b the two orders give the same number.
3. *What must `b^(-u)` be?* The law `b^(u+v)=b^u·b^v` with v=-u gives `b^u·b^(-u) = b^0 = 1`, so `b^(-u) = 1/b^u`.
4. *Why must the base be positive?* A negative number has no real square root, so `(-2)^(1/2)` has no real value. The section says: do not transfer the laws to `(-2)^x`.
5. *What about irrational exponents, such as `2^√2`?* No fraction equals `√2` (lesson 010). The value is defined as the number that `2^r` approaches as the rational r approaches `√2`. The Python run below shows the approach. The proof that this works belongs to real analysis, as the original text says.

**By hand, every step.** Evaluate `8^(2/3)`.

1. The exponent is `2/3`: numerator p=2, denominator q=3.
2. Take the cube root of the base first: which positive r has `r³=8`? Try `2·2·2=8`. So the cube root of 8 is 2.
3. Raise to the power p=2: `2²=4`.
4. So `8^(2/3)=4`.
5. Check by the other order: `8² = 64` first, then the cube root of 64: `4·4·4=64`, so it is 4. The same.
6. Check with an equivalent fraction, `4/6`: the sixth root of `8⁴=4096` must be 4. `4⁶ = 4096`. It is. This is the sentence "Equivalent fractions for p/q give the same positive value."

Evaluate `4^(-1/2)`.

1. The minus sign: `4^(-1/2) = 1/4^(1/2)`.
2. `4^(1/2)` is the positive square root of 4, which is 2.
3. So `4^(-1/2) = 1/2`.
4. Check with the law `b^u·b^(-u)=1`: `4^(1/2)·4^(-1/2) = 2·(1/2) = 1`.

**In Python, line by line.**

<!-- run:014-02 -->
```python
import math

print("8 ** (2/3)             =", 8 ** (2/3))
cube_root = round(8 ** (1/3))
print("cube root of 8         =", cube_root, " check:", cube_root**3)
print("(cube root of 8) ** 2  =", cube_root**2)
print("4 ** (-1/2)            =", 4 ** (-1/2))
print("1 / math.sqrt(4)       =", 1 / math.sqrt(4))

a = 2 ** 0.5
print("2 ** 0.5               =", a)
print("2 ** 0.5 * 2 ** 0.5    =", a * a)

print("approaching 2 ** sqrt(2) with rational exponents:")
for exponent in (1.4, 1.41, 1.414, 1.4142, 1.41421):
    print("  2 **", exponent, "=", 2 ** exponent)
print("  2 ** math.sqrt(2) =", 2 ** math.sqrt(2))
```
<!-- out:014-02 -->
```text
8 ** (2/3)             = 3.9999999999999996
cube root of 8         = 2  check: 8
(cube root of 8) ** 2  = 4
4 ** (-1/2)            = 0.5
1 / math.sqrt(4)       = 0.5
2 ** 0.5               = 1.4142135623730951
2 ** 0.5 * 2 ** 0.5    = 2.0000000000000004
approaching 2 ** sqrt(2) with rational exponents:
  2 ** 1.4 = 2.6390158215457884
  2 ** 1.41 = 2.657371628193023
  2 ** 1.414 = 2.6647496501840435
  2 ** 1.4142 = 2.6651190885323515
  2 ** 1.41421 = 2.6651375617941957
  2 ** math.sqrt(2) = 2.665144142690225
```

- `8 ** (2/3)` needs the parentheses. Without them, `8 ** 2/3` means `(8**2)/3`, about 21.33, because `**` is applied before `/`.
- The first output is `3.9999999999999996`, not 4. Python computes `2/3` first, as a **float**: a number stored in binary with about 16 significant decimal digits. Two thirds has no exact binary form, so the stored exponent is slightly less than `2/3`, and the result is slightly less than 4. The mathematics says exactly 4. The float is its neighbour.
- `cube_root = round(8 ** (1/3))` computes a float near 2 and rounds it to the nearest whole number, 2. The check `cube_root**3` is done with whole numbers and gives exactly 8. So the exact answer is `2**2 = 4`. This is the hand method: root first, with an exact check, then the power.
- `4 ** (-1/2)` and `1 / math.sqrt(4)` both print `0.5`. Here the exponent `-1/2` is exact in binary, and so is the result.
- `a = 2 ** 0.5` is the float nearest to `√2`. `a * a` prints `2.0000000000000004`: the law `b^u·b^u=b^(2u)` holds exactly in mathematics and to about 16 digits in floats.
- The loop raises 2 to the exponents 1.4, 1.41, 1.414, 1.4142, 1.41421, which are the decimal expansion of `√2` cut off after more and more digits. Each is a rational number. The outputs 2.639, 2.6574, 2.66475, 2.665119, 2.665138 settle toward the last line, `2 ** math.sqrt(2)`, about 2.665144. This is what "nearby exponents give nearby outputs" means in practice.

#### Idea 3: which laws hold, and for which bases

**Say it aloud.** Read `b^(u+v)=b^u b^v` as "b to the power of the sum of u and v equals b to the power u times b to the power v": adding exponents multiplies values. Read `(b^u)^v=b^(uv)` as "b to the power u, all raised to the power v, equals b to the power of the product of u and v": a power of a power multiplies the exponents.

**How to think about it.** For every law, ask "for which b, u, v?" The section's answer: for *positive* b the two laws hold for all real u and v. For negative b both laws hold for integer exponents, including negative integers: `(-2)^(-2) = 1/4 = (-2)^(-1)·(-2)^(-1)`. Some rational-exponent cases work with real roots: `(-8)^(1/3)·(-8)^(2/3) = (-2)·4 = -8`. But the laws need a domain check in each such case. For example, `((-8)^2)^(1/2) = √64 = 8`, whereas `(-8)^(2·1/2) = -8`: the power-of-a-power law fails there. For b=0, `0^u` is 0 for positive u and undefined for negative u (it would be `1/0`). Check one law with small numbers before trusting it: `2^(3+2) = 2^5 = 32` and `2^3·2^2 = 8·4 = 32`. And `(2^3)^2 = 8^2 = 64 = 2^6 = 2^(3·2)`.

**Common mistake.** Three notation slips with powers in Python, and one about negative bases. Each line below runs. None of the first six `print` lines raises an error, not even the negative base in the sixth; only the last call, `math.pow(-8, 1/3)`, does. That silence is why the slips are hard to see.

<!-- run:014-03 -->
```python
import math

print("2 ** 3   =", 2 ** 3)
print("2 ^ 3    =", 2 ^ 3)
print("2 * 3    =", 2 * 3)
print("-2 ** 2  =", -2 ** 2)
print("(-2) ** 2 =", (-2) ** 2)
print("(-8) ** (1/3) =", (-8) ** (1/3))
try:
    math.pow(-8, 1/3)
except ValueError as e:
    print("math.pow(-8, 1/3):", type(e).__name__, e)
```
<!-- out:014-03 -->
```text
2 ** 3   = 8
2 ^ 3    = 1
2 * 3    = 6
-2 ** 2  = -4
(-2) ** 2 = 4
(-8) ** (1/3) = (1.0000000000000002+1.7320508075688772j)
math.pow(-8, 1/3): ValueError math domain error
```

- `2 ** 3` is 8, the power. `2 ^ 3` is 1: in Python `^` is not a power. It is the "bitwise exclusive or" operator, which works on the binary digits of whole numbers. `2 * 3` is 6, the product. The original lesson's prerequisites warn about `2^3` against `2×3`; in Python there is a third thing to keep apart.
- `-2 ** 2` is -4. Python applies `**` before the minus sign, so it reads the line as `-(2**2)`. `(-2) ** 2` is 4.
- `(-8) ** (1/3)` prints `(1.0000000000000002+1.7320508075688772j)`. That is a **complex number** (lesson 018), written by Python with `j`. It is not the -2 that "the cube root of -8" might suggest. This Python operation returns a complex value. The real cube root of -8 is -2, but `** (1/3)` does not request that real root.
- `math.pow(-8, 1/3)` refuses instead: it raises `ValueError` with the message `math domain error`. The `try:` … `except ValueError as e:` lines run the call and, when that error is raised, print the error's type name and message in place of stopping the program.

How to notice: test a power expression on a case whose answer is known (`2**3` must be 8). The repair: use `**`, put parentheses around a negative base, and keep fractional exponents for positive bases.

**Why a researcher cares.** A **learning rate** is a positive multiplier that scales a training update; the update also depends on the training method and data. In this formula, `d_model` is the number of coordinates used to represent each token, `step` is the training-update count (at least 1 here), `warmup` is the positive number of updates during which the rate rises, and `factor` is an extra positive scale multiplier. The learning-rate formula of the Transformer paper is written with fractional and negative exponents: `noam_lr` at line 318 of [`code/transformer.py`](../../../code/transformer.py) returns `factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)`. To read it, three facts from this section are needed: `d_model ** -0.5` is `1/√d_model`; `step ** -0.5` is `1/√step`; and `warmup ** -1.5` is `1/(warmup·√warmup)`, because `-1.5 = -1 - 1/2` and exponents add when values multiply. The chapter that explains the formula is [chapter 10, section 10.5](../../../tutorial/10_training_and_inference.md#105-the-learning-rate-schedule-eq-3). The same file initialises weights with `std=self.cfg.d_model ** -0.5` (line 296). A researcher who reads `x ** -0.5` as "minus half of x" misreads every one of these lines.

## Multiplicative change differs from additive change

An exponential sequence `N_k = N_0 b^k` multiplies by b per integer step k. Here `N_0>0` is the initial value. If b>1, values grow; if 0<b<1, they decay. A **growth factor** of 1.2 means a 20% increase per step, while a decay factor 0.8 means a 20% decrease. Adding twenty each step is a different rule.

| Step k | Add 20: `100+20k` | Multiply by 1.2: `100(1.2)^k` |
| --- | --- | --- |
| 0 | 100 | 100 |
| 1 | 120 | 120 |
| 2 | 140 | 144 |
| 3 | 160 | 172.8 |

The first increment matches, but subsequent increments differ. Exponential growth is a proposed model when applied to measured data, not a law that every process must follow indefinitely.

For b>1, `b^x` is strictly increasing over real x: if v>u, then `b^v=b^u b^(v-u)>b^u`. For 0<b<1 it is strictly decreasing. Its range is all positive reals. It never outputs zero at a finite real input, even when decay makes values very small.

### Step by step: adding each step against multiplying each step

**Say it aloud.** Read `N_k = N_0 b^k` as "N sub k equals N sub zero times b to the k." By meaning: "the value after k steps is the starting value, multiplied by the factor b once for each step." `N_0` ("N sub zero" or "N naught") is the value at step zero, before any multiplication. The small k and 0 are labels (subscripts), not multiplications.

Say the two kinds of change with different words. "It grows by 20 per step" is additive. "It grows by 20 percent per step" or "by a factor of 1.2 per step" is multiplicative. How not to say it: do not shorten "by a factor of 1.2" to "by 1.2." "Grows by 1.2" means 1.2 is added.

**How to think about it.** Ask in order.

1. *What stays constant from step to step?* For an additive rule, the **difference** `N_(k+1) - N_k`. For a multiplicative rule, the **ratio** `N_(k+1)/N_k`. To classify data, compute both from the first few values and see which one is constant.
2. *How does a percentage become a factor?* "Increase by 20%" means: new = old + 0.20·old = old·(1+0.20) = old·1.2. "Decrease by 20%" means: new = old − 0.20·old = old·0.8. The factor is 1 plus the rate for growth and 1 minus the rate for decay.
3. *What do the cases of b mean?* b>1: each step makes the value larger (growth). 0<b<1: each step makes it smaller (decay). b=1: no change.
4. *What would break it?* A factor that changes from step to step. Then `N_0 b^k` is the wrong model, however well the first two points fit. The original text is firm that exponential growth applied to data is "a proposed model," not a law.
5. *What is the smallest example?* Start at 1, double each step: 1, 2, 4, 8.
6. *What is it not saying?* It does not say the value ever reaches zero under decay, and it does not say growth continues forever in a real process.

**By hand, every step.** Rebuild the table of the original text, one operation per step.

Additive rule, `100+20k`:

1. k=0: `100 + 20·0 = 100`.
2. k=1: `100 + 20 = 120`.
3. k=2: `120 + 20 = 140`.
4. k=3: `140 + 20 = 160`.

Multiplicative rule, `100·(1.2)^k`:

1. k=0: `100·1 = 100`, because `1.2^0 = 1`.
2. k=1: `100·1.2 = 120`.
3. k=2: `120·1.2 = 144`. In parts: `120·1 = 120` and `120·0.2 = 24`, sum 144.
4. k=3: `144·1.2 = 172.8`. In parts: `144 + 28.8`.
5. Check the last value by a different route, exact fractions: `1.2 = 6/5`, so `100·(6/5)³ = 100·216/125 = 21600/125 = 172.8`.

Now the differences and the ratios:

| Step | add 20 | difference | ratio | times 1.2 | difference | ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 0 → 1 | 100 → 120 | 20 | 1.2 | 100 → 120 | 20 | 1.2 |
| 1 → 2 | 120 → 140 | 20 | 1.1667 | 120 → 144 | 24 | 1.2 |
| 2 → 3 | 140 → 160 | 20 | 1.1429 | 144 → 172.8 | 28.8 | 1.2 |

The additive rule has constant difference and falling ratio. The multiplicative rule has constant ratio and rising difference: each increase is 1.2 times the previous increase (`24 = 20·1.2`, `28.8 = 24·1.2`). The first step is identical in both, which is why two data points can never tell the two rules apart.

Now the proof in the original text that `b^x` is strictly increasing for b>1. *To show:* if b>1 and v>u, then `b^v > b^u`.

1. Write `v = u + (v-u)`. The number `v-u` is positive because v>u.
2. Apply the law `b^(s+t) = b^s·b^t`: `b^v = b^u · b^(v-u)`.
3. A base larger than 1 raised to a positive exponent is larger than 1: `b^(v-u) > 1`. For a whole-number exponent this is "a product of numbers larger than 1"; for other positive exponents it is part of the extension to real exponents that the first section describes.
4. `b^u` is positive. Multiplying a positive number by a number larger than 1 makes it larger: `b^u · b^(v-u) > b^u`.
5. So `b^v > b^u`. The hypothesis b>1 was used in step 3 only. For 0<b<1, step 3 becomes `b^(v-u) < 1` and the conclusion reverses: the function is strictly decreasing.

Check with numbers: b=2, u=3, v=5. `2^5 = 2^3·2^2 = 8·4 = 32 > 8`. With b=1/2: `(1/2)^5 = 1/32 < 1/8 = (1/2)^3`.

"Its range is all positive reals. It never outputs zero." A product of positive numbers is positive, so `N_0 b^k` with positive `N_0` and b is positive at every step. Halving 1 gives 1/2, 1/4, 1/8, …: smaller without end, never zero.

**In Python, line by line.** The first snippet rebuilds the table with exact fractions and then looks far ahead.

<!-- run:014-04 -->
```python
from fractions import Fraction

factor = Fraction(6, 5)        # 1.2 exactly
print(" k  add 20   times 1.2   added this step   multiplied-rule increase")
previous = Fraction(100)
for k in range(0, 5):
    added = 100 + 20 * k
    multiplied = 100 * factor**k
    increase = multiplied - previous if k > 0 else 0
    print(f"{k:2d}  {added:6d}   {float(multiplied):9.2f}   {20 if k > 0 else 0:8d}          {float(increase):9.2f}")
    previous = multiplied

for k in (10, 20, 40):
    print(f"k={k}: add 20 gives {100 + 20*k}, times 1.2 gives {float(100 * factor**k):.1f}")
```
<!-- out:014-04 -->
```text
 k  add 20   times 1.2   added this step   multiplied-rule increase
 0     100      100.00          0               0.00
 1     120      120.00         20              20.00
 2     140      144.00         20              24.00
 3     160      172.80         20              28.80
 4     180      207.36         20              34.56
k=10: add 20 gives 300, times 1.2 gives 619.2
k=20: add 20 gives 500, times 1.2 gives 3833.8
k=40: add 20 gives 900, times 1.2 gives 146977.2
```

- `factor = Fraction(6, 5)` holds 1.2 as the exact fraction 6/5. The float `1.2` is not exactly 1.2; the fraction is. Text after `#` is a comment, ignored by Python.
- `previous = Fraction(100)` remembers the last multiplied value, so that the increase can be computed.
- Inside the loop, `added = 100 + 20 * k` is the additive rule and `multiplied = 100 * factor**k` is the multiplicative rule.
- `increase = multiplied - previous if k > 0 else 0` is a **conditional expression**: its value is `multiplied - previous` when `k > 0` is true, and 0 otherwise (at k=0 there is no earlier step).
- In the `print`, `float(multiplied)` converts the exact fraction to a float for display, and `:9.2f` prints it with two digits after the point in a field nine characters wide.
- `previous = multiplied` **rebinds** the name for the next pass of the loop.
- The second loop evaluates both rules at k = 10, 20 and 40.

The increases of the multiplied rule are 20, 24, 28.8, 34.56. At k=40 the additive rule has reached 900 and the multiplicative rule about 146,977. The same first step led to values that differ by a factor of more than 160.

The second snippet looks at decay, and at what a float does with a very small positive number.

<!-- run:014-05 -->
```python
from fractions import Fraction

for k in (1, 10, 100, 1000, 4000):
    print(f"k={k}: 100 * 0.8**k as a float = {100 * 0.8**k}")

exact = 100 * Fraction(4, 5)**4000
print("exact value at k=4000 is positive:", exact > 0)
print("its numerator has", len(str(exact.numerator)), "digits and its denominator has", len(str(exact.denominator)), "digits")
print("up 20% then down 20% from 100:", 100 * Fraction(6, 5) * Fraction(4, 5))
```
<!-- out:014-05 -->
```text
k=1: 100 * 0.8**k as a float = 80.0
k=10: 100 * 0.8**k as a float = 10.737418240000006
k=100: 100 * 0.8**k as a float = 2.0370359763344975e-08
k=1000: 100 * 0.8**k as a float = 1.2302319221611854e-95
k=4000: 100 * 0.8**k as a float = 0.0
exact value at k=4000 is positive: True
its numerator has 2409 digits and its denominator has 2795 digits
up 20% then down 20% from 100: 96
```

- The first loop computes `100·0.8^k` in floats. At k=1000 it prints `1.2302319221611854e-95`, which means about `1.23×10^(-95)`: tiny, and positive.
- At k=4000 it prints `0.0`. This contradicts the mathematics, which says the value is never zero. The float cannot store a positive number that small, so it stores zero. This event is called **underflow**.
- `exact = 100 * Fraction(4, 5)**4000` computes the same quantity exactly. `exact > 0` is `True`. `exact.numerator` and `exact.denominator` are its two whole numbers; `str(...)` turns a number into text and `len(...)` counts the characters. The numerator has 2409 digits and the denominator 2795, so the value is about `10^(-386)`: far below what a float can hold.
- The last line is the percentage check discussed next.

Keep the fifth output line, `0.0` at k=4000, in mind. The mathematical statement "an exponential never outputs zero" and the program output `0.0` are both correct descriptions of different objects: the real function, and its float approximation. The section on logs and products below shows why this matters for probabilities. (A **probability** is a number from 0 to 1 that says how likely an outcome is; that section defines it with an example.)

**Picture.** Look first at the left panel. The horizontal axis is the step k; the vertical axis is the value on an ordinary scale. The blue round markers (add 20 each step) lie on a straight line. The red square markers joined by a dashed line (multiply by 1.2 each step) start on the same two points and then bend upward, reaching about 9500 at k=25 while the blue line is at 600. Now the right panel: the same two data sets, but the vertical axis is **logarithmic**, meaning equal distances stand for equal *factors* (the gap from 100 to 1000 is as long as the gap from 1000 to 10,000). On that axis the red markers lie on a straight line and the blue ones bend. Conclude: an additive rule is a straight line on ordinary axes; a multiplicative rule is a straight line on a logarithmic axis. Which picture is straight tells you which kind of rule produced the data. The section "Logs carry multiplicative relationships into additive ones" explains why.

![Two panels showing the same two rules from step 0 to 25. Left, ordinary vertical axis: round markers on a straight line for adding 20, square markers on an upward-bending dashed curve for multiplying by 1.2. Right, logarithmic vertical axis: the square markers are on a straight line and the round markers bend](../../figures/014_add_vs_multiply.png)

**Common mistake.** Treating percentage changes as if they add. "Up 20%, then down 20%" does not return to the start. By hand: `100·1.2 = 120`, then `120·0.8 = 96`. The last line of the run above confirms 96. The product of the factors is `1.2·0.8 = 0.96`, not 1. How to notice: turn every percentage into a factor and multiply the factors. The factor that undoes 1.2 is `1/1.2 = 0.8333…`, a decrease of about 16.67%, not 20%.

A second mistake is to declare data "exponential" from two points, or because it "grows fast." Compute at least three values and check that consecutive ratios are equal.

**Why a researcher cares.** Many quantities in training change by a factor per step, not by an amount. A learning rate under exponential decay is multiplied by a fixed factor each period. A **gradient** lists how fast the loss changes as each model parameter changes. For one parameter, call that value at update t `g_t` ("g sub t"). An **exponential moving average**, used by the optimisers in [chapter 18](../../../tutorial/18_optimization_deep_dive.md), follows `m_t = β·m_(t-1) + (1-β)·g_t`, starting with `m_0=0`. Read it as "the new average is beta times the old average plus one minus beta times the new gradient value." β is the Greek letter beta, said "BAY-tuh"; here `0<β<1`. The subscripts label updates. An arriving gradient has coefficient `1-β`; the next update multiplies that contribution by β, and the next by β again. After k later updates its coefficient is `(1-β)·β^k`, so its weight relative to arrival is `β^k`. For β=0.9 the first three coefficients are 0.1, 0.09 and 0.081. Lesson 015 develops these update rules further. Problem 6 in the extra practice below computes how many steps such a decay needs to reach a target. The underflow shown above is also real research trouble: a probability or a gradient that should be tiny and positive becomes exactly `0.0`, and any later division by it or logarithm of it fails.

## A logarithm asks which exponent produced a value

For `b>0`, `b≠1`, and `y>0`, define:

```text
log_b(y) = x if and only if b^x = y.
```

Thus `log_2(8)=3`, `log_10(100)=2`, and `log_2(1/4)=-2`. The logarithm's output is an exponent; it is not y divided by b. Its real domain is `(0,∞)` and range all real numbers. Exponentials and logarithms are inverse functions:

```text
log_b(b^x) = x for every real x.
b^(log_b(y)) = y for every positive real y.
```

Base one is excluded because `1^x=1` cannot distinguish exponents. Nonpositive bases cannot supply this real inverse over the whole real line. There is no real `log_b(0)` or `log_b(-2)` for these bases. `log_b(1)=0` because b⁰=1.

Notation varies: `log` may mean base ten, base two, or the natural logarithm depending on the field. Always specify the base when context is unclear. `ln(y)` means the **natural logarithm**, with base e. The constant e is approximately 2.71828. One definition uses the limiting value of `(1+1/n)^n` as positive integer n grows without bound. Here a limiting value means the values approach a fixed number arbitrarily closely; later calculus teaches how to establish the limit. For now, e is a particular positive base, and the inverse definition supplies ln.

### Step by step: the logarithm as the answer to "which exponent?"

This is the central idea of the lesson, so it is taken in five parts: the definition, how to evaluate a logarithm by hand, the two inverse statements, the excluded bases and inputs, and the natural logarithm with its base e.

#### Idea 1: the definition

**Say it aloud.** Read `log_b(y)` as "log base b of y." Read it by meaning every time until it is automatic: "the exponent that b needs, to become y." Read `log_2(8)=3` as "log base two of eight equals three," and then say the same fact the other way: "two to the power three is eight." Read `ln(y)` as "natural log of y" or "l n of y." Read "if and only if" as: the two statements are true together or false together.

How not to say it: `log_2(8)` is not "log two times eight," and it is not "eight divided by two." The small 2 is the base, a label that says which exponential is being undone.

**How to think about it.** Ask in order.

1. *What kind of object is `log_b(y)`?* A number, and that number is an **exponent**. Keep this in view: whenever a logarithm appears, an exponent is being talked about.
2. *What are the three numbers and their roles?* In `b^x = y`: b is the base, x is the exponent, y is the value. The exponential function takes x and gives y. The logarithm takes y and gives x. Both sentences describe the same triple. `2^3=8` and `log_2(8)=3` are one fact written twice.
3. *What inputs are allowed?* y must be positive, because `b^x` is positive for every real x: no exponent can produce zero or a negative value. This positive input is called the **argument** of the logarithm.
4. *What outputs are possible?* Every real number. For a base above 1: positive when y>1, zero when y=1, negative when 0<y<1. For a base between 0 and 1 the signs are the other way round.
5. *What is the smallest example?* `log_2(2)=1`, because `2^1=2`. And `log_b(1)=0` for every allowed base, because `b^0=1`.
6. *What is it not saying?* It is not a division, a root or a multiplication. `log_2(8)` is 3; `8/2` is 4; `√8` is about 2.83; `2·8` is 16.

**By hand, every step.** Evaluate each logarithm by turning it into the question "which exponent?"

`log_2(8)`:

1. Name the unknown: `log_2(8) = x`.
2. Rewrite by the definition: `2^x = 8`.
3. List powers of 2 until 8 appears: `2^1=2`, `2^2=4`, `2^3=8`.
4. So x=3.

`log_10(100)`:

1. `10^x = 100`.
2. `10^1=10`, `10^2=100`. So x=2.

`log_2(1/4)`:

1. `2^x = 1/4`.
2. `4 = 2^2`, so `1/4 = 1/2^2 = 2^(-2)` by the rule for negative exponents (lesson 006).
3. So x=-2. A value between 0 and 1 has a negative logarithm (for a base above 1).

`log_2(10)`, which is not a whole number:

1. `2^x = 10`.
2. `2^3 = 8` is below 10 and `2^4 = 16` is above 10.
3. `2^x` is strictly increasing (previous section), so x is between 3 and 4.
4. This is an initial bound. Exact arithmetic can refine it: `2^13 = 8192 < 10000 = 10^4`. Taking positive fourth roots gives `2^(13/4) < 10`, so `13/4 < x` because `2^x` increases. Also `2^7 = 128 > 100 = 10²`. Taking positive square roots gives `2^(7/2) > 10`, so `x < 7/2`. Thus `3.25 < x < 3.5`. The run below automates further narrowing; the value is about 3.32.

Check each result by the other reading: `2^3=8`, `10^2=100`, `2^(-2)=1/4`, and `2^3 < 10 < 2^4`.

**In Python, line by line.** First the search by hand, done by a loop, then the library functions.

<!-- run:014-06 -->
```python
import math

for x in range(0, 6):
    print(x, 2**x, 2**x == 8)

print("math.log2(8)      =", math.log2(8))
print("math.log10(100)   =", math.log10(100))
print("math.log2(1/4)    =", math.log2(1/4))
print("2 ** math.log2(8) =", 2 ** math.log2(8))
print("math.log2(2 ** 5) =", math.log2(2 ** 5))
print("math.log2(1)      =", math.log2(1))
```
<!-- out:014-06 -->
```text
0 1 False
1 2 False
2 4 False
3 8 True
4 16 False
5 32 False
math.log2(8)      = 3.0
math.log10(100)   = 2.0
math.log2(1/4)    = -2.0
2 ** math.log2(8) = 8.0
math.log2(2 ** 5) = 5.0
math.log2(1)      = 0.0
```

- `import math` makes the `math` module's functions available.
- The loop prints x, `2**x`, and whether `2**x` equals 8. The comparison `==` gives `True` or `False`. It is `True` only on the line for x=3. That line *is* the statement `log_2(8)=3`.
- `math.log2(8)` is 3.0, `math.log10(100)` is 2.0, `math.log2(1/4)` is -2.0. These functions return floats, which is why `.0` appears.
- `2 ** math.log2(8)` is 8.0 and `math.log2(2 ** 5)` is 5.0: each function undoes the other.
- `math.log2(1)` is 0.0.

The next snippet computes `log_2(10)` using only the power operator, to show that a logarithm needs no special machinery: it is a search for an exponent.

<!-- run:014-07 -->
```python
low, high = 3.0, 4.0            # 2**3 = 8 < 10 < 16 = 2**4
for step in range(1, 11):
    middle = (low + high) / 2
    value = 2 ** middle
    if value < 10:
        low = middle
    else:
        high = middle
    print(f"step {step:2d}: tried {middle:.6f}, 2**tried = {value:.6f}, now between {low:.6f} and {high:.6f}")
```
<!-- out:014-07 -->
```text
step  1: tried 3.500000, 2**tried = 11.313708, now between 3.000000 and 3.500000
step  2: tried 3.250000, 2**tried = 9.513657, now between 3.250000 and 3.500000
step  3: tried 3.375000, 2**tried = 10.374716, now between 3.250000 and 3.375000
step  4: tried 3.312500, 2**tried = 9.934862, now between 3.312500 and 3.375000
step  5: tried 3.343750, 2**tried = 10.152408, now between 3.312500 and 3.343750
step  6: tried 3.328125, 2**tried = 10.043046, now between 3.312500 and 3.328125
step  7: tried 3.320312, 2**tried = 9.988808, now between 3.320312 and 3.328125
step  8: tried 3.324219, 2**tried = 10.015890, now between 3.320312 and 3.324219
step  9: tried 3.322266, 2**tried = 10.002340, now between 3.320312 and 3.322266
step 10: tried 3.321289, 2**tried = 9.995572, now between 3.321289 and 3.322266
```

- `low, high = 3.0, 4.0` binds two names at once (tuple assignment, lesson 012). They hold an exponent that is too small and one that is too large.
- `middle = (low + high) / 2` is the midpoint of the current interval.
- `value = 2 ** middle` raises 2 to that trial exponent.
- `if value < 10:` … `else:` is an **if statement**: when the condition is true the first indented line runs, otherwise the line under `else:` runs. If the trial gives less than 10, the true exponent is larger, so `low` moves up to `middle`. Otherwise `high` moves down.
- Each pass halves the interval. After ten passes its width is `1/2^10 = 1/1024`, about 0.001.

The last line shows the exponent trapped between 3.321289 and 3.322266. The library value is 3.321928. This method is called **bisection**. It works because `2^x` is strictly increasing: a trial that is too small can only be repaired by going up.

#### Idea 2: the two inverse statements

**Say it aloud.** Read `log_b(b^x) = x` as "log base b of b to the x equals x": "start with an exponent, build the value, then ask which exponent built it: you get the exponent back." Read `b^(log_b(y)) = y` as "b to the log base b of y equals y": "take the exponent that b needs to become y, give it to b, and b becomes y."

**How to think about it.** Two functions are **inverses** when each undoes the other. The domains matter. `log_b(b^x)=x` holds for every real x, because `b^x` is always positive and so is always an allowed input for the logarithm. `b^(log_b(y))=y` holds only for positive y, because the logarithm inside must exist first. With numbers: `log_2(2^5) = log_2(32) = 5`. And `2^(log_2(8)) = 2^3 = 8`.

**Picture.** Look first at the two marked points joined by a thin line near the top right: the square at `(3, 8)` on the solid red curve and the circle at `(8, 3)` on the dashed blue curve. The red curve is `y=2^x`: put in the exponent 3, read off the value 8. The blue curve is `y=log_2(x)`: put in the value 8, read off the exponent 3. The two points have their coordinates swapped. The same holds for the pairs `(0,1)` and `(1,0)`, and `(-2, 1/4)` and `(1/4, -2)`. Swapping the coordinates of a point reflects it in the dotted line `y=x`, so each curve is the mirror image of the other in that line. Now look at the bottom left: the blue curve dives downward as x approaches 0 from the right and does not exist at x=0 or left of it. Conclude: the logarithm is the exponential read backwards; its allowed inputs are exactly the exponential's possible outputs, the positive numbers.

![The solid curve of 2 to the x and the dashed curve of log base 2 of x, mirror images in the dotted line y equals x, with marked pairs of points such as 3 comma 8 on the first and 8 comma 3 on the second, and a note that the logarithm has no value at or left of zero](../../figures/014_exp_log_mirror.png)

**Moving picture.** [An exponential and its logarithm in the mirror](../../viz/pages/014_exponential_and_logarithm.html) The points (3, 8) and (8, 3) swap coordinates across y = x, as do (−2, 1/4) and (1/4, −2). Equal input steps multiply the exponential output by the base; base 0.5 gives decay, while base 1 has no logarithm. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, sliders for the exponent and the base, including decay and base 1, 2 questions to answer before you look, and a Python program that prints the same numbers. First calculate 2³ and 2⁻² by hand, then swap the coordinates of each point.

#### Idea 3: what is excluded, and why

**How to think about it.** Each exclusion in the section has a reason that fits in one line.

- *Base 1.* `1^x=1` for every x. The question "which exponent turns 1 into 5?" has no answer, and "which exponent turns 1 into 1?" has every answer. Either way there is no single exponent to call the logarithm.
- *Base 0 or negative.* `0^x` is 0 or undefined, and a negative base has no real value at exponents such as 1/2. Neither gives a function on all real exponents to invert.
- *Argument 0.* `b^x=0` has no solution: an exponential "never outputs zero."
- *Negative argument.* `b^x=-2` has no real solution: an exponential with a positive base is positive.
- *Argument 1.* Allowed, with `log_b(1)=0`.

**Common mistake.** Giving a logarithm an argument outside its domain, and reading a logarithm as a division. The run shows the first as a real error message and the second as two different numbers.

<!-- run:014-08 -->
```python
import math

for bad in (0.0, -2.0):
    try:
        math.log(bad)
    except ValueError as e:
        print(f"math.log({bad}):", type(e).__name__, e)

print("math.log(1e-300) =", math.log(1e-300))
print("8 / 2            =", 8 / 2, " but math.log2(8) =", math.log2(8))
```
<!-- out:014-08 -->
```text
math.log(0.0): ValueError math domain error
math.log(-2.0): ValueError math domain error
math.log(1e-300) = -690.7755278982137
8 / 2            = 4.0  but math.log2(8) = 3.0
```

- The loop tries `math.log(0.0)` and `math.log(-2.0)`. Each raises `ValueError` with the message `math domain error`: the input is outside the function's domain. `try:` … `except ValueError as e:` catches the error so the program continues, and prints the error's type name and message.
- `math.log(1e-300)` works. `1e-300` means `10^(-300)`, a tiny positive number, and its natural logarithm is about -690.78. A tiny positive argument gives a large negative logarithm, not an error. Only zero and negative arguments are refused.
- The last line shows `8 / 2` is 4.0 and `math.log2(8)` is 3.0.

How to notice the domain error before it happens: before writing `log(…)`, state why the argument is positive. In machine-learning code the usual cause is a probability that was computed as exactly 0.0 (by underflow, as in the previous section) and then passed to a logarithm. The repair is not to add a small number and hope; it is to compute the logarithm directly, as the section on products and sums shows.

#### Idea 4: `log`, `ln` and the number e

**Say it aloud.** Read `e` as the letter "e." Read `ln(y)` as "natural log of y": "the exponent that e needs, to become y." Read `(1+1/n)^n` as "one plus one over n, all to the power n."

**How to think about it.**

1. *What is e?* A fixed positive number, about 2.71828. Like `√2` it cannot be written as a fraction; unlike a variable it never changes. It is a base, chosen because it makes the calculus of later lessons simplest. For this lesson it is "a particular positive base," as the original says.
2. *What does bare `log` mean?* It depends on who writes it. In school texts and on calculators, base 10. In computer science, often base 2. In mathematics, in machine-learning papers and in Python's `math.log`, base e. When reading a paper, find out which. When writing, say which.
3. *Why three bases?* Base 10 matches decimal notation: for a whole number n≥1, the whole-number part of `log_10(n)`, that is `floor(log_10(n))` (the floor of lesson 003: the greatest whole number not above it), is the count of digits of n minus one. For example `log_10(999) ≈ 2.9996` has floor 2, and 999 has 3 digits; `log_10(1000) = 3`, and 1000 has 4 digits. Base 2 counts doublings and bits. Base e gives the simplest derivatives (a derivative is a rate of change; the calculus lessons define it). They differ only by a constant factor, as the change-of-base formula in the next section shows.
4. *What do the units of a logarithm depend on?* A base-2 logarithm of a probability ratio is measured in **bits**; a base-e logarithm in **nats**. Negative log-likelihood and cross-entropy losses computed with natural logarithms are measured in nats. Other losses have units set by their definitions: a squared error `(3 m - 1 m)² = 4 m²` is measured in square metres.

**In Python, line by line.**

<!-- run:014-09 -->
```python
import math

for n in (1, 2, 10, 100, 10_000, 1_000_000):
    print(f"n={n:>9,}: (1 + 1/n)**n = {(1 + 1/n)**n:.8f}")
print("math.e                  =", math.e)
print("math.log(math.e)        =", math.log(math.e))
print("math.exp(1)             =", math.exp(1))
print("math.log(100)           =", math.log(100), " (natural log, not 2)")
print("math.log10(100)         =", math.log10(100))
```
<!-- out:014-09 -->
```text
n=        1: (1 + 1/n)**n = 2.00000000
n=        2: (1 + 1/n)**n = 2.25000000
n=       10: (1 + 1/n)**n = 2.59374246
n=      100: (1 + 1/n)**n = 2.70481383
n=   10,000: (1 + 1/n)**n = 2.71814593
n=1,000,000: (1 + 1/n)**n = 2.71828047
math.e                  = 2.718281828459045
math.log(math.e)        = 1.0
math.exp(1)             = 2.718281828459045
math.log(100)           = 4.605170185988092  (natural log, not 2)
math.log10(100)         = 2.0
```

- The loop evaluates `(1 + 1/n)**n` for growing n. Python allows underscores inside a number for readability: `10_000` is ten thousand. The format `:>9,` right-aligns n in nine characters with commas; `:.8f` shows eight digits after the point.
- By hand for the first two: n=1 gives `(1+1)^1 = 2`. n=2 gives `(1.5)^2 = 2.25`.
- The values rise: 2, 2.25, 2.5937, 2.7048, 2.71815, 2.718280. These sampled values get closer to `math.e`, 2.718281828…. Their successive increments do not all shrink: the first is `2.25-2 = 0.25`, the next is `2.59374246-2.25 = 0.34374246`. A limiting value requires arbitrarily close approach as n grows without bound. This finite table illustrates that idea; it does not prove convergence.
- `math.log(math.e)` is 1.0: the exponent that e needs to become e is 1. `math.exp(1)` is e to the power 1, which is e.
- `math.log(100)` is about 4.605, because `math.log` is the *natural* logarithm: `e^4.605 ≈ 100`. `math.log10(100)` is 2.0.

**Why a researcher cares.** In classification with cross-entropy, a model's scores become probabilities and the loss is the negative natural logarithm of the probability given to the correct answer. For `0<p≤1`, `ln(p)` is the exponent that e needs to produce p. The loss `L=-ln(p)` is its nonnegative magnitude, so `p=e^(-L)`. For example, `p=e^(-2)` gives `ln(p)=-2` and `L=2`. The main tutorial builds this slowly in [Math 1D, unit L.13, "The logarithm asks 'which exponent?'"](../../../tutorial/00_math_foundations_1d_exponents_and_logarithms.md#log) and uses it in [chapter 16, section 16.4](../../../tutorial/16_probability_and_information_theory.md#164-maximum-likelihood-why-cross-entropy-is-the-objective). Two errors in real work come straight from this section: reading a loss reported in nats as if it were in bits (they differ by the factor `ln 2 ≈ 0.693`), and calling `log` on a probability that has become exactly zero.

**Notation for the next section.** Recall absolute value from lesson 003 and the square-root steps in lesson 013. Read `|u|` as "the absolute value of u": its distance from zero. It equals u for u≥0 and -u for u<0. For u=-3, `|u|=-(-3)=3`, so `u²=|u|²=9`.

## Derive the logarithm laws

Let u and v be positive and put `r=log_b(u)`, `s=log_b(v)`. Then u=b^r and v=b^s. Multiplying gives `uv=b^(r+s)`, so:

```text
log_b(uv) = log_b(u) + log_b(v).
log_b(u/v) = log_b(u) - log_b(v).
log_b(u^t) = t log_b(u), for real t and u>0.
```

The second follows by subtracting exponents; the third by multiplying exponents. State the positive-input restrictions before using them. In particular, `log_b(u²)=2log_b(u)` requires u>0 as written. For nonzero real u, the correct broader form is `log_b(u²)=2log_b(|u|)`.

There is no matching sum rule: `log_b(u+v)` generally differs from `log_b(u)+log_b(v)`. At base two with u=v=2, the first is `log_2(4)=2`, while the second is `1+1=2`; that example accidentally agrees. Choose u=v=1 instead: the first is one and the second zero. A good test must distinguish the proposed rule, not merely run without an error.

The **change-of-base formula** lets any other valid base a compute the same logarithm. If y=b^x, applying `log_a` gives `log_a(y)=x log_a(b)`. Since b≠1, the divisor is nonzero:

```text
log_b(y) = log_a(y)/log_a(b) = ln(y)/ln(b).
```

In particular, the sign of ln(b) is positive for b>1 and negative for 0<b<1. This matters when solving inequalities by division.

### Step by step: the three logarithm laws, the missing fourth, and change of base

Every law in this section is an exponent law of the first section, read through the definition "a logarithm is an exponent." This part proves each law slowly, uses the laws to compute logarithms by hand, shows the law that does not exist, and derives change of base.

#### The product law

**Say it aloud.** Read `log_b(uv) = log_b(u) + log_b(v)` as "log base b of u times v equals log base b of u plus log base b of v." By meaning: "the log of a product is the sum of the logs." Say why in one breath: "to multiply two powers of b, add their exponents; logs are those exponents."

How not to say it: not "the log of a sum," and not "the product of the logs." The product is *inside* the logarithm on the left; the sum is *outside* on the right.

**How to think about it.** Ask in order.

1. *What are the objects?* u and v are positive numbers. `log_b(u)` and `log_b(v)` are exponents. The law is a statement about exponents.
2. *What does the law trade?* A multiplication of values for an addition of exponents. Addition is the easier operation, for people and, as the later sections show, for floats.
3. *What hypotheses are needed?* u>0, v>0, b>0, b≠1. Each logarithm in the statement must exist.
4. *What is the smallest example?* `log_2(2·2) = log_2(4) = 2` and `log_2(2)+log_2(2) = 1+1 = 2`.
5. *What is it not saying?* Nothing about `log_b(u+v)`. See "the missing law" below.

**By hand, every step.** First with numbers, base 2, u=8 and v=4.

1. `log_2(8) = 3`, because `2^3=8`.
2. `log_2(4) = 2`, because `2^2=4`.
3. Left side: `8·4 = 32`, and `log_2(32) = 5`, because `2^5=32`.
4. Right side: `3+2 = 5`. The sides agree.
5. Why they agree: `8·4 = 2^3·2^2 = 2^(3+2) = 2^5`. The exponents were added.

Now the proof. *To show:* for u>0, v>0 and an allowed base b, `log_b(uv) = log_b(u)+log_b(v)`.

1. Name the two exponents: `r = log_b(u)` and `s = log_b(v)`. They exist because u and v are positive. This is where the hypothesis is used.
2. Rewrite each by the definition: `u = b^r` and `v = b^s`.
3. Multiply: `uv = b^r·b^s`.
4. Apply the exponent law `b^r·b^s = b^(r+s)`: `uv = b^(r+s)`.
5. Read step 4 through the definition: the exponent that b needs to become `uv` is `r+s`. So `log_b(uv) = r+s`.
6. Substitute the names back: `log_b(uv) = log_b(u)+log_b(v)`.

#### The quotient law and the power law

**Say it aloud.** `log_b(u/v) = log_b(u) - log_b(v)`: "the log of a quotient is the difference of the logs." `log_b(u^t) = t·log_b(u)`: "the log of a power is the exponent times the log." The second is the law that "brings the exponent down in front."

**By hand, every step.** Quotient law. Numbers first: `log_2(8/4) = log_2(2) = 1` and `3-2 = 1`. Proof, with r and s as before:

1. `u/v = b^r/b^s`.
2. Dividing by `b^s` is multiplying by `1/b^s`, and `1/b^s = b^(-s)` for every real s (Idea 2 of the first section, item 3, derived from the law `b^(u+v)=b^u·b^v`). So `b^r/b^s = b^r·b^(-s) = b^(r+(-s)) = b^(r-s)`, by the same law. (Lesson 006 proved this rule for whole-number exponents only; r and s here can be any real numbers.)
3. So `log_b(u/v) = r-s = log_b(u)-log_b(v)`.

A special case worth memorising: with u=1, `log_b(1/v) = log_b(1)-log_b(v) = 0-log_b(v) = -log_b(v)`. The log of a reciprocal is the negative of the log. For example `log_2(1/8) = -3`.

Power law. Numbers first: `log_2(8^3) = log_2(512) = 9`, because `2^9=512`; and `3·log_2(8) = 3·3 = 9`. Proof, for u>0 and any real t:

1. `u = b^r` with `r = log_b(u)`.
2. Raise both sides to the power t: `u^t = (b^r)^t`.
3. Exponent law for a power of a power: `(b^r)^t = b^(rt)`.
4. So `log_b(u^t) = rt = t·log_b(u)`.

The hypothesis u>0 matters in step 1. For u=-3, `log_b(u)` does not exist, yet `u²=9` is positive and `log_b(u²)` does exist. So `log_b(u²) = 2·log_b(u)` fails for negative u: the left side is a number and the right side is undefined. The repair in the original text is `log_b(u²) = 2·log_b(|u|)`, valid for every nonzero u, because `u²=|u|²` and `|u|` is positive.

**In Python, line by line.**

<!-- run:014-10 -->
```python
import math

u, v, t = 8.0, 4.0, 3.0
print("product :", math.log2(u * v), "=", math.log2(u), "+", math.log2(v))
print("quotient:", math.log2(u / v), "=", math.log2(u), "-", math.log2(v))
print("power   :", math.log2(u ** t), "=", t, "*", math.log2(u))

print("sum rule tested at u = v = 2:", math.log2(2 + 2), "against", math.log2(2) + math.log2(2))
print("sum rule tested at u = v = 1:", math.log2(1 + 1), "against", math.log2(1) + math.log2(1))

x = -3.0
print("math.log(x**2)        =", math.log(x**2))
print("2 * math.log(abs(x))  =", 2 * math.log(abs(x)))
try:
    2 * math.log(x)
except ValueError as e:
    print("2 * math.log(x):", type(e).__name__, e)
```
<!-- out:014-10 -->
```text
product : 5.0 = 3.0 + 2.0
quotient: 1.0 = 3.0 - 2.0
power   : 9.0 = 3.0 * 3.0
sum rule tested at u = v = 2: 2.0 against 2.0
sum rule tested at u = v = 1: 1.0 against 0.0
math.log(x**2)        = 2.1972245773362196
2 * math.log(abs(x))  = 2.1972245773362196
2 * math.log(x): ValueError math domain error
```

- `u, v, t = 8.0, 4.0, 3.0` binds three names. The first three `print` lines evaluate the left side of each law and then the pieces of the right side: `5.0 = 3.0 + 2.0`, `1.0 = 3.0 - 2.0`, `9.0 = 3.0 * 3.0`.
- The next two lines test the *false* rule `log(u+v) = log(u)+log(v)`. At u=v=2 it gives 2.0 against 2.0: it appears to hold. At u=v=1 it gives 1.0 against 0.0: it fails. This is the original text's warning that a test "must distinguish the proposed rule."
- `x = -3.0`. `math.log(x**2)` is `ln 9`, about 2.197. `2 * math.log(abs(x))` is `2·ln 3`, the same number. `2 * math.log(x)` raises `ValueError: math domain error`.

#### The missing law

**Common mistake.** Writing `log(u+v) = log(u)+log(v)`. There is no general rule that splits the logarithm of a sum into the sum of the logarithms. The correct right-hand side for `log(u)+log(v)` is `log(uv)`.

By hand with base 10, u=v=10: `log_10(10+10) = log_10(20) ≈ 1.301`, while `log_10(10)+log_10(10) = 1+1 = 2 = log_10(100)`. The false rule would claim `20 = 100`. Why did u=v=2 seem to work in the run above? Because `2+2 = 2·2`: for that one pair the sum happens to equal the product. How to notice: test a claimed law at an input pair where the sum and the product differ, such as 1 and 1, or 10 and 10. The repair: when a sum sits inside a logarithm, leave it there. (Machine learning needs exactly this quantity, the log of a sum of exponentials, so often that it has its own name and its own stable formula. It appears in the section on products and sums below.)

Two more false relatives: `log(u)·log(v)` is not `log(uv)`, and `log(u)/log(v)` is not `log(u/v)`. With base 2, u=8, v=4: `log(u)·log(v) = 3·2 = 6` but `log(uv) = 5`. And `log(u)/log(v) = 3/2`, but `log(u/v) = 1`. The quotient of two logs does have a meaning, shown next: it changes the base.

#### Computing logarithms by hand

With the three laws and two memorised values, most logarithms can be estimated without a machine. Memorise `log_10(2) ≈ 0.3010` and `log_10(3) ≈ 0.4771`. Also `log_10(10)=1`.

**By hand, every step.**

1. `log_10(6)`: `6=2·3`. Product law: `0.3010+0.4771 = 0.7781`.
2. `log_10(5)`: `5=10/2`. Quotient law: `1-0.3010 = 0.6990`.
3. `log_10(8)`: `8=2^3`. Power law: `3·0.3010 = 0.9030`.
4. `log_10(1.5)`: `1.5=3/2`. Quotient law: `0.4771-0.3010 = 0.1761`.
5. `log_10(0.5)`: `0.5=1/2`. Reciprocal: `-0.3010`.
6. `log_10(2000)`: `2000 = 2·10^3`. Product and power laws: `0.3010+3 = 3.3010`.
7. Check item 1 by a different route: `10^0.7781` should be near 6. Since `10^0.7781 = 10^0.3010·10^0.4771 ≈ 2·3 = 6`, it is.

<!-- run:014-11 -->
```python
import math

log10_2, log10_3 = 0.3010, 0.4771      # two values worth memorising
table = {
    "log10(6)  = log10(2) + log10(3)": (log10_2 + log10_3, 6),
    "log10(5)  = 1 - log10(2)":        (1 - log10_2, 5),
    "log10(8)  = 3 * log10(2)":        (3 * log10_2, 8),
    "log10(1.5) = log10(3) - log10(2)": (log10_3 - log10_2, 1.5),
    "log10(0.5) = -log10(2)":          (-log10_2, 0.5),
}
for label, (by_hand, y) in table.items():
    print(f"{label:34s} by hand {by_hand:8.4f}   math.log10 {math.log10(y):8.4f}")
print(f"ln(2)  = 2.3026 * log10(2) = {2.3026 * log10_2:.4f}   math.log {math.log(2):.4f}")
```
<!-- out:014-11 -->
```text
log10(6)  = log10(2) + log10(3)    by hand   0.7781   math.log10   0.7782
log10(5)  = 1 - log10(2)           by hand   0.6990   math.log10   0.6990
log10(8)  = 3 * log10(2)           by hand   0.9030   math.log10   0.9031
log10(1.5) = log10(3) - log10(2)   by hand   0.1761   math.log10   0.1761
log10(0.5) = -log10(2)             by hand  -0.3010   math.log10  -0.3010
ln(2)  = 2.3026 * log10(2) = 0.6931   math.log 0.6931
```

- `table = {...}` is a **dictionary**: a collection of pairs, each a **key** (here a text label) and a **value** (here a pair of numbers: the hand estimate and the number whose logarithm is wanted).
- `for label, (by_hand, y) in table.items():` visits each key with its value and unpacks the value's two numbers into `by_hand` and `y`.
- The `print` shows the hand estimate beside `math.log10(y)`. `:34s` pads the label to 34 characters; `:8.4f` shows four digits after the point.
- The last line converts a base-10 logarithm to a natural logarithm by multiplying by 2.3026, an approximation to `ln 10` rounded to four decimal places. That step is the change-of-base formula, derived next.

Every hand value agrees with the library to within 0.0001. The small differences in the last digit (0.7781 against 0.7782) come from the memorised values being rounded to four places.

**Picture.** Look first at the ruler at the bottom: the numbers 1 to 10 are not evenly spaced. Each number v is drawn at the distance `log_10(v)` from the mark for 1, so the gap from 1 to 2 is as long as the gap from 2 to 4, and as long as the gap from 4 to 8. Now the arrows. The solid blue arrow runs from 1 to 2; its length is `log_10(2)≈0.301`. The dashed red arrow has the length `log_10(3)≈0.477` and is laid down starting where the blue one ends. Together they end at the mark for 6. The long green arrow above shows the total, `log_10(6)≈0.778`. Conclude: adding two lengths on this ruler multiplies the two numbers. This is the product law as a picture, and it is how a slide rule multiplied numbers before electronic calculators.

![A ruler on which the numbers 1 to 10 are placed at distances equal to their base ten logarithms, with an arrow of length log 2 followed by a dashed arrow of length log 3 ending at the mark for 6, and a longer arrow above them labelled log 6 approximately 0.778, the sum of 0.301 and 0.477](../../figures/014_log_ruler.png)

#### Change of base

**Say it aloud.** Read `log_b(y) = ln(y)/ln(b)` as "log base b of y equals natural log of y over natural log of b." By meaning: "to get a logarithm in a base your tool does not have, take the logs of the argument and of the base in a base it does have, and divide."

**How to think about it.** Logarithms in two different bases measure the same thing in different units, like a length in metres and in feet. The conversion factor is a constant that depends only on the two bases, not on y. `log_2(y) = ln(y)/ln(2) ≈ ln(y)/0.6931 ≈ 1.4427·ln(y)`. So any logarithm is a constant multiple of any other. Changing between bases above 1 multiplies all values by a positive constant. It rescales the vertical axis and preserves the locations of minima and maxima. Changing from a base above 1 to one between 0 and 1 multiplies by a negative constant, which reflects the graph vertically and exchanges minima with maxima. For example, `log_(1/2)(y) = -log_2(y)`. With `y=x²+1`, the base-2 curve has its minimum zero at x=0; the base-1/2 curve has its maximum zero there.

**By hand, every step.** The derivation, for allowed bases a and b and y>0.

1. Name the unknown: `x = log_b(y)`.
2. By the definition: `b^x = y`.
3. Apply `log_a` to both sides. Equal positive numbers have equal logarithms: `log_a(b^x) = log_a(y)`.
4. Power law on the left: `x·log_a(b) = log_a(y)`.
5. Divide both sides by `log_a(b)`. This is allowed because `log_a(b)≠0`: the only number with logarithm zero is 1, and b≠1. This is where the hypothesis b≠1 is used.
6. `x = log_a(y)/log_a(b)`. With a=e: `log_b(y) = ln(y)/ln(b)`.

With numbers: `log_2(10) = ln(10)/ln(2) ≈ 2.302585/0.693147`. Divide: `0.693147·3 = 2.079441`; the remainder is `2.302585-2.079441 = 0.223144`; `0.223144/0.693147 ≈ 0.3219`. So `log_2(10) ≈ 3.3219`. Check by a different route, with base-10 logs: `log_10(10)/log_10(2) ≈ 1/0.3010 ≈ 3.322`. The same.

The sign remark at the end of the original section: `ln(b)` is positive when b>1, because the exponent that e needs to reach a number above 1 is positive. It is negative when 0<b<1. For example `ln(1/2) = -ln(2) ≈ -0.693`. Dividing an *inequality* by `ln(b)` therefore reverses its direction when 0<b<1. The threshold section uses this.

**In Python, line by line.**

<!-- run:014-12 -->
```python
import math

print("ln 10          =", math.log(10))
print("ln 2           =", math.log(2))
print("ln 10 / ln 2   =", math.log(10) / math.log(2))
print("math.log2(10)  =", math.log2(10))
print("log10(10)/log10(2) =", math.log10(10) / math.log10(2))
print("check: 2 ** 3.321928094887362 =", 2 ** 3.321928094887362)
print("math.log(125, 5) =", math.log(125, 5))
print("math.log(8, 2)   =", math.log(8, 2))
```
<!-- out:014-12 -->
```text
ln 10          = 2.302585092994046
ln 2           = 0.6931471805599453
ln 10 / ln 2   = 3.3219280948873626
math.log2(10)  = 3.321928094887362
log10(10)/log10(2) = 3.321928094887362
check: 2 ** 3.321928094887362 = 9.999999999999998
math.log(125, 5) = 3.0000000000000004
math.log(8, 2)   = 3.0
```

- `math.log(10)` and `math.log(2)` are the natural logarithms, about 2.302585 and 0.693147: the two numbers used in the hand division.
- `math.log(10) / math.log(2)` is the change-of-base formula. It prints `3.3219280948873626`. `math.log2(10)` prints `3.321928094887362`. The two differ in the 17th significant digit, the 16th digit after the point (the first has a final `6` that the second does not). Both are floats near the true value; neither is exact.
- `2 ** 3.321928094887362` prints `9.999999999999998`, not 10: undoing a rounded logarithm gives a neighbour of the original number.
- `math.log(125, 5)` uses the two-argument form of `math.log`, which the documentation says is calculated as `log(x)/log(base)`. Since `5^3=125`, the exact answer is 3. The float answer is `3.0000000000000004`. `math.log(8, 2)` happens to give exactly `3.0`.

That stray `4` in the 16th decimal place looks harmless. The threshold section shows it producing a wrong whole-number answer.

**Why a researcher cares.** The product law is the reason every language model works with **log-probabilities**: the probability of a sentence is a product of one probability per token, and its logarithm is a sum (main tutorial: [Math 1D, unit L.14](../../../tutorial/00_math_foundations_1d_exponents_and_logarithms.md#log-rules) and [unit L.15](../../../tutorial/00_math_foundations_1d_exponents_and_logarithms.md#change-base)). The quotient law turns a ratio of probabilities into a difference of log-probabilities, which is how two models are compared on the same text. A **temperature** is a positive parameter T used to adjust a probability distribution. Raise each positive probability to `1/T`, then divide by the sum of these powered values so that they add to 1 again. For `(4/5, 1/5)` and T=2, the square roots have ratio 2:1; normalising gives `(2/3, 1/3)`. For the softmax scores defined below, write `p_i=e^(z_i)/S`, where S is the sum of the exponentials. Then `p_i^(1/T)=e^(z_i/T)/S^(1/T)`. The common divisor cancels when these values are divided by their sum. Thus temperature is equivalent to dividing every score by T before softmax. Change of base is the bits-to-nats conversion: a loss of 1.0 nat is `1/ln 2 ≈ 1.4427` bits, treated in [Math 1D, unit L.18](../../../tutorial/00_math_foundations_1d_exponents_and_logarithms.md#nats-bits). A researcher who applies the non-existent sum law, or compares a loss in nats with one in bits, reports a wrong number without any error message.

## Solve equations while tracking the logarithm's domain

A function is **one-to-one**, or **injective**, when distinct inputs have distinct outputs. Equivalently, equal outputs imply equal inputs. A strictly increasing or strictly decreasing function has this property. For b>1, `log_b` increases: larger positive arguments must come from larger exponents under the increasing function `b^x`. For 0<b<1, `log_b` decreases because the exponential reverses that order. In particular, applying ln to an inequality between positive arguments preserves its direction.

Solve `3^(2x-1)=27`. Since 27=3³ and the exponential function is one-to-one, `2x-1=3`, giving x=2. This is exact and needs no decimal approximation.

Solve `log_2(x-1)=3`. First require x-1>0, so x>1. Convert to the exponential equation `x-1=2³=8`, giving x=9, which is allowed.

Solve `ln(x)+ln(x-1)=ln(6)`. Original domain requires x>1. The product law gives `ln[x(x-1)]=ln(6)`, so `x(x-1)=6` by injectivity of ln. Then `x²-x-6=(x-3)(x+2)=0`, candidates three and negative two. Only three is in the original domain. The product at negative two is positive, but each original log argument is negative; combining the logs cannot legalize that excluded input.

If you divide an equation by `ln(b)`, first ensure b≠1. Algebra with symbols needs the same restrictions as numeric arithmetic.

### Step by step: solving exponential and logarithmic equations without losing or inventing solutions

**Say it aloud.** Read "one-to-one" as: "different inputs always give different outputs." The other word for it, **injective**, is said "in-JEK-tiv." Read `3^(2x-1)=27` as "three to the power of the quantity two x minus one, equals twenty-seven"; the whole expression `2x-1` is the exponent. Read `log_2(x-1)=3` as "log base two of the quantity x minus one equals three." Read `ln(x)+ln(x-1)=ln(6)` as "natural log of x, plus natural log of the quantity x minus one, equals natural log of six." Without "the quantity," the middle part sounds like `ln(x)-1`.

How not to say it: do not say "cancel the logs" or "cancel the threes." Nothing is cancelled. Say what is used: "the function is one-to-one, so equal outputs come from equal inputs."

**How to think about it.** Ask in order, for every equation of this kind.

1. *What is the domain?* Before any algebra, write down what x must satisfy for every logarithm in the original equation to exist: each argument must be positive. Exponential expressions with a positive base place no restriction on x.
2. *Which tool removes the function?* If both sides are powers of the same base, use that the exponential is one-to-one: `b^u=b^v` gives u=v. If one side is a logarithm, use the definition: `log_b(u)=c` gives `u=b^c`. If both sides are logarithms with the same base, use that the logarithm is one-to-one: `log_b(u)=log_b(v)` gives u=v.
3. *Why is that allowed?* A strictly increasing function cannot give the same output for two different inputs: if u<v then the outputs are in the same strict order, so they differ. The same holds for strictly decreasing functions. `b^x` and `log_b` are **strictly monotonic** for every allowed base: strictly increasing everywhere (base above 1) or strictly decreasing everywhere (base between 0 and 1). So both are one-to-one.
4. *Did a step enlarge the domain?* The product law `ln(u)+ln(v)=ln(uv)` is the dangerous one. The left side needs u>0 *and* v>0. The right side needs only uv>0, which is also true when both are negative. So combining logs can let in candidates that the original equation forbids.
5. *Does each candidate satisfy the original equation?* Check every candidate against the domain written in step 1, and by substitution.

**By hand, every step.** Equation 1: `3^(2x-1)=27`.

1. Domain: none needed. `3^(anything real)` exists.
2. Write the right side as a power of 3: `27 = 3·3·3 = 3^3`.
3. The equation is `3^(2x-1) = 3^3`.
4. The function `3^u` is one-to-one, so the exponents are equal: `2x-1 = 3`.
5. Add 1 to both sides: `2x = 4`.
6. Divide both sides by 2: `x = 2`.
7. Check: `2·2-1 = 3` and `3^3 = 27`.

Equation 2: `log_2(x-1)=3`.

1. Domain: the argument must be positive, `x-1>0`, so x>1.
2. Rewrite by the definition of the logarithm: `x-1 = 2^3`.
3. Compute: `2^3 = 8`. So `x-1 = 8`.
4. Add 1: `x = 9`.
5. Domain check: 9>1. Allowed.
6. Check by substitution: `log_2(9-1) = log_2(8) = 3`.

Equation 3: `ln(x)+ln(x-1)=ln(6)`.

1. Domain: `ln(x)` needs x>0. `ln(x-1)` needs x>1. Both together: x>1.
2. Product law on the left (valid on the domain, where both arguments are positive): `ln(x(x-1)) = ln(6)`.
3. The natural logarithm is one-to-one: `x(x-1) = 6`.
4. Expand: `x² - x = 6`.
5. Subtract 6: `x² - x - 6 = 0`.
6. Factor (lesson 013): two numbers with product -6 and sum -1 are -3 and 2. `(x-3)(x+2) = 0`.
7. Zero-product property: x=3 or x=-2.
8. Domain check: 3>1, allowed. -2 is not greater than 1, rejected.
9. Check the survivor by substitution: `ln(3)+ln(2) = ln(3·2) = ln(6)`. True.
10. Look at why -2 appeared: `(-2)(-2-1) = (-2)(-3) = 6`, so -2 does solve the equation of step 3. But in the original equation it would need `ln(-2)` and `ln(-3)`, which do not exist. The candidate was created at step 2, when two logarithms were merged into one whose argument can be positive for negative x.

A candidate produced by correct algebra that fails the original equation is called an **extraneous solution**. It is not an error in the algebra; it is the reason the domain is written down first.

The last sentence of the original section, "If you divide an equation by `ln(b)`, first ensure b≠1": `ln(1)=0`, so dividing by `ln(b)` with b=1 is dividing by zero. Example: `1^x=1` leads to `x·ln(1)=ln(1)`, that is `x·0=0`, true for every x. Dividing by `ln(1)` would wrongly "give" x=1.

**In Python, line by line.**

<!-- run:014-13 -->
```python
import math

for x in (3, -2):
    print("candidate x =", x, " x*(x-1) =", x * (x - 1))
    try:
        left = math.log(x) + math.log(x - 1)
        print("   ln(x) + ln(x-1) =", left, "  ln(6) =", math.log(6))
    except ValueError as e:
        print("   ln(x) + ln(x-1):", type(e).__name__, e)

print("3 ** (2*2 - 1) =", 3 ** (2*2 - 1))
print("math.log2(9 - 1) =", math.log2(9 - 1))
```
<!-- out:014-13 -->
```text
candidate x = 3  x*(x-1) = 6
   ln(x) + ln(x-1) = 1.791759469228055   ln(6) = 1.791759469228055
candidate x = -2  x*(x-1) = 6
   ln(x) + ln(x-1): ValueError math domain error
3 ** (2*2 - 1) = 27
math.log2(9 - 1) = 3.0
```

- The loop tests both candidates of equation 3. For each it first prints `x*(x-1)`, the merged equation's left side. It is 6 for both candidates: the merged equation cannot tell them apart.
- Inside `try:`, `left = math.log(x) + math.log(x - 1)` evaluates the *original* left side. For x=3 it prints about 1.7918, equal to `math.log(6)`. For x=-2 the first `math.log` raises `ValueError`, the `except` block runs, and `math domain error` is printed.
- The last two lines check equations 1 and 2 by substitution: `3 ** (2*2 - 1)` is 27 and `math.log2(9 - 1)` is 3.0.

**Common mistake.** Reporting both candidates of equation 3, "x=3 or x=-2." The run above shows the symptom in a program: the merged form accepts -2, the original form raises an error. How to notice: substitute into the *original* equation, never only into a transformed one. The repair: write the domain as the first line of the solution and test candidates against it as the last line.

The opposite mistake loses a solution: solving `ln(x²)=ln(9)` by rewriting the left side as `2·ln(x)`. That rewrite assumes x>0 and finds only x=3. The original equation allows any nonzero x, and x=-3 is also a solution: `(-3)²=9`. Here the power law *shrank* the domain. The repair is the absolute value: `ln(x²)=2·ln(|x|)`, valid for every nonzero x. Then, step by step: `2·ln(|x|) = ln(9)`; write `9 = 3²` and use the power law, `ln(9) = 2·ln(3)`; so `2·ln(|x|) = 2·ln(3)`; divide both sides by 2: `ln(|x|) = ln(3)`; ln is one-to-one, so `|x| = 3`; so x=3 or x=-3.

**Why a researcher cares.** Derivations in papers apply these moves constantly: "take logs of both sides," "exponentiate both sides," "combine the logs." Each is valid only on a domain, and the domain is usually left unstated. In code the domain shows up as a crash or, worse, as `nan` ("not a number"), which NumPy returns for the logarithm of a negative number and which then spreads through every later calculation. The main tutorial's unit on this is [Math 1D, unit L.17, "Logs below one, at zero and of negative numbers"](../../../tutorial/00_math_foundations_1d_exponents_and_logarithms.md#log-domain). The habit to take from this section is to ask, of any step that removes or merges a logarithm, "did the set of allowed inputs change?"

## Thresholds and whole-step rounding

Suppose exact hypothetical counts follow `N_k=100·2^k` for nonnegative integer k. When do they first reach at least 1000?

```text
2^k ≥ 10
k ≥ log_2(10) ≈ 3.321928.
```

The first integer k meeting the threshold is four. Check both neighboring counts: k=3 gives 800, below the threshold; k=4 gives 1600, above it. The **ceiling** of a real number is the least integer greater than or equal to it. Threshold problems over integer steps often require a ceiling, followed by direct verification at the neighboring steps, especially with approximate logarithms.

For decay, direction changes. With `N_k=64(1/2)^k`, reaching at most eight requires `(1/2)^k≤1/8`, giving `k≥3`. Applying ln and dividing by the negative `ln(1/2)` reverses the inequality. Simply reusing an increasing-base inequality rule would give the wrong direction.

### Step by step: thresholds, ceilings, and the direction of an inequality

**Say it aloud.** Read `2^k ≥ 10` as "two to the k is at least ten." Read `k ≥ log_2(10)` as "k is at least log base two of ten." Read `⌈3.32⌉ = 4` as "the ceiling of three point three two is four": the least whole number that is not below it. Say the whole method in one sentence: "solve for the real exponent with a logarithm, round up to a whole step, then check that step and the one before it."

How not to say it: "round 3.32 to the nearest whole number." That gives 3, which is the wrong answer here: at k=3 the threshold has not been reached. A threshold needs the ceiling, not ordinary rounding.

**How to think about it.** Ask in order.

1. *What kind of object is k?* A whole number of steps: 0, 1, 2, …. The logarithm gives a real number, which usually is not whole. The answer to the question must be whole.
2. *Is the sequence growing or decaying?* Growing if the factor is above 1, decaying if it is between 0 and 1. This decides the direction of every inequality below.
3. *What does applying a logarithm do to an inequality?* A logarithm with base above 1 is strictly increasing, so it keeps the direction: if u≥v>0 then `log(u) ≥ log(v)`. `ln` has base e>1, so it keeps the direction.
4. *What does dividing by a logarithm do?* Dividing an inequality by a positive number keeps the direction; dividing by a negative number reverses it (lesson 007). `ln(b)` is positive for b>1 and negative for 0<b<1.
5. *Can the float be trusted at the boundary?* Not fully. A computed logarithm can be off in its last digit, and the ceiling of 3.0000000000000004 is 4 while the ceiling of 3 is 3. So always check the candidate step and its neighbour by direct evaluation, which uses exact whole-number arithmetic when the inputs are whole numbers.

**By hand, every step.** Growth: `N_k = 100·2^k`. Find the first whole k≥0 with `N_k ≥ 1000`.

1. Write the condition: `100·2^k ≥ 1000`.
2. Divide both sides by 100 (positive, direction kept): `2^k ≥ 10`.
3. Apply `log_2` to both sides (base 2>1, increasing, direction kept): `log_2(2^k) ≥ log_2(10)`.
4. Left side by the inverse property: `k ≥ log_2(10)`.
5. Evaluate: `log_2(10) ≈ 3.3219` (computed by hand in the laws section).
6. The whole numbers that satisfy `k ≥ 3.3219` are 4, 5, 6, …. The first is the ceiling: `⌈3.3219⌉ = 4`.
7. Check k=4 directly: `100·2^4 = 100·16 = 1600 ≥ 1000`. True.
8. Check the neighbour k=3: `100·2^3 = 100·8 = 800`. `800 ≥ 1000` is false. So 4 is the first.

Steps 7 and 8 use only whole-number multiplication. They would be a complete solution even without the logarithm: the logarithm tells you *where to look*, the direct check tells you *that it is right*.

Decay: `N_k = 64·(1/2)^k`. Find the first whole k≥0 with `N_k ≤ 8`.

1. Write the condition: `64·(1/2)^k ≤ 8`.
2. Divide both sides by 64: `(1/2)^k ≤ 8/64 = 1/8`.
3. Apply `ln` to both sides (increasing, direction kept): `ln((1/2)^k) ≤ ln(1/8)`.
4. Power law on the left: `k·ln(1/2) ≤ ln(1/8)`.
5. Evaluate the two logarithms: `ln(1/2) = -ln 2 ≈ -0.6931` and `ln(1/8) = -ln 8 = -3·ln 2 ≈ -2.0794`.
6. Divide both sides by `ln(1/2)`, which is *negative*: the direction reverses. `k ≥ ln(1/8)/ln(1/2)`.
7. Compute the quotient: `(-3·ln 2)/(-ln 2) = 3`. So `k ≥ 3`.
8. The first whole k is 3.
9. Check k=3: `64·(1/8) = 8 ≤ 8`. True. Check k=2: `64·(1/4) = 16 ≤ 8`. False.
10. Check by a different route that avoids the reversal: `(1/2)^k ≤ 1/8` is `1/2^k ≤ 1/2^3`. For positive numbers, a smaller reciprocal means a larger number: `2^k ≥ 2^3`, so `k ≥ 3`. The same.

If step 6 had kept the direction, the result would have been `k ≤ 3`, claiming that the quantity is at most 8 at steps 0, 1, 2 and 3. At k=0 the quantity is 64. The reversal is not optional.

**Picture.** Look first at the horizontal dashed red line at 1000: the threshold. The horizontal axis is the step k and the vertical axis is the count. The six blue dots are the counts at the whole steps, labelled with their values. Only the dots are data: the dotted grey curve through them shows `100·2^x` for real x and is drawn as a guide. That curve crosses the threshold at the vertical green dash-dot line, x≈3.32, which is not a whole step. The dot at k=3 (800) is below the threshold and the dot at k=4 (1600) is the first one above it. Conclude: the logarithm locates the crossing of the guide curve; the answer to the whole-step question is the first dot at or beyond that crossing, the ceiling.

![Counts 100, 200, 400, 800, 1600, 3200 at whole steps 0 to 5 as dots on a dotted exponential guide curve, a dashed horizontal threshold at 1000, and a vertical dash-dot line at about 3.32 where the guide curve crosses it; the dot at step 3 is below the threshold and the dot at step 4 is above](../../figures/014_threshold.png)

**In Python, line by line.** For positive `start` and `target` and `factor>1`, estimate with a logarithm, take the ceiling, then repair the answer by direct checks. This example assumes that the ratio and the powers used in the checks stay within the numeric range. A target of zero is outside this contract: it is already reached at k=0, but `ln(0/start)` is undefined. Supporting that case would require a check before taking the logarithm.

<!-- run:014-14 -->
```python
import math


def first_step_at_least(start, factor, target):
    """Find k >= 0 for positive start/target and factor > 1; keep arithmetic in range."""
    estimate = math.log(target / start) / math.log(factor)
    k = max(0, math.ceil(estimate))
    while k > 0 and start * factor**(k - 1) >= target:    # step back if the float log overshot
        k = k - 1
    while start * factor**k < target:                      # step forward if it undershot
        k = k + 1
    return estimate, k


for start, factor, target in [(100, 2, 1000), (80, 2, 600), (1, 5, 125), (1, 10, 1000)]:
    estimate, k = first_step_at_least(start, factor, target)
    print(f"{start}*{factor}**k >= {target}: log estimate {estimate!r}, ceil {math.ceil(estimate)}, answer k={k}, "
          f"values {start * factor**(k - 1)} then {start * factor**k}")
```
<!-- out:014-14 -->
```text
100*2**k >= 1000: log estimate 3.3219280948873626, ceil 4, answer k=4, values 800 then 1600
80*2**k >= 600: log estimate 2.9068905956085187, ceil 3, answer k=3, values 320 then 640
1*5**k >= 125: log estimate 3.0000000000000004, ceil 4, answer k=3, values 25 then 125
1*10**k >= 1000: log estimate 2.9999999999999996, ceil 3, answer k=3, values 100 then 1000
```

- `def first_step_at_least(start, factor, target):` defines a function with three inputs. The text in triple quotation marks under it is a **docstring**: a description for the reader, not executed.
- `estimate = math.log(target / start) / math.log(factor)` is the hand solution: `k ≥ ln(target/start)/ln(factor)`, a change of base.
- `k = max(0, math.ceil(estimate))` takes the ceiling, and uses 0 if the estimate is negative (the target is already met at the start).
- The first `while` loop repeats its indented line as long as its condition is true. It moves k down while the step before k already meets the target. This repairs an estimate that came out slightly too large.
- The second `while` loop moves k up while step k does not yet meet the target. This repairs an estimate that came out slightly too small.
- `return estimate, k` hands back both numbers.
- In the `print`, `{estimate!r}` uses `repr`: a short decimal representation that converts back to the same float. It does not show the full exact decimal expansion of the stored value.

Read the four lines. The first is the lesson's example: estimate 3.32…, ceiling 4, answer 4, values 800 then 1600. The second is exercise 6 of the original set: estimate 2.9069, answer 3, values 320 then 640. The third is the important one: `5^k ≥ 125`. The true answer is 3, because `5^3=125`. The float estimate is `3.0000000000000004`, its ceiling is **4**, and only the step-back loop returns the correct k=3. In the fourth, the estimate is `2.9999999999999996`, whose ceiling is 3, correct by luck. This is the original text's sentence, "followed by direct verification at the neighboring steps, especially with approximate logarithms," as a program.

The decay example, with the reversal:

<!-- run:014-15 -->
```python
import math

print("ln(1/2) =", math.log(1/2))
print("ln(1/8) =", math.log(1/8))
print("ln(1/8) / ln(1/2) =", math.log(1/8) / math.log(1/2))
for k in range(0, 6):
    value = 64 * (1/2)**k
    print(k, value, value <= 8)
```
<!-- out:014-15 -->
```text
ln(1/2) = -0.6931471805599453
ln(1/8) = -2.0794415416798357
ln(1/8) / ln(1/2) = 3.0
0 64.0 False
1 32.0 False
2 16.0 False
3 8.0 True
4 4.0 True
5 2.0 True
```

- The first two lines print the two negative logarithms from hand step 5. The third prints their quotient, 3.0: a negative number divided by a negative number is positive.
- The loop evaluates `64·(1/2)^k` for k from 0 to 5 and prints whether it is at most 8. The answer is `False` for k=0, 1, 2 and `True` from k=3 on. So the solution set is `k ≥ 3`, as the reversed inequality says.

**Common mistake.** Three slips, each producing a specific wrong answer for the growth example. Rounding to the nearest whole number: `round(3.32) = 3`, and 800 is below the threshold. Taking the floor (lesson 003: the greatest whole number not above the value, `math.floor` in Python): also 3. Trusting the ceiling of a float logarithm with no check: `math.ceil(math.log(125, 5))` is 4 in the run above, although `5^3 = 125` meets the target at step 3. How to notice: evaluate the sequence at the reported step and at the step before it. The repair is those two evaluations, every time.

For decay, the slip is keeping the inequality's direction after dividing by a negative logarithm, giving `k ≤ 3`. How to notice: test k=0.

**Why a researcher cares.** "How many steps until…" is a threshold question, and training is full of them. How many doublings of the data until the loss target is reached, if each doubling removes a fixed fraction? After how many steps has a decaying learning rate fallen below a floor? How many steps does an exponential moving average need to forget its starting value? The Adam optimiser's averages in [chapter 18, section 18.3](../../../tutorial/18_optimization_deep_dive.md#183-deriving-the-optimizers-block-c) weight a gradient from k steps ago by a factor `β^k`; Problem 6 in the extra practice below finds how many steps make that weight fall to 1%. The off-by-one that a float logarithm can cause is the same off-by-one that makes a schedule end one step early or a buffer one slot short.

## Logs carry multiplicative relationships into additive ones

If two positive dimensionless values differ by a factor of one thousand, their base-ten logs differ by three. A logarithmic axis shows multiplicative ratios through equal spacing. It compresses a wide range, but a straight line on transformed axes must be interpreted using the transformation.

Physical logarithms require a dimensionless argument. Rather than `ln(time)` with an unexplained unit, write `ln(t/t₀)` for positive times t and a stated reference time t₀ in the same units. Their ratio is dimensionless. Changing seconds to milliseconds changes both together and leaves the ratio unchanged.

Later probability and information theory will use logs of positive probabilities and ratios. These transform products into sums and describe multiplicative relationships. The mathematical domains remain in force; those later lessons will explicitly teach any limits used at zero.

### Step by step: why machine learning does its arithmetic in logarithms

The original section is three short paragraphs. They carry more of machine learning than any other part of this lesson, so this part is long. It has eight ideas: factors become differences; logarithmic axes; arguments without units; products of probabilities become sums of logs; softmax and cross-entropy computed by hand; the stable way to compute them; perplexity; and learning-rate schedules read on logarithmic axes. Four machine-learning terms are needed before their own lessons arrive; each is defined here at first use with one small example.

#### Idea 1: a factor becomes a difference

**Say it aloud.** "If one value is a thousand times another, their base-ten logs differ by three." In symbols, for positive u and v: `log_10(u) - log_10(v) = log_10(u/v)`. Read it by meaning: "the difference of two logs depends only on the ratio of the two values."

**How to think about it.** This is the quotient law read from right to left. Ask: *what stays the same if both values are scaled?* The ratio, and therefore the difference of the logs. 5 and 5000 differ by a factor of 1000. So do 0.00002 and 0.02. On an ordinary scale the first pair is 4995 apart and the second 0.01998 apart. On a base-10 logarithmic scale both pairs are exactly 3 apart.

**By hand, every step.**

1. `log_10(5000) = log_10(5·1000) = log_10(5) + 3 ≈ 0.6990 + 3 = 3.6990`.
2. `log_10(5) ≈ 0.6990`.
3. Difference: `3.6990 - 0.6990 = 3`.
4. `log_10(0.02) = log_10(2·10^(-2)) ≈ 0.3010 - 2 = -1.6990`.
5. `log_10(0.00002) = log_10(2·10^(-5)) ≈ 0.3010 - 5 = -4.6990`.
6. Difference: `-1.6990 - (-4.6990) = 3`.
7. Check by the law directly: both ratios are 1000 and `log_10(1000) = 3`.

**In Python, line by line.**

<!-- run:014-16 -->
```python
import math

print("factor 1000:", math.log10(5000) - math.log10(5), " and ", math.log10(0.02) - math.log10(0.00002))
values = [1, 10, 100, 1000, 10_000]
print("values        :", values)
print("gaps          :", [values[i + 1] - values[i] for i in range(4)])
logs = [math.log10(v) for v in values]
print("log10 values  :", logs)
print("gaps of logs  :", [logs[i + 1] - logs[i] for i in range(4)])

seconds, reference = 4.0, 2.0
print("ln(4 s / 2 s)       =", math.log(seconds / reference))
print("ln(4000 ms / 2000 ms) =", math.log(4000.0 / 2000.0))
print("ln(4) and ln(4000)  =", math.log(4.0), math.log(4000.0), " (the unit changed the bare number)")
```
<!-- out:014-16 -->
```text
factor 1000: 3.0  and  3.0
values        : [1, 10, 100, 1000, 10000]
gaps          : [9, 90, 900, 9000]
log10 values  : [0.0, 1.0, 2.0, 3.0, 4.0]
gaps of logs  : [1.0, 1.0, 1.0, 1.0]
ln(4 s / 2 s)       = 0.6931471805599453
ln(4000 ms / 2000 ms) = 0.6931471805599453
ln(4) and ln(4000)  = 1.3862943611198906 8.294049640102028  (the unit changed the bare number)
```

- The first line prints the two differences from the hand steps: 3.0 and 3.0.
- `values = [1, 10, 100, 1000, 10_000]` is a **list**: an ordered collection, written in square brackets. `values[i]` is the item at position i, counted from zero.
- `[values[i + 1] - values[i] for i in range(4)]` is a **list comprehension**: it builds a new list by evaluating the expression once for each i in 0, 1, 2, 3. It gives the gaps between neighbours: 9, 90, 900, 9000. Each gap is ten times the last.
- `logs = [math.log10(v) for v in values]` takes the base-10 log of every value: 0, 1, 2, 3, 4. The gaps of the logs are all 1.0. Equal factors have become equal steps.
- The last three lines belong to Idea 3 below.

#### Idea 2: a logarithmic axis

**How to think about it.** A **logarithmic axis** places each value v at the position `log(v)`. Equal distances along it then mean equal *factors*, not equal *amounts*. Three questions to ask of any plot:

1. *Is each axis ordinary or logarithmic?* Read the tick labels. Ticks at 1, 10, 100, 1000 with equal spacing mean logarithmic.
2. *What does a straight line mean on these axes?* On ordinary axes: constant amount added per step. With a logarithmic vertical axis: constant *factor* per step, that is, an exponential `y = A·b^x` with A>0, because `log(y) = log(A·b^x) = log(A) + log(b^x)` (product law) `= log(A) + x·log(b)` (power law), a line in x with slope `log(b)`. With both axes logarithmic: a **power law** `y = A·x^p` with A>0 and x>0, because `log(y) = log(A) + log(x^p)` (product law) `= log(A) + p·log(x)` (power law), a line in `log(x)` with slope p. The condition A>0 is needed so that `log(A)` exists.
3. *What is hidden?* Zero and negative values cannot be drawn on a logarithmic axis at all, and large absolute differences look small. The original text's warning is exact: "a straight line on transformed axes must be interpreted using the transformation."

The two-panel picture in the section on multiplicative change showed the first two cases. The last picture of this part shows the third.

#### Idea 3: the argument of a logarithm has no unit

**Say it aloud.** Read `ln(t/t₀)` as "natural log of t over t naught": "the log of how many reference times fit into t."

**How to think about it.** `b^x` multiplies a pure number by itself; its output is a pure number. So the logarithm, which undoes it, takes a pure number. "The exponent that e needs to become 4 seconds" has no meaning. Dividing by a reference quantity with the same unit removes the unit. The last three lines of the run above show the practical side: `ln(4 s / 2 s)` and `ln(4000 ms / 2000 ms)` are both `ln 2 ≈ 0.6931`, because the ratio does not depend on the unit. But the bare numbers give `ln(4) ≈ 1.386` and `ln(4000) ≈ 8.294`: the same duration, two different "logarithms," depending on whether it was written in seconds or milliseconds. A physical quantity can have different numerical readings in different units. The missing piece in the bare logarithm is a reference quantity. Specify that reference and take the logarithm of the dimensionless ratio; here `4/2 = 4000/2000 = 2`.

#### Idea 4: a product of probabilities becomes a sum of logs

Two definitions first. A **probability** is a number from 0 to 1 that a model assigns to an outcome: 0 means "cannot happen," 1 means "certain," 0.5 means "as likely as not." A **token** is one piece of text that a language model reads or predicts: a word, part of a word, or a punctuation mark. A language model reads the tokens so far and assigns a probability to each possible next token. One rule of probability is needed, stated here and proved in the probability lessons: the probability that a whole sequence of tokens is produced is the *product* of the probabilities the model gave to each token in turn. If the model gives 0.5 to the first token, and then 0.2 to the second given the first, the two-token sequence has probability `0.5·0.2 = 0.1`.

**Say it aloud.** `ln(p₁·p₂·…·pₙ) = ln(p₁) + ln(p₂) + … + ln(pₙ)`: "the log of the product of the probabilities equals the sum of their logs." The logarithm of a probability is called a **log-probability**. Say: "the log-probability of a sequence is the sum of the log-probabilities of its tokens."

**How to think about it.** Ask in order.

1. *What kind of number is a log-probability?* For a positive probability `0<p≤1`, `ln(p)` is zero or negative: `ln(1)=0`, `ln(0.5)≈-0.693`, `ln(0.1)≈-2.303`, `ln(0.001)≈-6.908`. Closer to zero is more probable. A log-probability of -2.3 is *larger* (better) than one of -6.9.
2. *What happens to the product as the sequence gets longer?* Every factor is at most 1, so the product cannot increase. How much it shrinks depends on the probabilities: 400 factors of 0.999 still give about 0.6702. The fixed probability 0.1 used below gives `10^(-400)` after 400 tokens.
3. *What happens to the sum?* Each token adds its own `ln(p)` to the running sum. These increments need not be equal: probabilities `1/2, 1/4, 1/8` add `-ln 2, -2·ln 2, -3·ln 2`. With fixed p=0.1, every increment is `ln(0.1) ≈ -2.3026`. The sums in the experiment below fit comfortably in the float range.
4. *Is any information lost by using the sum?* In exact mathematics, no: the logarithm is one-to-one and increasing, so `e^(sum)` recovers the product and preserves comparisons. A float exponential can underflow, so keep the log values for comparisons. The float sums also have rounding error.
5. *What would break it?* A probability of exactly zero: `ln(0)` does not exist. A model must never assign exactly zero to something that can occur.

**By hand, every step.** Three tokens, each given probability 0.1 by the model.

1. Product: `0.1·0.1 = 0.01`; `0.01·0.1 = 0.001`. The sequence has probability `10^(-3)`.
2. One log-probability: `ln(0.1) = -ln(10) ≈ -2.3026`.
3. Sum of three: `-2.3026·3 = -6.9078`.
4. Check the product law: `ln(0.001) = ln(10^(-3)) = -3·ln(10) ≈ -6.9078`. The same.
5. Now 400 such tokens. Product: `10^(-400)`. Sum: `400·(-ln 10) ≈ 400·(-2.302585) = -921.034 ≈ -921.03`, keeping two decimals. (With the four-decimal value, `400·(-2.3026) = -921.04`: multiplying by 400 also multiplies the rounding of `ln 10`.)
6. The number `10^(-400)` has 399 zeros after the decimal point before its first nonzero digit. The number -921.03 has seven characters.

Step 6 is the practical point. Now see what a computer does with each.

**In Python, line by line.**

<!-- run:014-17 -->
```python
import math
import sys

p = 0.1                       # probability the model gives to each correct token
product = 1.0
log_sum = 0.0
first_zero = None
for n in range(1, 401):
    product = product * p
    log_sum = log_sum + math.log(p)
    if n in (1, 2, 3, 100, 300, 323, 324, 400):
        print(f"n={n:3d}  product={product!r:24}  sum of logs={log_sum:.4f}")
    if product == 0.0 and first_zero is None:
        first_zero = n
print("the product first became exactly 0.0 at n =", first_zero)
print("smallest positive normal float:", sys.float_info.min)
print("smallest positive float       :", 5e-324)
print("exp(sum of logs) for n=3      :", math.exp(3 * math.log(p)))
```
<!-- out:014-17 -->
```text
n=  1  product=0.1                       sum of logs=-2.3026
n=  2  product=0.010000000000000002      sum of logs=-4.6052
n=  3  product=0.0010000000000000002     sum of logs=-6.9078
n=100  product=1.000000000000006e-100    sum of logs=-230.2585
n=300  product=1.0000000000000168e-300   sum of logs=-690.7755
n=323  product=1e-323                    sum of logs=-743.7350
n=324  product=0.0                       sum of logs=-746.0376
n=400  product=0.0                       sum of logs=-921.0340
the product first became exactly 0.0 at n = 324
smallest positive normal float: 2.2250738585072014e-308
smallest positive float       : 5e-324
exp(sum of logs) for n=3      : 0.0010000000000000002
```

- `product = 1.0` starts a running product at 1, the number that changes nothing when multiplied. `log_sum = 0.0` starts a running sum at 0, the number that changes nothing when added.
- `first_zero = None` uses the special value `None`, meaning "nothing yet," to remember that no zero has been seen.
- The loop runs for n from 1 to 400. Each pass multiplies the product by p and adds `math.log(p)` to the sum. The two running values describe the same sequence in two ways.
- `if n in (1, 2, 3, 100, 300, 323, 324, 400):` prints a line only for those values of n. `{product!r:24}` shows its short decimal representation, padded to 24 characters. Reading that decimal as a float recovers the stored value; treating it as an exact decimal is a different calculation.
- `if product == 0.0 and first_zero is None:` records the first n at which the product is exactly zero. `is None` tests whether the name still holds `None`.
- `sys.float_info.min` is the smallest positive float that keeps full precision, about `2.2×10^(-308)`. Below it floats continue with fewer digits down to about `5×10^(-324)`. Nothing positive is smaller.

Read the output. At n=3 the product is `0.0010000000000000002`: the hand value `10^(-3)`, with float rounding in the last digit. At n=300 it is about `10^(-300)`. At n=323 it prints `1e-323`. At n=324 it is `0.0`. The float has **underflowed**: the true value `10^(-324)` is positive, but smaller than any positive float, so zero is stored. From there on the product is zero for ever, and all information about the sequence is gone. Two different 400-token sequences, one much more likely than the other, would both show `0.0`. Meanwhile the sum of logs passes through -743.7, -746.0 and reaches -921.0340, the value from hand step 5, with no trouble.

324 tokens is a few paragraphs of text. Language models are trained and evaluated on sequences of thousands of tokens. Multiplying probabilities is not an available option; adding log-probabilities is the only one that works.

**Picture.** Look first at the left panel. The horizontal axis is the number of tokens n. The vertical axis is the probability of the sequence, on a logarithmic scale that runs from 1 at the top down to `10^(-320)`. The red line is the float product. It falls in a straight line (a constant factor of 0.1 per token is a straight line on a logarithmic axis) until it meets the bottom of the float range at n=324. The hatched band to the right marks the lengths at which the stored product is exactly 0.0; the true value keeps shrinking there, but the float cannot follow. Now the right panel: the same sequence as a sum of logs, on an ordinary vertical axis. The blue line passes n=324, marked with a dot, at -746.0 and continues to -921.0 at n=400. Conclude: the product leaves the range of numbers a machine can store; the sum never comes close to leaving it.

![Two panels against the number of tokens from 0 to 400. Left: on a logarithmic vertical axis the product of probabilities falls as a straight line to the bottom of the float range at 324 tokens, after which a hatched band marks where the float is exactly zero. Right: on an ordinary vertical axis the sum of log-probabilities falls as a straight line to minus 921 at 400 tokens](../../figures/014_underflow.png)

**Common mistake.** Computing a probability first and taking its logarithm afterwards: `math.log(product)`. For n≥324 in the run above this is `math.log(0.0)`, which raises `ValueError: math domain error` (shown in the section on the definition). How to notice: any `log(` whose argument was built by multiplying many numbers below 1. The repair: never form the product. Add the logs from the start.

#### Idea 5: softmax and cross-entropy, by hand

Two more definitions. A classifier (a language model is one, with one class per possible token) produces one real number per class, called a **logit**. Logits are scores: any real numbers, positive or negative, larger meaning "more likely." To turn scores into probabilities they must be made positive and made to add up to 1. The **softmax** does both: raise e to each logit (positive, by this lesson), then divide each by the total. For three logits `z₁, z₂, z₃`:

```text
p₁ = e^z₁ / (e^z₁ + e^z₂ + e^z₃),   and the same with z₂ or z₃ on top for p₂ and p₃.
```

The training loss for one example is the **cross-entropy loss**: the negative natural logarithm of the probability given to the correct class, `loss = -ln(p_correct)`.

**Say it aloud.** "p one equals e to the z one, over the sum of e to the z's." "The loss is minus the natural log of the probability of the correct class." By meaning: "the loss is zero when the model was sure and right, and grows without bound as the model gives the right answer less and less probability."

**How to think about it.** Ask in order.

1. *Why e to the logit?* An exponential turns any real number into a positive one, and turns *differences* of logits into *ratios* of probabilities: `p₁/p₂ = e^z₁/e^z₂ = e^(z₁-z₂)`. The first step holds because p₁ and p₂ have the same denominator, `S = e^z₁ + e^z₂ + e^z₃`: `p₁/p₂ = (e^z₁/S)/(e^z₂/S) = (e^z₁/S)·(S/e^z₂) = e^z₁/e^z₂`, and S cancels. The second step is the quotient rule for exponents. Only differences between logits matter.
2. *Why the negative log?* `ln(p)` is zero or negative for a positive probability; the minus sign makes the loss zero or positive. And by Idea 4 the loss of a whole sequence is the *sum* of the per-token losses, which is exactly minus the log-probability of the sequence. Making the total loss small makes the probability of the observed data large.
3. *What are the reference values?* p=1 gives loss 0. A uniform guess over V classes, p=1/V, gives loss `ln(V)`. For V=3 that is `ln 3 ≈ 1.0986`. A loss above `ln(V)` means the model does worse than guessing.
4. *What is it not?* Cross-entropy is not the fraction of wrong answers. A model can be right every time with loss well above zero (right but unsure).

**By hand, every step.** Logits `(2, 1, 0)`, correct class the first. Two values of the exponential are worth memorising: `e ≈ 2.7183` and `e² ≈ 7.3891`.

1. `e^2 ≈ 7.3891`.
2. `e^1 ≈ 2.7183`.
3. `e^0 = 1`.
4. Sum: `7.3891 + 2.7183 + 1 = 11.1074`.
5. `p₁ ≈ 7.3891/11.1074 ≈ 0.6652`.
6. `p₂ ≈ 2.7183/11.1074 ≈ 0.2447`.
7. `p₃ ≈ 1/11.1074 ≈ 0.0900`.
8. Check: `0.6652 + 0.2447 + 0.0900 = 0.9999`, which is 1 up to rounding in the fourth place.
9. Check a ratio: `p₁/p₂ ≈ 0.6652/0.2447 ≈ 2.718`, while the exact ratio is `e^(2-1)=e`. Each step of 1 in the logit is a factor of e in the probability.
10. Loss: `-ln(0.6652)`. Use the quotient law to avoid a logarithm of a decimal: `ln(p₁) ≈ ln(e^2/11.1074) = ln(e^2) - ln(11.1074) = 2 - ln(11.1074)`.
11. `ln(11.1074) = ln(10) + ln(1.11074) ≈ 2.3026 + 0.1050 = 2.4076` (the second term from a table or calculator).
12. `ln(p₁) ≈ 2 - 2.4076 = -0.4076`. Loss `≈ 0.4076`.

Step 10 contains a formula worth keeping, because it never forms a probability:

```text
loss = ln(e^z₁ + e^z₂ + e^z₃) - z_correct.
```

"The log of the sum of the exponentials, minus the correct logit." The first term is called **log-sum-exp**. It is the log of a sum, the quantity for which the laws section said there is no simplifying rule.

<!-- run:014-18 -->
```python
import math

logits = [2.0, 1.0, 0.0]
exps = [math.exp(z) for z in logits]
total = sum(exps)
probs = [e / total for e in exps]
print("e**z        :", [round(e, 4) for e in exps])
print("their sum   :", round(total, 4))
print("softmax     :", [round(p, 4) for p in probs])
print("sum of probs:", sum(probs))

correct = 0
loss_from_prob = -math.log(probs[correct])
loss_from_logits = math.log(total) - logits[correct]
print("-ln(p_correct)             :", loss_from_prob)
print("ln(sum of e**z) - z_correct:", loss_from_logits)
print("loss if the model had put p = 1.0 on it:", -math.log(1.0))
print("loss for a uniform guess over 3 classes:", -math.log(1/3), "= ln 3 =", math.log(3))
```
<!-- out:014-18 -->
```text
e**z        : [7.3891, 2.7183, 1.0]
their sum   : 11.1073
softmax     : [0.6652, 0.2447, 0.09]
sum of probs: 1.0
-ln(p_correct)             : 0.4076059644443803
ln(sum of e**z) - z_correct: 0.40760596444438013
loss if the model had put p = 1.0 on it: -0.0
loss for a uniform guess over 3 classes: 1.0986122886681098 = ln 3 = 1.0986122886681098
```

- `exps = [math.exp(z) for z in logits]` raises e to each logit. `math.exp(z)` is `e^z`. The printed values match hand steps 1 to 3.
- `total = sum(exps)` adds them: 11.1073 after rounding (the hand value 11.1074 used rounded pieces).
- `probs = [e / total for e in exps]` divides each by the total. Inside this comprehension the name `e` is a loop variable holding one of the exponentials; it is not the constant e.
- `correct = 0` is the position of the correct class. Python counts positions from zero, so position 0 is the first logit.
- `loss_from_prob = -math.log(probs[correct])` is the definition. `loss_from_logits = math.log(total) - logits[correct]` is the log-sum-exp form. They print `0.4076059644443803` and `0.40760596444438013`: equal to 15 digits, different in the 16th, because the two routes round differently.
- `-math.log(1.0)` prints `-0.0`. Floats have a negative zero; it equals zero in every comparison. The loss of a certain, correct prediction is zero.
- The last line shows the uniform-guess loss, `ln 3 ≈ 1.0986`.

**Picture.** Look first at the marked point at the bottom right: probability 1 on the correct answer, loss 0. The horizontal axis is the probability p given to the correct answer; the vertical axis is the loss `-ln(p)` in nats. Follow the curve to the left. At p=0.665, the example worked by hand, the loss is 0.408. At p=1/3, a uniform guess among three classes, it is 1.099. At p=0.09 it is 2.408, and at p=0.01 it is 4.605. The curve rises without bound as p approaches 0, and it has no point at p=0. Each division of p by 10 adds `ln 10 ≈ 2.303` to the loss, because `-ln(p/10) = -(ln p - ln 10) = -ln p + ln 10`. Conclude: the loss punishes confident wrong answers far more than it rewards confident right ones, and a single example with p near zero can dominate an average.

![The curve of minus the natural log of p for p between 0 and 1, falling from large values near p equals 0 to zero at p equals 1, with marked points at p equals 0.01, 0.09, one third, 0.665 and 1 and their losses 4.605, 2.408, 1.099, 0.408 and 0](../../figures/014_neg_log.png)

#### Idea 6: computing it without overflow

**How to think about it.** Logits in a real network can be large. `e^1000` is far beyond the largest float (about `1.8×10^308`), so the direct formula fails with **overflow**: a result too large to store. The cure uses one exponent law. Subtract any constant c from every logit:

```text
e^(z-c) = e^z / e^c,   so every term of the softmax is divided by the same e^c,
```

on the top and on the bottom, and the division cancels. The probabilities do not change. Choose c as the largest logit. Then the largest shifted logit is 0, its exponential is exactly 1, and every other exponential is between 0 and 1. Nothing can overflow. For the log-sum-exp, first factor `e^c` out of the sum, using `e^z = e^c·e^(z-c)` (exponents add: `c + (z-c) = z`): `e^z₁+e^z₂+e^z₃ = e^c·(e^(z₁-c)+e^(z₂-c)+e^(z₃-c))`. Then the product law and `ln(e^c) = c` give `ln(e^z₁+e^z₂+e^z₃) = c + ln(e^(z₁-c)+e^(z₂-c)+e^(z₃-c))`.

**By hand, every step.** Logits `(1000, 999, 998)`, correct class the first.

1. Largest logit: c=1000.
2. Shifted logits: `1000-1000 = 0`, `999-1000 = -1`, `998-1000 = -2`.
3. Exponentials: `e^0 = 1`, `e^(-1) ≈ 1/2.7183 ≈ 0.3679`, `e^(-2) ≈ 1/7.3891 ≈ 0.1353`.
4. Sum: `1 + 0.3679 + 0.1353 = 1.5032`.
5. Probabilities: `1/1.5032 ≈ 0.6652`, `0.3679/1.5032 ≈ 0.2447`, `0.1353/1.5032 ≈ 0.0900`.
6. These are the probabilities of `(2, 1, 0)`. They must be: the two sets of logits differ by the constant 998, and only differences matter.
7. Log-sum-exp: `1000 + ln(1.5032) ≈ 1000 + 0.4076 = 1000.4076`.
8. Subtracting the correct logit gives loss `≈ 1000.4076 - 1000 = 0.4076`. In code, cancel the large constant first: `loss = ln(total) - (z_correct-c)`. Here the shifted correct logit is zero, so the loss is `ln(total)`.

Do not add c back before subtracting it for log-probabilities. With three logits equal to `1e17`, the shifted logits are all zero and `total=3`. The correct log-probabilities are `-ln 3 ≈ -1.0986`. But the float `1e17 + ln(3)` rounds to `1e17`, so subtracting it from each original logit wrongly gives zero. Compute `log_prob_i = (z_i-c) - ln(total)` to retain the small normalising term.

<!-- run:014-19 -->
```python
import math

logits = [1000.0, 999.0, 998.0]

try:
    exps = [math.exp(z) for z in logits]
except OverflowError as e:
    print("naive softmax:", type(e).__name__, e)

biggest = max(logits)
shifted = [z - biggest for z in logits]
exps = [math.exp(z) for z in shifted]
total = sum(exps)
print("shifted logits:", shifted)
print("e**shifted    :", [round(e, 4) for e in exps])
print("softmax       :", [round(e / total, 4) for e in exps])
log_total = math.log(total)
log_sum_exp = biggest + log_total
print("log-sum-exp   :", log_sum_exp)
print("log-probs     :", [round(z - log_total, 4) for z in shifted])
print("same as logits [2, 1, 0]:", [round(z - math.log(math.exp(2) + math.exp(1) + math.exp(0)), 4) for z in (2.0, 1.0, 0.0)])
```
<!-- out:014-19 -->
```text
naive softmax: OverflowError math range error
shifted logits: [0.0, -1.0, -2.0]
e**shifted    : [1.0, 0.3679, 0.1353]
softmax       : [0.6652, 0.2447, 0.09]
log-sum-exp   : 1000.4076059644444
log-probs     : [-0.4076, -1.4076, -2.4076]
same as logits [2, 1, 0]: [-0.4076, -1.4076, -2.4076]
```

- The `try` block attempts the direct formula. `math.exp(1000.0)` raises `OverflowError` with the message `math range error`: the result is too large for a float. The `except` block prints that.
- `biggest = max(logits)` is the largest logit, 1000.0. `shifted` is `[0.0, -1.0, -2.0]`, hand step 2.
- The exponentials of the shifted logits are 1.0, 0.3679, 0.1353, and the softmax is `[0.6652, 0.2447, 0.09]`, hand steps 3 to 5.
- `log_total = math.log(total)` keeps the small normalising term. Adding `biggest` gives the log-sum-exp for display: about 1000.4076.
- `[z - log_total for z in shifted]` gives the three **log-probabilities** directly: -0.4076, -1.4076, -2.4076. The loss for the first class is 0.4076. No probability was formed and nothing overflowed.
- The last line computes the log-probabilities of the logits `(2, 1, 0)` by the direct formula, which is safe for such small logits. They are the same three numbers.

**Common mistake.** Writing softmax and cross-entropy as the formulas read, `exp`, divide, then `log`. With large logits the `exp` overflows, as above. With very negative logits each `exp` underflows to 0.0, the sum is 0.0, and the division is 0/0. How to notice: logits whose size exceeds a few hundred. The repair: subtract the maximum first and compute each log-probability as "shifted logit minus the log of the sum of shifted exponentials." Keep that subtraction in shifted coordinates. Deep-learning libraries provide this as one stable function. PyTorch's documentation for `torch.logsumexp` says "The computation is numerically stabilized," and its cross-entropy loss is documented as expecting "the unnormalized logits for each class," not probabilities.

#### Idea 7: perplexity

**Perplexity** is the usual way to report how well a language model predicts text. It is defined from the cross-entropy: take the *mean* loss per token, then raise e to it.

```text
perplexity = e^(mean of -ln(p) over the tokens).
```

**Say it aloud.** "Perplexity is e to the mean negative log-probability per token." By meaning: "the number of equally likely choices the model is, on average, as unsure as."

**How to think about it.** If a model spreads its probability evenly over V tokens every time, each `p=1/V`, each loss is `ln(V)`, the mean is `ln(V)`, and the perplexity is `e^(ln V) = V`. So a perplexity of 20 means "as unsure as a fair choice among 20 tokens." Lower is better, and 1 is perfect (loss 0). Perplexity is also the reciprocal of the *geometric mean* of the token probabilities: `(p₁·p₂·…·pₙ)^(-1/n)`. Three laws give this, one per step. The mean of the losses is `(-1/n)(ln p₁ + … + ln pₙ)`. (1) Product law: `ln p₁ + … + ln pₙ = ln(p₁·…·pₙ)`, so the mean is `(-1/n)·ln(p₁·…·pₙ)`. (2) Power law: `(-1/n)·ln(p₁·…·pₙ) = ln((p₁·…·pₙ)^(-1/n))`. (3) Inverse property `e^(ln y) = y`: `e^(ln((p₁·…·pₙ)^(-1/n))) = (p₁·…·pₙ)^(-1/n)`. A **geometric mean** of n positive numbers is the n-th root of their product; it is to multiplication what the ordinary mean is to addition.

**By hand, every step.** Four tokens with probabilities 1/2, 1/4, 1/8, 1/2. Base 2 makes the arithmetic exact; the answer does not depend on the base, as long as the same base is used for the log and for the power.

1. `-log_2(1/2) = 1`, `-log_2(1/4) = 2`, `-log_2(1/8) = 3`, `-log_2(1/2) = 1`. These are the losses in bits.
2. Sum: `1+2+3+1 = 7` bits.
3. Mean: `7/4 = 1.75` bits per token.
4. Perplexity: `2^1.75 = 2^1·2^0.75`. `2^0.75` is the fourth root of `2^3=8`, about 1.6818. So the perplexity is about `2·1.6818 = 3.3636`.
5. Check by the geometric mean. Product of the probabilities: `(1/2)(1/4)(1/8)(1/2) = 1/128`. Reciprocal: 128. Fourth root of 128: `128 = 2^7`, so the root is `2^(7/4) = 2^1.75`. The same.
6. Check in nats: the mean loss is `1.75·ln 2 ≈ 1.75·0.693147 = 1.21300725 ≈ 1.2130` nats (four decimals kept), and `e^1.2130 ≈ 3.3636`.

<!-- run:014-20 -->
```python
import math
from fractions import Fraction

probs = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 8), Fraction(1, 2)]   # probability given to each correct token

product = Fraction(1)
for p in probs:
    product = product * p
print("probability of the whole sequence:", product)

bits = [-math.log2(p) for p in probs]
print("-log2 of each:", bits)
mean_bits = sum(bits) / len(bits)
print("mean bits per token:", mean_bits)
print("perplexity = 2 ** mean bits:", 2 ** mean_bits)

nats = [-math.log(p) for p in probs]
mean_nats = sum(nats) / len(nats)
print("mean nats per token:", mean_nats)
print("perplexity = exp(mean nats):", math.exp(mean_nats))
print("(1/product) ** (1/4):", float(1 / product) ** (1 / 4))
print("uniform over 50,000 tokens: perplexity", math.exp(-math.log(1 / 50_000)))
```
<!-- out:014-20 -->
```text
probability of the whole sequence: 1/128
-log2 of each: [1.0, 2.0, 3.0, 1.0]
mean bits per token: 1.75
perplexity = 2 ** mean bits: 3.363585661014858
mean nats per token: 1.2130075659799042
perplexity = exp(mean nats): 3.363585661014858
(1/product) ** (1/4): 3.363585661014858
uniform over 50,000 tokens: perplexity 50000.00000000001
```

- `probs` holds the four probabilities as exact fractions. The loop multiplies them: `1/128`.
- `bits = [-math.log2(p) for p in probs]` is hand step 1: `[1.0, 2.0, 3.0, 1.0]`. `math.log2` accepts a `Fraction` and returns a float.
- `mean_bits = sum(bits) / len(bits)` is the mean, 1.75. `len(bits)` is the number of items, 4.
- `2 ** mean_bits` is the perplexity, 3.3636.
- The next three lines repeat the calculation in nats with `math.log` and `math.exp`. The mean is different (1.2130 nats in place of 1.75 bits) and the perplexity is the same number. A perplexity has no "bits or nats" attached; this logarithmic loss does.
- `float(1 / product) ** (1 / 4)` is the geometric-mean route: the fourth root of 128.
- The last line: a model that knows nothing about a vocabulary of 50,000 tokens has perplexity 50,000 (shown as `50000.00000000001`, float rounding again).

#### Idea 8: a learning-rate schedule on logarithmic axes

The **learning rate** scales a training update; the actual change also depends on the gradient and the training method. A **schedule** is a rule that changes it during training. Two families must be told apart: an *exponential* decay multiplies the rate by a fixed factor per step, `lr = lr₀·γ^k` (the step is in the exponent). γ is the Greek letter gamma, said "GAM-uh"; here it is the factor per step, a number between 0 and 1, and `lr₀` ("l r naught") is the starting rate. A *power-law* decay such as the Transformer's has the step in the base: after a warm-up of 4000 steps the rate is proportional to `step^(-0.5)`, that is, to `1/√step`.

<!-- run:014-21 -->
```python
import math


def noam_lr(step, d_model=512, warmup=4000):
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


for step in (1, 1000, 4000, 16000, 64000, 100000):
    print(f"step {step:6d}: lr = {noam_lr(step):.3e}")
print("peak (512*4000)**-0.5 =", f"{(512 * 4000) ** -0.5:.3e}")
print("lr(16000)/lr(4000)   =", noam_lr(16000) / noam_lr(4000), " (4 times the step, half the rate)")
print("log10 lr at 4000, 40000, 400000:", [round(math.log10(noam_lr(s)), 4) for s in (4000, 40000, 400000)])

lr0, gamma = 1e-3, 0.5          # exponential decay: halve every 1000 steps
for step in (0, 1000, 2000, 3000):
    print(f"exponential decay, step {step}: lr = {lr0 * gamma ** (step / 1000):.3e}")
estimate = 1000 * math.log(1e-5 / lr0) / math.log(gamma)
k = math.ceil(estimate)
print("first step with lr <= 1e-5: estimate", round(estimate, 3), "-> step", k)
print("check:", lr0 * gamma ** ((k - 1) / 1000) <= 1e-5, lr0 * gamma ** (k / 1000) <= 1e-5)
```
<!-- out:014-21 -->
```text
step      1: lr = 1.747e-07
step   1000: lr = 1.747e-04
step   4000: lr = 6.988e-04
step  16000: lr = 3.494e-04
step  64000: lr = 1.747e-04
step 100000: lr = 1.398e-04
peak (512*4000)**-0.5 = 6.988e-04
lr(16000)/lr(4000)   = 0.5  (4 times the step, half the rate)
log10 lr at 4000, 40000, 400000: [-3.1557, -3.6557, -4.1557]
exponential decay, step 0: lr = 1.000e-03
exponential decay, step 1000: lr = 5.000e-04
exponential decay, step 2000: lr = 2.500e-04
exponential decay, step 3000: lr = 1.250e-04
first step with lr <= 1e-5: estimate 6643.856 -> step 6644
check: False True
```

- `def noam_lr(step, d_model=512, warmup=4000):` defines the schedule of the Transformer paper, its equation (3). `d_model=512` and `warmup=4000` are **default values**: used when the caller does not supply those inputs. `min(a, b)` is the smaller of two numbers.
- Before step 4000 the smaller term is `step * warmup ** -1.5`, which grows in proportion to the step: at step 1000 the rate is exactly 1000 times the rate at step 1 (`1.747e-04` against `1.747e-07`). After step 4000 the smaller term is `step ** -0.5`.
- At step 4000 the two terms are equal and the rate peaks. By hand: `512·4000 = 2,048,000`, its square root is about 1431.1, and `1/1431.1 ≈ 6.988×10^(-4)`.
- `noam_lr(16000) / noam_lr(4000)` is 0.5: four times the step halves the rate, because `4^(-0.5) = 1/√4 = 1/2`. From 16000 to 64000 it halves again. A power law changes by a fixed factor when the step is *multiplied* by a fixed factor.
- The base-10 logs of the rate at steps 4000, 40,000 and 400,000 are -3.1557, -3.6557 and -4.1557: each tenfold increase of the step lowers the log by exactly 0.5. That constant, -0.5, is the exponent of the power law and the slope of the line in the right panel of the picture.
- The exponential decay halves when the step *increases by* 1000: 1.0e-03, 5.0e-04, 2.5e-04, 1.25e-04. The code writes `gamma ** (step / 1000)` with `gamma = 0.5`, the factor per 1000 steps. It is still the form `lr₀·γ^step`: by the power-of-a-power law, `0.5^(step/1000) = (0.5^(1/1000))^step`, so the factor per single step is `0.5^(1/1000) ≈ 0.999307`.
- The last three lines are a threshold problem from the previous section. `lr₀·0.5^(k/1000) ≤ 10^(-5)` gives `0.5^(k/1000) ≤ 0.01`, so `k/1000 ≥ ln(0.01)/ln(0.5) = log_2(100) ≈ 6.644` (direction reversed, negative divisor), so the first whole step is 6644. The check line confirms that step 6643 does not meet the target and step 6644 does.

**Picture.** Look first at the square marker in each panel: the peak at step 4000, rate `6.99×10^(-4)`. Both panels show the same schedule. On the left, with ordinary axes, the warm-up is a thin spike at the left edge and the decay is a long curve; it is hard to say anything precise about either. On the right both axes are logarithmic. The schedule is two straight lines: rising with slope +1 (rate proportional to the step) and then falling with slope -1/2 (rate proportional to `step^(-0.5)`). Conclude: straight lines on doubly logarithmic axes mean power laws, and the slopes are the exponents. An exponential decay would curve downward on these axes and would be straight only with an ordinary horizontal axis and a logarithmic vertical one.

![Two panels showing one learning-rate schedule from step 1 to 100,000. Left, ordinary axes: a sharp rise to a marked peak at step 4000 and a long slow decay. Right, both axes logarithmic: a straight rising line to the marked peak, then a straight falling line with half the steepness](../../figures/014_schedule.png)

**Why a researcher cares.** Every claim in this part is a line of code in the main tutorial, and each was opened to check it.

- *Sums of log-probabilities.* `item_logsum` in [`code/transformer_lbl/part7.py`](../../../code/transformer_lbl/part7.py) (lines 568–589) multiplies the per-step probabilities of a decoded sequence, adds their logs, shows `exp(sum)` equals the product, and then multiplies 400 probabilities of 0.1 to show the float product become zero. It is explained in [Transformer line by line, part 7](../../../tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md) and in [Math 1D, unit L.16](../../../tutorial/00_math_foundations_1d_exponents_and_logarithms.md#underflow). Beam search compares candidate sentences by these sums.
- *Log-softmax and rounding.* `log_softmax` at lines 70–72 of [`code/10_information_theory.py`](../../../code/10_information_theory.py) subtracts the maximum before exponentiation but adds it back before the final subtraction. That ordering avoids exponential overflow, yet loses the normalising term for logits such as `[1e17, 1e17, 1e17]`. Use the shifted subtraction taught in Idea 6 and Problem 5. The training loss in [`code/transformer.py`](../../../code/transformer.py) starts from `logits.log_softmax(dim=-1)` (line 342). The theory is [chapter 16, section 16.3](../../../tutorial/16_probability_and_information_theory.md#163-softmax-is-a-way-of-writing-down-a-categorical-distribution).
- *Perplexity.* [`code/03_train_tiny_gpt.py`](../../../code/03_train_tiny_gpt.py) line 152 prints `math.exp(vl)`, the exponential of the validation loss, as the perplexity; [chapter 16, section 16.7](../../../tutorial/16_probability_and_information_theory.md#167-perplexity-precisely) treats it in full.
- *The schedule.* `noam_lr` at line 318 of [`code/transformer.py`](../../../code/transformer.py); [chapter 10, section 10.5](../../../tutorial/10_training_and_inference.md#105-the-learning-rate-schedule-eq-3).

What goes wrong when this is misunderstood: a loss of `nan` after an overflow in a hand-written softmax; likelihoods that have rounded to zero or become stuck at tiny positive values, so that models cannot be compared reliably; a perplexity computed with a base-2 mean and an `exp`, which is silently wrong; a loss curve read on ordinary axes that hides a tenfold improvement late in training; and perplexities compared across models with different tokenisers, which the Transformer paper itself warns against for its own table.

## Python calculation

`math.log(y)` means natural log, `math.log2(y)` base two, and `math.log10(y)` base ten. `math.exp(x)` means e raised to x. These return floating-point values. `math.ceil` supplies the integer ceiling. The [official math reference](https://docs.python.org/3.14/library/math.html#power-and-logarithmic-functions) documents their domains and behavior.

Predict each output before running. Explain one result aloud afterward, then change an input to a boundary case and predict again.

```python
import math

print(math.log2(8))
print(math.log10(1000))
threshold = math.log2(10)
steps = math.ceil(threshold)
print(round(threshold, 6))
print(steps)
print(100 * 2**(steps - 1))
print(100 * 2**steps)
print(math.isclose(math.exp(math.log(5)), 5.0,
                   rel_tol=1e-12, abs_tol=0.0))
```

Expect `3.0`, `3.0`, `3.321928`, `4`, `800`, `1600`, `True`. The final comparison verifies an inverse relation numerically for one positive input. A **relative tolerance** scales its allowance to the compared values: here, for finite a and b, `|a−b| ≤ 10^(-12) max(|a|,|b|)`, with no additional absolute allowance. Unlike exact integer powers, floating-point logs may introduce rounding. Substituting into the original threshold expression confirms the whole-step answer. Logarithms turn multiplicative structure into additive structure; they do not eliminate numerical error or supply evidence for a growth model.

### Step by step: the Python functions, their bases, and their float behaviour

**Say it aloud.** Read `math.log(y)` as "math dot log of y," and add the base every time: "the natural log of y." Read `math.log2(y)` as "math dot log two of y," `math.log10(y)` as "math dot log ten of y," `math.exp(x)` as "math dot exp of x: e to the x," and `math.ceil(x)` as "math dot ceil of x: the ceiling of x."

How not to say it: `math.log(100)` is not "log of 100 is 2." It is about 4.605. The name `log` with no number means base e in Python's `math` module and in NumPy.

**How to think about it.** Ask in order, for each call.

1. *Which base?* `math.log` → e. `math.log2` → 2. `math.log10` → 10. `math.log(y, b)` → base b, computed as a quotient of two natural logs.
2. *Is the argument inside the domain?* Positive for every logarithm. Any real number for `math.exp`, but large inputs overflow (above about 709.78, because `e^709.78` is about the largest float).
3. *What type comes back?* A float for the logarithms and for `exp`. A whole number (`int`) for `math.ceil`.
4. *How exact is it?* These runs give close approximations. They do not establish a universal bound on the rounding error. Compare against the mathematical result for the actual stored input when assessing the function's error. Whole-number answers such as `log2(8)` come out exact for these functions; a quotient such as `math.log(125, 5)` may not.
5. *How should closeness be tested?* For numbers that are not near zero, a **relative tolerance**: an allowed difference that scales with the size of the numbers.

**In Python, line by line.** The original program, with the last comparison opened up so every number in it is visible.

<!-- run:014-22 -->
```python
import math
from decimal import Decimal

print(math.log2(8))
print(math.log10(1000))
threshold = math.log2(10)
steps = math.ceil(threshold)
print(round(threshold, 6))
print(steps)
print(100 * 2**(steps - 1))
print(100 * 2**steps)
back = math.exp(math.log(5))
print("exp(log(5))      :", repr(back))
print("exact stored value:", Decimal.from_float(back))
print("difference from 5:", abs(back - 5.0))
print("allowed by rel_tol=1e-12:", 1e-12 * max(abs(back), 5.0))
print(math.isclose(back, 5.0, rel_tol=1e-12, abs_tol=0.0))
print("back == 5.0      :", back == 5.0)
```
<!-- out:014-22 -->
```text
3.0
3.0
3.321928
4
800
1600
exp(log(5))      : 4.999999999999999
exact stored value: 4.99999999999999911182158029987476766109466552734375
difference from 5: 8.881784197001252e-16
allowed by rel_tol=1e-12: 5e-12
True
back == 5.0      : False
```

- `print(math.log2(8))` prints `3.0`: the exponent that 2 needs to become 8. The `.0` shows it is a float.
- `print(math.log10(1000))` prints `3.0`: `10^3 = 1000`.
- `threshold = math.log2(10)` binds the name to the float 3.321928094887362.
- `steps = math.ceil(threshold)` binds `steps` to the whole number 4.
- `print(round(threshold, 6))` shows `3.321928`. `round` returns a rounded copy for display; `threshold` is unchanged.
- `print(steps)` shows `4`, with no `.0`: an `int`.
- `100 * 2**(steps - 1)` is `100·2^3 = 800` and `100 * 2**steps` is `100·2^4 = 1600`. These are exact whole-number calculations. They are the "check both neighbouring counts" of the threshold section.
- `back = math.exp(math.log(5))` takes the natural log of 5 and then raises e to it. In mathematics the result is exactly 5.
- `repr(back)` gives the short decimal `4.999999999999999`, which converts back to the same float. `Decimal.from_float(back)` displays the exact stored value, `4.99999999999999911182158029987476766109466552734375`. Subtracting the short printed decimal from 5 by hand gives `10^(-15)`; subtracting the stored value gives about `8.8818×10^(-16)`.
- `abs(back - 5.0)` is the distance from 5: about `8.9×10^(-16)`.
- `1e-12 * max(abs(back), 5.0)` is what the relative tolerance allows: `10^(-12)·5 = 5×10^(-12)`.
- `math.isclose(back, 5.0, rel_tol=1e-12, abs_tol=0.0)` asks whether the distance is at most the allowance. It prints `True`.
- `back == 5.0` prints `False`. Exact equality fails for a correct calculation.

**By hand, every step.** The `isclose` decision, with the rule from the documentation: true when `|a-b| ≤ max(rel_tol·max(|a|,|b|), abs_tol)`. Here a is the stored float displayed as `4.999999999999999`, and b=5. Use the stored value, not that decimal treated as exact.

1. `|a-b| ≈ 8.9×10^(-16)`.
2. `max(|a|,|b|) = 5`.
3. `rel_tol·5 = 10^(-12)·5 = 5×10^(-12)`.
4. `abs_tol = 0`, so the larger allowance is `5×10^(-12)`.
5. Is `8.9×10^(-16) ≤ 5×10^(-12)`? Compare the powers of ten: `10^(-16)` is ten thousand times smaller than `10^(-12)`. Yes. Result `True`.
6. Check by scale: the difference is about `1.8×10^(-16)` of the value 5, less than one part in `10^15`. A float carries about 16 significant digits, so this is one unit in the last stored digit.

The original text draws the conclusion: the check "verifies an inverse relation numerically for one positive input." It does not prove `e^(ln y) = y` for every y; the proof is the definition of the logarithm.

**Common mistake.** Computing `log(1+x)` or `e^x - 1` for a very small x with the plain functions. The addition `1 + x` rounds away most of x before the logarithm sees it. Python has two functions made for this, `math.log1p(x)` for `ln(1+x)` and `math.expm1(x)` for `e^x - 1`.

<!-- run:014-23 -->
```python
import math

x = 1e-10
print("math.log(1 + x) =", math.log(1 + x))
print("math.log1p(x)   =", math.log1p(x))
print("math.exp(x) - 1 =", math.exp(x) - 1)
print("math.expm1(x)   =", math.expm1(x))
print("true value of both is close to x =", x)

p = 1e-17
print("1 - p == 1.0          :", 1 - p == 1.0)
print("math.log(1 - p)       =", math.log(1 - p))
print("math.log1p(-p)        =", math.log1p(-p))
```
<!-- out:014-23 -->
```text
math.log(1 + x) = 1.000000082690371e-10
math.log1p(x)   = 9.999999999500001e-11
math.exp(x) - 1 = 1.000000082740371e-10
math.expm1(x)   = 1.00000000005e-10
true value of both is close to x = 1e-10
1 - p == 1.0          : True
math.log(1 - p)       = 0.0
math.log1p(-p)        = -1e-17
```

For exact decimal x=`10^(-10)`, both mathematical values are close to x: `ln(1+x)` is slightly below and `e^x-1` slightly above. The program stores a nearby binary input, about `1.00000000000000003643×10^(-10)`. For that stored input, a 90-digit Decimal calculation gives `ln(1+x) ≈ 9.99999999950000036436×10^(-11)`. The naive `math.log(1+x)` has relative error about `8.3×10^(-8)`. The observed `math.log1p(x)` result is about `3.3895×10^(-27)` above the reference; the float immediately below it is about `9.5352×10^(-27)` below the reference. Thus this result is the nearest float to the answer for the stored input. Comparing instead with the exact-decimal problem includes input rounding and does not show a failure to round the function result to nearest. This checks one input on this machine; it is not a guarantee for every call. The [Python 3.13 documentation](https://docs.python.org/3.13/library/math.html#math.log1p) says `log1p` is "accurate for x near zero" (checked 2026-12-08).

For small x, the approximation used here is `ln(1+x) ≈ x`. It describes the local behaviour near x=0; calculus will justify it. The same advantage from avoiding subtraction of nearby floats appears in `expm1(x)` compared with `exp(x)-1`.

The last three lines are the case that matters in machine learning: `ln(1-p)` for a tiny probability p, which appears whenever a model must say how unlikely an event is. With p=`10^(-17)`, `1 - p` is *exactly* `1.0` as a float, so `math.log(1 - p)` is `0.0`: the tiny probability has vanished. `math.log1p(-p)` returns `-1e-17`. How to notice: a `1 +` or `1 -` next to a quantity that may be tiny, inside a `log`. The repair: `log1p` and `expm1`.

A second mistake, already seen: using `math.log(y, b)` and trusting a whole-number result. `math.log(125, 5)` gave `3.0000000000000004`. Prefer `math.log2` and `math.log10` when the base is 2 or 10; the documentation says they are "usually more accurate" than the two-argument form.

**In Python, line by line.** The same functions in NumPy, which applies them to every entry of an array at once. NumPy is a library, not plain Python. Each array holds values of one type: whole numbers, `True`/`False`, complex numbers or floats (`np.array([1, 2])` holds whole numbers). The arrays below hold floats.

<!-- run:014-24 -->
```python
import numpy as np

y = np.array([1.0, 2.0, 4.0, 8.0, 1000.0])
print("np.log2(y)  :", np.log2(y))
print("np.log10(y) :", np.log10(y))
print("np.log(y)   :", np.round(np.log(y), 4))
back = np.exp(np.log(y))
print("np.exp(np.log(y)):", back)
print("round-trip differences:", back - y)
print("exactly equal to y:", back == y)

with np.errstate(divide="ignore", invalid="ignore"):
    print("np.log of [1, 0, -1]:", np.log(np.array([1.0, 0.0, -1.0])))

logits = np.array([1000.0, 999.0, 998.0])
shifted = logits - logits.max()
log_probs = shifted - np.log(np.sum(np.exp(shifted)))
print("stable log-softmax:", np.round(log_probs, 4))
print("np.logaddexp(1000.0, 999.0):", np.logaddexp(1000.0, 999.0))
```
<!-- out:014-24 -->
```text
np.log2(y)  : [0.         1.         2.         3.         9.96578428]
np.log10(y) : [0.         0.30103    0.60205999 0.90308999 3.        ]
np.log(y)   : [0.     0.6931 1.3863 2.0794 6.9078]
np.exp(np.log(y)): [   1.    2.    4.    8. 1000.]
round-trip differences: [ 0.00000000e+00  0.00000000e+00  0.00000000e+00 -1.77635684e-15
 -2.27373675e-13]
exactly equal to y: [ True  True  True False False]
np.log of [1, 0, -1]: [  0. -inf  nan]
stable log-softmax: [-0.4076 -1.4076 -2.4076]
np.logaddexp(1000.0, 999.0): 1000.3132616875182
```

- `import numpy as np` loads NumPy under the short name `np`. `np.array([...])` makes an **array**: a block of numbers of one type on which arithmetic acts entry by entry.
- `np.log2(y)`, `np.log10(y)` and `np.log(y)` take the base-2, base-10 and natural logarithm of every entry. No loop is written. `np.round(..., 4)` rounds every entry to four places.
- `np.exp(np.log(y))` returns close approximations to the original values. The default array display hides small differences. The next two lines expose them: the entries for 8 and 1000 are not exactly equal to their inputs.
- `np.log(np.array([1.0, 0.0, -1.0]))` shows NumPy's behaviour outside the domain. It does not raise an error. It returns `-inf` ("negative infinity") for the logarithm of 0 and `nan` ("not a number") for the logarithm of -1, and normally prints a warning. `with np.errstate(divide="ignore", invalid="ignore"):` switches those warnings off for the indented line, so that this snippet prints only its result. In real work, leave the warnings on: they are the only signal.
- The next three lines are the stable log-softmax of the previous part, in array form. `logits.max()` is the largest entry; subtracting it shifts every logit. `np.sum(np.exp(shifted))` is the sum of the exponentials. The result is `[-0.4076 -1.4076 -2.4076]`, the hand values.
- `np.logaddexp(1000.0, 999.0)` computes `ln(e^1000 + e^999)` without overflow: about 1000.3133. By hand: `1000 + ln(1 + e^(-1)) ≈ 1000 + ln(1.3679) ≈ 1000 + 0.3133`.

Note the difference in behaviour between the two libraries. `math.log(0.0)` stops the program with `ValueError`. `np.log(0.0)` continues with `-inf`. A program that continues with `-inf` or `nan` can run for hours and produce a table of `nan`; that is the more dangerous failure.

**Why a researcher cares.** These few functions carry the loss computation of every model in the main tutorial. `math.exp` of a loss is a perplexity ([`code/10_information_theory.py`](../../../code/10_information_theory.py), lines 355–356, prints `PPL = exp(CE)`). `np.log` and `np.exp` with the maximum subtracted are the stable softmax of the same file (lines 64–72). `log1p` is the tool for `ln(1+x)` and `ln(1-p)` when x or p is tiny. The numerical side, overflow, underflow and the first non-finite value in a training run, is the subject of [chapter 40, section 40.3](../../../tutorial/40_numerics_and_mixed_precision.md#403-overflow-underflow-and-loss-scaling). Knowing which base a function uses, and what it returns outside its domain, is the difference between debugging a `nan` in minutes and in days.

## Mental model

Think of a logarithm as an exponent coordinate: it labels a positive value by the exponent needed to reach it from a chosen base. Multiplication then adds coordinates, and division subtracts them. The “number of doublings” picture is literal for integer powers of two and extends to fractional exponent coordinates. It does not make negative values or zero valid log inputs, and it depends on the chosen base.

## Speaking the language

Read `log_b(y)` as “log base b of y,” then explain “the exponent x for which b to x equals y.” Read ln as “natural log.” Distinguish **base**, **exponent**, **argument**, **growth factor**, **inverse function**, and **ceiling**. Say “constant multiplicative change per step” for an exponential sequence. “Exponential” is not a synonym for any rapid growth.

## Translation practice

“How many doublings give a factor of eight?” becomes `2^k=8`, hence `k=log_2(8)=3`; Python `math.log2(8)` after importing math. “At least 1000 after whole doublings from 100” becomes `100·2^k≥1000` with k a nonnegative integer. Repair “Python log means base ten”: `math.log` means natural log; write `math.log10` when you intend base ten.

## Exercises

1. Evaluate `log_2(32)`, `log_3(1/9)`, and `log_10(0.01)` exactly.
2. Evaluate `16^(3/4)` and `9^(-1/2)`. Explain why repeated multiplication alone is insufficient here.
3. Solve `5^(x+1)=125` and `log_3(2x-1)=2`, stating domains.
4. Solve `ln(x)+ln(x-2)=ln(3)` with the original domain retained.
5. Refute `ln(u+v)=ln(u)+ln(v)` with positive u,v. State the valid product rule.
6. A quantity starts at 80 and doubles per step. Find the first nonnegative integer step at which it is at least 600. Check the immediately previous step.
7. A quantity starts at 96 and halves per step. Find the first nonnegative integer step at which it is at most 12. Explain the inequality direction if logs are used.
8. For x=-3, is `ln(x²)=2ln(x)` a valid real identity? Give the correct version.
9. Explain the units problem with `ln(4 seconds)`. Supply a dimensionless argument with reference time two seconds.
10. Read `log_2(1/8)=-3` aloud and convert it into an exponential equality and a Python log expression. Repair “logarithms divide their argument by the base.”

## Worked solutions

1. Five, negative two, negative two: `2⁵=32`, `3^(-2)=1/9`, `10^(-2)=0.01`.
2. `16^(3/4)=(fourth root of 16)³=2³=8`. `9^(-1/2)=1/√9=1/3`. Rational powers use roots and reciprocals rather than a fractional count of factors.
3. Since 125=5³, `x+1=3`, x=2, allowed over the real exponent domain. For the log equation require `2x-1>0`, x>1/2; then `2x-1=9`, x=5, allowed.
4. Original domain x>2. Combine logs to get `x(x-2)=3`, so `x²-2x-3=(x-3)(x+1)=0`. Only x=3 is allowed; x=-1 would make both original arguments negative.
5. u=v=1: ln(2) is positive while ln(1)+ln(1)=0. Valid rule: `ln(uv)=ln(u)+ln(v)` for u,v>0.
6. Need `2^k≥7.5`. At k=2 the value is 320, below 600; k=3 gives 640. Since doubling increases the quantity, three is the first step.
7. Need `(1/2)^k≤1/8`, first met at k=3, giving twelve; k=2 gives twenty-four. Dividing the logged inequality by `ln(1/2)<0` reverses its direction, yielding k≥3.
8. No: ln(-3) is undefined over the reals. For nonzero real x use `ln(x²)=2ln(|x|)`, so at -3 it becomes ln(9)=2ln(3).
9. The ordinary real log's argument should be dimensionless. Use `ln[(4 seconds)/(2 seconds)]=ln(2)` with the reference specified.
10. “Log base two of one eighth equals negative three”: `2^(-3)=1/8`. Python `math.log2(1 / 8)` gives `-3.0`; it is an exponent, whereas dividing one eighth by two gives one sixteenth.

## Checkpoint

Solve `log_2(x-2)+log_2(x+2)=3` with domains. Both arguments positive requires x>2. The product rule gives `(x-2)(x+2)=8`, hence x²=12 and candidates ±√12. Only `√12=2√3` is allowed. Explain how the original log domains remove the negative candidate. Continue through lessons 015–020 before the [algebra assessment](../../assessments/02_algebra_core.md).

[Previous lesson](013_quadratics_and_completing_the_square.md) · [Next lesson](015_sequences_sums_and_recurrences.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever an exponential or a logarithm appears in a formula, a paper or a program.

1. **Where is the variable: in the base or in the exponent?** `x^p` is a power law. `b^x` is an exponential. They behave differently and are straight lines on different axes.
2. **Is the change additive or multiplicative?** Constant difference per step, or constant ratio per step? Compute three values and check before naming it.
3. **Which base?** `log` in a paper, `log` in code and `log` on a calculator may be three different functions. Find out. A loss in nats and a loss in bits differ by the factor `ln 2 ≈ 0.693`.
4. **What is the domain?** Every argument of every logarithm must be positive, and must have no unit. Write the condition down before the algebra. A probability inside a `log` must not be exactly zero.
5. **Which law is being used, and does it hold here?** Product, quotient and power laws need positive arguments. There is no rule that generally turns the log of a sum into a sum of logs. Merging logs can enlarge the domain; the power law with an even exponent can shrink it.
6. **Does an inequality change direction?** Applying `ln` keeps it. Dividing by `ln(b)` reverses it when 0<b<1.
7. **Is the answer a whole number of steps?** Then take a ceiling (or floor) and check the neighbouring steps by direct evaluation, because a float logarithm can be off in its last digit.
8. **Could a float overflow or underflow?** Repeated multiplication of positive probabilities can lose accuracy near the bottom of the float range, either rounding to zero or becoming stuck at a positive float. `exp` of a number above about 709 overflows. If so, work with sums of logs, and subtract the maximum before any `exp`.
9. **What axes is the plot on?** Read the tick labels before reading the curve. A straight line means "additive," "exponential" or "power law" depending on which axes are logarithmic.
10. **Was the result checked by a different route?** Undo the logarithm with a power; compare a hand estimate from `ln 2` and `ln 10` with the library; test a claimed law at a pair of inputs where sum and product differ.

### Where this lives in real systems

Each pointer was opened and checked on 2026-12-08.

- **Log-probabilities added, not probabilities multiplied.** `item_logsum`, lines 568–589 of [`code/transformer_lbl/part7.py`](../../../code/transformer_lbl/part7.py), used in [Transformer line by line, part 7](../../../tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md). The same underflow experiment, taught from zero, is [Math 1D, unit L.16](../../../tutorial/00_math_foundations_1d_exponents_and_logarithms.md#underflow).
- **Softmax and log-softmax.** `softmax` and `log_softmax`, lines 64–72 of [`code/10_information_theory.py`](../../../code/10_information_theory.py), subtract the maximum before `np.exp`. The log-softmax then adds it back, which can lose the normalising term. Problem 5 keeps the final subtraction in shifted coordinates. Theory: [chapter 16, section 16.3](../../../tutorial/16_probability_and_information_theory.md#163-softmax-is-a-way-of-writing-down-a-categorical-distribution).
- **Cross-entropy from log-softmax.** `label_smoothed_loss` in [`code/transformer.py`](../../../code/transformer.py) computes `logp = logits.log_softmax(dim=-1)` at line 342. Why this loss: [chapter 16, section 16.4](../../../tutorial/16_probability_and_information_theory.md#164-maximum-likelihood-why-cross-entropy-is-the-objective).
- **Perplexity as `exp` of the loss.** Line 152 of [`code/03_train_tiny_gpt.py`](../../../code/03_train_tiny_gpt.py); lines 355–356 of `code/10_information_theory.py`; [chapter 16, section 16.7](../../../tutorial/16_probability_and_information_theory.md#167-perplexity-precisely).
- **A schedule with fractional negative exponents.** `noam_lr`, line 318 of `code/transformer.py`; [chapter 10, section 10.5](../../../tutorial/10_training_and_inference.md#105-the-learning-rate-schedule-eq-3).
- **Exponential moving averages.** [Chapter 18, section 18.3](../../../tutorial/18_optimization_deep_dive.md#183-deriving-the-optimizers-block-c).
- **Nats and bits.** [Math 1D, unit L.18](../../../tutorial/00_math_foundations_1d_exponents_and_logarithms.md#nats-bits).
- **Overflow and underflow in training.** [Chapter 40, section 40.3](../../../tutorial/40_numerics_and_mixed_precision.md#403-overflow-underflow-and-loss-scaling).

### A small investigation

**Question.** Does repeated float multiplication by a fixed `0<p<1` always reach exactly 0.0? If it does, at which n? How does the outcome depend on p?

**Prediction, written before running.** The smallest positive float is `2^(-1074)`, about `4.9×10^(-324)`. A result smaller than half of that, `2^(-1075)`, is nearer to zero than to the smallest float and should be stored as 0.0. So the product `p^n` should first become zero at the first n with `p^n < 2^(-1075)`. Take natural logs (direction kept): `n·ln(p) < -1075·ln 2`. Divide by `ln(p)`, which is negative (direction reversed): `n > 1075·ln 2/(-ln p)`. So the prediction is: first zero at `floor(1075·ln 2/(-ln p)) + 1`, with `1075·ln 2 ≈ 745.133` kept to every digit, as the program below does. (Rounding the numerator matters at p=0.5: there `1075·ln 2/ln 2` is exactly 1075, while `745.13/ln 2 ≈ 1074.995` has floor 1074, which would give 1075.) For p=0.5 that is `floor(1075) + 1 = 1076`; for p=0.1 it is 324; for p=0.01 it is 162; for p=0.9 it is 7073.

**Method.** For each p, multiply 1.0 by p repeatedly and count the multiplications until the product equals 0.0. Stop after 20,000 multiplications whatever happens, so that the program cannot run for ever.

**Criterion, decided before running.** The prediction is supported if the measured n equals the predicted n for all four values of p. One mismatch means the rounding model in the prediction is wrong somewhere.

<!-- run:014-25 -->
```python
import math

LIMIT = 1075 * math.log(2)        # a float product rounds to 0.0 once it is below 2**-1075
CAP = 20_000                      # stop after this many factors whatever happens

print("  p      predicted first zero   measured                      true ln(product) there")
for p in (0.5, 0.1, 0.01, 0.9):
    predicted = math.floor(LIMIT / -math.log(p)) + 1
    product, n = 1.0, 0
    while product > 0.0 and n < CAP:
        product = product * p
        n = n + 1
    if product == 0.0:
        measured = f"zero at n = {n}"
    else:
        measured = f"stuck at {product!r} for n = {n}"
    print(f"{p:5}   {predicted:10d}             {measured:28s}  {n * math.log(p):.1f}")
```
<!-- out:014-25 -->
```text
  p      predicted first zero   measured                      true ln(product) there
  0.5         1076             zero at n = 1075              -745.1
  0.1          324             zero at n = 324               -746.0
 0.01          162             zero at n = 162               -746.0
  0.9         7073             stuck at 2.5e-323 for n = 20000  -2107.2
```

How to read the program: `math.floor(x)` is the largest whole number not above x. The `while` loop repeats as long as the product is positive and fewer than `CAP` factors have been used. The last column approximates the log of the mathematical product, `n·ln(p)`, without forming that product. It is rounded to one decimal place.

**Result.** The criterion is *not* met. Two of four predictions are right (p=0.1 at 324, p=0.01 at 162). For p=0.5 the product becomes zero at 1075, one step earlier than predicted. For p=0.9 it never becomes zero: after 20,000 factors the float is stuck at `2.5e-323`, while the log of the true product is about -2107.2. The stored product is too large by hundreds of orders of magnitude.

Both failures have the same cause, and it was missing from the prediction: near the bottom of their range, floats are whole multiples of `2^(-1074)` and each multiplication is *rounded to the nearest multiple*. For p=0.5, the product at n=1075 is exactly `2^(-1075)`, exactly halfway between 0 and the smallest float; the tie is rounded to zero. The prediction used "less than," and the halfway case went the other way. For p=0.9, multiplying a small multiple of `2^(-1074)` by 0.9 and rounding to the nearest multiple gives the same multiple back, so the product stops shrinking. (`2.5e-323` is five times the smallest float; using the stored float, `5·float(0.9)` in exact arithmetic is `4.5 + 1/9007199254740992`, slightly above the halfway point, so rounding gives five units again.)

**What would have changed my mind, and what this changes.** Had all four matched, "a float product reaches zero when its true value passes the float range" would have stood. It does not. The corrected statement is weaker and more useful: *below about `10^(-308)` a float product is unreliable in either direction.* It may be zero when the truth is positive, or stuck at a positive value hundreds of orders of magnitude too large. A program that tests `product == 0.0` to detect underflow would have missed the p=0.9 case entirely. The sum of logs has neither problem: the last column gives close approximations in every row without forming the tiny products.

### Say it in one minute

"An exponential function has the variable in the exponent: b to the x, with a positive base. Each unit step in x multiplies the output by b, so exponentials describe constant-factor change, where lines describe constant-amount change. A logarithm is the inverse: log base b of y is the exponent that b needs to become y. So its input must be positive and its output is an exponent. Because logs are exponents, the exponent laws become log laws: the log of a product is the sum of the logs, the log of a quotient is the difference, the log of a power brings the exponent down in front. There is no rule that generally turns the log of a sum into a sum of logs. Any two bases differ by a constant factor: log base b of y is natural log of y over natural log of b. In machine learning this matters in four places. A sequence probability is a product that can round to zero or become stuck at a tiny positive float, so we add log-probabilities. The softmax turns scores into probabilities with e to the score, and the cross-entropy loss is minus the natural log of the probability of the right answer, computed as the log of the sum of shifted exponentials minus the shifted correct logit. Perplexity is e to the mean loss: the effective number of equally likely choices. And on logarithmic axes, exponentials and power laws become straight lines, which is how schedules and loss curves are read."

## More practice, fully worked

Eight new problems, from routine to hard. Try each before reading its solution.

### Problem 1 (by hand, routine)

Evaluate exactly: `log_2(64)`, `log_10(0.001)`, `log_5(1/25)`, `ln(e³)`, `27^(2/3)` and `log_4(8)`.

**Solution.**

1. `log_2(64)`: `2^x=64`. Powers of 2: 2, 4, 8, 16, 32, 64. That is `2^6`. Answer 6.
2. `log_10(0.001)`: `0.001 = 1/1000 = 10^(-3)`. Answer -3.
3. `log_5(1/25)`: `25=5^2`, so `1/25=5^(-2)`. Answer -2.
4. `ln(e³)`: the exponent that e needs to become `e³` is 3. Answer 3 (inverse property).
5. `27^(2/3)`: cube root of 27 is 3, because `3·3·3=27`. Then `3²=9`. Answer 9.
6. `log_4(8)`: `4^x=8`. Write both as powers of 2: `(2^2)^x = 2^3`, so `2^(2x)=2^3`. The exponential is one-to-one: `2x=3`, `x=3/2`. Check: `4^(3/2) = (√4)^3 = 2^3 = 8`. Check by change of base: `log_2(8)/log_2(4) = 3/2`.

### Problem 2 (by hand, with two memorised values)

Using only `ln 2 ≈ 0.693` and `ln 10 ≈ 2.303`, estimate `ln 8`, `ln 5`, `ln 0.5`, `log_2(1000)`, and the number of bits needed to count to one million (the smallest whole k with `2^k ≥ 10^6`).

**Solution.**

1. `ln 8 = ln(2^3) = 3·ln 2 ≈ 3·0.693 = 2.079`. Power law.
2. `ln 5 = ln(10/2) = ln 10 - ln 2 ≈ 2.303 - 0.693 = 1.610`. Quotient law.
3. `ln 0.5 = ln(1/2) = -ln 2 ≈ -0.693`. Reciprocal.
4. `log_2(1000) = ln(1000)/ln 2 = 3·ln 10/ln 2 ≈ 6.909/0.693 ≈ 9.97`. Change of base and power law.
5. `2^k ≥ 10^6` means `k ≥ log_2(10^6) = 6·ln 10/ln 2 ≈ 13.818/0.693 ≈ 19.94`. Ceiling: 20.
6. Check the last answer directly, with whole numbers: `2^10 = 1024`, so `2^20 = 1024² = 1,048,576 ≥ 1,000,000`, and `2^19 = 524,288 < 1,000,000`. So k=20.

<!-- run:014-26 -->
```python
import math

ln2, ln10 = 0.693, 2.303
print("ln 8      by hand", round(3 * ln2, 3), "   library", round(math.log(8), 4))
print("ln 5      by hand", round(ln10 - ln2, 3), "   library", round(math.log(5), 4))
print("ln 0.5    by hand", -ln2, "  library", round(math.log(0.5), 4))
print("log2 1000 by hand", round(3 * ln10 / ln2, 2), "   library", round(math.log2(1000), 4))
print("log2 1e6  by hand", round(6 * ln10 / ln2, 2), "  library", round(math.log2(1e6), 4))
print("2**19 =", 2**19, "  10**6 =", 10**6, "  2**20 =", 2**20)
```
<!-- out:014-26 -->
```text
ln 8      by hand 2.079    library 2.0794
ln 5      by hand 1.61    library 1.6094
ln 0.5    by hand -0.693   library -0.6931
log2 1000 by hand 9.97    library 9.9658
log2 1e6  by hand 19.94   library 19.9316
2**19 = 524288   10**6 = 1000000   2**20 = 1048576
```

The hand estimates agree with the library to two or three digits. The largest gap is in the last row, 19.94 against 19.9316: the three-digit values of `ln 2` and `ln 10` were divided and multiplied by 6, which enlarges their rounding. The whole-number conclusion, 20 bits, is not affected, and the last line confirms it exactly.

### Problem 3 (find and repair the error)

A solution reads: "`ln(x)+ln(x+3)=ln(10)`. Combine: `ln(x²+3x)=ln(10)`, so `x²+3x-10=0`, so `(x+5)(x-2)=0`. The solutions are x=-5 and x=2." Find the error, repair it, and explain where the wrong candidate came from.

**Solution.** The algebra is correct line by line. The error is that the domain of the original equation was never stated, so a candidate outside it was reported.

1. Domain: `ln(x)` needs x>0; `ln(x+3)` needs x>-3. Both: x>0.
2. Product law, valid on the domain: `ln(x(x+3))=ln(10)`.
3. `ln` is one-to-one: `x²+3x=10`.
4. `x²+3x-10=(x+5)(x-2)=0`: candidates -5 and 2.
5. Domain check: 2>0, allowed. -5 is not greater than 0, rejected.
6. Check 2 in the original: `ln(2)+ln(5)=ln(10)`. True.
7. Where -5 came from: at -5 the merged argument is `(-5)(-2)=10`, positive, so the merged equation accepts it. The original would need `ln(-5)` and `ln(-2)`. Merging two logs replaced the condition "x>0 and x+3>0" with the weaker condition "x(x+3)>0."

The only solution is x=2.

### Problem 4 (explain aloud)

Explain aloud, to someone who knows the exponent laws, why the logarithm of a product is the sum of the logarithms, and why there is no such rule for the logarithm of a sum.

**Model answer.** "A logarithm is an exponent. Log base b of u is the exponent r with b to the r equal to u, and log base b of v is the exponent s with b to the s equal to v. Multiply u and v: b to the r times b to the s is b to the power of the sum of r and s, because multiplying powers of the same base adds the exponents. So the exponent that b needs to become u times v is r plus s, and that is the statement: log of u v equals log u plus log v. It needs u and v positive, so that their logs exist. Adding powers does not generally add their exponents. With base two and r=s=3, eight plus eight is sixteen, or two to the fourth power; adding the exponents would give two to the sixth power, sixty-four. Factoring gives `b^r+b^s = b^r·(1+b^(s-r))`. The product law then gives logarithm `r+log_b(1+b^(s-r))`. A logarithm of a sum remains. A quick test shows the tempting rule is false: with base ten, log of ten plus ten is log of twenty, about one point three, but log ten plus log ten is two."

What makes this answer complete: it states what a logarithm is before using it, it names the exponent law that does the work, it states the hypothesis, and it gives a counterexample at inputs where the sum and the product differ.

### Problem 5 (coding)

Write `log_softmax(logits)` and `cross_entropy(logits, correct)` in plain Python so that they work for very large and very negative logits. Test on `[2, 1, 0]`, `[1002, 1001, 1000]`, `[-1000, -1001, -1002]` and `[0, 0, 0]`, then add `[1e17, 1e17, 1e17]` and `[-1e17, -1e17, -1e17]`, with the first class correct. Predict the six losses before running. Assume a nonempty list of finite logits whose shifted differences fit in floats.

**Solution.** The first three lists have the same *differences* between logits (2, 1, 0 after subtracting the smallest), so they must give the same log-probabilities and the same loss, 0.4076 from the lesson. The last three lists are uniform over three classes: loss `ln 3 ≈ 1.0986`.

<!-- run:014-27 -->
```python
import math


def log_softmax(logits):
    biggest = max(logits)
    shifted = [z - biggest for z in logits]
    total = sum(math.exp(z) for z in shifted)
    log_total = math.log(total)
    return [z - log_total for z in shifted]


def cross_entropy(logits, correct):
    return -log_softmax(logits)[correct]


for logits in ([2.0, 1.0, 0.0], [1002.0, 1001.0, 1000.0], [-1000.0, -1001.0, -1002.0], [0.0, 0.0, 0.0], [1e17] * 3, [-1e17] * 3):
    lp = log_softmax(logits)
    print(logits, "->", [round(v, 4) for v in lp], " probs sum to", round(sum(math.exp(v) for v in lp), 12),
          " loss for class 0:", round(cross_entropy(logits, 0), 4))
```
<!-- out:014-27 -->
```text
[2.0, 1.0, 0.0] -> [-0.4076, -1.4076, -2.4076]  probs sum to 1.0  loss for class 0: 0.4076
[1002.0, 1001.0, 1000.0] -> [-0.4076, -1.4076, -2.4076]  probs sum to 1.0  loss for class 0: 0.4076
[-1000.0, -1001.0, -1002.0] -> [-0.4076, -1.4076, -2.4076]  probs sum to 1.0  loss for class 0: 0.4076
[0.0, 0.0, 0.0] -> [-1.0986, -1.0986, -1.0986]  probs sum to 1.0  loss for class 0: 1.0986
[1e+17, 1e+17, 1e+17] -> [-1.0986, -1.0986, -1.0986]  probs sum to 1.0  loss for class 0: 1.0986
[-1e+17, -1e+17, -1e+17] -> [-1.0986, -1.0986, -1.0986]  probs sum to 1.0  loss for class 0: 1.0986
```

Line by line: `biggest = max(logits)` is the constant to subtract. `shifted` stores each logit minus the maximum. `total = sum(math.exp(z) for z in shifted)` adds exponentials of numbers that are all zero or negative, so each is between 0 and 1 and nothing overflows; the largest contributes exactly 1, so the total is at least 1 and its logarithm exists. `log_total = math.log(total)` keeps the normalising term small. `return [z - log_total for z in shifted]` gives one log-probability per class without adding the maximum back. `cross_entropy` picks the entry of the correct class and negates it. The output confirms the prediction: three identical rows of log-probabilities, loss 0.4076, and three uniform rows with loss 1.0986, even at ±`1e17`. In every row the sum of `e^(log-prob)` prints as 1.0 to twelve decimal places. A direct `math.exp(1002.0)` would have raised `OverflowError`, and `math.exp(-1000.0)` returns `0.0`, which would make the direct formula divide zero by zero.

### Problem 6 (connects to machine learning: how long an average remembers)

An exponential moving average with factor β gives a gradient from k steps ago a weight proportional to `β^k` (see [chapter 18, section 18.3](../../../tutorial/18_optimization_deep_dive.md#183-deriving-the-optimizers-block-c)). After how many whole steps has that weight fallen to at most 1% of its starting size, for β=0.9, β=0.99 and β=0.999?

**Solution.**

1. Condition: `β^k ≤ 0.01`.
2. Apply `ln` (increasing, direction kept): `k·ln(β) ≤ ln(0.01)`.
3. β is between 0 and 1, so `ln(β)` is negative. Dividing reverses the direction: `k ≥ ln(0.01)/ln(β)`.
4. `ln(0.01) = ln(10^(-2)) = -2·ln 10 ≈ -4.6052`.
5. β=0.9: `ln(0.9) ≈ -0.10536`. Quotient: `4.6052/0.10536 ≈ 43.71`. Ceiling: 44.
6. β=0.99: `ln(0.99) ≈ -0.010050`. Quotient ≈ 458.2. Ceiling: 459.
7. β=0.999: `ln(0.999) ≈ -0.0010005`. Quotient ≈ 4602.9. Ceiling: 4603.
8. Check each answer and its neighbour by direct evaluation (the program does this).

<!-- run:014-28 -->
```python
import math

for beta in (0.9, 0.99, 0.999):
    estimate = math.log(0.01) / math.log(beta)
    k = math.ceil(estimate)
    print(f"beta={beta}: estimate {estimate:.3f}, first whole k = {k}, "
          f"beta**(k-1) = {beta**(k - 1):.6f}, beta**k = {beta**k:.6f}")
print("rule of thumb ln(100) / (1 - beta):", [round(math.log(100) / (1 - beta), 1) for beta in (0.9, 0.99, 0.999)])
```
<!-- out:014-28 -->
```text
beta=0.9: estimate 43.709, first whole k = 44, beta**(k-1) = 0.010775, beta**k = 0.009698
beta=0.99: estimate 458.211, first whole k = 459, beta**(k-1) = 0.010021, beta**k = 0.009921
beta=0.999: estimate 4602.867, first whole k = 4603, beta**(k-1) = 0.010009, beta**k = 0.009999
rule of thumb ln(100) / (1 - beta): [46.1, 460.5, 4605.2]
```

In each row `beta**(k-1)` is above 0.01 and `beta**k` is at or below it, so the ceilings are right. The pattern: each extra 9 in β multiplies the memory by about ten. Use the earlier small-x approximation `ln(1+x) ≈ x`. Set `x=β-1`; when β is close to 1, x is close to zero and `1+x=β`. Substitution gives `ln(β) ≈ β-1`. Negate both sides: `-ln(β) ≈ 1-β`. This gives the rule of thumb in the last line, `ln(100)/(1-β)`: 46.1, 460.5 and 4605.2, each within a few steps of the exact answers. Research consequence: an average with β=0.999 still carries 1% of a gradient from 4600 steps ago. After a sudden change in the gradients, such an average needs thousands of steps to catch up.

### Problem 7 (connects to machine learning: cross-entropy and perplexity by hand)

(a) A model outputs the logits `(3, 1, 1)`. Compute the softmax probabilities and the cross-entropy loss when the correct class is the second, and when it is the first. Use `e³ ≈ 20.0855` and `e ≈ 2.7183`. (b) A language model gives the three tokens of a sentence the probabilities 0.5, 0.1 and 0.02. Compute the log-probability of the sentence, the mean loss per token, and the perplexity.

**Solution (a).**

1. Exponentials: `e^3 ≈ 20.0855`, `e^1 ≈ 2.7183`, `e^1 ≈ 2.7183`.
2. Sum: `20.0855 + 2.7183 + 2.7183 = 25.5221`.
3. `p₁ ≈ 20.0855/25.5221 ≈ 0.7870`.
4. `p₂ = p₃ ≈ 2.7183/25.5221 ≈ 0.1065`.
5. Check: `0.7870 + 0.1065 + 0.1065 = 1.0000`.
6. Log-sum-exp: `ln(25.5221) ≈ 3.2395`.
7. Loss if the second class is correct: `3.2395 - 1 = 2.2395`.
8. Loss if the first class is correct: `3.2395 - 3 = 0.2395`.
9. Compare with the uniform-guess loss `ln 3 ≈ 1.0986`: when the second class is the right one, this confident model does worse than guessing.

**Solution (b).**

1. `ln(0.5) = -ln 2 ≈ -0.6931`.
2. `ln(0.1) = -ln 10 ≈ -2.3026`.
3. `ln(0.02) = ln(2/100) = ln 2 - 2·ln 10 ≈ 0.69315 - 4.60517 = -3.91202 ≈ -3.9120`. Five decimals are carried and four kept: with four-decimal inputs, `0.6931 - 4.6052 = -3.9121`, one unit off in the last place.
4. Log-probability of the sentence, by the product law, with the five-decimal values `ln 2 ≈ 0.69315` and `ln 10 ≈ 2.30259`: `-0.69315 - 2.30259 - 3.91202 = -6.90776 ≈ -6.9078`. (The four-decimal values `-0.6931 - 2.3026 - 3.9120` add to `-6.9077`: three roundings can add up to one unit in the last place.)
5. Check: the product of the probabilities is `0.5·0.1·0.02 = 0.001`, and `ln(0.001) = -3·ln 10 ≈ -6.9078`.
6. Mean loss per token: `6.9078/3 = 2.3026` nats.
7. Perplexity: approximately `e^2.3026`, close to 10. The exact mean loss is `ln 10`, so the exact perplexity is `e^(ln 10)=10`.
8. Check by the geometric mean: the cube root of `1/0.001 = 1000` is 10.

<!-- run:014-29 -->
```python
import math

logits = [3.0, 1.0, 1.0]
total = sum(math.exp(z) for z in logits)
print("sum of e**z :", round(total, 4))
print("softmax     :", [round(math.exp(z) / total, 4) for z in logits])
print("loss, correct class is the second:", round(math.log(total) - logits[1], 4))
print("loss, correct class is the first :", round(math.log(total) - logits[0], 4))

probs = [0.5, 0.1, 0.02]
losses = [-math.log(p) for p in probs]
print("per-token losses:", [round(v, 4) for v in losses])
print("sum:", round(sum(losses), 4), " mean:", round(sum(losses) / 3, 4))
print("perplexity:", round(math.exp(sum(losses) / 3), 6))
```
<!-- out:014-29 -->
```text
sum of e**z : 25.5221
softmax     : [0.787, 0.1065, 0.1065]
loss, correct class is the second: 2.2395
loss, correct class is the first : 0.2395
per-token losses: [0.6931, 2.3026, 3.912]
sum: 6.9078  mean: 2.3026
perplexity: 10.0
```

Every printed value matches the hand steps. On average this model was as unsure as a fair choice among 10 tokens, although its three probabilities were very different. The one token with probability 0.02 contributes 3.912 of the total loss 6.9078, more than half.

### Problem 8 (hard: the log of a sum of exponentials)

For real numbers a and b, show that `ln(e^a + e^b) = max(a,b) + ln(1 + e^(-|a-b|))`. Use it to evaluate `ln(e^1000 + e^999)` by hand. Then show that for n real numbers with largest value m, the log-sum-exp L satisfies `m ≤ L ≤ m + ln(n)`, and say when each end is reached.

**Solution.** Suppose a≥b; the other case is the same with the letters exchanged. Then `max(a,b)=a` and `|a-b|=a-b`.

1. Factor `e^a` out of the sum: `e^a + e^b = e^a·(1 + e^b/e^a)`.
2. Exponent law for division, as in the quotient law above (`1/e^a = e^(-a)`, then add exponents): `e^b/e^a = e^b·e^(-a) = e^(b-a) = e^(-(a-b))`.
3. So `e^a + e^b = e^a·(1 + e^(-(a-b)))`.
4. Take `ln` and apply the product law (both factors are positive): `ln(e^a) + ln(1 + e^(-(a-b)))`.
5. Inverse property: `ln(e^a) = a`. Result: `a + ln(1 + e^(-(a-b)))`, which is the claim.
6. With a=1000, b=999: `1000 + ln(1 + e^(-1)) ≈ 1000 + ln(1.3679) ≈ 1000 + 0.3133 = 1000.3133`.

The exponential on the right is of a number that is zero or negative, so it is between 0 and 1 and cannot overflow. The formula is safe for any a and b.

Now the bounds, for numbers `z₁, …, zₙ` with largest value m.

1. Factor out `e^m`: the sum of the `e^(zᵢ)` equals `e^m` times the sum of the `e^(zᵢ-m)`.
2. Each `zᵢ-m ≤ 0`, so each `e^(zᵢ-m)` is greater than 0 and at most 1.
3. The term with `zᵢ=m` is `e^0=1`. So the sum of the `e^(zᵢ-m)` is at least 1.
4. There are n terms, each at most 1. So that sum is at most n.
5. Take `ln` of `e^m·(sum)`: `L = m + ln(sum)`, with `1 ≤ sum ≤ n`.
6. `ln` is increasing: `ln 1 ≤ ln(sum) ≤ ln n`, that is `0 ≤ ln(sum) ≤ ln n`.
7. So `m ≤ L ≤ m + ln(n)`.
8. The upper end is reached when every term is 1: all the numbers are equal. The lower end is approached, never reached for n≥2, when the other numbers are far below m, so that their terms are close to 0.

<!-- run:014-30 -->
```python
import math

a, b = 1000.0, 999.0
by_formula = max(a, b) + math.log1p(math.exp(-abs(a - b)))
print("max + log1p(exp(-|a-b|)) =", by_formula)
print("1 + ln(1 + 1/e) with small numbers:", 1 + math.log(1 + math.exp(-1)), " ln(e**1 + e**0) =", math.log(math.e + 1))
for logits in ([5.0, 5.0, 5.0, 5.0], [5.0, -50.0, -50.0, -50.0]):
    m = max(logits)
    lse = m + math.log(sum(math.exp(z - m) for z in logits))
    print(logits, " max =", m, " log-sum-exp =", round(lse, 6), " max + ln(n) =", round(m + math.log(len(logits)), 6))
```
<!-- out:014-30 -->
```text
max + log1p(exp(-|a-b|)) = 1000.3132616875182
1 + ln(1 + 1/e) with small numbers: 1.3132616875182228  ln(e**1 + e**0) = 1.3132616875182228
[5.0, 5.0, 5.0, 5.0]  max = 5.0  log-sum-exp = 6.386294  max + ln(n) = 6.386294
[5.0, -50.0, -50.0, -50.0]  max = 5.0  log-sum-exp = 5.0  max + ln(n) = 6.386294
```

The first line is step 6: 1000.3132616875182. The second checks the identity on numbers small enough for the direct formula, a=1 and b=0: both routes give 1.3132616875182228. The last two lines show the two ends of the bound for n=4: four equal logits attain the upper bound exactly in mathematics; the displayed value is rounded, `m + ln 4 ≈ 6.386294`; one logit far above the rest gives 5.0 to six decimal places. This is why the log-sum-exp is called a "smooth maximum," and why the cross-entropy loss `L - z_correct` is close to zero when the correct logit is far above all the others.

## Notebook

The companion notebook is the workbench for this lesson: [`notebooks/prereq_steps/pq014_exponentials_and_logarithms.ipynb`](../../../notebooks/prereq_steps/pq014_exponentials_and_logarithms.ipynb) (its source of truth is the paired `.py` file beside it). It follows the lesson's order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and followed by "What to notice." It redraws all eight figures of this lesson. You can change the base and the growth factor of the two rules and switch the vertical axis between ordinary and logarithmic, change the number bisected for in the "which exponent?" search, change the logits of a softmax and watch the probabilities and the loss, change the per-token probability and the length of a sequence to move the point of underflow, and change the warm-up of the learning-rate schedule. It ends with five "Try it" exercises whose answer cells run. Values meant to be changed are marked `# <- edit me`.

## Sources

Every URL below was opened on 2026-12-08 and checked to say what is cited. The list of what was checked, with the supporting phrase from each page, is in `runs/prereq_steps_20261208/014_sources_checked.md`.

**Primary sources**

1. *math — Mathematical functions*, Python 3.13 documentation, Python Software Foundation. <https://docs.python.org/3.13/library/math.html> (accessed 2026-12-08). States that `math.log` with one argument is the natural logarithm and with two arguments is "calculated as `log(x)/log(base)`"; that `log2` and `log10` are "usually more accurate" than the two-argument form; that `log1p` "is calculated in a way which is accurate for x near zero"; that `expm1` avoids the "significant loss of precision" of `exp(x) - 1`; that `exp` returns e raised to x; the rule and defaults of `math.isclose`; that `ceil` returns "the smallest integer greater than or equal to x"; and that the current implementation raises `ValueError` for invalid operations such as `log(0.0)` and `OverflowError` for results that overflow, "for example, `exp(1000.0)`". Used in: the definition, laws, threshold, products-and-sums and Python sections.
2. *6. Expressions*, The Python Language Reference 3.13. <https://docs.python.org/3.13/reference/expressions.html> (accessed 2026-12-08). States that `^` is the bitwise XOR, that `-1**2` results in `-1`, and that "Raising a negative number to a fractional power results in a complex number." Used in: the first section.
3. *sys — System-specific parameters and functions*, Python 3.13 documentation. <https://docs.python.org/3.13/library/sys.html> (accessed 2026-12-08). `sys.float_info.min` is "The minimum representable positive normalized float," and `math.ulp(0.0)` gives "the smallest positive denormalized representable float." Used in: the products-and-sums section and the small investigation.
4. *15. Floating-Point Arithmetic: Issues and Limitations*, The Python Tutorial 3.13. <https://docs.python.org/3.13/tutorial/floatingpoint.html> (accessed 2026-12-08). Floats are binary fractions; IEEE 754 binary64 has 53 bits of precision. Used wherever a float result differs from the exact one.
5. *numpy.log* and *numpy.logaddexp*, NumPy v2.5 Manual. <https://numpy.org/doc/2.5/reference/generated/numpy.log.html>, <https://numpy.org/doc/2.5/reference/generated/numpy.logaddexp.html> (accessed 2026-12-08). `numpy.log` is the "Natural logarithm, element-wise"; its example shows the logarithm of 0 as `-inf`, and its notes say values that cannot be expressed as a real number yield `nan`. `logaddexp` is the "Logarithm of the sum of exponentiations of the inputs," useful "where the calculated probabilities of events may be so small as to exceed the range of normal floating point numbers." Used in: the Python section.
6. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin, "Attention Is All You Need," arXiv:1706.03762 (submitted 12 June 2017; version 7 read). <https://arxiv.org/abs/1706.03762>, text at <https://arxiv.org/html/1706.03762v7> (accessed 2026-12-08). Section 5.3 gives the learning-rate formula `lrate = d_model^(-0.5) · min(step_num^(-0.5), step_num · warmup_steps^(-1.5))`, describes it as "increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number," and states "We used warmup_steps=4000." The caption of Table 3 says "Listed perplexities are per-wordpiece … and should not be compared to per-word perplexities." Used in: the first section, the schedule idea and its picture.
7. *Perplexity of fixed-length models*, Hugging Face Transformers documentation. <https://huggingface.co/docs/transformers/perplexity> (accessed 2026-12-08). "Perplexity is defined as the exponentiated average negative log-likelihood of a sequence," and "This is also equivalent to the exponentiation of the cross-entropy between the data and model predictions." Used in: the perplexity idea.
8. *CrossEntropyLoss* and *torch.logsumexp*, PyTorch 2.15 documentation. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html>, <https://docs.pytorch.org/docs/2.15/generated/torch.logsumexp.html> (accessed 2026-12-08). "The input is expected to contain the unnormalized logits for each class"; the class-index case "is equivalent to applying LogSoftmax on an input, followed by NLLLoss"; for `logsumexp`, "The computation is numerically stabilized." Used in: the softmax and stable-computation ideas.

**Secondary sources to expand with**

- *College Algebra 2e*, OpenStax (Rice University), section 6.1 "Exponential Functions." <https://openstax.org/books/college-algebra-2e/pages/6-1-exponential-functions> (accessed 2026-12-08). Constant percentage change against constant amount, with many worked examples and compound interest.
- *College Algebra 2e*, OpenStax, section 6.3 "Logarithmic Functions." <https://openstax.org/books/college-algebra-2e/pages/6-3-logarithmic-functions> (accessed 2026-12-08). Converting between logarithmic and exponential form; common and natural logarithms. Note that it writes bare `log` for base 10.
- *College Algebra 2e*, OpenStax, section 6.5 "Logarithmic Properties." <https://openstax.org/books/college-algebra-2e/pages/6-5-logarithmic-properties> (accessed 2026-12-08). The product, quotient and power rules and change of base, with practice in expanding and condensing.
- David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic," *Computing Surveys*, March 1991. <https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html> (accessed 2026-12-08). The reference for rounding, cancellation and the limits of float range that lie behind the underflow and `log1p` material.

**Unverified**

- Ian Goodfellow, Yoshua Bengio and Aaron Courville, *Deep Learning* (MIT Press), chapter 4 "Numerical Computation," is the usual textbook reference for underflow, overflow and the stabilised softmax. The page <https://www.deeplearningbook.org/contents/numerical.html> could not be read in full on 2026-12-08 (the fetched text was cut off before section 4.1), so its wording was not checked and nothing in this lesson relies on it.
- The explanation in the small investigation of *why* the product for p=0.9 stays at `2.5e-323` (rounding 4.5 units up to 5 because the float `0.9` is slightly above nine tenths) is this lesson's own reasoning from the IEEE 754 rounding rule. The measured behaviour is from the run shown; the explanation was not checked against an external source.
