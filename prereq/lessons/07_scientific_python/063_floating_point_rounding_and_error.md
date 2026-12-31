# 063 Floating point rounding and error

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The added snippets were run with Python 3.13.5 and NumPy 2.5.4 on 2026-12-08; the two code blocks of the original "Translation practice" section were run again on that interpreter and print the same lines.

## Prerequisites

Use lesson 031's distinction between integers and floats, binary powers, absolute values, and calculus derivatives from lessons 039–041. Review geometric series and recurrences in lesson 015, induction in 010, and binomial coefficients in 019 for the summation proof. Python loops, imports, and generators come from lessons 032–034 and 059. Lessons 061–062 explain array operations as exact finite-dimensional maps. This lesson asks how a finite representation changes their evaluation. The examples require only Python's standard library; no NumPy behavior is assumed.

**A correction to the text above.** The original prerequisite paragraph says the examples require only the standard library. The added layer also uses NumPy, and snippet 063-13 uses PyTorch for bfloat16. Use the repository environment, which supplies both. Each example explains the library operations it uses.

## Learning goals

Describe the binary64 numbers and distinguish normal values, subnormal values, zero, and exceptional values. Prove a scoped relative rounding bound and a sequential-summation absolute error bound. Separate representation error, arithmetic error, and input conditioning. Inspect neighboring floats and compare an explicit accumulation loop, current Python sum, and math.fsum without attributing one algorithm's guarantee to another.

## State the observed environment and the mathematical model separately

The **radix** is the base of a positional number system: ten for decimal and two for binary. In a representation consisting of a sign, a digit sequence, and a power of the radix, the digit sequence is the **significand** and the power's index is the **exponent**. For example, decimal 6.25×10³ has significand 6.25 and exponent three. Floating point permits the exponent to vary while the available number of significand digits stays fixed. **Rounding** replaces an exact value by a representable value according to a specified rule.

The course CLI on host `example-gpu-host` was checked on 2026-10-04: CPython 3.14.8, Linux, aarch64. Its `sys.float_info` reports radix two, significand precision 53, `min_exp` −1021, `max_exp` 1024, and rounding indicator one. The documentation defines those attributes using the underlying C floating-point constants; the rounding indicator describes the mode at interpreter startup. Its value one denotes nearest rounding. These observations identify this environment, not every possible Python platform. [Python float information](https://docs.python.org/3.14/library/sys.html#sys.float_info).

We analyze the **binary64 model** with 53 significant binary digits, the exponent range below, and rounding to nearest with ties to even. A bit is a binary digit zero or one. The model uses one sign bit, eleven exponent bits, and 52 stored fraction bits. It includes **gradual underflow**: increasingly small nonzero values remain representable below the normal range, with decreasing relative precision, as derived below. Its representation agrees with the inspected properties. A **correctly rounded operation** returns the result of applying the specified rounding rule to the exact mathematical operation on its stored inputs. Proofs about such operations are conditional on that arithmetic model; the probe does not certify every compiler option, library function, hardware instruction, or future process state.

### Step by step: the words radix, significand and exponent, and what the machine reports

This part takes the section above one idea at a time: how a number is written in base two, what "a fixed number of significand digits with a moving exponent" means, what your own interpreter reports about its floats, and what the phrase "correctly rounded" promises.

#### Idea 1: positional notation in base two

**Say it aloud.** Read `110.01` in base two digit by digit: "one one zero point zero one, base two". Do not say "one hundred ten point zero one": that reading is base ten and names a different number. Read it by meaning as "one four, one two, no ones, no halves, one quarter". Read `6.25 = 1.5625 × 2²` as "six point two five equals one point five six two five times two squared"; by meaning, "a number between one and two, scaled by a power of two".

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* A numeral: a way of writing one number. `6.25` (base ten) and `110.01` (base two) are two spellings of the same number, as "six and a quarter" is a third.
2. *What does each position mean?* In base ten the places are worth `..., 100, 10, 1, 1/10, 1/100, ...`: each place is ten times the place to its right. In base two the places are worth `..., 4, 2, 1, 1/2, 1/4, 1/8, ...`: each place is two times the place to its right. The base is also called the **radix**.
3. *What digits are allowed?* In base two only `0` and `1`. One binary digit is one **bit**.
4. *What is fixed and what varies?* The place values are fixed by the base. The digits vary from number to number.
5. *What is the smallest example?* `0.1` in base two is one half. `0.01` in base two is one quarter. `10` in base two is two.
6. *What is it not saying?* The point in `110.01` is a **binary point**, not a decimal point. The digits after it count halves, quarters and eighths, not tenths and hundredths.

**By hand, every step.** Write `6.25` in base two. Do the whole part and the part after the point separately.

Whole part, 6. Divide by two again and again; the remainders are the bits, last one first.

1. `6 ÷ 2 = 3` remainder `0`. The ones bit is `0`. (Division with remainder: `6 = 2 × 3 + 0`.)
2. `3 ÷ 2 = 1` remainder `1`. The twos bit is `1`. (`3 = 2 × 1 + 1`.)
3. `1 ÷ 2 = 0` remainder `1`. The fours bit is `1`. (`1 = 2 × 0 + 1`.)
4. The quotient is 0, so stop. Read the remainders from the last to the first: `110`.

Part after the point, 0.25. Multiply by two again and again; the whole part that appears is the next bit.

5. `0.25 × 2 = 0.5`. The whole part is `0`. The halves bit is `0`. Keep `0.5`. (Doubling moves the binary point one place to the right, as multiplying by ten moves a decimal point.)
6. `0.5 × 2 = 1.0`. The whole part is `1`. The quarters bit is `1`. Keep `0.0`.
7. Nothing is left, so stop. The bits after the point are `01`.
8. Join the two parts: `6.25` in base ten is `110.01` in base two.

Check by a different route: add the place values. `1 × 4 + 1 × 2 + 0 × 1 + 0 × 1/2 + 1 × 1/4 = 4 + 2 + 1/4 = 6.25`. The check agrees.

Now move the binary point so that exactly one nonzero digit stands before it. This is scientific notation in base two.

9. `110.01 = 1.1001 × 2²`. (Moving the binary point two places to the left divides by `2² = 4`, so multiply by `2²` to keep the value.)
10. The digit sequence `1.1001` is the **significand**. Its value is `1 + 1/2 + 0/4 + 0/8 + 1/16 = 1.5625`.
11. The index `2` on the power of two is the **exponent**.

Check: `1.5625 × 4 = 6.25`. The check agrees.

**In Python, line by line.** The snippet does steps 1 to 8 for any nonnegative exact fraction. It is plain Python with `fractions.Fraction`, so no rounding takes place inside it.

<!-- run:063-01 -->
```python
from fractions import Fraction

def binary_digits(value, places):
    whole = int(value)                 # the part before the point
    rest = value - whole               # the part after the point, 0 <= rest < 1
    left = ""
    while whole > 0:
        left = str(whole % 2) + left   # remainder on division by two is the next digit
        whole = whole // 2
    right = ""
    for place in range(places):
        rest = rest * 2                # doubling moves the binary point one place right
        digit = int(rest)              # the digit that crossed the point: 0 or 1
        right = right + str(digit)
        rest = rest - digit
        if rest == 0:
            break
    return (left or "0") + "." + right, rest

for value in [Fraction(25, 4), Fraction(3, 4), Fraction(5, 8), Fraction(1, 10)]:
    digits, left_over = binary_digits(value, 12)
    print(f"{str(value):>5} = {float(value):<6} decimal = {digits} binary, left over {left_over}")
```
<!-- out:063-01 -->
```text
 25/4 = 6.25   decimal = 110.01 binary, left over 0
  3/4 = 0.75   decimal = 0.11 binary, left over 0
  5/8 = 0.625  decimal = 0.101 binary, left over 0
 1/10 = 0.1    decimal = 0.000110011001 binary, left over 3/5
```

Line by line:

- `from fractions import Fraction` makes the exact rational type available. Say: "from fractions import Fraction".
- `def binary_digits(value, places):` defines a function with two parameters: the exact number and the largest count of bits to produce after the point.
- `whole = int(value)` keeps the part before the point. For `Fraction(25, 4)`, `whole` holds `6`. `rest = value - whole` holds `Fraction(1, 4)`.
- `while whole > 0:` repeats while there is something left to divide. Inside it, `whole % 2` is the remainder on division by two (the next bit) and `whole // 2` is the quotient. `left = str(whole % 2) + left` puts the new bit in front of the bits found so far, which is why the remainders come out "last one first". Say: "left gets the text of whole modulo two, joined in front of left".
- `for place in range(places):` runs the doubling step at most `places` times.
- `rest = rest * 2` doubles. `digit = int(rest)` is the whole part that appeared, `0` or `1`. `rest = rest - digit` removes it. `right = right + str(digit)` appends the bit.
- `if rest == 0: break` stops when nothing is left.
- `return (left or "0") + "." + right, rest` returns two things: the text of the binary numeral, and what was still left over when the function stopped. `left or "0"` gives `"0"` when `left` is the empty text.
- The last three lines call the function on four numbers and print one row for each.

Read the output. The first three rows end with `left over 0`: those numbers have a finite binary numeral. The last row, `1/10`, does not: after twelve bits there is still `3/5` of the last place left over. The section "A displayed decimal is not the stored rational number" below proves that this never ends.

**Common mistake.** Reading the binary numeral as if it were decimal. `0.1` in base two is one half, not one tenth. The row for `5/8` shows `0.101`: that is `1/2 + 1/8 = 5/8 = 0.625`, not "zero point one zero one" of anything in base ten. To notice the mistake, add the place values and compare with the number you started from. The repair is to say the base every time: "zero point one zero one, base two".

#### Idea 2: floating point keeps the digit count fixed and lets the exponent move

**Say it aloud.** "A floating-point number is a sign, a significand with a fixed number of digits, and an exponent." By meaning: "I may keep 53 binary digits of the number, wherever its binary point is."

**How to think about it.**

1. *What kind of object is a float?* One number chosen from a finite list. The list contains every number of the form "sign, 53 binary digits, power of two" with the exponent in an allowed range.
2. *What is fixed?* The count of significand digits: 53 bits in binary64. *What varies?* The digits, the exponent and the sign.
3. *Why "floating"?* The binary point is not at a fixed place. `1.1001 × 2²` and `1.1001 × 2⁻⁷` use the same five digits; the exponent slides the point.
4. *What would break it?* A number that needs more than 53 binary digits (it must be rounded), or an exponent outside the allowed range (overflow or underflow).
5. *What is it not saying?* "53 bits" does not mean "53 bits after the point". It means 53 significant bits in total, counted from the first `1`.

A decimal picture of the same design: allow three significant decimal digits and any exponent. Then `6.25 × 10³` is allowed and `6.257 × 10³` is not; it must become `6.26 × 10³`. Replacing `6257` by `6260` is **rounding**. The error is `3`, small next to `6260`. In the same three-digit format the number `0.00625` is `6.25 × 10⁻³`, stored exactly. The format keeps the same number of digits for large and small numbers. That is the whole idea.

#### Idea 3: what your interpreter reports

**Say it aloud.** Read `sys.float_info.mant_dig` as "sys dot float info dot mant dig"; by meaning, "the number of base-two digits in the significand of a float on this machine". Read `sys.float_info.epsilon` as "the gap between one and the next float above one".

**How to think about it.** Two different things are on the table, and the section's title tells you to keep them apart.

1. *An observation.* What this interpreter, on this machine, today, reports about its `float` type. It is a fact about one environment.
2. *A model.* The binary64 rules: 53 significant bits, exponents from −1022 to 1023, round to nearest with ties to even. Proofs are about the model.
3. *The link.* If the observation matches the model's parameters, the proofs apply to this machine as far as the machine follows the model. A printed `53` does not prove that every library function rounds correctly.

**In Python, line by line.** Standard library only.

<!-- run:063-02 -->
```python
import sys

info = sys.float_info
print("radix (the base)            :", info.radix)
print("mant_dig (significand bits) :", info.mant_dig)
print("min_exp, max_exp            :", info.min_exp, info.max_exp)
print("rounds (1 means to nearest) :", info.rounds)
print("epsilon                     :", info.epsilon, "=", info.epsilon.hex())
print("min (smallest normal)       :", info.min, "=", info.min.hex())
print("max (largest finite)        :", info.max, "=", info.max.hex())
print("epsilon == 2**-52           :", info.epsilon == 2.0**-52)
print("min == 2**(min_exp - 1)     :", info.min == 2.0**(info.min_exp - 1))
print("bits used: 1 sign + 11 exponent + 52 fraction =", 1 + 11 + 52)
half = info.epsilon / 2
print("epsilon / 2                 :", half, " is it positive?", half > 0)
print("1.0 + epsilon / 2 == 1.0    :", 1.0 + half == 1.0)
print("1.0 + epsilon == 1.0        :", 1.0 + info.epsilon == 1.0)
```
<!-- out:063-02 -->
```text
radix (the base)            : 2
mant_dig (significand bits) : 53
min_exp, max_exp            : -1021 1024
rounds (1 means to nearest) : 1
epsilon                     : 2.220446049250313e-16 = 0x1.0000000000000p-52
min (smallest normal)       : 2.2250738585072014e-308 = 0x1.0000000000000p-1022
max (largest finite)        : 1.7976931348623157e+308 = 0x1.fffffffffffffp+1023
epsilon == 2**-52           : True
min == 2**(min_exp - 1)     : True
bits used: 1 sign + 11 exponent + 52 fraction = 64
epsilon / 2                 : 1.1102230246251565e-16  is it positive? True
1.0 + epsilon / 2 == 1.0    : True
1.0 + epsilon == 1.0        : False
```

Line by line:

- `import sys` loads the module that describes the running interpreter. `info = sys.float_info` gives the name `info` to a record of facts about the `float` type. This reads the interpreter's existing record. The format limits come from the underlying C floating-point constants; `rounds` records the rounding mode at interpreter startup, as the original section states.
- `info.radix` is `2`: floats here are binary.
- `info.mant_dig` is `53`: the significand has 53 bits. ("Mant" is short for mantissa, an older word for the significand.)
- `info.min_exp` and `info.max_exp` are `-1021` and `1024`. They are one larger than the exponents −1022 and 1023 of the model. The documentation defines `min_exp` as "the minimum integer e such that `radix**(e-1)` is a normalized float", so the exponent of the smallest normal value is `min_exp - 1 = -1022`. The line `min == 2**(min_exp - 1)` prints `True` and confirms that reading: the smallest normal value is `2⁻¹⁰²²`. In the same way `max_exp - 1 = 1023` is the largest exponent.
- `info.rounds` is `1`: round to nearest.
- `info.epsilon` prints `2.220446049250313e-16`, which is `2⁻⁵²`. The method `.hex()` shows the same float in an exact form explained in the next section.
- `info.min` and `info.max` are the smallest positive normal float and the largest finite float.
- The last three lines divide epsilon by two and add the result to `1.0`.

Read the last three output lines together. `epsilon / 2` is a positive float, about `1.11e-16`. But `1.0 + epsilon / 2 == 1.0` is `True`: the sum landed back on `1.0`. And `1.0 + epsilon == 1.0` is `False`. So epsilon says something about what happens next to `1.0`. It says nothing about how small a float can be.

**Common mistake.** Saying "epsilon is the smallest float" or testing `if x < sys.float_info.epsilon` to mean "x is zero". The output above shows a positive float, `epsilon / 2`, that is smaller than epsilon, and `info.min` is about `2.2e-308`, smaller again by 292 powers of ten. You notice the mistake when a program treats a legitimate small value such as `1e-20` as zero. The repair is to name the three numbers apart: epsilon is the gap above one (`2⁻⁵²`); `sys.float_info.min` is the smallest positive normal float (`2⁻¹⁰²²`); the smallest positive float of all is the smallest subnormal (`2⁻¹⁰⁷⁴`, next section).

#### Idea 4: "correctly rounded"

**Say it aloud.** "A correctly rounded addition returns the float nearest to the exact sum of its two stored inputs." Stress "stored": the operation sees the floats it was given, not the numbers you meant to type.

**How to think about it.**

1. *What kind of statement is this?* A promise about one operation: take the two input floats as exact real numbers, compute the exact real result, then apply the rounding rule once.
2. *What is it not saying?* It does not say the result is exact. It does not say the inputs were what you intended. It does not cover a chain of operations: each operation rounds once, and the errors can combine.
3. *Which operations?* The lesson assumes it for `+`, `-`, `*`, `/` on floats. It does not assume it for `math.sin`, `math.exp` or other library functions.
4. *What would break it?* A result outside the finite range, or a machine that does not follow the model.

**Why a researcher cares.** Every tensor in a model is made of numbers of this kind, usually with 32 or 16 bits instead of 64. [Chapter 40, section 40.1](../../../tutorial/40_numerics_and_mixed_precision.md) of the main tutorial prints the same three fields (sign, exponent, fraction) for the formats used in training, and its program [code/numerics/float_formats.py](../../../code/numerics/float_formats.py) prints the limits of each. A researcher who reads "the loss became NaN at step 4,000" or "the two runs differ in the seventh digit" needs to know which of the three things happened: an input was rounded when it was stored, an operation rounded its result, or a result left the finite range. The next sections teach each one.

## Normal and subnormal values have different spacing rules

A nonzero **normal** finite number has the form

```text
(−1)^s (1 + k·2^(−52)) 2^e,
s∈{0,1},  0≤k<2^52,  −1022≤e≤1023.
```

Here k is an integer. The sign bit s gives a positive number when s=0 and a negative number when s=1. The leading binary one is implicit, giving 53 significant bits from 52 stored fraction bits. The mathematical exponent e differs from the encoded exponent E, the integer represented by the eleven exponent bits: normal values use E=1,…,2046 and e=E−1023. For example, 1.5=(1+1/2)2⁰ uses k=2⁵¹, while −6=−(1+1/2)2² changes the sign and exponent.

In the interval [2ᵉ,2ᵉ⁺¹), successive normal numbers are separated by 2ᵉ⁻⁵². Such an interval is sometimes called a **binade**. Spacing grows with magnitude: near eight the spacing is 2⁻⁴⁹, while at 2⁵³ the next larger float is 2⁵³+2. Every integer from −2⁵³ through 2⁵³ is representable, but not every larger integer is.

The smallest positive normal value is 2⁻¹⁰²². The largest finite value is `(2−2⁻⁵²)2¹⁰²³`, approximately 1.7976931348623157×10³⁰⁸. The reported `min_exp` is −1021 because the documented convention uses radix raised to `min_exp−1`; it is not the smallest mathematical exponent e in the displayed normal form.

**Subnormal** values, also called denormalized values, fill the gap between zero and the normal range. Positive ones are `k·2⁻¹⁰⁷⁴` for integers 1≤k<2⁵². Their spacing is the constant 2⁻¹⁰⁷⁴, approximately 4.94×10⁻³²⁴. They use the zero encoded exponent without an implicit leading one. Their relative precision decreases near zero. The smallest normal value is 2⁵² times the smallest subnormal value.

Both signs of zero have zero numerical magnitude. The all-ones encoded exponent is reserved for infinities and NaNs, meaning “not a number,” rather than additional finite real values. The finite-real error bounds below do not apply to those objects. **Overflow** concerns results beyond the finite range; **underflow** concerns extremely small results and loss of relative precision. An exact subnormal value need not itself have suffered rounding error.

### Step by step: taking a float apart, and the spacing between floats

This part takes the section above one idea at a time: the three bit fields and the formula that turns them into a number, the bits of `1.0` and of `0.1` read by hand, the gap between neighbouring floats and why it doubles at each power of two, the largest and smallest values, and the special values (subnormals, the two zeros, infinity and NaN).

#### Idea 1: three fields and one formula

**Say it aloud.** Read `(−1)^s (1 + k·2^(−52)) 2^e` symbol by symbol as "minus one to the power s, times the quantity one plus k times two to the minus fifty-two, times two to the power e". Read it by meaning as "a sign, times a significand between one and two, times a power of two". Read `e = E − 1023` as "little e equals big E minus ten twenty-three"; by meaning, "the true exponent is the stored exponent with the bias removed".

**How to think about it.**

1. *What kind of object is each letter?* `s` is one bit, 0 or 1. `E` is a whole number from 0 to 2047, held in 11 bits. `k` is a whole number from 0 to `2⁵² − 1`, held in 52 bits. `e` is a whole number computed from `E`. The result is one real number.
2. *What does each field do?* `s` chooses the sign. `e` chooses a **binade**: the interval from `2^e` up to, but not including, `2^(e+1)`. `k` chooses one of `2⁵²` equally spaced points inside that binade.
3. *Why is there a `1 +`?* In base two the first significant digit of a nonzero number is always `1`. A digit that is always `1` need not be stored. So 52 stored bits give 53 significant bits. The unstored `1` is the **implicit leading bit**.
4. *Why store `E` and not `e`?* `E` is never negative, so no second sign is needed. Subtracting the fixed number 1023 (the **bias**) produces negative exponents.
5. *What is fixed and what varies?* The widths 1, 11, 52 and the bias 1023 are fixed by the format. The bits vary.
6. *What is the smallest example?* `1.0`: `s = 0`, `k = 0`, `e = 0`, so the value is `(+1) × (1 + 0) × 2⁰ = 1`.
7. *What is it not saying?* The formula is for **normal** numbers only, those with `E` from 1 to 2046. `E = 0` and `E = 2047` have their own rules (Idea 4).

**By hand, every step.** Decode the 64 bits of `1.0`. The snippet below prints them as `0 | 01111111111 | 000...0`.

1. Sign field: `0`. So `s = 0` and `(−1)⁰ = +1`. (Any number to the power zero is one.)
2. Exponent field: `01111111111`. Its eleven place values, left to right, are `1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1`. The first bit is 0 and the other ten are 1. So `E = 512 + 256 + 128 + 64 + 32 + 16 + 8 + 4 + 2 + 1`. (Place value in base two.)
3. Add in pairs: `512 + 256 = 768`; `768 + 128 = 896`; `896 + 64 = 960`; `960 + 32 = 992`; `992 + 16 = 1008`; `1008 + 8 = 1016`; `1016 + 4 = 1020`; `1020 + 2 = 1022`; `1022 + 1 = 1023`. So `E = 1023`.
4. Remove the bias: `e = E − 1023 = 1023 − 1023 = 0`.
5. Fraction field: 52 zeros. So `k = 0`.
6. Substitute: `(+1) × (1 + 0 × 2⁻⁵²) × 2⁰ = 1 × 1 × 1 = 1`.

Check by a different route: ten ones in a row are one less than the next power of two, `2¹⁰ − 1 = 1023`. The check agrees with step 3.

Now decode the bits of `0.1`: `0 | 01111111011 | 1001 1001 ... 1001 1010`.

1. Sign field `0`: the number is positive.
2. Exponent field `01111111011`. It differs from the field of `1.0` in one place: the bit worth 4 is `0`. So `E = 1023 − 4 = 1019`. (Step 3 above, with the term 4 removed.)
3. `e = 1019 − 1023 = −4`. So the number lies in the binade from `2⁻⁴ = 1/16 = 0.0625` to `2⁻³ = 1/8 = 0.125`. That is where one tenth is. (A first check that costs nothing.)
4. Fraction field: the pattern `1001` written twelve times, then `1010`. That is `12 × 4 + 4 = 52` bits.
5. The significand is `1.1001 1001 1001 ...` in base two. Its first bits are worth `1 + 1/2 + 1/16 + 1/32 + 1/256 + ...`. The first five terms give `1 + 0.5 + 0.0625 + 0.03125 + 0.00390625 = 1.59765625`.
6. Multiply by `2⁻⁴`: `1.59765625 / 16 = 0.099853515625`. Using more bits moves this closer to `0.1`. (The exact value needs all 52 bits; the snippet computes it.)

Check by a different route: `0.1 × 16 = 1.6`, so the significand must be near `1.6`. Step 5 found `1.5977` from the first nine bits. The check agrees.

Encode `−6` by hand, the other direction.

1. The number is negative, so `s = 1`.
2. `6` in base two is `110` (Idea 1 of the previous part). Move the binary point: `110 = 1.10 × 2²`. So `e = 2`.
3. `E = e + 1023 = 1025`. In eleven bits: `1025 = 1024 + 1`, which is `10000000001`.
4. The significand is `1.1`. Drop the leading `1`; the stored fraction bits are `1` followed by 51 zeros. As a whole number, `k = 2⁵¹`.
5. The 64 bits are `1 | 10000000001 | 1000...0`.

Check: `(−1)¹ × (1 + 2⁵¹ × 2⁻⁵²) × 2² = −1 × (1 + 1/2) × 4 = −6`. The check agrees, and it matches the original text's `s=1, k=2⁵¹, e=2`.

**In Python, line by line.** The module `struct` turns a float into its eight bytes. Everything else is integer and `Fraction` arithmetic, so the rebuilt value is exact.

<!-- run:063-03 -->
```python
import struct
from fractions import Fraction

def take_apart(x):
    raw = struct.pack(">d", x)                    # the 8 bytes of the float, first byte first
    as_integer = int.from_bytes(raw, "big")       # the same 64 bits read as one whole number
    bits = format(as_integer, "064b")             # 64 characters, each "0" or "1"
    s = int(bits[0], 2)                           # 1 sign bit
    E = int(bits[1:12], 2)                        # 11 exponent bits, read as a whole number
    k = int(bits[12:], 2)                         # 52 fraction bits, read as a whole number
    e = E - 1023                                  # remove the bias
    value = (-1) ** s * (1 + Fraction(k, 2**52)) * Fraction(2) ** e
    print(f"x = {x!r}")
    print(f"  bytes    : {raw.hex()}")
    print(f"  sign     : {bits[0]}")
    print(f"  exponent : {bits[1:12]}  E = {E}, e = E - 1023 = {e}")
    print(f"  fraction : {bits[12:]}")
    print(f"  k        : {k}")
    print(f"  rebuilt  : {value}")
    print(f"  same as the stored float: {value == Fraction(x)}   hex: {x.hex()}")

for x in [1.0, 0.1, 1.5, -6.0]:
    take_apart(x)
```
<!-- out:063-03 -->
```text
x = 1.0
  bytes    : 3ff0000000000000
  sign     : 0
  exponent : 01111111111  E = 1023, e = E - 1023 = 0
  fraction : 0000000000000000000000000000000000000000000000000000
  k        : 0
  rebuilt  : 1
  same as the stored float: True   hex: 0x1.0000000000000p+0
x = 0.1
  bytes    : 3fb999999999999a
  sign     : 0
  exponent : 01111111011  E = 1019, e = E - 1023 = -4
  fraction : 1001100110011001100110011001100110011001100110011010
  k        : 2702159776422298
  rebuilt  : 3602879701896397/36028797018963968
  same as the stored float: True   hex: 0x1.999999999999ap-4
x = 1.5
  bytes    : 3ff8000000000000
  sign     : 0
  exponent : 01111111111  E = 1023, e = E - 1023 = 0
  fraction : 1000000000000000000000000000000000000000000000000000
  k        : 2251799813685248
  rebuilt  : 3/2
  same as the stored float: True   hex: 0x1.8000000000000p+0
x = -6.0
  bytes    : c018000000000000
  sign     : 1
  exponent : 10000000001  E = 1025, e = E - 1023 = 2
  fraction : 1000000000000000000000000000000000000000000000000000
  k        : 2251799813685248
  rebuilt  : -6
  same as the stored float: True   hex: -0x1.8000000000000p+2
```

Line by line:

- `import struct` loads the module that converts Python values to and from raw bytes.
- `raw = struct.pack(">d", x)` packs the float `x` into bytes. The text `">d"` is a format: `d` means "a double, 8 bytes, in the IEEE 754 binary64 format", and `>` means "most significant byte first" (called big-endian), so the sign bit comes first when the bytes are read left to right. `raw` holds 8 bytes. Say: "raw gets x packed as a big-endian double".
- `as_integer = int.from_bytes(raw, "big")` reads the same 64 bits as one whole number. No bit changes; only the interpretation changes.
- `bits = format(as_integer, "064b")` writes that whole number in base two, padded on the left with zeros to 64 characters. `bits` is text.
- `s = int(bits[0], 2)` takes the first character and reads it as a base-two numeral. `bits[1:12]` is a **slice**: characters number 1 up to but not including 12, eleven characters. `bits[12:]` is everything from character 12 to the end, 52 characters. `int(text, 2)` reads text as base two.
- `e = E - 1023` removes the bias.
- `value = (-1) ** s * (1 + Fraction(k, 2**52)) * Fraction(2) ** e` is the formula of the section, in exact arithmetic. `Fraction(2) ** e` is an exact power of two even when `e` is negative.
- The `print` lines show each field. `raw.hex()` prints the bytes with two base-sixteen digits for each byte.
- `value == Fraction(x)` compares the rebuilt number with `Fraction(x)`, which is the exact value of the float `x`. It prints `True` four times: the formula and the bits agree.
- `x.hex()` is Python's built-in exact spelling of a float.

Read the output for `0.1`. The line `rebuilt` is `3602879701896397/36028797018963968`. That is the number the machine holds when you type `0.1`. It is not `1/10`. The next section is about that difference.

How to read `x.hex()`: `0x1.999999999999ap-4`. `0x` marks base sixteen. `1.` is the implicit leading bit. Each of the 13 digits after the point stands for four fraction bits (`13 × 4 = 52`): the digit `9` is `1001` and the digit `a` (ten) is `1010`. So `999999999999a` is `1001` twelve times and then `1010`, the fraction field printed above. `p-4` means "times two to the power minus four"; the letter `p` is used because `e` is itself a base-sixteen digit. Say it: "hex one point nine nine ... nine a, times two to the minus four".

**Picture.** Look first at the top row, `1.0`. The single crossed box on the left is the sign bit. The eleven striped boxes are the exponent field; ten of them hold `1`. The 52 plain boxes are the fraction field; all hold `0`. Then look at the bottom row, `0.1`. One exponent bit has changed (the bit worth 4), and the fraction field shows the repeating pattern `1001 1001 ...` that ends in `1010`. The numbers under the boxes are bit positions, counted from 0 at the right. Conclude: a float is a fixed-width record with three fields, and "taking it apart" means reading three whole numbers out of it.

![Two rows of 64 boxes showing the sign, exponent and fraction bits of 1.0 and of 0.1](../../figures/063_bit_fields.png)

**Common mistake.** Reading the stored exponent as the true exponent. For `1.0` the exponent field holds `1023`, and `2¹⁰²³` is about `9 × 10³⁰⁷`, not 1. You notice the mistake because the decoded value is absurdly large. The repair is to subtract the bias every time: `e = E − 1023`. A second form of the same mistake is to forget the implicit leading bit and compute `k × 2⁻⁵² × 2^e`; for `1.0` that gives `0`, which is also absurd.

#### Idea 2: the gap between neighbouring floats

**Say it aloud.** Read "in the interval `[2ᵉ, 2ᵉ⁺¹)`, successive normal numbers are separated by `2ᵉ⁻⁵²`" as "between two to the e, included, and two to the e plus one, not included, neighbouring floats are two to the e minus fifty-two apart". By meaning: "the gap is the size of the binade divided into two-to-the-fifty-two equal steps".

**How to think about it.**

1. *Where does the gap come from?* Raise `k` by one. The value changes by `1 × 2⁻⁵² × 2^e = 2^(e−52)`. That is the gap.
2. *What is fixed and what varies?* Inside one binade `e` is fixed, so the gap is constant. Crossing a power of two raises `e` by one and doubles the gap.
3. *How many floats are in each binade?* Always `2⁵²`, one for each value of `k`. Wide binades and narrow binades hold the same count; that is why the spacing differs.
4. *What does this mean in relative terms?* Gap divided by value is between `2⁻⁵³` and `2⁻⁵²` everywhere in the normal range. Floats give about the same **relative** precision at every magnitude and very different **absolute** precision.
5. *What would break it?* Leaving the normal range: below `2⁻¹⁰²²` the gap stops shrinking (Idea 4).
6. *What is it not saying?* The gap is not a fixed number such as `1e-16`. Near `1e16` the gap is `2`.

**By hand, every step.** First a toy format, small enough to list completely: 2 fraction bits instead of 52, so the value is `(1 + k/4) × 2^e` with `k` in `0, 1, 2, 3`.

1. Take `e = 0`. The four values are `1 + 0/4 = 1`, `1 + 1/4 = 5/4`, `1 + 2/4 = 3/2`, `1 + 3/4 = 7/4`. The gap is `1/4`. (Substitute `k = 0, 1, 2, 3`.)
2. Take `e = 1`. Multiply each value by 2: `2, 5/2, 3, 7/2`. The gap is `1/2`. (Every value doubled, so every difference doubled.)
3. Take `e = 2`. Multiply by 2 again: `4, 5, 6, 7`. The gap is `1`.
4. Take `e = −1`. Halve the values of step 1: `1/2, 5/8, 3/4, 7/8`. The gap is `1/8`.
5. Look at a boundary. The last value with `e = 0` is `7/4`, and the first with `e = 1` is `2`. The difference is `2 − 7/4 = 1/4`: the smaller gap, the one of the binade below.
6. The general rule for the toy format: gap `= 2^(e − 2)`, where 2 is the number of fraction bits.

Check by a different route: count. From 1 up to 2 the binade has width 1 and holds 4 values, so the gap is `1/4`. From 4 up to 8 the width is 4 and the count is still 4, so the gap is `1`. Both agree with the rule.

Now binary64, where the number of fraction bits is 52 and the rule is gap `= 2^(e − 52)`.

1. At `x = 1`: `1 = 2⁰`, so `e = 0`, and the gap is `2^(0 − 52) = 2⁻⁵²`, about `2.22 × 10⁻¹⁶`.
2. At `x = 8`: `8 = 2³`, so `e = 3`, and the gap is `2^(3 − 52) = 2⁻⁴⁹`, about `1.78 × 10⁻¹⁵`. It is `2³ = 8` times the gap at 1.
3. At `x = 1000`: `2⁹ = 512 ≤ 1000 < 1024 = 2¹⁰`, so `e = 9`, and the gap is `2^(9 − 52) = 2⁻⁴³`, about `1.14 × 10⁻¹³`.
4. At `x = 2⁵³`: `e = 53`, and the gap is `2^(53 − 52) = 2¹ = 2`. The next float after `2⁵³` is `2⁵³ + 2`. The whole number `2⁵³ + 1` is not a float.
5. At `x = 2⁵²`: `e = 52`, gap `2⁰ = 1`. So every whole number from `2⁵²` to `2⁵³` is a float, and from `2⁵³` on, only the even ones.

Check: the snippet computes the same gaps with `math.ulp` and compares. Say "ulp" as one word; it means **unit in the last place**. For a positive finite float below the maximum, `math.ulp(x)` returns the gap to the next larger float. At the maximum it returns the gap downward. At zero it returns the smallest positive subnormal. For negative `x`, it returns `math.ulp(-x)`. The section "Inspect neighbors" below explains why direction matters. [Python `math.ulp`](https://docs.python.org/3.13/library/math.html#math.ulp).

**In Python, line by line.** First the toy format, in exact fractions.

<!-- run:063-05 -->
```python
from fractions import Fraction

FRACTION_BITS = 2                     # the toy format stores 2 fraction bits (binary64 stores 52)
print("toy format: value = (1 + k/4) * 2**e, k in 0..3, e in -1..2")
previous = None
for e in range(-1, 3):
    values = [(1 + Fraction(k, 2**FRACTION_BITS)) * Fraction(2) ** e for k in range(2**FRACTION_BITS)]
    gap = values[1] - values[0]
    text = "  ".join(f"{str(v):>4}" for v in values)
    print(f"e = {e:>2}: {text}   gap inside this binade = {gap} = 2**({e} - {FRACTION_BITS})")
    if previous is not None:
        print(f"         gap across the boundary below {values[0]}: {values[0] - previous}")
    previous = values[-1]
```
<!-- out:063-05 -->
```text
toy format: value = (1 + k/4) * 2**e, k in 0..3, e in -1..2
e = -1:  1/2   5/8   3/4   7/8   gap inside this binade = 1/8 = 2**(-1 - 2)
e =  0:    1   5/4   3/2   7/4   gap inside this binade = 1/4 = 2**(0 - 2)
         gap across the boundary below 1: 1/8
e =  1:    2   5/2     3   7/2   gap inside this binade = 1/2 = 2**(1 - 2)
         gap across the boundary below 2: 1/4
e =  2:    4     5     6     7   gap inside this binade = 1 = 2**(2 - 2)
         gap across the boundary below 4: 1/2
```

- `FRACTION_BITS = 2` names the size of the toy fraction field.
- `for e in range(-1, 3):` runs the block for `e = −1, 0, 1, 2`.
- `values = [... for k in range(2**FRACTION_BITS)]` is a list comprehension: it builds the list of the four values `(1 + k/4) × 2^e` for `k = 0, 1, 2, 3`.
- `gap = values[1] - values[0]` is the difference of the first two.
- The two `print` calls show the binade and the gap across the boundary below it. `previous` remembers the last value of the binade before.

The output repeats the hand calculation: gaps `1/8, 1/4, 1/2, 1`, and across each boundary the gap of the lower binade.

**Picture.** Look first at the four squares between 1 and 2: four values, equally spaced by `1/4`. Then look at the four triangles between 2 and 4: the same count of values spread over twice the width, so the gap is `1/2`. Then the four diamonds between 4 and 8, gap `1`. Each marker shape is one binade (one value of `e`), and the dotted vertical lines are the powers of two where the gap doubles. The horizontal axis is the ordinary number line. Between 0 and `1/2` the toy format has no values at all; binary64 fills the matching region with subnormals (Idea 4). Conclude: floats are dense near zero and sparse far from it, and the count in each binade is constant.

![A number line from 0 to 8 with every positive value of a toy float format marked; the spacing doubles at 1, 2 and 4](../../figures/063_toy_number_line.png)

**Moving picture.** [Binary ticks and the rounding gap](../../viz/pages/063_floating_point_number_line.html) It starts with the same 2 fraction bits: the gaps between 1 and 2, 2 and 4, and 4 and 8 are 1/4, 1/2 and 1. It extends the toy exponents to −2 through 3, shows nearest rounding and its half-gap bound, then compares the toy with Python’s 53 significant bits. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, sliders for the significand bits and the real input x, 2 questions to answer before you look, and a Python program that prints the same numbers. First list the four values between 1 and 2 and decide where the midpoint 1.375 rounds.

Now binary64 itself.

<!-- run:063-04 -->
```python
import math

print(f"{'x':>22} {'e':>5} {'predicted 2**(e-52)':>24} {'math.ulp(x)':>24} same")
for x in [1.0, 1.5, 2.0, 8.0, 1000.0, 2.0**52, 2.0**53, 1e16, 1e300, 0.001, 1e-300]:
    m, exponent = math.frexp(x)     # x = m * 2**exponent with 0.5 <= m < 1
    e = exponent - 1                # so x = (2m) * 2**e with 1 <= 2m < 2
    predicted = 2.0 ** (e - 52)
    print(f"{x:>22} {e:>5} {predicted:>24} {math.ulp(x):>24} {predicted == math.ulp(x)}")

big = 2.0**53
print("2**53 as an integer:", int(big))
print("2**53 + 1 == 2**53 :", big + 1.0 == big)
print("2**53 + 2          :", int(big + 2.0))
print("floats in [1, 2)   :", int((2.0 - 1.0) / math.ulp(1.0)))
print("floats in [8, 16)  :", int((16.0 - 8.0) / math.ulp(8.0)))
```
<!-- out:063-04 -->
```text
                     x     e      predicted 2**(e-52)              math.ulp(x) same
                   1.0     0    2.220446049250313e-16    2.220446049250313e-16 True
                   1.5     0    2.220446049250313e-16    2.220446049250313e-16 True
                   2.0     1    4.440892098500626e-16    4.440892098500626e-16 True
                   8.0     3   1.7763568394002505e-15   1.7763568394002505e-15 True
                1000.0     9   1.1368683772161603e-13   1.1368683772161603e-13 True
    4503599627370496.0    52                      1.0                      1.0 True
    9007199254740992.0    53                      2.0                      2.0 True
                 1e+16    53                      2.0                      2.0 True
                1e+300   996   1.487016908477783e+284   1.487016908477783e+284 True
                 0.001   -10    2.168404344971009e-19    2.168404344971009e-19 True
                1e-300  -997           1.6578092e-316           1.6578092e-316 True
2**53 as an integer: 9007199254740992
2**53 + 1 == 2**53 : True
2**53 + 2          : 9007199254740994
floats in [1, 2)   : 4503599627370496
floats in [8, 16)  : 4503599627370496
```

- `m, exponent = math.frexp(x)` splits a float into a significand `m` with `0.5 ≤ m < 1` and a whole-number exponent, so that `x = m × 2^exponent`. This is the C convention, with the significand below one.
- `e = exponent - 1` converts to this lesson's convention, where the significand is from 1 up to 2. Doubling `m` and lowering the exponent by one leaves the value unchanged.
- `predicted = 2.0 ** (e - 52)` is the rule. `math.ulp(x)` is Python's own answer. The column `same` is `True` in every row.
- `big = 2.0**53`, then `big + 1.0 == big` prints `True`: adding one to `2⁵³` returns `2⁵³`. `int(big + 2.0)` prints `9007199254740994`.
- The last two lines divide the width of a binade by its gap and print the same count twice: `4503599627370496`, which is `2⁵²`.

Read the row for `1e+16`: gap `2.0`. Read the row for `1e-300`: gap about `1.66e-316`. The gap follows the magnitude.

**Common mistake.** Using a float as a counter or as an identifier. A program that keeps a step count, a token count or a row id in a float works until the count passes the point where the gap exceeds one. The output above shows the failure for binary64: `2**53 + 1 == 2**53` is `True`, so "add one" stops changing the value at 9,007,199,254,740,992. In 32-bit floats the same thing happens at `2²⁴ = 16,777,216` (shown in the part on other formats below and in Problem 7). You notice it when a counter stops increasing or two different ids compare equal. The repair is to count in integers.

#### Idea 3: the largest finite value and the smallest normal value

**Say it aloud.** Read `(2 − 2⁻⁵²) 2¹⁰²³` as "two minus two to the minus fifty-two, all times two to the ten twenty-three". By meaning: "the largest significand times the largest power of two".

**By hand, every step.**

1. The largest `k` is `2⁵² − 1` (all 52 fraction bits are 1).
2. The largest significand is `1 + (2⁵² − 1) × 2⁻⁵²`. Distribute: `(2⁵² − 1) × 2⁻⁵² = 2⁵² × 2⁻⁵² − 1 × 2⁻⁵² = 1 − 2⁻⁵²`. (Distributive law; `2⁵² × 2⁻⁵² = 2⁰ = 1`.)
3. So the largest significand is `1 + 1 − 2⁻⁵² = 2 − 2⁻⁵²`.
4. The largest normal `E` is 2046, so the largest `e` is `2046 − 1023 = 1023`.
5. The largest finite float is `(2 − 2⁻⁵²) × 2¹⁰²³`.
6. The smallest normal float has the smallest significand, `1` (`k = 0`), and the smallest normal `E`, which is 1, so `e = 1 − 1023 = −1022`. It is `2⁻¹⁰²²`.

Check: the hex form of `sys.float_info.max` printed earlier is `0x1.fffffffffffffp+1023`. Thirteen digits `f` are 52 one bits, and the exponent is 1023. The hex form of `sys.float_info.min` is `0x1.0000000000000p-1022`. Both agree.

#### Idea 4: subnormals, the two zeros, infinity and NaN

**Say it aloud.** "Subnormal" is said "sub-normal": below the normal range. Read `k·2⁻¹⁰⁷⁴` as "k times two to the minus ten seventy-four". "NaN" is said "nan", to rhyme with "can", and stands for "not a number".

**How to think about it.**

1. *What problem do subnormals solve?* Without them there would be a hole between 0 and `2⁻¹⁰²²` (the empty region near zero in the toy picture). With them, the floats continue down to zero in equal steps of `2⁻¹⁰⁷⁴`.
2. *What changes in the formula?* When `E = 0` there is no implicit leading one, and the exponent is fixed at −1022: the value is `(−1)^s × (k × 2⁻⁵²) × 2⁻¹⁰²² = (−1)^s × k × 2⁻¹⁰⁷⁴`. (Add the exponents: `−52 + (−1022) = −1074`.)
3. *What does it cost?* Relative precision. The smallest subnormal has one significant bit, not 53.
4. *What is `E = 2047` for?* It is reserved. With `k = 0` it means infinity (plus or minus by the sign bit). With `k ≠ 0` it means NaN, the result of an operation with no meaningful value such as infinity minus infinity.
5. *What is it not saying?* Infinity and NaN are not real numbers. No error bound of this lesson applies to them. A NaN is not "a very large number"; it is a marker that a computation stopped making sense.

**By hand, every step.** The ratio of the smallest normal to the smallest subnormal.

1. Smallest normal: `2⁻¹⁰²²`. Smallest subnormal: `1 × 2⁻¹⁰⁷⁴` (take `k = 1`).
2. Divide: `2⁻¹⁰²² / 2⁻¹⁰⁷⁴ = 2^(−1022 − (−1074)) = 2^(−1022 + 1074) = 2⁵²`. (Dividing powers of one base subtracts the exponents.)

Check: there are `2⁵² − 1` positive subnormals (`k` from 1 to `2⁵² − 1`), each one step of `2⁻¹⁰⁷⁴` above the one before, and one more step reaches the smallest normal. `2⁵²` steps of `2⁻¹⁰⁷⁴` make `2⁻¹⁰²²`. The check agrees.

**In Python, line by line.**

<!-- run:063-06 -->
```python
import math
import struct
import sys

def fields(x):
    bits = format(int.from_bytes(struct.pack(">d", x), "big"), "064b")
    return bits[0], int(bits[1:12], 2), int(bits[12:], 2)

smallest = math.ulp(0.0)
rows = [("smallest subnormal", smallest), ("largest subnormal", math.nextafter(sys.float_info.min, 0.0)),
        ("smallest normal", sys.float_info.min), ("largest finite", sys.float_info.max),
        ("plus zero", 0.0), ("minus zero", -0.0), ("infinity", math.inf), ("nan", math.nan)]
print(f"{'name':<19} {'printed':>23}  s {'E':>4}  k")
for name, x in rows:
    s, E, k = fields(x)
    print(f"{name:<19} {x!r:>23}  {s} {E:>4}  {k}")

print("smallest subnormal == 2**-1074:", smallest == 2.0**-1074)
print("half of it rounds to          :", smallest / 2)
print("smallest normal / smallest subnormal == 2**52:", sys.float_info.min / smallest == 2.0**52)
print("largest finite * 2            :", sys.float_info.max * 2)
print("inf - inf                     :", math.inf - math.inf)
nan = math.nan
print("nan == nan:", nan == nan, "  math.isnan(nan):", math.isnan(nan))
print("0.0 == -0.0:", 0.0 == -0.0, "  copysign(1, -0.0):", math.copysign(1.0, -0.0))
```
<!-- out:063-06 -->
```text
name                                printed  s    E  k
smallest subnormal                   5e-324  0    0  1
largest subnormal    2.225073858507201e-308  0    0  4503599627370495
smallest normal     2.2250738585072014e-308  0    1  0
largest finite      1.7976931348623157e+308  0 2046  4503599627370495
plus zero                               0.0  0    0  0
minus zero                             -0.0  1    0  0
infinity                                inf  0 2047  0
nan                                     nan  0 2047  2251799813685248
smallest subnormal == 2**-1074: True
half of it rounds to          : 0.0
smallest normal / smallest subnormal == 2**52: True
largest finite * 2            : inf
inf - inf                     : nan
nan == nan: False   math.isnan(nan): True
0.0 == -0.0: True   copysign(1, -0.0): -1.0
```

- `fields(x)` is the take-apart function again, returning the sign bit as text and `E` and `k` as whole numbers.
- `math.ulp(0.0)` is the smallest positive float. `math.nextafter(sys.float_info.min, 0.0)` is the float one step below the smallest normal, moving toward zero: the largest subnormal.
- The table shows the fields of eight values. Read the column `E`: `0` for the subnormals and both zeros, `1` for the smallest normal, `2046` for the largest finite, `2047` for infinity and NaN.
- `smallest / 2` prints `0.0`: half the smallest positive float is exactly halfway between 0 and that float, and the tie goes to zero (ties to even; zero's last bit is 0). This is **underflow** to zero.
- `sys.float_info.max * 2` prints `inf`: this is **overflow**. Python's `*` on floats returns infinity here and raises no exception.
- `math.inf - math.inf` prints `nan`.
- `nan == nan` prints `False`. NaN compares unequal to everything, itself included. `math.isnan(nan)` prints `True`.
- `0.0 == -0.0` prints `True`: the two zeros are equal as numbers. `math.copysign(1.0, -0.0)` prints `-1.0`: the sign bit of minus zero is set, and `copysign` reads it.

**Common mistake.** Testing for NaN with `==`. The line `nan == nan: False` is the real output: `if loss == float("nan"):` is never true, so the test never fires and a broken run continues. You notice it when a log is full of `nan` and the guard that was meant to stop it stayed silent. The repair is `math.isnan(x)` for one float (or `x != x`, which is true only for NaN), and `np.isnan` or `np.isfinite` for arrays (lesson 064).

**Why a researcher cares.** Three places. (1) Counting: any quantity that must count exactly (steps, tokens, examples) belongs in an integer type, because of the `2⁵³` and `2²⁴` limits above. (2) NaN and infinity in training: an overflow can produce `inf`; a later invalid operation can produce `nan`, which can propagate through dependent updates. Infinity alone does not force that outcome: `inf + 1` stays infinite and `1/inf` is zero, whereas `inf - inf` and `inf/inf` give NaN. [Chapter 40, section 40.9](../../../tutorial/40_numerics_and_mixed_precision.md) of the main tutorial is about stopping at the first nonfinite value, and its program [code/numerics/nan_hunter.py](../../../code/numerics/nan_hunter.py) does that. (3) Masking in attention: [code/transformer.py](../../../code/transformer.py), line 63, fills masked scores with `torch.finfo(scores.dtype).min`, the most negative finite float of the tensor's type, and the comment above that line explains that a true `-inf` would turn a fully masked row into NaN. That line is this section in use: "largest finite value" and "infinity" behave differently, and the code chooses between them on purpose.

## A displayed decimal is not the stored rational number

A finite binary float represents a rational with a power-of-two denominator. Since a reduced denominator ten contains a factor five, the exact number 1/10 cannot have a finite binary expansion. On this host, the literal `0.1` stores the rational `3602879701896397/2⁵⁵`, exceeding 1/10 by `1/180143985094819840`. The short display `0.1` is a convenient decimal spelling of that stored value, not an assertion that its rational value is exactly one tenth. [Python floating-point tutorial](https://docs.python.org/3.14/tutorial/floatingpoint.html).

Three objects matter: the intended real input, the stored float, and the printed string. Converting an existing float to `Fraction` recovers its exact stored rational value. It does not recover an earlier intention to enter one tenth. `Fraction(1,10)` explicitly supplies that different rational input. A computation can be exact for its stored inputs and still differ from the intended problem because conversion already changed those inputs.

For an exact reference value r and approximation a, the **signed error** is a−r, the **absolute error** is |a−r|, and the **relative error** is |a−r|/|r| when r≠0. Absolute error has the reference quantity's units; relative error is a unitless ratio. For r=100 and a=101 the absolute error is one and the relative error is 1/100. For r=0, that ratio is undefined even if a is also zero. Always identify r: error against an intended input and error against a stored input answer different questions.

### Step by step: the number you typed, the number that is stored, and the text that is printed

This part takes the section above one idea at a time: why one tenth has no finite binary numeral, which float the text `0.1` becomes and how far it is from one tenth, why `0.1` is nevertheless printed as `0.1`, and the three kinds of error (signed, absolute, relative) worked on the famous case `0.1 + 0.2`.

#### Idea 1: one tenth never ends in base two

**Say it aloud.** "One tenth in base two is zero point zero zero zero one one, zero zero one one, zero zero one one, and so on without end." By meaning: "one tenth is a repeating binary fraction, as one third is a repeating decimal fraction."

**How to think about it.**

1. *What kind of statement is this?* A statement about a numeral, not about the number. One tenth is a perfectly good number. Its base-two spelling is infinite.
2. *Which numbers have a finite binary numeral?* A finite binary numeral with `n` bits after the point is a whole number divided by `2ⁿ`. So only fractions whose denominator, in lowest terms, is a power of two.
3. *What is the smallest example?* `1/2 = 0.1` (base two) ends. `1/5` does not end. `1/10` does not end.
4. *What is it not saying?* It does not say floats are "inaccurate" in general. `0.5`, `0.25`, `0.75`, `6.25` and every whole number up to `2⁵³` are stored exactly.

**By hand, every step.** Binary long division of `1/10`: double the remainder; the whole part that appears is the next bit.

1. Start with remainder `1/10`.
2. Double: `2/10 = 1/5`. Whole part `0`. Bit 1 is `0`. Remainder `1/5`.
3. Double: `2/5`. Whole part `0`. Bit 2 is `0`. Remainder `2/5`.
4. Double: `4/5`. Whole part `0`. Bit 3 is `0`. Remainder `4/5`.
5. Double: `8/5 = 1 + 3/5`. Whole part `1`. Bit 4 is `1`. Remainder `3/5`.
6. Double: `6/5 = 1 + 1/5`. Whole part `1`. Bit 5 is `1`. Remainder `1/5`.
7. Stop and look. The remainder `1/5` is the remainder after step 2. The next step depends only on the remainder, so steps 3 to 6 repeat without end and produce the bits `0011` again and again.
8. So `1/10 = 0.0 0011 0011 0011 ...` in base two.

Check by a different route: the repeating block `0011` after the first bit. The block is worth `3/16` in its first position, `3/256` in its second, and so on: a geometric series (lesson 015) with first term `3/16` and ratio `1/16`. Its sum is `(3/16) / (1 − 1/16) = (3/16) / (15/16) = 3/15 = 1/5`. The block starts one place after the point, which halves it: `1/5 × 1/2 = 1/10`. The check agrees.

The general fact, as a short proof. *To show:* a fraction `p/q` in lowest terms has a finite binary numeral only if `q` is a power of two. *Assume* `p/q` has a finite binary numeral with `n` bits after the point.

1. Then `p/q = m/2ⁿ` for some whole number `m`. (Definition of a numeral with `n` places after the point.)
2. Cross-multiply: `p × 2ⁿ = m × q`. (Multiply both sides by `q × 2ⁿ`, which is not zero.)
3. So `q` divides `p × 2ⁿ`. (The right side is a multiple of `q`.)
4. `q` shares no factor with `p`. (That is what "lowest terms" means; this is where the hypothesis is used.)
5. So every prime factor of `q` is a prime factor of `2ⁿ`, and the only prime factor of `2ⁿ` is 2. Hence `q` is a power of two.

For `1/10`, `q = 10 = 2 × 5` has the prime factor 5. So `1/10` has no finite binary numeral. The same argument in base ten explains why `1/3` never ends there: 3 does not divide a power of ten.

#### Idea 2: which float the text `0.1` becomes

**Say it aloud.** Read `3602879701896397/2⁵⁵` as "the whole number three six zero two ... three nine seven, divided by two to the fifty-five". By meaning: "the float nearest to one tenth, written as an exact fraction". Do not say "zero point one is stored as zero point one"; say "the text zero point one is converted to the nearest float, which is slightly more than one tenth".

**How to think about it.**

1. *What happens when Python reads `0.1`?* It finds the float nearest to the real number one tenth and stores that float. This conversion is a rounding, and it happens once, when the text is read.
2. *Which floats are candidates?* One tenth is between `1/16` and `1/8`, so `e = −4` and the gap between floats there is `2^(−4 − 52) = 2⁻⁵⁶`. The candidates are the two multiples of `2⁻⁵⁶` on either side of one tenth.
3. *What decides?* The nearer one wins.
4. *What is it not saying?* The stored number is not "0.1 with noise". It is one definite rational number, the same on every machine that follows binary64.

**By hand, every step.** Find the float nearest to `1/10`.

1. Express one tenth in units of the gap: `(1/10) / 2⁻⁵⁶ = 2⁵⁶ / 10`. (Dividing by `2⁻⁵⁶` is multiplying by `2⁵⁶`.)
2. `2⁵⁶ = 72,057,594,037,927,936`. (Exact integer; Python prints it for `2**56`.)
3. Divide by ten: `7,205,759,403,792,793.6`. (Move the decimal point one place.)
4. So one tenth lies between gap-multiple number `7,205,759,403,792,793` and number `7,205,759,403,792,794`, at `0.6` of the way from the lower to the upper.
5. `0.6 > 0.5`, so the upper one is nearer. Distance to the upper: `0.4` gaps. Distance to the lower: `0.6` gaps. (Round to nearest.)
6. The stored float is `7,205,759,403,792,794 × 2⁻⁵⁶`.
7. The numerator is even. Halve it and lower the power of two by one: `3,602,879,701,896,397 × 2⁻⁵⁵`. That is the lesson's `3602879701896397/2⁵⁵`. (Equivalent fractions.)
8. The error is `0.4` gaps: `0.4 × 2⁻⁵⁶ = (2/5) × 2⁻⁵⁶ = 2⁻⁵⁵ / 5 = 1/(5 × 2⁵⁵)`. And `5 × 2⁵⁵ = 5 × 36,028,797,018,963,968 = 180,143,985,094,819,840`. So the stored float exceeds one tenth by `1/180143985094819840`, the number in the original text.

Check by a different route: the relative size of the error. `(0.4 × 2⁻⁵⁶) / (1/10) = 4 × 2⁻⁵⁶ = 2⁻⁵⁴`. The next section proves the relative error of rounding is at most `2⁻⁵³`; here it is half of that bound. The check is consistent.

**In Python, line by line.** Standard library only: `Fraction`, `Decimal` and `math`.

<!-- run:063-07 -->
```python
from decimal import Decimal
from fractions import Fraction
import math

stored = Fraction(0.1)                 # the exact value of the float that the text 0.1 produced
intended = Fraction(1, 10)             # the number one tenth
print("stored numerator   :", stored.numerator)
print("stored denominator :", stored.denominator, "= 2**55:", stored.denominator == 2**55)
print("as_integer_ratio   :", (0.1).as_integer_ratio())
print("stored, all digits :", Decimal(0.1))
print("stored - intended  :", stored - intended)
print("printed forms      :", repr(0.1), format(0.1, ".17g"), format(0.1, ".20f"))

below = Fraction(math.nextafter(0.1, 0.0))
above = Fraction(math.nextafter(0.1, 1.0))
unit = Fraction(1, 2**56)              # the gap between neighbouring floats near 0.1
print("distance of each neighbour from one tenth, in units of 2**-56:")
print("  float below 0.1  :", (intended - below) / unit)
print("  the float 0.1    :", (stored - intended) / unit)
print("  float above 0.1  :", (above - intended) / unit)
print("gap between neighbouring floats here, same units:", (above - stored) / unit)

remainder, digits, seen = Fraction(1, 10), "", []
for place in range(1, 14):
    seen.append(remainder)
    remainder = remainder * 2
    digit = int(remainder)
    remainder = remainder - digit
    digits = digits + str(digit)
    if remainder in seen:
        print(f"1/10 in binary = 0.{digits}...  after place {place} the remainder {remainder} "
              f"returns to its value before place {seen.index(remainder) + 1}")
        break
```
<!-- out:063-07 -->
```text
stored numerator   : 3602879701896397
stored denominator : 36028797018963968 = 2**55: True
as_integer_ratio   : (3602879701896397, 36028797018963968)
stored, all digits : 0.1000000000000000055511151231257827021181583404541015625
stored - intended  : 1/180143985094819840
printed forms      : 0.1 0.10000000000000001 0.10000000000000000555
distance of each neighbour from one tenth, in units of 2**-56:
  float below 0.1  : 3/5
  the float 0.1    : 2/5
  float above 0.1  : 7/5
gap between neighbouring floats here, same units: 1
1/10 in binary = 0.00011...  after place 5 the remainder 1/5 returns to its value before place 2
```

- `stored = Fraction(0.1)` converts the float to an exact fraction. No rounding happens here; a float is a rational number and `Fraction` writes it down. `intended = Fraction(1, 10)` is one tenth, built from two integers.
- `stored.numerator` and `stored.denominator` are the two integers of the fraction in lowest terms. `(0.1).as_integer_ratio()` is the float's own method for the same pair.
- `Decimal(0.1)` converts the float to its exact decimal expansion, all 55 digits after the point. The expansion ends, because a denominator `2⁵⁵` divides `10⁵⁵`.
- `stored - intended` is exact subtraction of fractions: `1/180143985094819840`.
- `repr(0.1)` is the text Python shows by default. `format(0.1, ".17g")` asks for 17 significant digits. `format(0.1, ".20f")` asks for 20 digits after the point. Three different texts, one stored float.
- `math.nextafter(0.1, 0.0)` is the neighbouring float toward zero and `math.nextafter(0.1, 1.0)` is the neighbour toward one. The three distances from one tenth, in units of the gap, are `3/5`, `2/5` and `7/5`: the float `0.1` is the nearest of the three, as step 5 found.
- The loop at the end is the binary long division of the hand steps, with a list `seen` of earlier remainders. It stops when a remainder returns.

**Common mistake.** Believing the printed text. `print(0.1)` shows `0.1`, so it seems that one tenth is stored. The output line `stored, all digits` is the truth: `0.1000000000000000055511151231257827021181583404541015625`. Python prints the short text `0.1` because `repr` chooses the shortest decimal text that converts back to the same float; the Python tutorial describes this choice. Short output is a convenience for the reader and not a statement about the stored value. The repair when you need the truth: `Fraction(x)`, `Decimal(x)` or `x.hex()`.

#### Idea 3: three objects, and three kinds of error

**Say it aloud.** Read `a − r` as "a minus r": the signed error. Read `|a − r|` as "the absolute value of a minus r": the absolute error. Read `|a − r|/|r|` as "the absolute value of a minus r, divided by the absolute value of r": the relative error. Always finish the sentence with the reference: "... against the intended value" or "... against the exact sum of the stored inputs".

**How to think about it.**

1. *How many objects are there?* Three: the number you meant (one tenth), the float that is stored (`3602879701896397/2⁵⁵`), and the text that is printed (`0.1`). Most confusion about floats is a confusion between two of these.
2. *What kind of object is each error?* A number. The signed error has a sign and the units of `r`. The absolute error is nonnegative with the units of `r`. The relative error is nonnegative with no units.
3. *What is `r`?* The reference: the value you treat as correct. You choose it. Different choices answer different questions.
4. *What would break it?* `r = 0` breaks relative error (division by zero). Use absolute error there.
5. *What is the smallest example?* `r = 100`, `a = 101`: signed error `+1`, absolute error `1`, relative error `1/100`.

**By hand, every step.** The addition `0.1 + 0.2`, followed exactly. Work in units of `2⁻⁵⁴`, the gap between floats from `1/4` to `1/2`, where the answer lies.

1. Stored `0.1` is `7,205,759,403,792,794 × 2⁻⁵⁶`. In units of `2⁻⁵⁴` divide the count by 4: `1,801,439,850,948,198.5` units. (`2⁻⁵⁶ = 2⁻⁵⁴ / 4`.)
2. Stored `0.2` is twice the stored `0.1`, because doubling a float only raises its exponent: `3,602,879,701,896,397` units. (Multiplying by two is exact.)
3. Exact sum of the two stored values: `1,801,439,850,948,198.5 + 3,602,879,701,896,397 = 5,404,319,552,844,595.5` units. (Exact rational addition.)
4. The sum is not a whole number of units, so it is not a float. The two candidate floats are `5,404,319,552,844,595` units and `5,404,319,552,844,596` units.
5. The sum is exactly halfway between them: a **tie**. The tie rule picks the candidate whose last bit is even. `...595` is odd and `...596` is even. So the addition returns `5,404,319,552,844,596` units. (Round to nearest, ties to even.)
6. Now the float for the text `0.3`. Three tenths in units: `0.3 × 2⁵⁴ = 5,404,319,552,844,595.2`. The nearest whole count is `...595`. So `float("0.3")` is `5,404,319,552,844,595` units.
7. The two results differ by one unit: `0.1 + 0.2` is one float above `0.3`. That is why `0.1 + 0.2 == 0.3` is `False`.

Now the three errors of the computed sum `a` against the intended result `r = 3/10`.

8. Signed error: `a − r = (5,404,319,552,844,596 − 5,404,319,552,844,595.2)` units `= 0.8` units `= 0.8 × 2⁻⁵⁴`. As a fraction: `(4/5) × 2⁻⁵⁴ = 1/(5 × 2⁵²) = 1/22517998136852480`, about `4.44 × 10⁻¹⁷`.
9. Absolute error: the same, since it is positive: about `4.44 × 10⁻¹⁷`.
10. Relative error: `(0.8 × 2⁻⁵⁴) / (3/10) = (8/3) × 2⁻⁵⁴ = (4/3) × 2⁻⁵³`, about `1.48 × 10⁻¹⁶`.

Check by a different route: the snippet computes all of this with `Fraction`.

Before the code, name the comparison unit: **unit roundoff**, `u = 2⁻⁵³`. It bounds the relative error of one correctly rounded basic operation when its exact nonzero result lies in the normal finite range. The next section proves this bound. It does not bound the combined error of input conversions and an operation against the numbers you intended.

**In Python, line by line.**

<!-- run:063-08 -->
```python
from fractions import Fraction
import math

a, b = 0.1, 0.2
exact_sum = Fraction(a) + Fraction(b)          # exact sum of the two STORED values
computed = a + b                               # what float addition returns
lower = math.nextafter(computed, 0.0)          # the float one step below the returned one
unit = Fraction(1, 2**54)                      # the spacing of floats in [0.25, 0.5)
print("a + b printed            :", repr(computed))
print("0.3 printed              :", repr(0.3))
print("a + b == 0.3             :", computed == 0.3)
print("exact sum / 2**-54       :", exact_sum / unit)
print("float below   / 2**-54   :", Fraction(lower) / unit)
print("returned float / 2**-54  :", Fraction(computed) / unit)
print("float(0.3)    / 2**-54   :", Fraction(0.3) / unit)
tenths = Fraction(3, 10) / unit
print("three tenths  / 2**-54   :", tenths.numerator // tenths.denominator, "+", tenths % 1)

reference = Fraction(3, 10)                    # intended real result
approx = Fraction(computed)
signed = approx - reference
print("signed error   a - r     :", signed, "=", float(signed))
print("absolute error |a - r|   :", float(abs(signed)))
print("relative error |a - r|/|r|:", float(abs(signed) / abs(reference)))
print("in units of u = 2**-53   :", float(abs(signed) / abs(reference) * 2**53))
print("math.isclose(a + b, 0.3) :", math.isclose(computed, 0.3))
```
<!-- out:063-08 -->
```text
a + b printed            : 0.30000000000000004
0.3 printed              : 0.3
a + b == 0.3             : False
exact sum / 2**-54       : 10808639105689191/2
float below   / 2**-54   : 5404319552844595
returned float / 2**-54  : 5404319552844596
float(0.3)    / 2**-54   : 5404319552844595
three tenths  / 2**-54   : 5404319552844595 + 1/5
signed error   a - r     : 1/22517998136852480 = 4.4408920985006264e-17
absolute error |a - r|   : 4.4408920985006264e-17
relative error |a - r|/|r|: 1.4802973661668753e-16
in units of u = 2**-53   : 1.1234567890053333
math.isclose(a + b, 0.3) : True
```

- `exact_sum = Fraction(a) + Fraction(b)` is the exact sum of the two stored floats, the quantity of step 3. `computed = a + b` is what float addition returns.
- `lower = math.nextafter(computed, 0.0)` is the float one step below the returned one.
- Dividing by `unit = Fraction(1, 2**54)` expresses each number as a count of gaps. The line `exact sum / 2**-54` prints `10808639105689191/2`: an odd number over two, a half-integer, the tie of step 5.
- The next three lines print the two candidates and `float(0.3)`: `...595`, `...596`, `...595`.
- `tenths % 1` is the part after the point of the exact count for three tenths: `1/5`, the `.2` of step 6.
- `signed`, then its absolute value, then the relative error, are the three errors of steps 8 to 10. The line `in units of u = 2**-53` prints `1.1234567890053333`: the relative error is `4/3` of the unit roundoff. It is more than one unit roundoff because three roundings contributed: the conversion of `0.1`, the conversion of `0.2`, and the addition. The reference here is the *intended* result. Against the exact sum of the *stored* inputs, the addition alone is wrong by half a gap (the tie of step 5), which is approximately `5/6` of a unit roundoff in relative terms.

  Here is that last division with its reference kept exact. Write `rₛ` for the exact sum of the stored inputs. Step 3 gives `rₛ = (3/10)(1 + u/2)`, and half the gap is `(1/2)2⁻⁵⁴ = u/4`. Thus the addition's relative error is `(u/4)/rₛ = [5/(6(1 + u/2))]u ≈ (5/6)u`. The coefficient is slightly below `5/6`. Dividing by the intended `3/10` instead would give exactly `5/6`, but would change the reference.
- `math.isclose(computed, 0.3)` prints `True`: the two floats are within the function's default relative tolerance of `1e-09`.

**Common mistake.** Comparing computed floats with `==`. The output shows `a + b == 0.3 : False`. In real code this appears as a test that fails "for no reason", a loop that never ends (Problem 3 below), or a dictionary lookup that misses. You notice it by printing both sides with `repr` or `.hex()`: `0.30000000000000004` against `0.3`. There are three repairs, for three situations. If the quantities are exact by nature (money in cents, counts), use integers or `Fraction`. If they are measurements or results of arithmetic, compare with a stated tolerance, for example `math.isclose(a, b, rel_tol=1e-9)`, and write down why that tolerance is acceptable. If you need to know which of two floats is which, compare their exact values with `Fraction`.

**Why a researcher cares.** Three objects appear in every experiment: the hyperparameter you wrote (`lr = 0.1`), the value the machine holds, and the value a log prints. A learning rate of `0.1` in a 32-bit tensor is `0.100000001490116...`, and in a 16-bit format it is `0.0999755859375` (shown in the part on other formats below). A log that prints four digits shows `0.1000` for all of them. When two runs "with the same settings" differ, the first question is which of the three objects was the same. [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md) of the main tutorial draws this as a chain, "real inputs -> stored rounded inputs -> products -> reduction tree -> output cast", with one error at each arrow, and its rule "compare against the same stored inputs" is this section's rule "always identify r".

## Prove the nearest-rounding relative bound

Let fl(z), read “f l of z,” mean the nearest representable value to an exact real number z, with midpoint ties choosing the candidate whose final retained significand bit is even, meaning zero. At zero use its zero bit pattern for this rule. This is mathematical notation for a rounding map, not a built-in Python function. Suppose z is nonzero, its magnitude is at least 2⁻¹⁰²² and at most the largest finite value, and the stated nearest-rounding model applies.

Choose e so that 2ᵉ≤|z|<2ᵉ⁺¹. The surrounding spacing is at most 2ᵉ⁻⁵². Choosing a nearest endpoint therefore gives absolute error at most half that spacing:

```text
|fl(z)−z| ≤ 2^(e−53) ≤ 2^(−53)|z|.
```

At a binade boundary the finer neighboring spacing cannot increase this upper bound. At the largest finite endpoint the value is already representable. Negative inputs have the same error bound by symmetry of the grid. Thus, with **unit roundoff** u=2⁻⁵³ and signed relative rounding error δ=(fl(z)−z)/z,

```text
fl(z)=z(1+δ),     |δ|≤u.
```

For z=0 we may set δ=0 because zero is exact. For a basic addition, subtraction, multiplication, or division, apply this statement to the exact result of that operation on its stored operands; division also requires a nonzero denominator. We assume that operation is correctly rounded and its exact nonzero result lies in the normal finite range. Arbitrary transcendental-library results do not automatically inherit this proof.

The **machine epsilon** reported by `sys.float_info.epsilon` is the gap above one, 2⁻⁵², which is twice u. These constants answer different questions: adjacent-value spacing versus a relative rounding-error bound. At the exact midpoint 1+u, ties to even gives one. At the exact midpoint 1+3u, it gives 1+4u, since the lower candidate 1+2u has an odd final significand bit.

For small magnitudes in the subnormal region, nearest rounding instead gives an absolute bound of half the subnormal spacing, 2⁻¹⁰⁷⁵. This number is a positive real bound even though it is not a positive binary64 value. The exact real z=2⁻¹⁰⁷⁵ rounds to zero under ties to even, giving relative error one, not at most u. Excluding underflow from the relative model is mathematically necessary.

### Step by step: round to nearest, ties to even, and the bound it gives

This part takes the section above one idea at a time: the rounding map `fl` and the tie rule on cases, the proof of the relative bound with every step named, the difference between epsilon and the unit roundoff `u`, why the bound fails for subnormals, and the first of the four failures every practitioner meets: **absorption**, where a small number added to a large one disappears.

#### Idea 1: the rounding map and the tie rule

**Say it aloud.** Read `fl(z)` as "f l of z". By meaning: "the float nearest to the exact real number z; when z is exactly halfway between two floats, the one whose last fraction bit is zero". Do not read `fl` as "float of z" in the sense of Python's `float(z)` on a float: `fl` takes an exact real number, with all its digits, and returns a member of the float grid.

**How to think about it.**

1. *What kind of object is `fl`?* A function from real numbers to floats. Its input is exact. Its output is on the grid.
2. *What does it do to a number already on the grid?* Nothing: `fl(1.5) = 1.5`.
3. *What does it do to a number between two neighbouring floats?* It picks the nearer one.
4. *What about exactly halfway?* A rule is needed. "Ties to even" picks the neighbour whose stored fraction ends in the bit `0`, that is, the one with even `k`.
5. *Why "to even" and not "always up"?* Always rounding ties up pushes every tie in one direction, and over many operations that bias adds up. Across successive midpoints on an equally spaced part of the grid, ties to even alternates down and up. A program need not encounter those midpoints equally often: repeatedly rounding the same exact `1 + u` always returns `1`, with signed error `−u`.
6. *What is it not saying?* "Even" refers to the last bit of the significand. It does not mean the value is an even whole number.

**By hand, every step.** Let `u = 2⁻⁵³`. The floats immediately above 1 are `1`, `1 + 2u`, `1 + 4u`, `1 + 6u`, because the gap above 1 is `2⁻⁵² = 2u`. Their `k` values are `0, 1, 2, 3`.

Round the exact real number `1 + u`.

1. It lies between the floats `1` and `1 + 2u`. (`0 < u < 2u`.)
2. Distance to `1`: `u`. Distance to `1 + 2u`: `2u − u = u`. Equal distances: a tie.
3. `1` has `k = 0`, even. `1 + 2u` has `k = 1`, odd.
4. Ties to even: `fl(1 + u) = 1`.

Round the exact real number `1 + 3u`.

1. It lies between `1 + 2u` (`k = 1`) and `1 + 4u` (`k = 2`).
2. Distance to each is `u`: a tie.
3. `k = 2` is even. So `fl(1 + 3u) = 1 + 4u`. This tie went up; the first one went down.

Round the exact real number `1 + 1.35u` (not a tie).

1. It lies between `1` and `1 + 2u`.
2. Distance to `1`: `1.35u`. Distance to `1 + 2u`: `0.65u`.
3. `0.65u < 1.35u`, so `fl(1 + 1.35u) = 1 + 2u`. The tie rule is not consulted.

Check by a different route: the snippet below implements the rule in exact arithmetic and compares with Python's own conversion.

**Picture.** Look first at the horizontal line: the circles and squares are four consecutive floats, `1`, `1 + 2u`, `1 + 4u`, `1 + 6u`. Circles have an even last bit and squares an odd one; the text under each says so. The dashed vertical marks are the midpoints `1 + u`, `1 + 3u`, `1 + 5u`. Each solid arrow starts at an exact value that sits on a midpoint and ends at the float it rounds to: all three end on a circle. The two dashed arrows start at exact values that are not midpoints and end at the nearer float, a square. The axis counts in units of `u` above 1. Conclude: off a midpoint, nearness decides; on a midpoint, the last bit decides, and ties go alternately down and up.

![A number line with the floats 1, 1+2u, 1+4u, 1+6u and arrows showing where exact values round](../../figures/063_ties_to_even.png)

**In Python, line by line.** The function `fl` below is the rounding rule written out for positive numbers in the normal range, in exact `Fraction` arithmetic. It is a teaching tool and not a replacement for the machine's rounding.

<!-- run:063-09 -->
```python
from fractions import Fraction

U = Fraction(1, 2**53)                       # unit roundoff u

def fl(z):
    """Round a positive exact rational in the normal range to binary64: nearest, ties to even."""
    e = 0
    while Fraction(2) ** (e + 1) <= z:       # find e with 2**e <= z < 2**(e+1)
        e += 1
    while Fraction(2) ** e > z:
        e -= 1
    spacing = Fraction(2) ** (e - 52)        # gap between floats in this binade
    steps = (z - Fraction(2) ** e) / spacing # how many gaps z lies above 2**e (may be fractional)
    k = steps.numerator // steps.denominator # the grid point at or below z
    left_over = steps - k                    # between 0 and 1
    if left_over > Fraction(1, 2):
        k += 1                               # nearer to the upper grid point
    elif left_over == Fraction(1, 2) and k % 2 == 1:
        k += 1                               # a tie: choose the even k
    return Fraction(2) ** e + k * spacing

cases = [("1 + u", 1 + U), ("1 + 3u", 1 + 3 * U), ("1 + 5u", 1 + 5 * U),
         ("1 + u + u/1024", 1 + U + U / 1024), ("1 + u - u/1024", 1 + U - U / 1024),
         ("1/10", Fraction(1, 10)), ("1/3", Fraction(1, 3)), ("2/3", Fraction(2, 3)),
         ("2**53 + 1", Fraction(2**53 + 1)), ("2**53 + 3", Fraction(2**53 + 3))]
print(f"{'exact z':<16} {'fl(z) as 1 + ? u, or value':<28} {'delta / u':>10}  matches Python")
for name, z in cases:
    rounded = fl(z)
    delta = (rounded - z) / z
    python = Fraction(z.numerator / z.denominator)      # Python's own correctly rounded division
    shown = f"1 + {(rounded - 1) / U} u" if z < 2 and z > 1 else str(float(rounded))
    print(f"{name:<16} {shown:<28} {float(delta / U):>10.4f}  {rounded == python}")
print("float results:", 1.0 + 2.0**-53 == 1.0, 1.0 + 3 * 2.0**-53 == 1.0 + 2.0**-51)
```
<!-- out:063-09 -->
```text
exact z          fl(z) as 1 + ? u, or value    delta / u  matches Python
1 + u            1 + 0 u                         -1.0000  True
1 + 3u           1 + 4 u                          1.0000  True
1 + 5u           1 + 4 u                         -1.0000  True
1 + u + u/1024   1 + 2 u                          0.9990  True
1 + u - u/1024   1 + 0 u                         -0.9990  True
1/10             0.1                              0.5000  True
1/3              0.1234567890053333              -0.5000  True
2/3              0.6666666666666666              -0.5000  True
2**53 + 1        9007199254740992.0              -1.0000  True
2**53 + 3        9007199254740996.0               1.0000  True
float results: True True
```

- `U = Fraction(1, 2**53)` is the unit roundoff as an exact fraction.
- Inside `fl`, the two `while` loops find the whole number `e` with `2^e ≤ z < 2^(e+1)`: the first raises `e` while the next power of two is still at most `z`, the second lowers it while `2^e` is above `z`.
- `spacing = Fraction(2) ** (e - 52)` is the gap in that binade.
- `steps = (z - Fraction(2) ** e) / spacing` is how many gaps `z` lies above the bottom of the binade. It is usually not a whole number.
- `k = steps.numerator // steps.denominator` is the whole part: the grid point at or below `z`. `left_over = steps - k` is between 0 and 1.
- The `if` raises `k` when `z` is more than half a gap above the lower grid point. The `elif` handles the tie: exactly half, and `k` odd, so the even neighbour is one up. In every other case `k` stays.
- The function returns the grid point as an exact fraction.
- In the loop over `cases`, `delta = (rounded - z) / z` is the signed relative error. `python = Fraction(z.numerator / z.denominator)` divides the two integers with `/`, which returns a float, and converts that float back to an exact fraction. The last column compares Python's float with the result of `fl` and prints `True` in every row: on these ten inputs Python's division returned the nearest float, with ties to even.

Read the column `delta / u`. For the three ties `1 + u`, `1 + 3u`, `1 + 5u` it is `-1`, `+1`, `-1`: the ties go down, up, down, and the size of the relative error is one `u` (to four decimals). For `1/10` it is `0.5`: the result of the hand calculation in the previous part. No row is above 1 in size. That is the bound of this section, seen on ten cases. Ten cases are not a proof; the proof follows.

#### Idea 2: the proof of the relative bound, one step at a time

**Say it aloud.** Read `|fl(z) − z| ≤ 2^(e−53) ≤ 2^(−53)|z|` as "the absolute value of f l of z minus z is at most two to the e minus fifty-three, which is at most two to the minus fifty-three times the absolute value of z". Read `fl(z) = z(1 + δ), |δ| ≤ u` as "f l of z equals z times one plus delta, where the absolute value of delta is at most u". By meaning: "rounding changes a number by at most one part in two to the fifty-three".

**How to think about it.**

1. *What is to be shown?* For every real `z` in the normal range, the rounded value differs from `z` by at most the fraction `u = 2⁻⁵³` of `|z|`.
2. *What may be assumed?* `z` is not zero; `2⁻¹⁰²² ≤ |z| ≤` the largest finite float; rounding is to nearest.
3. *What kind of statement is it?* An inequality that holds for all such `z`. One example cannot prove it; one counterexample would refute it.
4. *What is the plan?* Bound the absolute error by half a gap. Then compare the gap with `|z|`.

**By hand, every step.** Take `z > 0` (the negative case is the mirror image, step 8).

1. Choose the whole number `e` with `2^e ≤ z < 2^(e+1)`. (Every positive real lies in exactly one binade. The hypothesis `z ≥ 2⁻¹⁰²²` makes `e ≥ −1022`, so the binade is in the normal range: *first use of the range hypothesis*.)
2. The floats in `[2^e, 2^(e+1)]` are spaced `2^(e−52)` apart, and both ends are floats. (Spacing rule of the earlier section. If `e = 1023` the upper end `2¹⁰²⁴` is not a float, but then `z` is at most the largest finite float by hypothesis, so `z` still lies between two floats or on one: *second use of the range hypothesis*.)
3. So `z` lies between two neighbouring floats `a ≤ z ≤ b` with `b − a = 2^(e−52)`. (Step 2.)
4. The nearer of `a` and `b` is at distance at most half of `b − a`. (If both distances were more than half the gap, they would add to more than the gap, but they add to exactly `b − a`.)
5. `fl(z)` is the nearer one, so `|fl(z) − z| ≤ (1/2) × 2^(e−52) = 2^(e−53)`. (*Use of the hypothesis "round to nearest"*. The tie rule does not matter here: in a tie both candidates are at exactly half a gap.)
6. From step 1, `2^e ≤ z`. Multiply both sides by the positive number `2⁻⁵³`: `2^(e−53) ≤ 2⁻⁵³ z`. (Multiplying an inequality by a positive number keeps its direction.)
7. Chain steps 5 and 6: `|fl(z) − z| ≤ 2^(e−53) ≤ 2⁻⁵³ z`. Divide by `z > 0`: `|fl(z) − z| / z ≤ 2⁻⁵³ = u`. (*Use of the hypothesis `z ≠ 0`*.)
8. For `z < 0`, the floats are symmetric about zero (the sign bit flips the sign and nothing else), so `fl(−z) = −fl(z)` and the same bound holds with `|z|`.
9. Define `δ = (fl(z) − z)/z`. Then `fl(z) = z + zδ = z(1 + δ)` and `|δ| ≤ u`. (Rearranging the definition.)

Numbers for one case, `z = 1/10`: `e = −4`; gap `2⁻⁵⁶`; half a gap `2⁻⁵⁷`; the true error found earlier is `0.4 × 2⁻⁵⁶ = 0.8 × 2⁻⁵⁷`, which is at most `2⁻⁵⁷` (step 5 holds); and `δ = 2⁻⁵⁴ = u/2` (step 7 holds with room to spare).

Check by a different route: where is the bound attained? At `z = 1 + u`: `e = 0`, the error is exactly `u`, and `δ = −u/(1 + u)`, a little less than `u` in size. The table above prints `-1.0000` for it. So the bound cannot be improved by more than a factor `1 + u`.

What happens if a hypothesis is dropped. Drop "normal range" and take `z = 2⁻¹⁰⁷⁵`. The floats on either side are `0` and `2⁻¹⁰⁷⁴`, `z` is exactly halfway, and ties to even gives `0` (zero's last bit is 0). The relative error is `|0 − z|/|z| = 1`, not `u`. The proof breaks at step 2: below `2⁻¹⁰²²` the gap is the constant `2⁻¹⁰⁷⁴` and no longer `2^(e−52)`, so it does not shrink with `z`.

#### Idea 3: epsilon is a gap; u is a rounding bound

**Say it aloud.** "Machine epsilon is two to the minus fifty-two, the gap from one to the next float. Unit roundoff is two to the minus fifty-three, an upper bound on relative error when rounding a nonzero exact result in the normal finite range. Epsilon is twice u."

**How to think about it.** They answer two different questions. "How far apart are neighbouring floats at 1?" is answered by epsilon. "How far can one rounding move a nonzero exact result in the normal finite range, relative to its size?" is bounded by `u`. In each binade, the absolute error is at most half its gap; dividing by the magnitude gives the bound just proved. Papers and libraries use the word "epsilon" for either one. When you read "machine epsilon", check which number the author means: `2.2e-16` is the gap, `1.1e-16` is the unit roundoff.

#### Idea 4: failure one, absorption

**Absorption** is this section's bound seen from the other side. For a finite stored `x`, use the gap from `x` to its finite neighbour in the direction of the signed increment. If the increment's magnitude is strictly less than half that gap, nearest rounding returns `x`: the increment has been absorbed. At exactly half the gap, the tie rule decides whether absorption occurs.

**Say it aloud.** "Ten to the sixteen plus one equals ten to the sixteen, in floats." By meaning: "one is half the gap at ten to the sixteen; the exact sum is a tie, and the tie goes back to ten to the sixteen."

**How to think about it.**

1. *What is the gap at the large number in the update direction?* An increase uses the neighbour above; a decrease uses the neighbour below. These gaps can differ at a power of two.
2. *Is the small number less than half of it?* Then it vanishes completely. Is it exactly half? Then it is a tie and vanishes or not according to the last bit. Is it more than half but less than a full gap? Then the sum moves by a full gap, which is more than you added.
3. *What is it not saying?* The small number is not "too small for a float". `1.0` is a perfectly good float. It is too small *relative to the other operand*.

**By hand, every step.** `10¹⁶ + 1` in binary64.

1. `2⁵³ = 9,007,199,254,740,992 ≤ 10¹⁶ < 2⁵⁴`. So `e = 53`. (Compare with the two powers.)
2. The gap at `10¹⁶` is `2^(53 − 52) = 2`. Half the gap is `1`.
3. The exact sum is `10¹⁶ + 1`: an odd whole number. The floats here are the even whole numbers. So the sum is not a float; it lies exactly halfway between `10¹⁶` and `10¹⁶ + 2`. A tie.
4. In units of the gap, `10¹⁶` is `5 × 10¹⁵`, an even count, and `10¹⁶ + 2` is `5 × 10¹⁵ + 1`, an odd count. (`10¹⁶ / 2 = 5 × 10¹⁵`.) The stored fraction count is measured from the binade's start: `k = (10¹⁶ − 2⁵³)/2 = 5 × 10¹⁵ − 2⁵²`. Subtracting the even integer `2⁵²` preserves parity, so the count from zero gives the same final bit as `k`.
5. Ties to even: the result is `10¹⁶`. The `1` is gone.
6. Repeat a thousand times: every addition starts from `10¹⁶` again, meets the same tie and returns `10¹⁶`. A thousand ones add up to nothing.
7. Add `1000` once instead: `10¹⁶ + 1000` is an even whole number, so it is a float, and the sum is exact.

Check by a different route: add the thousand ones to each other first. Small whole numbers add exactly, giving `1000.0`, and then step 7 applies. Same inputs, different order, different answer. Floating-point addition is not associative: `(a + b) + c` and `a + (b + c)` can differ.

**In Python, line by line.** The first half is plain Python. The second half uses NumPy for a 32-bit float; `import numpy as np` loads the array library under the short name `np`, and `np.float32(1.0)` makes one number stored in the 32-bit format (the part on other formats below takes that format apart).

<!-- run:063-10 -->
```python
import math
import numpy as np

big = 1e16
print("ulp(1e16)                       :", math.ulp(big))
print("1e16 + 1.0 == 1e16              :", big + 1.0 == big)
total = big
for _ in range(1000):
    total = total + 1.0                 # each 1.0 is half a gap: a tie, rounded back to even
print("1e16 plus 1.0, a thousand times :", total - big)
print("1e16 plus 1000.0, once          :", (big + 1000.0) - big)
small_first = 0.0
for _ in range(1000):
    small_first = small_first + 1.0     # exact: small whole numbers
print("the 1000 ones summed first      :", (big + small_first) - big)

weight = np.float32(1.0)                # a model weight stored in 32 bits
step = np.float32(1e-8)                 # learning rate times gradient
print("float32 gap above 1.0           :", np.spacing(weight))
print("float32: 1.0 - 1e-8 == 1.0      :", weight - step == weight)
moved = weight
for _ in range(1_000_000):
    moved = moved - step
print("after a million such updates    :", moved)
print("float64: combined update once   :", 1.0 - 1_000_000 * 1e-8)
```
<!-- out:063-10 -->
```text
ulp(1e16)                       : 2.0
1e16 + 1.0 == 1e16              : True
1e16 plus 1.0, a thousand times : 0.0
1e16 plus 1000.0, once          : 1000.0
the 1000 ones summed first      : 1000.0
float32 gap above 1.0           : 1.1920929e-07
float32: 1.0 - 1e-8 == 1.0      : True
after a million such updates    : 1.0
float64: combined update once   : 0.99

```

- `math.ulp(big)` prints `2.0`, the gap of step 2. `big + 1.0 == big` prints `True`, step 5.
- The first loop adds `1.0` a thousand times to a total that starts at `1e16`. The underscore in `for _ in range(1000)` is a name for a loop variable that is not used. `total - big` prints `0.0`: step 6.
- `(big + 1000.0) - big` prints `1000.0`: step 7.
- The second loop adds the thousand ones to `0.0` first, then adds the result to `big`: `1000.0`. The order of the additions decided the answer.
- `weight = np.float32(1.0)` and `step = np.float32(1e-8)` are 32-bit floats. `np.spacing(weight)` gives the gap above this positive value: `1.1920929e-07`, which is `2⁻²³`.
- `weight - step == weight` prints `True`. The step `1e-8` is smaller than half the gap *below* 1.0 in 32 bits (that gap is `2⁻²⁴`, about `6e-8`; half of it is about `3e-8`).
- The loop subtracts the step a million times. `moved` prints `1.0`. The last line combines the million increments with a multiplication, then subtracts once in binary64; it prints `0.99`. It does not run a million binary64 subtractions. In exact decimal arithmetic the combined change is `1,000,000 × 10⁻⁸ = 0.01`.

**Common mistake.** Updating a large running quantity with many small increments in a narrow format, and trusting the result because no error or warning appeared. The output above is the real behaviour: a million updates, no warning, no change. You notice it when a weight, a moving average or a counter "stops learning" although the gradients are not zero. The check that catches it is `update != 0 and (value + update == value)`, with finite `value` and signed `update` stored in the target format and the addition performed in that format. For subtraction, `update` includes the minus sign. This exact equality deliberately detects an unchanged stored value. A gap estimate must use the update direction: `np.spacing` is signed for negative inputs, and the downward gap at a positive power of two is smaller than the upward gap. Ties can also be absorbed. The repairs: keep the accumulated quantity in a wider format, accumulate the small numbers separately before adding them to the large one, or use compensated summation (the last section of this lesson).

**Why a researcher cares.** A gradient step is `weight = weight − learning_rate × gradient`: a large number minus a small one. With a small learning rate late in training, the step can fall below half the gap of the weight's format. [Chapter 40, section 40.4](../../../tutorial/40_numerics_and_mixed_precision.md) of the main tutorial, under "Why the optimizer stays wide", reports this experiment for the 16-bit format bfloat16: after repeated small updates the 32-bit weight has moved to about `0.9000012875`, and the bfloat16 weight "remains exactly one". That is the reason mixed-precision training keeps a 32-bit master copy of the weights and of the optimizer's running averages, and uses 16 bits only for temporary values. Problem 7 below works out the threshold for each format.

## Inspect neighbors and state which spacing you mean

`math.nextafter(x,y)` moves one representable step from x toward y by default. `math.ulp(x)` reports the unit in the last place associated with x. For positive finite x below the maximum it gives the upward spacing; at the maximum it uses the downward spacing, and at zero it gives the smallest positive subnormal. [Python neighboring-float functions](https://docs.python.org/3.14/library/math.html#math.nextafter).

At one, the upward gap is 2⁻⁵², but the downward gap is 2⁻⁵³ because the preceding value belongs to the smaller binade. Saying “one ulp away” without specifying a reference and direction can conceal this boundary. An ulp is a local spacing unit, not one fixed absolute tolerance for all magnitudes.

### Step by step: stepping from one float to the next, and the same design with fewer bits

This part takes the section above one idea at a time: the two functions `math.nextafter` and `math.ulp`, why the gap above 1 and the gap below 1 differ, and then the three shorter formats used in machine learning (float32, float16 and bfloat16) taken apart in the same way and drawn on one plot of gap against magnitude.

#### Idea 1: `nextafter` and `ulp`

**Say it aloud.** Read `math.nextafter(x, y)` as "math dot next after x toward y". By meaning: "the neighbouring float of x on the side where y is". Read `math.ulp(x)` as "math dot ulp of x", where "ulp" is said as one word and stands for "unit in the last place". By meaning: "the value of the last bit of x's significand, which is the gap from x to the next float away from zero for finite nonzero x below the largest magnitude; at the largest magnitude use the gap toward zero, and at zero use the smallest positive subnormal".

**How to think about it.**

1. *What kind of object does each return?* A float. `nextafter` returns a neighbour (a point on the grid). `ulp` returns a gap (a distance).
2. *What does the second argument of `nextafter` do?* It gives a direction only. `math.nextafter(1.0, math.inf)` and `math.nextafter(1.0, 5.0)` are the same float: one step up from 1.
3. *Which gap does `ulp` report?* For a positive finite float below the maximum, the gap **upward**. The Python documentation says: "return the value of the least significant bit of x, such that the first float bigger than x is `x + ulp(x)`".
4. *What is the boundary case?* A power of two. Above it the gap is the gap of its own binade; below it the gap is that of the binade underneath, half as large.
5. *What is it not saying?* "One ulp" is not one fixed number. It depends on the float you stand on, and at a power of two it also depends on the direction.

**By hand, every step.** The two gaps at `1.0`.

1. `1 = 2⁰`, so `1` is the bottom of the binade `e = 0`, where the gap is `2^(0 − 52) = 2⁻⁵²`. The next float up is `1 + 2⁻⁵²`.
2. Below 1 the floats belong to the binade `e = −1`, from `1/2` to `1`, where the gap is `2^(−1 − 52) = 2⁻⁵³`. The next float down is `1 − 2⁻⁵³`.
3. Ratio of the gaps: `2⁻⁵² / 2⁻⁵³ = 2`. The gap up is twice the gap down.
4. In hex: `1 + 2⁻⁵²` is `0x1.0000000000001p+0` (the last fraction bit set). `1 − 2⁻⁵³` is `0x1.fffffffffffffp-1`: exponent −1, all 52 fraction bits set, which is `(2 − 2⁻⁵²) × 2⁻¹ = 1 − 2⁻⁵³`.

Check by a different route: the largest float below 1 must be the largest float of the binade `[1/2, 1)`, that is, the largest significand `2 − 2⁻⁵²` times `2⁻¹`. Multiply out: `1 − 2⁻⁵³`. The check agrees with step 2.

**In Python, line by line.** Standard library only.

<!-- run:063-11 -->
```python
import math
import sys

up = math.nextafter(1.0, math.inf)
down = math.nextafter(1.0, -math.inf)
print("next float above 1.0 :", up.hex(), " gap up  :", (up - 1.0).hex())
print("next float below 1.0 :", down.hex(), " gap down:", (1.0 - down).hex())
print("ulp(1.0)             :", math.ulp(1.0).hex())
print("ulp(down)            :", math.ulp(down).hex())
print("gap up / gap down    :", (up - 1.0) / (1.0 - down))

top = sys.float_info.max
print("ulp(max)             :", math.ulp(top).hex())
print("max - previous float :", (top - math.nextafter(top, 0.0)).hex())
print("nextafter(max, inf)  :", math.nextafter(top, math.inf))
print("ulp(0.0)             :", math.ulp(0.0), "=", math.ulp(0.0).hex())
print("ulp(-8.0) == ulp(8.0):", math.ulp(-8.0) == math.ulp(8.0))

x = 1.0
for step in range(1, 4):
    x = math.nextafter(x, math.inf)
    print(f"step {step} above 1.0: {x!r}  hex {x.hex()}")
print("nextafter(1.0, inf, steps=3) :", math.nextafter(1.0, math.inf, steps=3).hex())
```
<!-- out:063-11 -->
```text
next float above 1.0 : 0x1.0000000000001p+0  gap up  : 0x1.0000000000000p-52
next float below 1.0 : 0x1.fffffffffffffp-1  gap down: 0x1.0000000000000p-53
ulp(1.0)             : 0x1.0000000000000p-52
ulp(down)            : 0x1.0000000000000p-53
gap up / gap down    : 2.0
ulp(max)             : 0x1.0000000000000p+971
max - previous float : 0x1.0000000000000p+971
nextafter(max, inf)  : inf
ulp(0.0)             : 5e-324 = 0x0.0000000000001p-1022
ulp(-8.0) == ulp(8.0): True
step 1 above 1.0: 1.0000000000000002  hex 0x1.0000000000001p+0
step 2 above 1.0: 1.0000000000000004  hex 0x1.0000000000002p+0
step 3 above 1.0: 1.0000000000000007  hex 0x1.0000000000003p+0
nextafter(1.0, inf, steps=3) : 0x1.0000000000003p+0
```

- `up = math.nextafter(1.0, math.inf)` is one step above 1; `down = math.nextafter(1.0, -math.inf)` is one step below. `math.inf` is the float infinity, used here only as a direction.
- `(up - 1.0).hex()` prints the gap up, `2⁻⁵²`. `(1.0 - down).hex()` prints the gap down, `2⁻⁵³`. Both subtractions are exact, because each difference is itself a float.
- `math.ulp(1.0)` is the gap up. `math.ulp(down)` is `2⁻⁵³`: standing on the float below 1, the gap up from there (back to 1) is the small one.
- `math.ulp(top)` for the largest finite float prints `2⁹⁷¹`, and `top - math.nextafter(top, 0.0)` is the same: at the maximum, where there is no finite float above, `ulp` reports the gap downward, as the documentation says. `math.nextafter(top, math.inf)` is `inf`.
- `math.ulp(0.0)` is `5e-324`, the smallest subnormal. `math.ulp(-8.0) == math.ulp(8.0)` is `True`: the sign is ignored.
- The loop takes three steps upward from 1 and prints each float. The printed decimals `1.0000000000000002`, `...04`, `...07` are not equally spaced as texts, because each is the shortest text that identifies its float; the hex forms show the equal steps `...1`, `...2`, `...3`.
- The last line uses the `steps` argument (added in Python 3.12) to take three steps in one call.

**Common mistake.** Writing a tolerance as "a few ulps" without saying of which number. The output shows two gaps at the single point `1.0`: `2⁻⁵²` up and `2⁻⁵³` down. And `ulp(1000.0)` is 512 times `ulp(1.0)`. A test such as `abs(a - b) < 4 * math.ulp(1.0)` is a fixed absolute tolerance of about `8.9e-16`; it is far too strict for values near a million and far too loose for values near `1e-20`. You notice the mistake when a comparison that passes on small test values fails on large real ones. The repair is to scale by the values compared, `abs(a - b) <= 4 * math.ulp(max(abs(a), abs(b)))`, or to use a relative tolerance and say so.

#### Idea 2: float32, float16 and bfloat16

The design is the same: a sign bit, an exponent field with a bias, a fraction field with an implicit leading one. Only the field widths change.

| format | total bits | sign / exponent / fraction bits | significant bits `p` | bias | gap above 1, `2^(1−p)` | unit roundoff, `2^(−p)` |
| --- | --- | --- | --- | --- | --- | --- |
| binary64 (`float`, `np.float64`) | 64 | 1 / 11 / 52 | 53 | 1023 | `2⁻⁵²` ≈ 2.2e-16 | `2⁻⁵³` ≈ 1.1e-16 |
| binary32 (`np.float32`, `torch.float32`) | 32 | 1 / 8 / 23 | 24 | 127 | `2⁻²³` ≈ 1.2e-7 | `2⁻²⁴` ≈ 6.0e-8 |
| binary16 (`np.float16`, `torch.float16`) | 16 | 1 / 5 / 10 | 11 | 15 | `2⁻¹⁰` ≈ 9.8e-4 | `2⁻¹¹` ≈ 4.9e-4 |
| bfloat16 (`torch.bfloat16`) | 16 | 1 / 8 / 7 | 8 | 127 | `2⁻⁷` ≈ 7.8e-3 | `2⁻⁸` ≈ 3.9e-3 |

The first three rows are formats of the IEEE 754 standard. The fourth, **bfloat16**, is not: the PyTorch documentation describes `torch.bfloat16` as "16-bit floating point, sometimes referred to as Brain floating point, S-E-M 1-8-7", where S-E-M stands for sign, exponent and significand (fraction) bits, and describes `torch.float16` as "S-E-M 1-5-10". NumPy has no bfloat16 type, so the bfloat16 snippet below uses `torch`.

**Say it aloud.** "Float thirty-two has twenty-four significant bits: about seven decimal digits. Float sixteen has eleven significant bits: about three decimal digits, and a small range. B-float sixteen has eight significant bits: between two and three decimal digits, and the normal exponent range of float thirty-two."

**How to think about it.**

1. *What do exponent bits buy?* Range: how large and how small a number can be before overflow or underflow.
2. *What do fraction bits buy?* Resolution: how fine the grid is inside each binade.
3. *What is the trade in 16 bits?* There are 15 bits after the sign. float16 gives 5 to the exponent and 10 to the fraction: fine grid, short range (largest value 65504). bfloat16 gives 8 to the exponent and 7 to the fraction: coarse grid, the same normal exponent range as float32. Both have smallest positive normal value `2⁻¹²⁶`, but their endpoints differ: bfloat16 has a slightly smaller largest finite value and a larger smallest positive subnormal.
4. *How does bfloat16 relate to float32?* It has the same sign bit and the same 8 exponent bits, and its 7 fraction bits are the first 7 of float32's 23. A bfloat16 value is a float32 value rounded to its top 16 bits.
5. *What is it not saying?* More range is not more precision. bfloat16 can hold `1e30`, which float16 cannot; float16 can tell `1.001` from `1.000`, which bfloat16 cannot.

**By hand, every step.** The limits of float16, from the field widths.

1. Fraction bits: 10. So `p = 11`, the gap above 1 is `2⁻¹⁰ = 1/1024 ≈ 0.000977`, and `u = 2⁻¹¹`.
2. Exponent bits: 5. `E` runs from 0 to 31. `E = 0` and `E = 31` are reserved, so normal values use `E` from 1 to 30. The bias is 15. So `e` runs from `1 − 15 = −14` to `30 − 15 = 15`.
3. Largest finite value: largest significand `2 − 2⁻¹⁰` times `2¹⁵`: `2 × 32768 − 2⁻¹⁰ × 32768 = 65536 − 32 = 65504`. (Distributive law; `2¹⁵ = 32768`; `32768/1024 = 32`.)
4. Smallest normal value: `2⁻¹⁴ = 1/16384 ≈ 6.10 × 10⁻⁵`.
5. Smallest subnormal: `2⁻¹⁰ × 2⁻¹⁴ = 2⁻²⁴ ≈ 5.96 × 10⁻⁸`. (No leading one; the last fraction bit alone.)
6. First whole number that is not a float16: the gap reaches 2 at `2¹¹ = 2048`, so `2049` is the first. For float32 the same reasoning gives `2²⁴ + 1 = 16,777,217`; for binary64, `2⁵³ + 1`.

Check: the snippet prints `65504`, `6.104e-05` and `5.96e-08` for float16.

The largest finite value is not the exact cutoff for rounding to infinity. In float16 the top-binade gap is `2^(15−10) = 32`. Half of it is 16, so the overflow midpoint is `65504 + 16 = 65520`. Under nearest rounding with ties to even, positive exact values in `[65504, 65520)` round to `65504`; at `65520` and above they overflow to infinity. The midpoint rounds toward the next even significand, which would need an exponent outside the finite format.

Compare bfloat16 with float32 using the same rules. Their smallest positive subnormals are `2^(−126−7) = 2⁻¹³³` and `2^(−126−23) = 2⁻¹⁴⁹`; the ratio is `2¹⁶ = 65536`. Their maxima are `(2 − 2⁻⁷)2¹²⁷ ≈ 3.38953 × 10³⁸` and `(2 − 2⁻²³)2¹²⁷ ≈ 3.40282 × 10³⁸`. Equal exponent fields do not give identical representable endpoints.

Now round one tenth to bfloat16 by hand, starting from its float32 bits `0 | 01111011 | 10011001100110011001101` (printed by the second snippet below).

1. Keep the sign bit `0` and the exponent bits `01111011`. (bfloat16 has the same two fields.) `01111011` is `64 + 32 + 16 + 8 + 2 + 1 = 123`, and `123 − 127 = −4`: the binade of one tenth, as before.
2. Keep the first 7 fraction bits: `1001100`. The 16 bits that must be dropped are `1100110011001101`.
3. The dropped part begins with `1` and has further ones after it, so it is more than half of one unit of the last kept bit. Round up. (Round to nearest; not a tie.)
4. `1001100 + 1 = 1001101`. The bfloat16 bits are `0 | 01111011 | 1001101`.
5. Decode: fraction `1001101` in base two is `64 + 8 + 4 + 1 = 77`, so the significand is `1 + 77/128 = 205/128`.
6. Value: `(205/128) × 2⁻⁴ = 205/2048 = 0.10009765625`.
7. Relative error against one tenth: `(0.10009765625 − 0.1)/0.1 = 0.0009765625`, about `0.1` percent. For float32 it is about `1.5 × 10⁻⁸`, and for binary64 about `5.6 × 10⁻¹⁷`.

Check: the snippet prints `decodes to 0.10009765625` for the value `0.1`.

**In Python, line by line.** First float16, float32 and float64 with NumPy. `np.finfo(kind)` returns a record of facts about a float type, as `sys.float_info` does for Python's `float`.

<!-- run:063-12 -->
```python
from fractions import Fraction
import numpy as np

print(f"{'format':<8} {'bits':>4} {'sig bits':>8} {'gap above 1':>12} {'smallest normal':>16} "
      f"{'smallest > 0':>13} {'largest finite':>15}")
for kind in [np.float16, np.float32, np.float64]:
    info = np.finfo(kind)
    print(f"{kind.__name__:<8} {info.bits:>4} {info.nmant + 1:>8} {float(info.eps):>12.4g} "
          f"{float(info.tiny):>16.4g} {float(info.smallest_subnormal):>13.4g} {float(info.max):>15.6g}")

tenth = Fraction(1, 10)
for kind in [np.float16, np.float32, np.float64]:
    stored = Fraction(float(kind(0.1)))          # float() widens exactly; Fraction reads the exact value
    relative = abs(stored - tenth) / tenth
    print(f"0.1 stored as {kind.__name__:<8}: {float(stored)!r:<22} relative error {float(relative):.3g}")

for kind, power in [(np.float16, 11), (np.float32, 24), (np.float64, 53)]:
    limit = kind(2**power)
    print(f"{kind.__name__}: 2**{power} + 1 == 2**{power} is {limit + kind(1) == limit};"
          f" gap at 2**{power} is {float(np.spacing(limit))}")
with np.errstate(over="ignore"):                 # do not print NumPy's overflow warning
    print("float16(70000.0) :", np.float16(70000.0))
print("float16(1e-8)    :", np.float16(1e-8))
```
<!-- out:063-12 -->
```text
format   bits sig bits  gap above 1  smallest normal  smallest > 0  largest finite
float16    16       11    0.0009766        6.104e-05      5.96e-08           65504
float32    32       24    1.192e-07        1.175e-38     1.401e-45     3.40282e+38
float64    64       53     2.22e-16       2.225e-308    4.941e-324    1.79769e+308
0.1 stored as float16 : 0.0999755859375        relative error 0.000244
0.1 stored as float32 : 0.10000000149011612    relative error 1.49e-08
0.1 stored as float64 : 0.1                    relative error 5.55e-17
float16: 2**11 + 1 == 2**11 is True; gap at 2**11 is 2.0
float32: 2**24 + 1 == 2**24 is True; gap at 2**24 is 2.0
float64: 2**53 + 1 == 2**53 is True; gap at 2**53 is 2.0
float16(70000.0) : inf
float16(1e-8)    : 0.0
```

- `for kind in [np.float16, np.float32, np.float64]:` runs the block for each of the three types. `kind.__name__` is the type's name as text.
- `info.bits` is the total width. `info.nmant` is the number of stored fraction bits; adding one for the implicit leading bit gives the significant bits. `info.eps` is the gap above 1. `info.tiny` is the smallest normal value. `info.smallest_subnormal` and `info.max` are what their names say.
- `kind(0.1)` rounds one tenth into the format. `float(...)` widens it to binary64, which is exact because every float16 and float32 value is also a binary64 value. `Fraction(...)` then reads the exact value. The relative errors are `0.000244` for float16, `1.49e-08` for float32 and `5.55e-17` for float64.
- The next loop checks step 6 of the hand work: in each format, `2^p + 1` equals `2^p`, and `np.spacing` reports a gap of `2.0` there.
- `np.float16(70000.0)` prints `inf`: 70000 is above the overflow midpoint 65520, so the conversion overflows. The line `with np.errstate(over="ignore"):` tells NumPy not to print its overflow warning for the indented line; the value is the same with or without it.
- `np.float16(1e-8)` prints `0.0`: `1e-8` is below half the smallest subnormal of float16 (`5.96e-08`), so it rounds to zero. This is underflow, and Problem 6 below shows the damage it does.

Now bfloat16, with `torch`.

<!-- run:063-13 -->
```python
import struct
import torch

def bf16_bits(value):
    """The 16 bits torch stores for one bfloat16 value."""
    t = torch.tensor([value], dtype=torch.float32).to(torch.bfloat16)
    as_int = t.view(torch.int16).item() & 0xFFFF     # reread the same 16 bits as a whole number
    return format(as_int, "016b"), t.to(torch.float64).item()

def f32_bits(value):
    return format(int.from_bytes(struct.pack(">f", value), "big"), "032b")

for value in [1.0, 0.1, 6.5, 1.003]:
    wide = f32_bits(value)
    narrow, back = bf16_bits(value)
    print(f"value {value}")
    print(f"  float32  : {wide[0]} {wide[1:9]} {wide[9:]}")
    print(f"  bfloat16 : {narrow[0]} {narrow[1:9]} {narrow[9:]}   decodes to {back!r}")

for name, kind in [("bfloat16", torch.bfloat16), ("float16", torch.float16), ("float32", torch.float32)]:
    info = torch.finfo(kind)
    print(f"{name:<9} eps {info.eps:<12.6g} smallest normal {info.tiny:<12.6g} max {info.max:.6g}")

big = torch.tensor([70000.0])
print("70000 as float16 :", big.to(torch.float16).item())
print("70000 as bfloat16:", big.to(torch.bfloat16).item())
one = torch.tensor([1.0], dtype=torch.bfloat16)
print("bfloat16: 1 + 0.003 == 1 :", (one + 0.003 == one).item())
```
<!-- out:063-13 -->
```text
value 1.0
  float32  : 0 01111111 00000000000000000000000
  bfloat16 : 0 01111111 0000000   decodes to 1.0
value 0.1
  float32  : 0 01111011 10011001100110011001101
  bfloat16 : 0 01111011 1001101   decodes to 0.10009765625
value 6.5
  float32  : 0 10000001 10100000000000000000000
  bfloat16 : 0 10000001 1010000   decodes to 6.5
value 1.003
  float32  : 0 01111111 00000000110001001001110
  bfloat16 : 0 01111111 0000000   decodes to 1.0
bfloat16  eps 0.0078125    smallest normal 1.17549e-38  max 3.38953e+38
float16   eps 0.000976562  smallest normal 6.10352e-05  max 65504
float32   eps 1.19209e-07  smallest normal 1.17549e-38  max 3.40282e+38
70000 as float16 : inf
70000 as bfloat16: 70144.0
bfloat16: 1 + 0.003 == 1 : True
```

- `torch.tensor([value], dtype=torch.float32)` makes a one-element tensor holding `value` as a float32. `.to(torch.bfloat16)` converts it to bfloat16; this is where the rounding of the hand steps happens.
- `t.view(torch.int16)` rereads the same 16 bits as a 16-bit whole number without changing them. `.item()` extracts the Python integer, and `& 0xFFFF` keeps its low 16 bits so that a set sign bit does not make the number negative. `format(as_int, "016b")` writes the 16 bits as text.
- `t.to(torch.float64).item()` widens the stored bfloat16 value exactly and returns it as a Python float.
- `f32_bits` uses `struct.pack(">f", value)`: the format letter `f` means a 4-byte binary32 float.
- For each value the snippet prints the float32 bits and the bfloat16 bits, split as sign, exponent, fraction. Compare the rows: the exponent fields are identical, and the bfloat16 fraction is the first 7 bits of the float32 fraction, rounded.
- `torch.finfo(kind)` reports the gap above 1 (`eps`), the smallest normal value (`tiny`) and the largest finite value for each type.
- The last three lines: 70000 becomes `inf` in float16 and `70144.0` in bfloat16 (the nearest bfloat16 value; the gap there is `2⁹ = 512`). And in bfloat16, `1 + 0.003 == 1` is `True`: `0.003` is below half the gap above 1, which is `2⁻⁸ ≈ 0.0039`.

Read the row for `1.003`: its float32 fraction begins with eight zeros: the seven kept fraction bits are zero, and the first dropped bit is also zero. The dropped part is less than half a gap, so bfloat16 stores exactly `1.0`. A change of 0.3 percent is invisible in bfloat16. Read the row for `6.5`: its normalized binary form is `1.101 × 2²`, so it needs three fraction-bit positions, including the zero in the middle. Indeed, `(1 + 1/2 + 0/4 + 1/8) × 4 = 6.5`. Every format listed has enough bits to store it exactly. Whether a value survives a narrower format depends on how many significant bits it needs, not on how many decimal digits you typed.

**Picture.** Look first at the lowest staircase, the solid line: binary64. Each flat step is one binade, where the gap is constant; at each power of two the gap doubles. On these axes (both logarithmic, base two) the staircase climbs along a straight line of slope one: gap proportional to magnitude. The dashed line (float32), the dash-dot line (float16) and the dotted line (bfloat16) are the same staircase lifted by 29, 42 and 45 powers of two. The horizontal dotted line marks a gap of 1; the filled circle on each staircase is where that format's gap reaches 1: `2⁷` for bfloat16, `2¹⁰` for float16, `2²³` for float32, `2⁵²` for binary64. One binade later the gap is 2 and the format begins to skip whole numbers. The cross marks where float16 ends, below `2¹⁶`; the float16 line also begins only at `2⁻¹⁴`, its smallest normal value. The dotted bfloat16 line continues to the right edge, because both formats' normal exponent ranges extend beyond this plot. Conclude: fewer fraction bits lift the whole staircase (every gap is larger by the same factor), and fewer exponent bits shorten it.

![Log-log plot of the gap between neighbouring floats against magnitude for binary64, float32, float16 and bfloat16](../../figures/063_spacing_vs_magnitude.png)

**Common mistake.** Choosing bfloat16 or float16 "because the values are small enough to fit" and checking only the range. The output shows the other limit: `bfloat16: 1 + 0.003 == 1 : True`. A value can be well inside the range and still be unable to change by a small amount. You notice it when a quantity that should drift slowly stays frozen. The repair is to ask two questions of every tensor: is its largest magnitude inside the range, and is the smallest change it must register larger than half the gap at its magnitude?

**Why a researcher cares.** Training and serving large models in 16-bit formats halves memory and can run faster, so it is common practice, and each choice has a failure of its own. float16 has largest finite value 65504; with nearest rounding, positive exact results at or above 65520 overflow, which a loss or an unnormalised score can reach. bfloat16 does not overflow there, but it rounds every value to 8 significant bits. [Chapter 40](../../../tutorial/40_numerics_and_mixed_precision.md) of the main tutorial is about these choices: section 40.1 prints the same limits (`bf16 16 0.0078125 1.17549435e-38 3.38953139e+38` and `fp16 16 0.0009765625 6.10351562e-05 65504`, the numbers in the output above), section 40.3 is about overflow and loss scaling in float16, and section 40.4 keeps 32-bit master weights. Its program [code/numerics/float_formats.py](../../../code/numerics/float_formats.py) splits `6.5` into fields in float32 and bfloat16, as the snippet above does.

## Cancellation exposes input errors and can also reveal an unstable formula

**Cancellation** occurs when subtracting nearby values, or adding nearly opposite values, leaves a result small compared with the operands. Let intended operands be x,y and stored operands be x+eₓ,y+eᵧ. Before rounding the subtraction, the result differs from x−y by eₓ−eᵧ. Let η≥0 be a common bound on the relative input perturbations. If x≠y and `|eₓ|≤η|x|`, `|eᵧ|≤η|y|`, applying the triangle inequality to eₓ−eᵧ bounds the relative discrepancy by

```text
η (|x|+|y|)/|x−y|.
```

The factor κ=(|x|+|y|)/|x−y| is a componentwise relative **condition number** for this subtraction problem: it measures sensitivity to relative perturbations of the two supplied inputs. “Componentwise” means each input's perturbation is bounded relative to that input's own magnitude. A problem is **ill-conditioned** at an input when small allowed input changes can produce much larger relative output changes. Near cancellation makes κ large. At a zero exact result, relative error with that denominator is undefined; use an absolute error question instead.

Cancellation does not require a badly rounded subtraction. Let the true inputs be x=1+2⁻⁵⁴ and y=1. Rounding x first gives one, so subtracting the stored numbers gives exactly zero. The intended difference was 2⁻⁵⁴. The final subtraction has zero rounding error for its actual operands, while the total relative error is one because input conversion erased the difference. Conversely, subtracting one from the stored float 1+2⁻⁵² gives the exactly representable difference 2⁻⁵².

An algebraic reformulation can help when cancellation belongs to the chosen algorithm. For x>0,

```text
sqrt(1+x)−1 = x/(sqrt(1+x)+1).
```

Multiply the left expression by one in the form `(sqrt(1+x)+1)/(sqrt(1+x)+1)`. The expression sqrt(1+x)+1 is the **conjugate** of sqrt(1+x)−1: the sign between the two terms changes. The numerator becomes `(sqrt(1+x))²−1=x` and the denominator is positive, proving the identity. With x=2⁻⁵⁴, the computed intermediate 1+x rounds to one; on the inspected runtime sqrt(1) returns one, so the left evaluation gives zero. The right evaluation retains x in its numerator and gives x/2, which is exactly representable here. If f(x)=sqrt(1+x)−1, then for x>0 the exact relative error of the approximation x/2 is

```text
|(x/2)−f(x)|/f(x) = (sqrt(1+x)+1)/2−1
                   = (sqrt(1+x)−1)/2 ≤ x/4.
```

To justify the inequality, both sqrt(1+x) and 1+x/2 are nonnegative, and `(1+x/2)²=1+x+x²/4≥1+x`; taking square roots preserves their order. This is a scoped improvement: the bound concerns the approximation x/2, and the evaluated rationalized expression was shown to return that approximation for this particular x. It is not a guarantee about every x and implementation.

For a differentiable function with x≠0 and f(x)≠0, the relative derivative factor |x f′(x)/f(x)| measures the limiting ratio of relative output change to relative input change: divide `|(f(x+h)−f(x))/f(x)|` by `|h/x|` and let h tend to zero. Here `f′(x)=1/(2sqrt(1+x))`; substituting the rationalized expression for f(x) gives `(sqrt(1+x)+1)/(2sqrt(1+x))`, which approaches one as x approaches zero from above. The original one-input function is therefore relatively well-conditioned near zero. Its sensitivity to the supplied x is mild even though the subtraction-based algorithm loses the answer. This distinction separates **conditioning**, a property of the input-output problem, from **numerical stability**, how well a chosen evaluation controls errors in solving that problem. Related library functions `math.log1p(x)` and `math.expm1(x)` are designed for log(1+x) and exp(x)−1 near zero. [Python small-increment functions](https://docs.python.org/3.14/library/math.html#math.log1p).

### Step by step: cancellation, produced for real and then repaired

This part takes the section above one idea at a time: what cancellation is and what the condition number `κ` measures, the proof of the bound `η κ`, the second of the four failures (catastrophic cancellation) produced with the lesson's square-root formula and repaired by the conjugate, the difference between an ill-conditioned problem and an unstable formula, and two more repairs that every practitioner uses: `log1p`/`expm1` and the centred variance.

#### Idea 1: cancellation and the condition number of a subtraction

**Say it aloud.** Read `κ = (|x| + |y|)/|x − y|` as "kappa equals the absolute value of x plus the absolute value of y, divided by the absolute value of x minus y". By meaning: "how many times a relative error in the inputs can be magnified in the difference". Read `η` as "eta": the largest relative error in each input. Read `η κ` as "eta times kappa".

**How to think about it.**

1. *What kind of object is `κ`?* A number, at least 1, with no units. It belongs to the *problem* "subtract y from x at these inputs". It is not a property of any program.
2. *What makes it large?* A small denominator `|x − y|` next to a large numerator `|x| + |y|`: two inputs that nearly cancel.
3. *What is the smallest example?* `x = 3, y = 1`: `κ = 4/2 = 2`. Harmless. `x = 1.01, y = 1`: `κ = 2.01/0.01 = 201`. `x = 1.000001, y = 1`: `κ ≈ 2,000,000`.
4. *What does `κ = 201` mean in digits?* `201` is a little more than `10²`. A relative input error can be magnified by a factor of 201, corresponding to about `log10(201) ≈ 2.3032` decimal digits of relative accuracy. For `η = 0.001`, errors `e_x = 0.00101` and `e_y = −0.001` attain the bound: `|e_x − e_y|/|x − y| = 0.00201/0.01 = 0.201 = 201η`.
5. *What would break it?* `x = y`: the difference is zero and relative error is undefined. Ask for absolute error.
6. *What is it not saying?* It does not say the subtraction rounds badly. The subtraction of two nearby floats is usually exact. The damage was done earlier, when the inputs were rounded; subtraction removes the digits the inputs agreed on and leaves the digits where they were wrong.

A decimal picture. Two measurements, each correct to six significant digits: `x = 1.23456` and `y = 1.23444`. The difference is `0.00012`. The subtraction is exact. But the leading four digits `1.234` cancelled, and only two of the six digits you paid for survive. The difference is known to two digits, not six.

**By hand, every step.** The bound of the section. *To show:* if the stored inputs are `x + e_x` and `y + e_y` with `|e_x| ≤ η|x|` and `|e_y| ≤ η|y|`, and `x ≠ y`, then the difference of the stored inputs has relative error at most `η κ` against `x − y`.

1. Difference of the stored inputs: `(x + e_x) − (y + e_y)`. (Substitute.)
2. Regroup: `(x − y) + (e_x − e_y)`. (Remove parentheses; reorder the terms.)
3. So the error against the intended difference is `e_x − e_y`. (Subtract `x − y`.)
4. `|e_x − e_y| ≤ |e_x| + |e_y|`. (Triangle inequality: the size of a sum or difference is at most the sum of the sizes.)
5. `|e_x| + |e_y| ≤ η|x| + η|y| = η(|x| + |y|)`. (The two hypotheses on the input errors; then factor out `η`.)
6. Divide by `|x − y|`, which is positive because `x ≠ y`: relative error `≤ η(|x| + |y|)/|x − y| = η κ`. (*This is where the hypothesis `x ≠ y` is used.*)

Numbers: `x = 1.01`, `y = 1`. `|x| + |y| = 2.01`. `|x − y| = 0.01`. `κ = 2.01/0.01 = 201`.

Check by a different route, on the real floats. Typing `1.01` stores a float with relative error about `8.79 × 10⁻¹⁸`; `1.0` is stored exactly. The float subtraction `1.01 − 1.0` is exact. Its result has relative error about `8.88 × 10⁻¹⁶` against `0.01`. The ratio is `101`: the input error was magnified a hundredfold. The bound allows `201` because it covers the worst case, where both inputs are wrong in opposite directions; here only one input was wrong, and the factor is `|x|/|x − y| = 1.01/0.01 = 101`.

**In Python, line by line.** Exact `Fraction` arithmetic for the intended values; floats only where the lesson is about floats.

<!-- run:063-16 -->
```python
from fractions import Fraction

def kappa(x, y):
    return (abs(x) + abs(y)) / abs(x - y)

pairs = [(Fraction(3), Fraction(1)), (Fraction(101, 100), Fraction(1)),
         (Fraction(1000001, 1000000), Fraction(1)), (1 + Fraction(1, 2**54), Fraction(1)),
         (Fraction(3), Fraction(-1))]
eta = Fraction(1, 2**53)                      # each input wrong by at most one unit roundoff, relatively
print(f"{'x':>22} {'y':>3} {'x - y':>12} {'kappa':>12} {'eta * kappa':>12}")
for x, y in pairs:
    k = kappa(x, y)
    print(f"{float(x):>22.17g} {float(y):>3.0f} {float(x - y):>12.3g} {float(k):>12.6g} {float(eta * k):>12.3g}")

x, y = Fraction(101, 100), Fraction(1)
stored_x, stored_y = Fraction(1.01), Fraction(1.0)
e_x, e_y = stored_x - x, stored_y - y
difference = stored_x - stored_y              # 1.01 - 1.0 is exact in floats (checked on the next line)
print("float subtraction exact  :", Fraction(1.01 - 1.0) == difference)
print("input error e_x          :", float(e_x), " relative:", float(abs(e_x) / x))
print("output error e_x - e_y   :", float(difference - (x - y)))
print("relative output error    :", float(abs(difference - (x - y)) / (x - y)))
print("ratio output / input     :", float((abs(difference - (x - y)) / (x - y)) / (abs(e_x) / x)))
print("bound eta*kappa, eta=|e_x|/x:", float(abs(e_x) / x * kappa(x, y)))
print("1.01 - 1.0 printed       :", 1.01 - 1.0)
```
<!-- out:063-16 -->
```text
                     x   y        x - y        kappa  eta * kappa
                     3   1            2            2     2.22e-16
                  1.01   1         0.01          201     2.23e-14
    1.0000009999999999   1        1e-06        2e+06     2.22e-10
                     1   1     5.55e-17  3.60288e+16            4
                     3  -1            4            1     1.11e-16
float subtraction exact  : True
input error e_x          : 8.881784197001253e-18  relative: 8.7938457396052e-18
output error e_x - e_y   : 8.881784197001253e-18
relative output error    : 8.881784197001252e-16
ratio output / input     : 101.0
bound eta*kappa, eta=|e_x|/x: 1.7675629936606453e-15
1.01 - 1.0 printed       : 0.010000000000000009
```

- `def kappa(x, y):` computes the condition number from the formula.
- The table runs five pairs. Read the column `kappa`: `2`, `201`, about `2e+06`, about `3.6e+16` and `1`. The last pair, `3` and `−1`, has opposite signs: `|x − y| = 4 = |x| + |y|`, so `κ = 1`. Subtracting numbers of opposite sign (which adds their sizes) never cancels.
- The column `eta * kappa` uses `η = 2⁻⁵³`, one unit roundoff. For the fourth pair it prints `4`: a bound of 400 percent, which says nothing can be promised. That pair is the lesson's `1 + 2⁻⁵⁴` and `1`.
- `stored_x = Fraction(1.01)` is the exact value of the float that `1.01` became. `e_x = stored_x - x` is its input error.
- `Fraction(1.01 - 1.0) == difference` prints `True`: the float subtraction returned the exact difference of the stored inputs. The subtraction did not round.
- The last lines print the input error, the output error, their relative sizes and the ratio `101.0`.
- `1.01 - 1.0` prints `0.010000000000000009`. The trailing `9` is the magnified input error, visible in the seventeenth significant digit: count from the first `1`, then fifteen zeros, then the `9`.

**Common mistake.** Blaming the subtraction, and trying to repair it by "subtracting more carefully". The output line `float subtraction exact : True` shows that the subtraction was perfect. You notice the real cause by checking the operands with `Fraction` or `.hex()`: they already differ from the intended values. The repairs are upstream: avoid creating the nearly equal operands (reformulate, next idea), or carry more digits into them.

#### Idea 2: failure two, catastrophic cancellation, and its repair

**Catastrophic cancellation** is cancellation in which the operands carry rounding error, so that the difference has few or no correct digits.

**Say it aloud.** Read `sqrt(1+x) − 1 = x/(sqrt(1+x) + 1)` as "the square root of one plus x, minus one, equals x divided by the quantity square root of one plus x, plus one". By meaning: "the same function written without a subtraction of nearly equal numbers".

**How to think about it.**

1. *Where is the dangerous subtraction?* For small `x`, `sqrt(1 + x)` is very close to 1. Subtracting 1 cancels almost everything.
2. *Where was the information lost?* Before the subtraction, in `1 + x`. Near 1 the gap between floats is `2⁻⁵²`, so `1 + x` keeps `x` only to that resolution. If `x` is `10⁻¹²`, it survives with about four significant digits. If `x` is below `2⁻⁵³`, it is absorbed (failure one) and nothing survives.
3. *What does the repair do?* It rewrites the expression so that the small quantity `x` appears on its own, in a numerator, at full relative precision. The sum `sqrt(1 + x) + 1` is near 2 and is harmless.
4. *What is it not saying?* The two formulas are equal as real-number expressions for every `x > 0`. They are different programs.

**By hand, every step.** Derive the repair. Start from `sqrt(1 + x) − 1` with `x > 0`.

1. Multiply by `(sqrt(1 + x) + 1)/(sqrt(1 + x) + 1)`. (This is multiplication by one. The denominator is at least 2, so it is not zero.)
2. The numerator becomes `(sqrt(1 + x) − 1)(sqrt(1 + x) + 1)`.
3. Expand with the rule `(a − b)(a + b) = a² − b²`, taking `a = sqrt(1 + x)` and `b = 1`: `(sqrt(1 + x))² − 1²`. (Difference of squares, lesson 011.)
4. `(sqrt(1 + x))² = 1 + x`. (Definition of the square root; `1 + x > 0`.)
5. So the numerator is `1 + x − 1 = x`.
6. Result: `sqrt(1 + x) − 1 = x/(sqrt(1 + x) + 1)`.

The expression `sqrt(1 + x) + 1` is the **conjugate** of `sqrt(1 + x) − 1`: the same two terms with the sign between them changed.

Check by a different route, with a number where every square root is exact: `x = 3`. Left side: `sqrt(4) − 1 = 2 − 1 = 1`. Right side: `3/(2 + 1) = 1`. The check agrees.

Now trace both formulas in floats for `x = 2⁻⁵⁴`.

1. `1 + 2⁻⁵⁴`: the gap above 1 is `2⁻⁵²`, half the gap is `2⁻⁵³`, and `2⁻⁵⁴` is less than half the gap. So the sum rounds to `1.0`. (Absorption.)
2. Direct formula: `sqrt(1.0) = 1.0`, and `1.0 − 1.0 = 0.0`. The computed answer is `0`.
3. The true answer is close to `x/2 = 2⁻⁵⁵`, which is not zero. Relative error of the direct formula: `|0 − true|/|true| = 1`, that is, 100 percent.
4. Rationalized formula: the denominator is `sqrt(1.0) + 1.0 = 2.0`, and `2⁻⁵⁴ / 2.0 = 2⁻⁵⁵`, exact, because dividing by two only lowers the exponent.
5. The true answer is `x/(sqrt(1 + x) + 1)` with the real square root, slightly more than 1; the lesson shows that `x/2` has relative error at most `x/4 = 2⁻⁵⁶` against it. The rationalized formula is correct to about 17 digits.

**In Python, line by line.** The reference values come from the `decimal` module with 60 significant digits, so that the reference is far more accurate than either float formula.

<!-- run:063-14 -->
```python
from decimal import Decimal, getcontext
import math

getcontext().prec = 60                      # 60 significant decimal digits for the reference

def reference(x):
    """Evaluate sqrt(1 + x) - 1 at 60-digit working precision; cancellation loses digits."""
    return (Decimal(1) + Decimal(x)).sqrt() - Decimal(1)

print(f"{'x':>8} {'direct':>24} {'rationalized':>24} {'rel err direct':>15} {'rel err ration.':>16}")
for power in [-4, -8, -12, -14, -15, -16, -18]:
    x = 10.0**power
    direct = math.sqrt(1.0 + x) - 1.0
    rationalized = x / (math.sqrt(1.0 + x) + 1.0)
    true = reference(x)
    err_direct = abs(Decimal(direct) - true) / true
    err_rational = abs(Decimal(rationalized) - true) / true
    print(f"{x:>8.0e} {direct:>24.17e} {rationalized:>24.17e} {float(err_direct):>15.2e} {float(err_rational):>16.2e}")

x = 2.0**-54
print("x = 2**-54: 1.0 + x == 1.0 is", 1.0 + x == 1.0)
print("direct      :", (math.sqrt(1.0 + x) - 1.0).hex())
print("rationalized:", (x / (math.sqrt(1.0 + x) + 1.0)).hex(), " x/2:", (x / 2).hex())
```
<!-- out:063-14 -->
```text
       x                   direct             rationalized  rel err direct  rel err ration.
   1e-04  4.99987500623966241e-05  4.99987500624960997e-05        1.99e-12         6.49e-17
   1e-08  4.99999996961264515e-09  4.99999998749999989e-09        3.58e-09         5.47e-17
   1e-12  5.00044450291170506e-13  4.99999999999874984e-13        8.89e-05         1.21e-17
   1e-14  4.88498130835068878e-15  4.99999999999998816e-15        2.30e-02         1.33e-16
   1e-15  4.44089209850062616e-16  4.99999999999999940e-16        1.12e-01         5.28e-17
   1e-16  0.00000000000000000e+00  4.99999999999999990e-17        1.00e+00         2.50e-17
   1e-18  0.00000000000000000e+00  5.00000000000000036e-19        1.00e+00         2.50e-19
x = 2**-54: 1.0 + x == 1.0 is True
direct      : 0x0.0p+0
rationalized: 0x1.0000000000000p-55  x/2: 0x1.0000000000000p-55

```

- `getcontext().prec = 60` sets the working precision of `Decimal` arithmetic to 60 significant digits.
- `reference(x)` converts the float `x` to `Decimal` exactly, adds one, takes the square root to 60 digits and subtracts one. In 60-digit arithmetic the subtraction still cancels digits, and plenty are left: for `x = 10⁻¹⁸`, about 18 cancel and 42 remain.
- In the loop, `x = 10.0**power` is the float nearest that power of ten. `direct` and `rationalized` are the two float formulas.
- `err_direct` and `err_rational` are relative errors against the reference, computed in `Decimal`.
- The format `{x:>8.0e}` prints `x` in scientific notation with no digits after the point, right-aligned in 8 columns; `{direct:>24.17e}` prints 17 digits after the point.

Read the column `rel err direct` downward: `1.99e-12`, `3.58e-09`, `8.89e-05`, `2.30e-02`, `1.12e-01`, `1.00e+00`, `1.00e+00`. The direct error grows irregularly as `x` shrinks, then reaches 1 when the computed result becomes zero. It stays at 1 for the remaining smaller input shown. At `x = 10⁻¹⁴` the direct formula is wrong by 2.3 percent; at `10⁻¹⁵` by 11 percent; from `10⁻¹⁶` on it returns exactly zero, an error of 100 percent. Read the column `rel err ration.`: never above `1.33e-16`. The last three lines repeat the lesson's own case `x = 2⁻⁵⁴`.

**Picture.** Look first at the circles joined by a solid line: the relative error of the direct formula. `x` gets smaller toward the right. The circles roughly follow the dash-dot scale guide `2u/x`: a factor of ten decrease in `x` costs about one decimal digit along this trend. Individual points vary with rounding. To the right of the dashed vertical line at `x = 2⁻⁵²` the circles sit at 1: the direct formula returns exactly zero there. Then look at the squares joined by a dashed line: the rationalized formula stays near the dotted horizontal line, the unit roundoff `u`, across sixteen powers of ten, and to the right of the vertical line it falls below `u`, because there it returns exactly `x/2`, whose relative error is at most `x/4` (the bound proved above). Both axes are logarithmic. Conclude: the two curves are the same mathematical function; the gap between them, up to sixteen orders of magnitude, is the price of one badly placed subtraction.

Why does the direct result already vanish at `x = 2⁻⁵² = 2u`, rather than only below `u`? At `x = 2u`, `1 + x` is exactly representable and is greater than one. But `(1 + u)² = 1 + 2u + u² > 1 + 2u`. Taking square roots shows `sqrt(1 + 2u) < 1 + u`, the midpoint between `1` and `1 + 2u`. Thus the square root rounds to `1`, and the final subtraction gives zero. For positive representable `x ≤ 2u`, the rounded `1 + x` is no larger, so the same argument applies. In the plotted range, division by two is exact; the rationalized formula therefore returns `x/2`. This explains the vertical line without claiming that `1 + x` itself has already rounded to one there.

![Log-log plot of the relative error of two formulas for sqrt(1+x)-1 against x; the direct formula's error rises to 1 while the rationalized one stays near the unit roundoff](../../figures/063_cancellation.png)

#### Idea 3: an unstable formula is not an ill-conditioned problem

**Say it aloud.** "Conditioning belongs to the problem. Stability belongs to the algorithm." Read `|x f′(x)/f(x)|` as "the absolute value of x times f prime of x, divided by f of x": the relative condition number of a one-input function.

**How to think about it.**

1. *Two different questions.* "If the input changes by a small relative amount, by how much does the exact answer change, relatively?" That is conditioning. "Does this particular sequence of float operations deliver an answer about as accurate as the conditioning allows?" That is stability.
2. *What can each property tell me?* A well-conditioned problem limits amplification of small input errors. A stable algorithm controls the additional arithmetic error, subject to its precision and range assumptions. An unstable formula can lose accuracy even on a well-conditioned problem: that is this section's square root. Ill-conditioning permits large error amplification; it does not force an inaccurate answer. For example, take exact inputs `x = 1 + 2⁻⁵²`, `y = 1`. Their subtraction has `κ = (2 + 2⁻⁵²)/2⁻⁵² = 2⁵³ + 1 = 9007199254740993`, yet both inputs and their computed difference `2⁻⁵²` are exact. If conversion has already erased the distinction between inputs, an algorithm given only those stored values cannot recover it.
3. *How to tell which case you are in?* Compute the condition number of the *whole* function of the *original* input. If it is small and your answer is bad, the formula is to blame.

**By hand, every step.** The relative condition number of `f(x) = sqrt(1 + x) − 1` at small `x > 0`.

1. `f′(x) = 1/(2 sqrt(1 + x))`. (Derivative of a square root with the chain rule, lessons 039 to 041.)
2. `f(x) = x/(sqrt(1 + x) + 1)`. (The identity of Idea 2.)
3. `x f′(x)/f(x) = [x/(2 sqrt(1 + x))] × [(sqrt(1 + x) + 1)/x]`. (Dividing by a fraction is multiplying by its reciprocal.)
4. Cancel `x`: `(sqrt(1 + x) + 1)/(2 sqrt(1 + x))`. (`x ≠ 0`.)
5. As `x` approaches 0, `sqrt(1 + x)` approaches 1, so the expression approaches `(1 + 1)/(2 × 1) = 1`.

A relative condition number near 1 means small relative input changes undergo little relative amplification in the limiting derivative sense. One is not a universal minimum: here `κ_f(x) = 1/2 + 1/(2 sqrt(1 + x))`, so `1/2 < κ_f(x) < 1` for `x > 0`. At `x = 3`, it is `(2 + 1)/(2 × 2) = 3/4`. The 100 percent error of the direct formula came from the formula alone. Compare with the subtraction *inside* the direct formula: its two operands are `sqrt(1 + x) ≈ 1` and `1`, and its `κ` is about `2/(x/2) = 4/x`, which is `4 × 10¹⁶` for `x = 10⁻¹⁶`. The whole function is well-conditioned although one of its steps is not. The repair removes that step.

#### Idea 4: the same repair in the standard library, and the centred variance

**Say it aloud.** Read `math.log1p(x)` as "log one p of x": the natural logarithm of one plus x, computed without forming `1 + x`. Read `math.expm1(x)` as "exp m one of x": e to the x, minus one, computed without the subtraction.

**How to think about it.** The pattern is the same three times. A formula adds a small quantity to a large one and later subtracts the large one. The addition rounds the small quantity to the grid of the large one (absorption), and the subtraction then exposes that damage (cancellation). The repair is always to avoid forming the large intermediate: use a function designed for the small argument, or subtract the large common part *first*, before squaring or exponentiating.

**By hand, every step.** The variance of three measurements `100000000`, `100000001`, `100000002` (that is, `10⁸`, `10⁸ + 1`, `10⁸ + 2`). The **variance** (lesson 055) is the mean of the squared distances from the mean.

1. Mean: `(10⁸ + 10⁸ + 1 + 10⁸ + 2)/3 = (3 × 10⁸ + 3)/3 = 10⁸ + 1`.
2. Distances from the mean: `−1, 0, +1`. Squares: `1, 0, 1`. Mean of the squares: `2/3`. So the variance is `2/3`. (Definition.)
3. The other textbook formula is "mean of the squares minus the square of the mean". Squares of the data: `10¹⁶`, `10¹⁶ + 2 × 10⁸ + 1`, `10¹⁶ + 4 × 10⁸ + 4`. (`(a + b)² = a² + 2ab + b²`.)
4. Their mean: `(3 × 10¹⁶ + 6 × 10⁸ + 5)/3 = 10¹⁶ + 2 × 10⁸ + 5/3`.
5. Square of the mean: `(10⁸ + 1)² = 10¹⁶ + 2 × 10⁸ + 1`.
6. Difference: `5/3 − 1 = 2/3`. In exact arithmetic both formulas agree.
7. In floats, steps 4 and 5 produce numbers near `10¹⁶`, where the gap is `2`. The parts `5/3` and `1`, which carry the whole answer, are smaller than the gap. They cannot be stored. The difference of the two rounded numbers is a multiple of 2: the snippet gets `2.0`, three times the true variance.

Check: step 2 and step 6 agree in exact arithmetic, and the snippet's exact `Fraction` computation prints `2/3`.

**In Python, line by line.** Standard library only.

<!-- run:063-15 -->
```python
from fractions import Fraction
import math

x = 1e-10
print("log(1 + x)   :", math.log(1.0 + x))
print("log1p(x)     :", math.log1p(x))
print("exp(x) - 1   :", math.exp(x) - 1.0)
print("expm1(x)     :", math.expm1(x))
print("1 + x stored :", Fraction(1.0 + x) - 1, "against x =", Fraction(x))
print("that is x times", float((Fraction(1.0 + x) - 1) / Fraction(x)))

data = [100000000.0, 100000001.0, 100000002.0]         # three measurements with a large mean
n = len(data)
mean = sum(data) / n
mean_of_squares = sum(v * v for v in data) / n
unstable = mean_of_squares - mean * mean               # E[x**2] - (E[x])**2
stable = sum((v - mean) ** 2 for v in data) / n        # E[(x - mean)**2]
exact = sum((Fraction(v) - Fraction(sum(map(Fraction, data)), n)) ** 2 for v in data) / n
print("mean                     :", mean)
print("mean of squares          :", mean_of_squares)
print("square of the mean       :", mean * mean)
print("variance, subtract last  :", unstable)
print("variance, subtract first :", stable)
print("variance, exact          :", exact)
print("gap between floats near 1e16:", math.ulp(mean * mean))
```
<!-- out:063-15 -->
```text
log(1 + x)   : 1.000000082690371e-10
log1p(x)     : 9.999999999500001e-11
exp(x) - 1   : 1.000000082740371e-10
expm1(x)     : 1.00000000005e-10
1 + x stored : 56295/562949953421312 against x = 7737125245533627/77371252455336267181195264
that is x times 1.000000082740371
mean                     : 100000001.0
mean of squares          : 1.0000000200000002e+16
square of the mean       : 1.00000002e+16
variance, subtract last  : 2.0
variance, subtract first : 0.6666666666666666
variance, exact          : 2/3
gap between floats near 1e16: 2.0
```

- `math.log(1.0 + x)` with `x = 1e-10` prints `1.000000082690371e-10`; `math.log1p(x)` prints `9.999999999500001e-11`. The true value is `x − x²/2 + ...`, a little less than `10⁻¹⁰`, so `log1p` is right and the direct formula is wrong from the eighth significant digit on.
- `math.exp(x) - 1.0` and `math.expm1(x)` show the same failure and repair for `e^x − 1`.
- The two lines with `Fraction(1.0 + x) - 1` show where the digits went: the float `1.0 + x` stores, in place of `x`, the number `56295/562949953421312`, which is `x` times `1.000000082740371`. The addition replaced `x` by a neighbour on the coarse grid near 1. The logarithm then faithfully computed the logarithm of the wrong number.
- `data` holds the three measurements as floats (all three are whole numbers below `2⁵³`, so they are stored exactly).
- `mean_of_squares` and `mean * mean` are steps 4 and 5 in floats: `1.0000000200000002e+16` and `1.00000002e+16`.
- `unstable` is their difference: `2.0`. `stable` subtracts the mean from each value first and then squares: `0.6666666666666666`. `exact` is the same computation in fractions: `2/3`.
- Unpack `exact` from the inside out. `map(Fraction, data)` converts each stored input to its exact fraction. `sum(...)` adds those fractions exactly, giving `300000003`. `Fraction(sum(...), n)` divides by `n = 3`, giving the rational mean `100000001`. For each `v`, `Fraction(v)` is its exact value; subtracting the rational mean gives `−1`, `0`, `1`. Squaring gives `1`, `0`, `1`. The outer `sum` gives `2`, and `/ n` gives the exact variance `2/3`. The compact expression recomputes the same rational mean for each `v`; it never uses the earlier float variable `mean`.
- The last line prints the gap near `10¹⁶`: `2.0`. The unstable result is one gap.

**Common mistake.** "The numbers are float64, so precision is not a problem." The variance above was computed entirely in float64 and is wrong by a factor of three. Switching to more bits moves the point of failure; it does not remove it. In float32 the same formula fails for data near `10⁴` ([Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md) runs exactly that case: for `[10000, 10001, 10002]` the two moment terms both round to `100020000.0` and their difference is zero). You notice the mistake when a variance comes out zero, negative, or as a suspiciously round number. The repair is the reformulation: subtract the mean before squaring.

**Why a researcher cares.** Variances are computed inside every normalisation layer and every statistics report, and they are computed on activations whose mean can be far larger than their spread. A variance that rounds to zero is then divided by: the result is `inf` or `nan`, or, with a small constant added to the denominator, a wildly wrong scale. The functions `log1p` and `expm1` exist in Python's `math`, in NumPy and in PyTorch for the same reason, and formulas such as `log(1 − p)` for a probability `p` near zero or `log(1 + exp(x))` for the softplus function are written with them in careful code. When a derivation in a paper is algebraically correct and the implementation gives garbage, the first thing to look for is a subtraction of nearly equal quantities. [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md), under "Catastrophic cancellation and stable reformulations", states the rule: "Subtract the large common offset *before squaring*."

## Propagate input and operation errors separately

For addition, let z=x+y, but evaluate stored operands with errors eₓ,eᵧ. Under the relative rounding model at their sum,

```text
computed = (z+eₓ+eᵧ)(1+δ),
|computed−z| ≤ (1+u)(|eₓ|+|eᵧ|)+u|z|.
```

Subtracting z from the first expression gives `(eₓ+eᵧ)(1+δ)+zδ`. Apply the triangle inequality and |δ|≤u to get the second expression. The inherited input errors and the new arithmetic error are separate contributions. Subtraction has the same absolute bound with z=x−y, because the inherited perturbation becomes eₓ−eᵧ. Dividing by a small |z| can magnify a modest absolute error.

For multiplication, if stored inputs are x(1+α) and y(1+β), and their product obeys the rounding model, the computed result is `xy(1+α)(1+β)(1+δ)`. If x,y are nonzero, |α|,|β|≤η, and |δ|≤u, expand the product and subtract one. Bounding its terms `α+β+δ+αβ+αδ+βδ+αβδ` gives relative error at most `2η+u+η²+2ηu+η²u=(1+η)²(1+u)−1`. This includes cross terms; simply discarding them would be an approximation needing its own stated scope.

### Step by step: inherited error, new error, and what happens when the result leaves the range

This part takes the section above one idea at a time: the addition bound derived with every step and then checked on `0.1 + 0.2` with exact numbers, the multiplication bound expanded term by term, and the third of the four failures: **overflow** in the exponential function, where the hypothesis "the result lies in the finite range" fails, with its standard repair, the log-sum-exp shift.

#### Idea 1: the addition bound

**Say it aloud.** Read `computed = (z + e_x + e_y)(1 + δ)` as "computed equals the quantity z plus e sub x plus e sub y, times one plus delta". By meaning: "the float result is the exact sum of the stored operands, changed by one relative rounding error". Read `|computed − z| ≤ (1 + u)(|e_x| + |e_y|) + u|z|` as "the absolute value of computed minus z is at most one plus u, times the sum of the sizes of the two input errors, plus u times the size of z". By meaning: "total error is at most the errors you brought in, very slightly inflated, plus one new rounding".

**How to think about it.**

1. *What are the objects?* `x, y`: the intended operands. `e_x, e_y`: how far the stored operands are from them. `z = x + y`: the intended sum. `δ`: the relative rounding error of this one addition. All are real numbers.
2. *What is known and what is only bounded?* In a real program you know none of them exactly. You know bounds: `|δ| ≤ u` from the rounding model, and whatever you know about the inputs.
3. *What is the plan?* Write the computed value in terms of these, subtract `z`, and separate the terms that come from the inputs from the term that comes from this operation.
4. *What would break it?* A result outside the normal finite range: then `|δ| ≤ u` is not available (Idea 3).
5. *What is it not saying?* It is a bound, not a prediction. The actual error is usually smaller, because errors of opposite sign partly cancel.

**By hand, every step.**

1. The stored operands are `x + e_x` and `y + e_y`. Their exact sum is `x + y + e_x + e_y = z + e_x + e_y`. (Definition of `z`.)
2. The float addition returns that exact sum times `(1 + δ)` with `|δ| ≤ u`. So `computed = (z + e_x + e_y)(1 + δ)`. (Rounding model of the earlier section, applied to the exact result of this operation.)
3. Expand: `computed = z + e_x + e_y + zδ + (e_x + e_y)δ`. (Distributive law.)
4. Subtract `z`: `computed − z = (e_x + e_y) + (e_x + e_y)δ + zδ`.
5. Factor the first two terms: `computed − z = (e_x + e_y)(1 + δ) + zδ`. (Distributive law, backwards.) The first term is the **inherited** error. The second, `zδ`, is the **new** error.
6. Take sizes: `|computed − z| ≤ |e_x + e_y| × |1 + δ| + |z| × |δ|`. (Triangle inequality; the size of a product is the product of the sizes.)
7. `|e_x + e_y| ≤ |e_x| + |e_y|`, `|1 + δ| ≤ 1 + u`, and `|δ| ≤ u`. (Triangle inequality twice; the rounding model.)
8. Substitute: `|computed − z| ≤ (1 + u)(|e_x| + |e_y|) + u|z|`.

Numbers. The lesson's exercise 8 has intended addends 2 and 3, each wrong by at most `10⁻⁶`. Then `z = 5`, and the bound is `(1 + u)(10⁻⁶ + 10⁻⁶) + 5u = 2(1 + u) × 10⁻⁶ + 5u`. With `u ≈ 1.1 × 10⁻¹⁶` this is about `2 × 10⁻⁶ + 5.6 × 10⁻¹⁶`. The inherited part is about four thousand million times the new part: here the inputs decide the accuracy, and the arithmetic is irrelevant.

Check by a different route: follow `0.1 + 0.2` exactly, in units of `2⁻⁵⁶`. From the earlier part: `e_x = 0.4` units (stored `0.1` is `0.4` gaps above one tenth). Stored `0.2` is twice stored `0.1`, so `e_y = 0.8` units. Inherited total before rounding: `1.2` units. The addition then rounded upward by half of a `2⁻⁵⁴` gap, which is `2` units of `2⁻⁵⁶`. Total: `1.2 + 2 = 3.2` units. The bound: `(1 + u)(0.4 + 0.8) + u × 0.3 × 2⁵⁶` units. Since `u × 2⁵⁶ = 2³ = 8`, the last term is `0.3 × 8 = 2.4` units, and the bound is about `1.2 + 2.4 = 3.6` units. The true error `3.2` is below the bound `3.6`. The snippet prints the same numbers.

**In Python, line by line.** Exact `Fraction` arithmetic throughout; floats appear only as the things being studied.

<!-- run:063-17 -->
```python
from fractions import Fraction

U = Fraction(1, 2**53)

x, y = Fraction(1, 10), Fraction(2, 10)       # intended operands
sx, sy = Fraction(0.1), Fraction(0.2)         # stored operands
e_x, e_y = sx - x, sy - y                     # inherited input errors
z = x + y                                     # intended sum
exact_stored_sum = sx + sy                    # z + e_x + e_y
computed = Fraction(0.1 + 0.2)                # the float the addition returned
delta = (computed - exact_stored_sum) / exact_stored_sum
unit = Fraction(1, 2**56)
print("e_x in units of 2**-56        :", e_x / unit)
print("e_y in units of 2**-56        :", e_y / unit)
print("delta / u                     :", float(delta / U))
inherited = (e_x + e_y) * (1 + delta)
new = z * delta
print("inherited part (e_x+e_y)(1+d) :", float(inherited / unit), "units")
print("new part z*delta              :", float(new / unit), "units")
print("their sum                     :", float((inherited + new) / unit), "units")
print("computed - z                  :", float((computed - z) / unit), "units")
bound = (1 + U) * (abs(e_x) + abs(e_y)) + U * abs(z)
print("bound (1+u)(|e_x|+|e_y|)+u|z| :", float(bound / unit), "units")
print("|computed - z| <= bound       :", abs(computed - z) <= bound)

a, b = Fraction(1, 10), Fraction(3, 10)
alpha = (Fraction(0.1) - a) / a
beta = (Fraction(0.3) - b) / b
exact_product = Fraction(0.1) * Fraction(0.3)
d = (Fraction(0.1 * 0.3) - exact_product) / exact_product
total = (Fraction(0.1 * 0.3) - a * b) / (a * b)
print("alpha/u, beta/u, delta/u      :", float(alpha / U), float(beta / U), float(d / U))
print("(1+alpha)(1+beta)(1+delta)-1  :", float(((1 + alpha) * (1 + beta) * (1 + d) - 1) / U), "u")
print("measured relative error       :", float(total / U), "u")
eta = max(abs(alpha), abs(beta))
print("bound (1+eta)**2 (1+u) - 1    :", float(((1 + eta) ** 2 * (1 + U) - 1) / U), "u")
print("0.1 * 0.3 printed             :", 0.1 * 0.3)
```
<!-- out:063-17 -->
```text
e_x in units of 2**-56        : 2/5
e_y in units of 2**-56        : 4/5
delta / u                     : 0.8123456789005333
inherited part (e_x+e_y)(1+d) : 1.2000000000000002 units
new part z*delta              : 2.0 units
their sum                     : 3.2 units
computed - z                  : 3.2 units
bound (1+u)(|e_x|+|e_y|)+u|z| : 3.6 units
|computed - z| <= bound       : True
alpha/u, beta/u, delta/u      : 0.5 -0.1234567890053333 -0.5
(1+alpha)(1+beta)(1+delta)-1  : -0.1234567890053333 u
measured relative error       : -0.1234567890053333 u
bound (1+eta)**2 (1+u) - 1    : 2.0 u
0.1 * 0.3 printed             : 0.03
```

- `x, y` are the intended operands as exact fractions; `sx, sy` are the stored floats as exact fractions; `e_x, e_y` are the differences.
- `exact_stored_sum = sx + sy` is step 1. `computed = Fraction(0.1 + 0.2)` is the float result. `delta` is solved from step 2: `(computed − exact) / exact`.
- `unit = Fraction(1, 2**56)` lets every quantity be printed as a count of `2⁻⁵⁶`.
- `inherited = (e_x + e_y) * (1 + delta)` and `new = z * delta` are the two terms of step 5. They print `1.2000000000000002` and `2.0` units. Their sum is `3.2`, and the line `computed - z` prints `3.2` as well: the decomposition of step 5 is an identity, and here it is checked on real numbers.
- `bound` is step 8: `3.6` units. The comparison prints `True`.
- The second half does the same for a product, `0.1 × 0.3`. `alpha` and `beta` are the relative input errors, `d` is the relative rounding error of the multiplication, and `total` is the measured relative error of the result against `3/100`.

Read the product lines. `alpha/u = 0.5`, `beta/u = −0.333`, `delta/u = −0.5`. The three relative errors nearly cancel: the measured total is `−0.333 u`. The bound, which must allow all three to push the same way, is `2.0 u`. And `0.1 * 0.3` prints `0.03`: this time the result is the float nearest to three hundredths, by luck of the signs.

#### Idea 2: the multiplication bound, expanded

**Say it aloud.** Read `xy(1 + α)(1 + β)(1 + δ)` as "x y times one plus alpha, times one plus beta, times one plus delta". By meaning: "relative errors of a product multiply as factors, which for small errors is nearly the same as adding them".

**How to think about it.** For a product, think in relative errors. For a sum, think in absolute errors. This is the single most useful habit in error analysis: multiplication and division add *relative* errors; addition and subtraction add *absolute* errors, and can then turn a small absolute error into a large relative one (cancellation).

**By hand, every step.** Expand `(1 + α)(1 + β)(1 + δ) − 1`.

1. `(1 + α)(1 + β) = 1 + α + β + αβ`. (Distributive law: each term of the first bracket times each term of the second.)
2. Multiply by `(1 + δ)`: `1 + α + β + αβ + δ + αδ + βδ + αβδ`. (Distributive law again: the four terms, then the four terms times `δ`.)
3. Subtract 1: `α + β + δ + αβ + αδ + βδ + αβδ`. Seven terms: three single errors, three products of two, one product of three.
4. Bound each term using `|α| ≤ η`, `|β| ≤ η`, `|δ| ≤ u`: `η + η + u + η² + ηu + ηu + η²u`. (Triangle inequality; sizes of products.)
5. Collect: `2η + u + η² + 2ηu + η²u`.
6. Recognise the result: `(1 + η)²(1 + u) − 1`. Expand to confirm: `(1 + 2η + η²)(1 + u) − 1 = 1 + 2η + η² + u + 2ηu + η²u − 1`, the same five terms after the two constants cancel.

Numbers: with `η = u`, the bound is `(1 + u)³ − 1 = 3u + 3u² + u³`. The terms `3u²` and `u³` are about `10⁻³²` and `10⁻⁴⁸`; next to `3u ≈ 3.3 × 10⁻¹⁶` they change nothing you could print. The lesson keeps them anyway, because a proof that drops terms without saying so is no longer a proof. Saying "approximately `2η + u`, ignoring products of small quantities" is fine; it is a different, weaker statement.

Check: the snippet's product example has `η = u/2` and prints the bound `2.0 u`: `2 × 0.5 + 1 = 2`, plus cross terms too small to show.

#### Idea 3: failure three, overflow in `exp`, and the log-sum-exp repair

Both bounds above assumed that each result lies in the normal finite range. The exponential function leaves that range quickly.

**Say it aloud.** Read `log Σᵢ exp(zᵢ)` as "the log of the sum over i of e to the z sub i"; its name is "log-sum-exp". Read the repair `m + log Σᵢ exp(zᵢ − m)`, with `m = maxᵢ zᵢ`, as "m, plus the log of the sum over i of e to the quantity z sub i minus m, where m is the largest z". By meaning: "factor the largest exponential out of the sum before computing anything".

**How to think about it.**

1. *How fast does `exp` grow?* For a whole number `x`, `exp(x)` is `e ≈ 2.718` multiplied by itself `x` times. `exp(10)` is about 22,026. `exp(100)` is about `2.7 × 10⁴³`. `exp(709)` is about `8.2 × 10³⁰⁷`, and the largest float is about `1.8 × 10³⁰⁸`.
2. *Where is the edge?* `exp(x)` reaches the largest finite value near `x = log(largest float)`: about `709.78` in binary64, `88.72` in float32 and `11.09` in float16. These are approximate landmarks, not strict cutoffs. An exact result slightly above the maximum can round back to it, as the float16 midpoint calculation showed. The observed cutoff also depends on the stored input and the library's evaluation of `exp`.
3. *Where does a model compute `exp` of a large number?* In the **softmax** function, which turns a list of real scores `z₁, ..., zₙ` (called **logits**) into positive numbers that add to one: `pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)`. And in its logarithm, which the training loss uses: `log pᵢ = zᵢ − log Σⱼ exp(zⱼ)`.
4. *Is the answer itself large?* No. For scores `1000, 1001, 1002` the log-sum-exp is about `1002.4`, and the softmax values are between 0 and 1. Only the *intermediate* `exp(1000)` is too large. That is the signature of a repairable failure: the answer is representable and an intermediate is not.
5. *What is the repair?* Subtract the largest score from every score first. Then the largest exponent is `exp(0) = 1` and every other is between 0 and 1. No overflow is possible.
6. *What is it not saying?* The repair does not help if a score is already `inf` or `nan`. It repairs the formula, not the input.

**By hand, every step.** Derive the shift. Let `m` be any real number (the largest `zᵢ` is the useful choice).

1. `exp(zᵢ) = exp(m + (zᵢ − m))`. (Add and subtract `m` in the exponent.)
2. `exp(m + (zᵢ − m)) = exp(m) × exp(zᵢ − m)`. (Law of exponents: `e^(a+b) = e^a e^b`.)
3. `Σᵢ exp(zᵢ) = Σᵢ exp(m) exp(zᵢ − m) = exp(m) × Σᵢ exp(zᵢ − m)`. (The factor `exp(m)` is the same in every term, so it comes out of the sum: distributive law.)
4. Take logarithms: `log Σᵢ exp(zᵢ) = log[exp(m) × Σᵢ exp(zᵢ − m)]`.
5. `= log exp(m) + log Σᵢ exp(zᵢ − m)`. (Law of logarithms: `log(ab) = log a + log b`, for positive `a` and `b`. The sum of exponentials is positive.)
6. `= m + log Σᵢ exp(zᵢ − m)`. (`log exp(m) = m`.)

With `m = max zᵢ`, every `zᵢ − m ≤ 0`, so every `exp(zᵢ − m)` is in `(0, 1]`, and at least one of them (the term of the maximum) is exactly 1. The sum is between 1 and `n`, and its logarithm is between 0 and `log n`.

Numbers: `z = (1000, 1001, 1002)`.

1. `m = 1002`.
2. Shifted scores: `−2, −1, 0`.
3. Exponentials, displayed to six decimal places: `exp(−2) ≈ 0.135335`, `exp(−1) ≈ 0.367879`, `exp(0) = 1`.
4. Sum the unrounded terms: `S = exp(−2) + exp(−1) + 1 ≈ 1.503215`.
5. Logarithm of that unrounded sum: `log S ≈ 0.407606`.
6. Result: `1002 + log S ≈ 1002.407606`.
7. Softmax, again displaying six decimal places after computing with unrounded terms: `exp(−2)/S ≈ 0.090031`, `exp(−1)/S ≈ 0.244728`, `1/S ≈ 0.665241`.

Check by a different route: the same shift applied to the small scores `(1, 2, 3)` must give `3 + log S ≈ 3.407606`, and for those the unshifted formula can be evaluated directly: `log(e + e² + e³) ≈ log(2.718282 + 7.389056 + 20.085537) = log(30.192875) ≈ 3.407606` (six decimal places in the displayed approximations). The check agrees. A second check: the three softmax values add to `0.090031 + 0.244728 + 0.665241 = 1.000000`.

**In Python, line by line.** The first half is plain Python with `math`; the second half does the softmax with NumPy arrays.

<!-- run:063-18 -->
```python
import math
import numpy as np

print("log of the largest float :", math.log(1.7976931348623157e308))
print("exp(709)                 :", math.exp(709.0))
try:
    math.exp(710.0)
except OverflowError as error:
    print("exp(710)                 :", type(error).__name__, "-", error)

scores = [1000.0, 1001.0, 1002.0]

def logsumexp_naive(values):
    return math.log(sum(math.exp(v) for v in values))

def logsumexp_stable(values):
    top = max(values)                                   # factor out the largest term
    return top + math.log(sum(math.exp(v - top) for v in values))

try:
    logsumexp_naive(scores)
except OverflowError as error:
    print("naive log-sum-exp        :", type(error).__name__)
print("stable log-sum-exp       :", logsumexp_stable(scores))
print("shifted exponentials     :", [math.exp(v - max(scores)) for v in scores])
small = [1.0, 2.0, 3.0]
print("both agree on small input:", logsumexp_naive(small), logsumexp_stable(small))

z = np.array(scores)
with np.errstate(over="ignore", invalid="ignore"):      # NumPy returns inf and nan instead of raising
    raw = np.exp(z)
    naive_softmax = raw / raw.sum()
print("np.exp(scores)           :", raw)
print("naive softmax            :", naive_softmax)
shifted = np.exp(z - z.max())
print("stable softmax           :", shifted / shifted.sum())

low = [-1000.0, -1001.0]
print("exp(-1000)               :", math.exp(-1000.0))
try:
    logsumexp_naive(low)
except ValueError as error:
    print("naive on very negative   :", type(error).__name__, "-", error)
print("stable on very negative  :", logsumexp_stable(low))
```
<!-- out:063-18 -->
```text
log of the largest float : 709.782712893384
exp(709)                 : 8.218407461554972e+307
exp(710)                 : OverflowError - math range error
naive log-sum-exp        : OverflowError
stable log-sum-exp       : 1002.4076059644444
shifted exponentials     : [0.1353352832366127, 0.36787944117144233, 1.0]
both agree on small input: 3.4076059644443806 3.4076059644443806
np.exp(scores)           : [inf inf inf]
naive softmax            : [nan nan nan]
stable softmax           : [0.09003057 0.24472847 0.66524096]
exp(-1000)               : 0.0
naive on very negative   : ValueError - math domain error
stable on very negative  : -999.6867383124818
```

- `math.log(1.7976931348623157e308)` prints `709.782712893384`: the logarithm of the largest finite value, the landmark in step 2 of "How to think".
- `math.exp(709.0)` is finite. `math.exp(710.0)` raises `OverflowError`; the `try`/`except` catches it and prints the name of the exception and its message, `math range error`. Python's `math` module raises an exception on overflow; NumPy, further down, returns `inf`.
- `logsumexp_naive` is the formula as written: a generator expression `math.exp(v) for v in values` feeds `sum`, and `math.log` is applied to the total. On the scores `1000, 1001, 1002` it fails with `OverflowError` at the first `exp`.
- `logsumexp_stable` is the repair: `top = max(values)`, then `top + math.log(sum(math.exp(v - top) ...))`. It prints `1002.4076059644444`.
- The next line prints the three shifted exponentials, the numbers of hand step 3.
- On the small scores `1, 2, 3` both functions print the same sixteen digits, `3.4076059644443806`: the repair changes nothing where the naive formula already worked.
- `z = np.array(scores)` makes a NumPy array of the three scores. `np.exp(z)` applies `exp` to each entry and returns `[inf inf inf]`. `raw / raw.sum()` is `inf / inf` in each entry, which is `nan`. `with np.errstate(over="ignore", invalid="ignore"):` silences the two warnings NumPy would print; the values are the same without it.
- `shifted = np.exp(z - z.max())` subtracts the largest score from every entry first. The stable softmax prints `[0.09003057 0.24472847 0.66524096]`, the numbers of hand step 7.
- The last four lines are the opposite edge. `math.exp(-1000.0)` is `0.0`: underflow. The naive formula then takes `math.log(0.0)` and raises `ValueError: math domain error`. The stable formula returns `-999.6867383124818`.

**Picture.** Look first at the left panel. The black line is the base-ten logarithm of `exp(x)`: a straight line, because the logarithm of an exponential is linear. The three horizontal lines are the largest finite values of float64, float32 and float16, and each cross is where `exp(x)` passes that value: `x ≈ 709.78`, `88.72` and `11.09`. A score of 12 already overflows float16. Then look at the right panel: the three bars are `exp(score − largest score)` for the scores 1000, 1001, 1002. Each bar is between 0 and 1, and the largest is exactly 1. The bars carry different hatch patterns as well as different colours. Conclude: the exponentials of the raw scores are far above every ceiling in the left panel, and the exponentials of the shifted scores are bounded by 1 whatever the scores are.

![Left: a straight line for log10 of exp(x) crossing the largest float16, float32 and float64 values. Right: three bars for the shifted exponentials 0.1353, 0.3679 and 1](../../figures/063_exp_overflow.png)

**Common mistake.** Computing probabilities first and taking their logarithm afterwards: `log(softmax(z))`. The output above demonstrates two failures of *unshifted exponentials*: large positive scores overflow, and large negative scores underflow before the logarithm. The `ValueError` for `[-1000, -1001]` comes from taking `log(0)` after both exponentials became zero. It is not a tiny-probability example: shifting those scores gives probabilities about `0.7311` and `0.2689`.

A different failure occurs even with a shifted softmax: for scores `[0, −1000]`, the small probability rounds to zero before you take its logarithm. Compute the log probability directly, retaining the shift through the final subtraction:

```text
log pᵢ = (zᵢ − m) − log Σⱼ exp(zⱼ − m),     m = maxⱼ zⱼ.
```

**Say it aloud.** "The quantity z sub i minus m, minus the log of the sum over j of e to the quantity z sub j minus m." By meaning: "subtract the common score offset before forming the log probability". In exact arithmetic this equals `zᵢ − logsumexp(z)`, but the programs can differ. For `[1e16, 1e16]`, adding `log(2)` back to `m` rounds back to `m`; subtracting that result from each original score gives zero. Keeping the shift gives `−log(2)` for each. Use a library `log_softmax` for log probabilities; `logsumexp` computes a different quantity.

**In Python, line by line.** This separates the two log-probability failures from the unshifted-exponential failure above.

<!-- run:063-28 -->
```python
import math

def log_softmax_shifted(values):
    top = max(values)
    shifted = [v - top for v in values]
    log_total = math.log(sum(math.exp(v) for v in shifted))
    return [v - log_total for v in shifted]

scores = [1e16, 1e16]
top = max(scores)
lse = top + math.log(sum(math.exp(v - top) for v in scores))
late = [v - lse for v in scores]
direct = log_softmax_shifted(scores)
print("subtract log-sum-exp afterwards:", late)
print("keep the shift to the end      :", direct)
print("sum of exp of late results    :", sum(math.exp(v) for v in late))
print("sum of exp of direct results  :", sum(math.exp(v) for v in direct))
scores = [0.0, -1000.0]
terms = [math.exp(v) for v in scores]  # these scores already have maximum zero
small_probability = terms[1] / sum(terms)
print("small probability             :", small_probability)
try:
    math.log(small_probability)
except ValueError as error:
    print("log of rounded probability    :", type(error).__name__)
print("direct log probability        :", log_softmax_shifted(scores)[1])
```
<!-- out:063-28 -->
```text
subtract log-sum-exp afterwards: [0.0, 0.0]
keep the shift to the end      : [-0.6931471805599453, -0.6931471805599453]
sum of exp of late results    : 2.0
sum of exp of direct results  : 1.0
small probability             : 0.0
log of rounded probability    : ValueError
direct log probability        : -1000.0

```

- `top` is the largest score; `shifted` removes it from each score before any exponential or final subtraction.
- `log_total` is the logarithm of the shifted exponential sum. Subtracting it from each shifted score gives the log probabilities.
- `late` subtracts an already rounded log-sum-exp from the original scores. The exponential sum of these false log probabilities is 2; the direct results give 1.
- The second case forms the small probability before its logarithm and catches the resulting error. The final line computes the log probability directly and retains `−1000`.

**Why a researcher cares.** The training loss of every language model is a log-softmax of the model's scores. The main tutorial's Transformer does not exponentiate and then take a logarithm: [code/transformer.py](../../../code/transformer.py), line 342, calls `logits.log_softmax(dim=-1)`, and line 394 does the same during beam search. [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md) shows the shifted softmax on the scores `[100, 101]` and states its limit: the safe version "does not repair already-infinite logits or a row whose every entry was masked out". Section 40.3 of that chapter is about the same overflow in float16, where the ceiling is 65504 and `exp` passes it at `x ≈ 11`, and about the loss scaling used to keep small gradients from underflowing. The proof of the shift is three lines of algebra; forgetting it costs a training run.

## Prove a sequential-summation bound

Let x₁,…,xₙ be already represented finite numbers, with integer n≥1. Define the algorithm explicitly: set ŝ₁=x₁, then `ŝₖ=fl(ŝₖ₋₁+xₖ)` for k=2,…,n. Read ŝₖ as “s hat sub k”: the computed partial sum after the first k terms. Assume each addition obeys the preceding relative model, including exact-zero results, and assume (n−1)u<1. We compare with the exact real sum S of these stored inputs.

First prove a product bound. For a nonnegative integer m, the notation ∏ from j=1 to m means multiply the indexed factors; an empty product equals one. Let C(m,k), read “m choose k,” count the k-element subsets of m positions. If m factors satisfy |δⱼ|≤u, expanding their product selects either one or δⱼ from each factor. A term selecting k of the δⱼ has magnitude at most uᵏ, and there are C(m,k) such selections. Bounding every nonconstant term gives

```text
|∏(1+δⱼ)−1| ≤ Σ from k=1 to m of C(m,k)u^k
              ≤ Σ from k=1 to infinity of (mu)^k
              = mu/(1−mu) = γ_m,     provided mu<1.
```

The second inequality uses C(m,k)≤mᵏ: put each k-element choice in increasing order to assign it a distinct ordered k-tuple, among mᵏ possibilities. Extending a finite sum of nonnegative terms to an infinite one can only increase it. The geometric series supplies the last equality. For m=0 the empty product gives error zero, agreeing with γ₀=0. The symbol γₘ is an abbreviation for the bound m u/(1−m u), not a measured error or another machine constant. This proves the lemma instead of assuming accumulated errors are exactly mu.

Repeated substitution of the addition model writes ŝₙ as a sum of the xᵢ, each multiplied by the later rounding factors. For n=2, both inputs acquire the factor 1+δ₂. For n=3,

```text
ŝ₃ = x₁(1+δ₂)(1+δ₃) + x₂(1+δ₂)(1+δ₃) + x₃(1+δ₃).
```

For the induction step, add xₖ₊₁ to the expression for ŝₖ and multiply everything by 1+δₖ₊₁. Every previous coefficient acquires one factor and the new input acquires that factor alone. Starting with the exact first input, this proves that no coefficient contains more than n−1 factors. The bound γₘ increases with m while mu<1: the function t/(1−t) has derivative 1/(1−t)²>0 for 0≤t<1. Thus write each coefficient as 1+θᵢ with |θᵢ|≤γ_(n−1). Subtract S=Σᵢxᵢ and apply the triangle inequality to Σᵢxᵢθᵢ to obtain

```text
|ŝₙ−S| ≤ γ_(n−1) Σᵢ |xᵢ|.
```

When S≠0, the relative bound is γ_(n−1)κ_sum, where `κ_sum=Σ|xᵢ|/|S|`. Same-sign nonzero inputs have κ_sum=1. Severe cancellation can make it enormous. This bound describes this sequential algorithm on stored inputs; it does not eliminate input-conversion error, prove that the bound is attained, or describe a different summation routine. For an empty sequence we separately define its sum as exact zero.

### Step by step: the summation bound, and a long sum that drifts

This part takes the section above one idea at a time: the algorithm and its notation, the product lemma for two and three factors and then in general, the expansion of the computed sum for three terms, the final bound checked on four real floats, and the fourth of the four failures: **accumulated error** in a long sum, measured and drawn.

#### Idea 1: the algorithm and the notation

**Say it aloud.** Read `ŝₖ = fl(ŝₖ₋₁ + xₖ)` as "s hat sub k equals f l of s hat sub k minus one, plus x sub k". By meaning: "the computed running total after k terms is the rounded sum of the previous computed total and the next input". The hat means "computed": `ŝₖ` is a float the machine holds, while `S` without a hat is the exact real sum. Read `γₘ = mu/(1 − mu)` as "gamma sub m equals m u over one minus m u".

**How to think about it.**

1. *What kind of object is each symbol?* `x₁, ..., xₙ`: floats, the stored inputs. `ŝₖ`: a float. `S`: a real number, the exact sum of the stored inputs. `δₖ`: the relative rounding error when input `xₖ` is added, a real number with `|δₖ| ≤ u`. Since `ŝ₁ = x₁` is copied, `δ₂` belongs to the first addition and `δ₃` to the second: the subscript counts terms consumed, not additions performed. `γₘ`: a number slightly larger than `mu`.
2. *What is the reference?* `S`, the exact sum of the *stored* inputs. The bound says nothing about what you meant to type.
3. *How many additions are there?* `n − 1`. The first input is copied, not added.
4. *What is the plan?* Each addition multiplies everything accumulated so far by `(1 + δ)`. So each input ends up multiplied by a product of such factors. Bound the products, then add up.
5. *What is it not saying?* It is about this loop, in this order. Another order, or another summation routine, has another analysis.

In Python the algorithm is the loop `total = x[0]`, then `total = total + x[k]` for `k = 1, ..., n − 1`.

#### Idea 2: the product lemma

**Say it aloud.** Read `|∏(1 + δⱼ) − 1| ≤ γₘ` as "the absolute value of the product of one plus delta sub j, minus one, is at most gamma sub m". By meaning: "m roundings in a row behave like one rounding of size about m u".

**By hand, every step.** Two factors first, `m = 2`.

1. `(1 + δ₁)(1 + δ₂) = 1 + δ₁ + δ₂ + δ₁δ₂`. (Distributive law.)
2. Subtract 1: `δ₁ + δ₂ + δ₁δ₂`.
3. Sizes: `|δ₁ + δ₂ + δ₁δ₂| ≤ |δ₁| + |δ₂| + |δ₁||δ₂| ≤ u + u + u² = 2u + u²`. (Triangle inequality; each `|δ| ≤ u`.)
4. In the lemma's language: there are `C(2,1) = 2` terms with one `δ` and `C(2,2) = 1` term with two. So the bound is `C(2,1)u + C(2,2)u² = 2u + u²`.
5. Replace each count by something simpler and larger: `C(2,1) = 2 ≤ 2¹` and `C(2,2) = 1 ≤ 2² = 4`. So `2u + u² ≤ 2u + 4u² = (2u) + (2u)²`.
6. Add the rest of the geometric series, which only increases the right side: `(2u) + (2u)² ≤ (2u) + (2u)² + (2u)³ + ...`. (All terms are positive.)
7. Sum the series: a geometric series with first term `a = 2u` and ratio `r = 2u < 1` has sum `a/(1 − r) = 2u/(1 − 2u)`. (Lesson 015.) That is `γ₂`.

Three factors, `m = 3`.

1. Expand `(1 + δ₁)(1 + δ₂)(1 + δ₃) − 1`: three single terms `δ₁, δ₂, δ₃`; three pairs `δ₁δ₂, δ₁δ₃, δ₂δ₃`; one triple `δ₁δ₂δ₃`. The counts are `C(3,1) = 3`, `C(3,2) = 3`, `C(3,3) = 1`. (Each term picks, from each bracket, either the 1 or the δ; a term with `k` deltas corresponds to a choice of `k` brackets out of 3. Lesson 019.)
2. Bound: `3u + 3u² + u³`.
3. `3 ≤ 3¹`, `3 ≤ 3² = 9`, `1 ≤ 3³ = 27`. So the bound is at most `3u + 9u² + 27u³ = (3u) + (3u)² + (3u)³`.
4. At most the full geometric series: `3u/(1 − 3u) = γ₃`.

The general step is the same sentence with `m` in place of 3: a term with `k` deltas has size at most `uᵏ`; there are `C(m,k)` of them; `C(m,k) ≤ mᵏ`; and the series `Σ (mu)ᵏ` sums to `mu/(1 − mu)` when `mu < 1`.

Why `C(m,k) ≤ mᵏ`. `C(m,k)` counts sets of `k` different positions out of `m`. Write each set as a list in increasing order. Different sets give different lists. Every such list is one of the `mᵏ` lists of length `k` with entries from `m` positions (repeats and any order allowed). So there are at most `mᵏ` sets.

Where each hypothesis is used: `|δⱼ| ≤ u` in bounding each term; `mu < 1` when the geometric series is summed (for `mu ≥ 1` the series does not converge and `γₘ` would be negative or undefined).

How big is `γₘ` in practice? `γₘ = mu/(1 − mu)`. For `m` = one million, `mu ≈ 1.1 × 10⁻¹⁰`, and `1/(1 − mu)` differs from 1 by one part in ten thousand million. So `γₘ` is `mu` for every practical purpose. The division by `1 − mu` is there to make the statement true, not to change the number.

Check by a different route: is the lemma tight? Take all three `δ = +u`. Then `(1 + u)³ − 1 = 3u + 3u² + u³` exactly, which is `3.0000000000000004 u`, and `γ₃ = 3.000000000000001 u`. The bound exceeds the worst case in the sixteenth digit only.

#### Idea 3: the computed sum, expanded

**By hand, every step.** Three inputs.

1. `ŝ₁ = x₁`. (The first input is copied.)
2. `ŝ₂ = fl(ŝ₁ + x₂) = (x₁ + x₂)(1 + δ₂)`. (Rounding model for the first addition.)
3. `ŝ₃ = fl(ŝ₂ + x₃) = (ŝ₂ + x₃)(1 + δ₃)`. (Rounding model for the second addition.)
4. Substitute step 2 into step 3: `ŝ₃ = [(x₁ + x₂)(1 + δ₂) + x₃](1 + δ₃)`.
5. Distribute: `ŝ₃ = x₁(1 + δ₂)(1 + δ₃) + x₂(1 + δ₂)(1 + δ₃) + x₃(1 + δ₃)`. This is the displayed formula of the section.
6. Count the factors: `x₁` and `x₂` carry two each; `x₃` carries one. In general an input carries one factor for each addition that happens at or after its arrival, so at most `n − 1`.
7. Write each coefficient as `1 + θᵢ`. By the product lemma, `|θ₁| ≤ γ₂`, `|θ₂| ≤ γ₂`, `|θ₃| ≤ γ₁ ≤ γ₂`. (`γₘ` increases with `m`.)
8. `ŝ₃ − S = x₁θ₁ + x₂θ₂ + x₃θ₃`. (Subtract `S = x₁ + x₂ + x₃`.)
9. `|ŝ₃ − S| ≤ |x₁||θ₁| + |x₂||θ₂| + |x₃||θ₃| ≤ γ₂(|x₁| + |x₂| + |x₃|)`. (Triangle inequality; step 7.)

The induction step for general `n` is step 3 and step 5 again: adding `xₖ₊₁` and rounding multiplies every earlier coefficient by one more factor `(1 + δₖ₊₁)` and gives the new input that factor alone.

Notice what the bound multiplies: `Σ|xᵢ|`, the sum of the *sizes* of the inputs, and not `|S|`. If the inputs have mixed signs and nearly cancel, `Σ|xᵢ|` is much larger than `|S|`, and the *relative* error `|ŝₙ − S|/|S|` can be large. Their ratio `κ_sum = Σ|xᵢ|/|S|` is the condition number of the sum, the many-term version of the `κ` of the cancellation section.

**In Python, line by line.** The first half checks the product lemma with exact fractions. The second half follows a real four-term float sum and computes every `δₖ` exactly.

<!-- run:063-19 -->
```python
from fractions import Fraction

U = Fraction(1, 2**53)

def gamma(m):
    return m * U / (1 - m * U)

deltas = [U, -U, U]                            # three rounding errors, each as large as allowed
product = Fraction(1)
for d in deltas:
    product = product * (1 + d)
print("m = 3 mixed signs (+,-,+): |product - 1| / u =", float(abs(product - 1) / U))
all_plus = (1 + U) ** 3 - 1
print("m = 3 all plus: ((1+u)**3 - 1)/u            =", float(all_plus / U))
print("3u + 3u**2 + u**3 equals it                 :", 3 * U + 3 * U**2 + U**3 == all_plus)
print("gamma_3 / u                                 =", float(gamma(3) / U))
print("(1+u)**3 - 1 <= gamma_3                     :", all_plus <= gamma(3))

values = [0.1, 0.2, 0.3, 0.4]
running = values[0]
exact_inputs = [Fraction(v) for v in values]
print(f"{'k':>2} {'float partial sum':>22} {'delta_k / u':>12}")
print(f"{1:>2} {running!r:>22} {'(none)':>12}")
for k in range(1, len(values)):
    before = Fraction(running) + exact_inputs[k]      # exact sum of the two stored operands
    running = running + values[k]                      # the rounded float sum
    delta = (Fraction(running) - before) / before
    print(f"{k + 1:>2} {running!r:>22} {float(delta / U):>12.4f}")
S = sum(exact_inputs)
error = abs(Fraction(running) - S)
bound = gamma(len(values) - 1) * sum(abs(v) for v in exact_inputs)
print("exact sum of stored inputs S :", float(S))
print("|computed - S| / u           :", float(error / U))
print("bound gamma_3 * sum|x_i| / u :", float(bound / U))
print("error <= bound               :", error <= bound)
```
<!-- out:063-19 -->
```text
m = 3 mixed signs (+,-,+): |product - 1| / u = 0.9999999999999999
m = 3 all plus: ((1+u)**3 - 1)/u            = 3.0000000000000004
3u + 3u**2 + u**3 equals it                 : True
gamma_3 / u                                 = 3.000000000000001
(1+u)**3 - 1 <= gamma_3                     : True
 k      float partial sum  delta_k / u
 1                    0.1       (none)
 2    0.30000000000000004       0.8333
 3     0.6000000000000001       0.8333
 4                    1.0      -1.0000
exact sum of stored inputs S : 1.0
|computed - S| / u           : 0.25
bound gamma_3 * sum|x_i| / u : 3.000000000000001
error <= bound               : True

```

- `gamma(m)` is the formula `mu/(1 − mu)` in exact fractions.
- `deltas = [U, -U, U]` is a choice of three rounding errors of full size with mixed signs. The loop multiplies the factors `(1 + d)`. The product differs from 1 by `0.9999999999999999 u`: mixed signs largely cancel.
- `all_plus = (1 + U) ** 3 - 1` is the worst case. It equals `3u + 3u² + u³` exactly (the line prints `True`) and is at most `γ₃` (`True`).
- `values = [0.1, 0.2, 0.3, 0.4]` are four floats. `exact_inputs` are their exact values.
- In the loop, `before = Fraction(running) + exact_inputs[k]` is the exact sum of the two stored operands of this addition; `running = running + values[k]` is the float addition; `delta` is the relative rounding error of this step, in units of `u`.
- The table prints the partial sums `0.1`, `0.30000000000000004`, `0.6000000000000001`, `1.0`, with `δ/u` equal to `0.8333`, `0.8333` and `−1.0000`.
- `S` is the exact sum of the stored inputs. `error` is `|ŝ₄ − S|`. `bound` is `γ₃ Σ|xᵢ|`.

Read the last four lines. The exact sum of the four stored inputs prints as `1.0` when converted to a float, but it is not exactly 1 (each stored input is slightly off its decimal). The computed sum is exactly `1.0`. The absolute error is `0.25 u`. The bound is approximately `3 u`, just over twelve times the error. The displayed `δ/u` values are relative errors of different partial sums, so they cannot be added directly. For each step, let `bₖ` be its exact pre-rounding sum. Its signed absolute rounding error is `eₖ = δₖ bₖ`. Exact fractions give `e₂/u = 1/4`, `e₃/u = 1/2`, and `e₄/u = −1`. These absolute errors add: `(ŝ₄ − S)/u = 1/4 + 1/2 − 1 = −1/4`. To see why, subtract the exact running sum after each addition; the new error is the preceding error plus `eₖ`. Thus the reported magnitude is `1/4 u`. A bound must also cover errors that reinforce each other.

#### Idea 4: failure four, accumulated error in a long sum

**Say it aloud.** "Adding zero point one a million times does not give one hundred thousand." By meaning: "each addition rounds; a million roundings accumulate".

**How to think about it.**

1. *Which error is this?* Not the input error: the reference is `n` times the *stored* float `0.1`, so the conversion of `0.1` is excluded. What remains is the error of the `n − 1` additions.
2. *How large can it be?* The bound is `γₙ₋₁ Σ|xᵢ| ≈ (n − 1)u × n × 0.1`. It grows like `n²`: the number of roundings grows with `n`, and so does the size of the total that each rounding acts on.
3. *How large is it really?* Smaller than the bound, by a factor that depends on the inputs. Measure it.
4. *What is the repair?* A summation method that keeps track of the lost low bits. `math.fsum` is one (next section). On these inputs its result agrees with rounding the exact sum once. Its documented contract includes a possible double-rounding exception on some builds.
5. *What is it not saying?* A long sum in float64 is not usually a disaster: a million terms lose about six of sixteen digits in the worst case. In float32 the same sum has only seven digits to lose.

**By hand, every step.** The size of the bound for `n = 1,000,000` copies of `0.1` in binary64.

1. `Σ|xᵢ| = n × 0.1 ≈ 100,000 = 10⁵`. (All terms positive and equal.)
2. `γₙ₋₁ ≈ (n − 1)u ≈ 10⁶ × 1.11 × 10⁻¹⁶ = 1.11 × 10⁻¹⁰`. (Idea 2: `γₘ ≈ mu`.)
3. Bound: `1.11 × 10⁻¹⁰ × 10⁵ = 1.11 × 10⁻⁵`.
4. So the loop's total is within about `0.00001` of the exact sum of the stored inputs: about ten correct significant digits out of sixteen, guaranteed.

Check: the table below prints the bound `1.110e-05` for `n = 1000000` and a measured error of `1.333e-06`, about one eighth of the bound.

Now float32, where `u = 2⁻²⁴ ≈ 6 × 10⁻⁸`, by a rougher argument. A running total kept in float32 can only take values on the float32 grid. When the total is between `2¹⁹ = 524,288` and `2²⁰ = 1,048,576`, the float32 gap is `2^(19−23) = 1/16 = 0.0625`. Adding `0.1` must move the total by a whole number of gaps: `0.1/0.0625 = 1.6`, which rounds to 2 gaps, `0.125`. So in that range every "add 0.1" adds `0.125`: 25 percent too much. Between `2¹⁸` and `2¹⁹` the gap is `0.03125`, `0.1/0.03125 = 3.2` rounds to 3 gaps, `0.09375`: about 6 percent too little. The errors are systematic, not random, and they do not average out.

**In Python, line by line.** Plain Python for binary64; NumPy for the float32 demonstration.

<!-- run:063-20 -->
```python
from fractions import Fraction
import math
import numpy as np

U = Fraction(1, 2**53)
tenth = Fraction(0.1)                              # the stored input, exactly
print(f"{'n':>9} {'loop total':>22} {'loop error':>12} {'fsum error':>11} {'bound':>10} {'error/bound':>12}")
total, done = 0.0, 0
for n in [10, 100, 1000, 10_000, 100_000, 1_000_000]:
    while done < n:
        total += 0.1
        done += 1
    exact = n * tenth                              # exact sum of the n stored inputs
    loop_error = Fraction(total) - exact
    fsum_error = Fraction(math.fsum([0.1] * n)) - exact
    m = n - 1
    bound = m * U / (1 - m * U) * exact            # gamma_(n-1) times the sum of |x_i|
    print(f"{n:>9} {total!r:>22} {float(loop_error):>12.3e} {float(fsum_error):>11.3e} "
          f"{float(bound):>10.3e} {float(abs(loop_error) / bound):>12.5f}")

many = np.full(10_000_000, 0.1, dtype=np.float32)  # ten million copies of float32(0.1)
sequential = np.cumsum(many)[-1]                   # running total kept in float32, one add at a time
wide = np.sum(many, dtype=np.float64)              # the same stored values, added in float64
print("float32 running total of ten million 0.1 :", sequential)
print("the same values accumulated in float64   :", wide)
print("np.sum in float32 (pairwise)             :", np.sum(many))
```
<!-- out:063-20 -->
```text
        n             loop total   loop error  fsum error      bound  error/bound
       10     0.9999999999999999   -1.665e-16  -5.551e-17  9.992e-16      0.16667
      100       9.99999999999998   -2.010e-14  -5.551e-16  1.099e-13      0.18283
     1000       99.9999999999986   -1.412e-12  -5.551e-15  1.109e-11      0.12735
    10000     1000.0000000001588    1.588e-10  -5.551e-14  1.110e-09      0.14302
   100000     10000.000000018848    1.885e-08  -5.551e-13  1.110e-07      0.16977
  1000000     100000.00000133288    1.333e-06  -5.551e-12  1.110e-05      0.12006
float32 running total of ten million 0.1 : 1.087937e+06
the same values accumulated in float64   : 1000000.0149011612
np.sum in float32 (pairwise)             : 1.0000001e+06
```

- `tenth = Fraction(0.1)` is the stored input, exactly.
- The outer `for n in [...]` visits six values of `n`. The inner `while done < n:` continues the same running total from where the previous `n` stopped, so the million additions are done once and not six times.
- `exact = n * tenth` is the exact sum of `n` copies of the stored input: the reference `S`.
- `loop_error` is the signed error of the loop. `fsum_error` is the signed error of `math.fsum` on the same list; `[0.1] * n` builds a list of `n` copies.
- `bound` is `γₙ₋₁ × S`, with `m = n − 1`.
- `np.full(10_000_000, 0.1, dtype=np.float32)` builds an array of ten million copies of the float32 nearest to one tenth. The underscores in `10_000_000` are only for readability.
- `np.cumsum(many)` returns the array of running totals, each kept in float32; `[-1]` takes the last one. This is the sequential loop, done by NumPy.
- `np.sum(many, dtype=np.float64)` adds the same float32 values with a float64 accumulator. `np.sum(many)` adds them in float32 with NumPy's own method.

Read the table. The column `loop error` grows from `1.7e-16` at `n = 10` to `1.3e-06` at `n = 1,000,000`: ten powers of ten in error for five powers of ten in `n`, the `n²` growth of the bound. For these six measurements, `error/bound` ranges from about `0.12006` to `0.18283`: the loop uses approximately 12.0 to 18.3 percent of the bound. The column `fsum error` is `-5.551e-17 × n/10` in every row: it is the single rounding of the exact answer to the nearest float, and nothing accumulates.

Read the last three lines. The float32 running total of ten million tenths is `1.087937e+06`, not one million: wrong by 8.8 percent. The same stored values accumulated in float64 give `1000000.0149011612`; the excess `0.0149` is the input error (float32's `0.1` is `0.100000001490116`, times ten million), not an addition error. NumPy's own float32 `np.sum` gives `1.0000001e+06`: it does not add left to right. The NumPy documentation says it often uses "partial pairwise summation", and that `cumsum(a)[-1]` may differ from `sum(a)` for that reason.

**Picture.** Look first at the circles joined by a solid line: the measured error of the loop, for `n` from 10 to one million. Both axes are logarithmic. The circles rise by about two powers of ten for each power of ten in `n`, parallel to the dash-dot line above them, which is the proved bound. They never cross it. Then look at the squares joined by a dashed line: the error of `math.fsum`. They stay below the dotted line, `u` times the exact sum, an upper bound for rounding one final answer in the normal finite range. At `n` = one million the loop's error is more than a hundred thousand times the error of `fsum`. Conclude: on these positive inputs the loop accumulates much more error, while `fsum` agrees with rounding the exact sum once. The next section states the limits of that observation.

![Log-log plot of summation error against the number of terms: the loop rises under its bound with slope two, and math.fsum stays near u times the sum](../../figures/063_sum_error.png)

**Common mistake.** Accumulating a long running total in a narrow float: `total = np.float32(0)` followed by a million `total += loss`, or a float32 array of running sums. The real output above is the result: `1.087937e+06` for a true sum near one million, with no warning. You notice it when a mean computed over a large dataset differs between a streaming implementation and a one-shot implementation, or when a running total stops increasing. The assertion that catches it is a comparison with a float64 accumulation of the same data on a sample. The repairs: accumulate in float64 (`np.sum(a, dtype=np.float64)`), or use a compensated or exact method (`math.fsum` for Python floats), or sum in chunks.

**Why a researcher cares.** An evaluation loss is a sum over millions of tokens divided by their count. A training log's "mean loss per epoch" is a running sum. If the accumulator is a float32 or float16 tensor, the reported number can be wrong in the second or third digit, enough to reverse a comparison between two models. [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md), under "A million terms: storage, accumulator and output", runs this experiment in bfloat16: a running total kept in bfloat16 "stalls at `.5`", and the chapter separates three choices that this lesson has also separated: the format the inputs are stored in, the format of the accumulator, and the format of the output. The program is [code/numerics/error_experiments.py](../../../code/numerics/error_experiments.py); its function `gamma` on line 27 is the `γₘ` of this section.

## Summation algorithms need their own contracts

On the verified host, a loop accumulating [10¹⁶,1,−10¹⁶] returns zero, whereas both built-in `sum` and `math.fsum` return one. Python changed float summation in version 3.12 to improve accuracy on most builds. Consequently, current `sum` must not be described as identical to the explicit sequential loop. [Python sum documentation](https://docs.python.org/3.14/library/functions.html#sum).

A more demanding example uses exactly representable powers: `[2¹²⁰,2⁶⁰,1,−2¹²⁰,−2⁶⁰]`. Its exact sum is one. At 2¹²⁰ the upward spacing is 2⁶⁸, so adding either 2⁶⁰ or one separately moves less than halfway toward the next float and rounds back to 2¹²⁰. The successive loop totals are therefore 2¹²⁰, 2¹²⁰, 2¹²⁰, zero, and −2⁶⁰. Here the verified built-in sum returns zero, while fsum returns one. These are concrete comparisons, not a proof that one routine wins on every input.

`math.fsum` retains multiple partial sums to improve accuracy. Its documentation includes arithmetic assumptions and a possible double-rounding limitation on some builds. It is neither an exact real-number accumulator nor an unconditional correctly-rounded guarantee on every platform: even the exact sum 1+2⁻⁵⁴ cannot be returned as a single binary64 number. [Python fsum contract](https://docs.python.org/3.14/library/math.html#math.fsum).

### Step by step: three ways to add a list, and what each one promises

This part takes the section above one idea at a time: the loop, the built-in `sum` and `math.fsum` traced on the lesson's two examples, a compensated summation written out so that you can see how a second variable keeps what an addition lost, and what "contract" means for a library routine.

#### Idea 1: trace the loop by hand

**Say it aloud.** "The loop on ten to the sixteen, one, minus ten to the sixteen returns zero; the exact sum is one." By meaning: "the one is absorbed by the first addition, and the cancellation that follows shows the loss".

**How to think about it.**

1. *What kind of failure is this?* Two of the four failures in sequence: absorption (the `1` disappears into `10¹⁶`), then cancellation (subtracting `10¹⁶` leaves only what survived, which is nothing).
2. *What is the condition number of this sum?* `κ_sum = Σ|xᵢ|/|S| = (10¹⁶ + 1 + 10¹⁶)/1 ≈ 2 × 10¹⁶`. The bound `γ₂ κ_sum ≈ 2u × 2 × 10¹⁶ ≈ 4.4` allows a relative error above 100 percent. The loop returns zero for an exact sum of one, so its actual relative error is `|0 − 1|/1 = 1`, exactly 100 percent. The bound permits more; the loop does not attain it.
3. *Is the problem hopeless?* No. The exact answer, 1, is a float. The inputs are exact. Only the order and method of adding lose it.

**By hand, every step.** The loop on `[10¹⁶, 1, −10¹⁶]`.

1. `total = 0 + 10¹⁶ = 10¹⁶`. Exact.
2. `total = 10¹⁶ + 1`. The gap at `10¹⁶` is 2; the exact sum is a tie between `10¹⁶` and `10¹⁶ + 2`; ties to even gives `10¹⁶`. (The absorption of the earlier part.)
3. `total = 10¹⁶ − 10¹⁶ = 0`. Exact.
4. The loop returns `0`. The exact sum is `1`.

The loop on `[2¹²⁰, 2⁶⁰, 1, −2¹²⁰, −2⁶⁰]`.

1. `total = 2¹²⁰`. Exact.
2. The gap at `2¹²⁰` is `2^(120−52) = 2⁶⁸`. Half the gap is `2⁶⁷`. The addend `2⁶⁰` is less than half the gap, so `total` stays `2¹²⁰`. (Absorption.)
3. The addend `1` is less than half the gap. `total` stays `2¹²⁰`.
4. `total = 2¹²⁰ − 2¹²⁰ = 0`. Exact.
5. `total = 0 − 2⁶⁰ = −2⁶⁰`. Exact.
6. The loop returns `−2⁶⁰`, about `−1.15 × 10¹⁸`. The exact sum is `1`.

Check by a different route: reorder the first list to `[10¹⁶, −10¹⁶, 1]`. Then `10¹⁶ − 10¹⁶ = 0` exactly and `0 + 1 = 1` exactly. The same three numbers in another order give the right answer.

#### Idea 2: a second variable that keeps what was lost

**Say it aloud.** "Compensated summation keeps two numbers: the running total, and a running record of the low-order part that each addition rounded away."

**How to think about it.**

1. *What does an addition lose?* The exact sum `a + b` is a real number; the float sum `s = fl(a + b)` is its nearest float; the difference `(a + b) − s` is the **residual**. It is the negative of the signed rounding error `s − (a + b)`, using the earlier convention "approximation minus reference".
2. *Can a program recover it?* Yes, with float operations alone. For finite inputs with `|a| ≥ |b|`, compute `(a − s) + b`, using correctly rounded binary operations, gradual underflow and no overflow. The subtraction `a − s` gives back the part of `b` that reached the total, with the sign changed; adding `b` leaves the part that did not. For the cases traced below you can check each step by hand.
3. *What does the method do with it?* It adds these recovered pieces into a second variable and adds that variable to the total once, at the end.
4. *What is it not?* It is not exact arithmetic. The second variable is itself a float and can absorb or round. The second trace below shows that.

Why can the subtraction be exact? Two nonnegative floats within a factor of two have an exactly representable difference in this model (Goldberg, Theorem 11, linked in Sources). For positive `a` and `0 ≤ b ≤ a`, the rounded sum `s` lies between `a` and `2a`, so this rule applies to `a − s`. For `−a/2 ≤ b < 0`, it lies between `a/2` and `a`, so the rule still applies. For `−a ≤ b < −a/2`, `a` and `−b` are within a factor of two: the original sum is exact, and `a − s = −b` is representable. Negative `a` follows by reversing signs; `a = 0` forces `b = 0`.

The complete recovery, including the final addition of `b`, is the **FastTwoSum** result: the two returned floats `s` and the residual have exact real sum `a + b` under these hypotheses. [Ogita, Rump and Oishi, Algorithm 1.1](https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf), opened 2026-12-08, states that the correction is "exact if the input is ordered by magnitude". This does not promise that adding many residuals into `lost` is exact.

A step where the total changes: `a = 10¹⁶`, `b = 3`. The exact sum is halfway between `10¹⁶ + 2` and `10¹⁶ + 4`; the even candidate is `s = 10¹⁶ + 4`. Then `a − s = −4` exactly, and `(a − s) + b = −4 + 3 = −1` exactly. The residual is negative because this addition rounded upward by one. In real arithmetic, `s + (−1) = a + b`; performing that final addition in one float would round again.

**By hand, every step.** The function `compensated_sum` of the snippet below, on `[10¹⁶, 1, −10¹⁶]`. Start: `total = 0`, `lost = 0`.

1. Value `10¹⁶`. `new_total = 0 + 10¹⁶ = 10¹⁶`. Is `|total| ≥ |value|`? `0 ≥ 10¹⁶` is false, so use the second branch: `lost += (value − new_total) + total = (10¹⁶ − 10¹⁶) + 0 = 0`. Now `total = 10¹⁶`, `lost = 0`.
2. Value `1`. `new_total = 10¹⁶ + 1 = 10¹⁶` (absorbed). Is `|10¹⁶| ≥ |1|`? True, so the first branch: `lost += (total − new_total) + value = (10¹⁶ − 10¹⁶) + 1 = 1`. Now `total = 10¹⁶`, `lost = 1`. The absorbed `1` has been caught.
3. Value `−10¹⁶`. `new_total = 10¹⁶ − 10¹⁶ = 0`. Is `|10¹⁶| ≥ |−10¹⁶|`? True: `lost += (10¹⁶ − 0) + (−10¹⁶) = 0`. Now `total = 0`, `lost = 1`.
4. Return `total + lost = 0 + 1 = 1`. Correct.

The same function on `[2¹²⁰, 2⁶⁰, 1, −2¹²⁰, −2⁶⁰]`.

1. Value `2¹²⁰`: `total = 2¹²⁰`, `lost = 0`.
2. Value `2⁶⁰`: absorbed by the total; caught: `lost = 2⁶⁰`.
3. Value `1`: absorbed by the total; the first branch adds `1` to `lost`: `2⁶⁰ + 1`. But the gap at `2⁶⁰` is `2⁸ = 256`, so this addition absorbs the `1` as well: `lost` stays `2⁶⁰`. The record of losses has itself lost something.
4. Value `−2¹²⁰`: `total = 0`; the recovered piece is `(2¹²⁰ − 0) − 2¹²⁰ = 0`; `lost = 2⁶⁰`.
5. Value `−2⁶⁰`: `new_total = −2⁶⁰`; `|0| ≥ |−2⁶⁰|` is false; `lost += (−2⁶⁰ − (−2⁶⁰)) + 0 = 0`; `total = −2⁶⁰`, `lost = 2⁶⁰`.
6. Return `−2⁶⁰ + 2⁶⁰ = 0`. The exact sum is `1`. One level of compensation was not enough for three magnitudes.

**In Python, line by line.** Standard library only.

<!-- run:063-21 -->
```python
import math

def loop_sum(values):
    total = 0.0
    trace = []
    for value in values:
        total = total + value
        trace.append(total)
    return total, trace

def compensated_sum(values):
    """Neumaier's method: a second variable collects what each addition rounded away."""
    total = 0.0
    lost = 0.0
    for value in values:
        new_total = total + value
        if abs(total) >= abs(value):
            lost += (total - new_total) + value     # the low part of value that did not fit
        else:
            lost += (value - new_total) + total     # the low part of total that did not fit
        total = new_total
    return total + lost

cases = {"[1e16, 1, -1e16]": [1e16, 1.0, -1e16],
         "[2**120, 2**60, 1, -2**120, -2**60]": [2.0**120, 2.0**60, 1.0, -(2.0**120), -(2.0**60)],
         "[2**53, -2**53, 1]": [2.0**53, -(2.0**53), 1.0]}
for name, values in cases.items():
    total, trace = loop_sum(values)
    print(name)
    print("  loop totals     :", trace)
    print("  loop            :", total)
    print("  built-in sum    :", sum(values))
    print("  compensated_sum :", compensated_sum(values))
    print("  math.fsum       :", math.fsum(values))
print("fsum([1.0, 2**-54]) == 1.0 :", math.fsum([1.0, 2.0**-54]) == 1.0)
```
<!-- out:063-21 -->
```text
[1e16, 1, -1e16]
  loop totals     : [1e+16, 1e+16, 0.0]
  loop            : 0.0
  built-in sum    : 1.0
  compensated_sum : 1.0
  math.fsum       : 1.0
[2**120, 2**60, 1, -2**120, -2**60]
  loop totals     : [1.329227995784916e+36, 1.329227995784916e+36, 1.329227995784916e+36, 0.0, -1.152921504606847e+18]
  loop            : -1.152921504606847e+18
  built-in sum    : 0.0
  compensated_sum : 0.0
  math.fsum       : 1.0
[2**53, -2**53, 1]
  loop totals     : [9007199254740992.0, 0.0, 1.0]
  loop            : 1.0
  built-in sum    : 1.0
  compensated_sum : 1.0
  math.fsum       : 1.0
fsum([1.0, 2**-54]) == 1.0 : True
```

- `loop_sum(values)` is the explicit loop. It also collects every intermediate total in the list `trace`, so the output shows the hand traces of Idea 1.
- `compensated_sum(values)` is the method traced in Idea 2. This form, which compares `abs(total)` with `abs(value)` to decide which operand's low part was lost, is known as Neumaier's variant of Kahan's compensated summation (see Sources).
- `cases` is a dictionary: each key is a label and each value is a list of floats. `for name, values in cases.items():` visits each pair.
- For each list the snippet prints the loop's intermediate totals, the loop's result, the built-in `sum`, `compensated_sum` and `math.fsum`.
- The last line adds `1.0` and `2⁻⁵⁴` with `fsum` and compares with `1.0`.

Read the output as a table of four methods on three inputs.

| input | exact sum | loop | built-in `sum` | `compensated_sum` | `math.fsum` |
| --- | --- | --- | --- | --- | --- |
| `[1e16, 1, -1e16]` | 1 | 0.0 | 1.0 | 1.0 | 1.0 |
| `[2**120, 2**60, 1, -2**120, -2**60]` | 1 | about −1.15e18 | 0.0 | 0.0 | 1.0 |
| `[2**53, -2**53, 1]` | 1 | 1.0 | 1.0 | 1.0 | 1.0 |

On these three inputs the built-in `sum` and the hand-written `compensated_sum` return the same values. That is an observation about three inputs. The Python documentation says only that since version 3.12 the summation of floats uses "an algorithm that gives higher accuracy and better commutativity on most builds"; it does not name the algorithm, and it says "most builds", not "all". Do not write code that depends on `sum` being either the plain loop or any one compensated method.

The last output line, `fsum([1.0, 2**-54]) == 1.0 : True`, is the limit of even the best method: the exact sum `1 + 2⁻⁵⁴` is not a float, so the best possible returned value is the nearest float, `1.0`. Here the result is correctly rounded but not exact. The documentation's word "accurate" is not an unconditional guarantee of correct rounding; its qualification appears in Idea 3 below.

#### Idea 3: what a contract is

**Say it aloud.** "A contract is what the documentation promises, under stated conditions. An observation is what I saw on my inputs."

**How to think about it.**

1. *What does each routine promise?* The loop: the bound `γₙ₋₁ Σ|xᵢ|` proved in the previous section, under the rounding model. Built-in `sum`: "higher accuracy" than that on most builds, with no stated bound. `math.fsum`: the documentation says it "avoids loss of precision by tracking multiple intermediate partial sums", that its accuracy "depends on IEEE-754 arithmetic guarantees and the typical case where the rounding mode is half-even", and that on some builds it "may occasionally double-round an intermediate sum causing it to be off in its least significant bit". NumPy's `np.sum`: "often" partial pairwise summation, with precision that "may vary depending on other parameters".
2. *What does none of them promise?* The exact real sum. A float result is one float.
3. *What does a passing example prove?* That the routine returned that value for that input on that build. Nothing about other inputs.
4. *How should code be written, then?* Choose the routine whose documented promise covers your need; write a test with a case that the weaker routines fail (the lists above are such cases); and record the interpreter and library versions with the result.

**Common mistake.** Describing `sum(values)` as "the loop `for v in values: total += v`", and porting a result from one implementation to another on that belief. The table above is the real behaviour on Python 3.13: on `[1e16, 1, -1e16]` the loop gives `0.0` and `sum` gives `1.0`. A program that was validated with `sum` and then rewritten as a loop (or moved to a language where summation is the plain loop, or to `np.cumsum`) changes its answers. You notice it when "the same" computation in two places disagrees in a late digit or, on ill-conditioned data, completely. The repair is to name the summation method in the method description and to test it on a discriminating input.

**Why a researcher cares.** Reproducibility. Two implementations of one metric can differ only in the order or the method of summation: a Python `sum`, a NumPy `sum` (pairwise), a GPU reduction (which may add the terms in another order), a running total in a training loop. All are "the sum", and their float results differ. Even when the sum is well-conditioned (`κ_sum` near 1, as for positive losses), accuracy still depends on the accumulator's precision, the number of terms, the summation method and its range assumptions. The earlier ten-million-term float32 running sum has `κ_sum = 1` yet about 8.8 percent relative error. Compare the applicable error bound or measured discrepancy with the tolerance your use requires. When it is ill-conditioned (a sum of positive and negative terms that nearly cancel, such as a difference of two large log-likelihoods computed term by term) the differences can be the whole answer. [Chapter 40, section 40.8](../../../tutorial/40_numerics_and_mixed_precision.md) of the main tutorial is about deterministic versus fast arithmetic, and its section 40.2 uses Kahan's compensated summation, an earlier form of the idea in Idea 2 that subtracts the recorded loss from the next term, in [code/numerics/error_experiments.py](../../../code/numerics/error_experiments.py) (function `kahan`, line 9). A result you report should say which sum produced it.

## Mental model

Picture representable numbers as a grid whose spacing changes with magnitude. Rounding selects a nearby grid point; algorithms decide how often and where that happens. This model separates the input grid from the exact mathematical problem. It does not turn rounding errors into independent random noise, justify an arbitrary tolerance, or describe every library implementation.

## Speaking the language

Say “absolute error against the exact sum of the stored inputs,” or “relative error against the intended real result,” naming the reference. Read u as “unit roundoff,” δ as “delta,” η as “eta,” κ as “kappa,” and γₘ as “gamma sub m.” The semantic reading of γₘ is “m u divided by one minus m u, requiring m u less than one.” Read fl(z)=z(1+δ) as “the rounded value equals the exact value times one plus delta”; its meaning is a bounded multiplicative error under the stated representation and rounding hypotheses. Distinguish epsilon, an ulp, a relative condition number, and an observed discrepancy. Repair “cancellation means subtraction rounded badly”: the lost information may already be in its operands.

## Translation practice

Translate “find the gap from one to its next larger representable value” into `next(1, toward +∞)−1`, then into `math.nextafter(1.0, math.inf) - 1.0`. Here next is explanatory mathematical notation, not Python's iterator function `next`; `math.inf` supplies a direction toward positive infinity. The gap is 2⁻⁵². Changing the direction to negative infinity and using `1.0 - math.nextafter(1.0, -math.inf)` gives 2⁻⁵³, a counterexample to assuming equal gaps on both sides of one.

Predict this probe using the model. The method `value.hex()` returns an exact hexadecimal string for a finite float; it does not change that float. Hexadecimal notation uses base sixteen for the significand and the `p` exponent for a power of two; each hexadecimal digit represents four binary bits. Thus `0x1.8p+2` denotes `(1+8/16)2²=6`, not 1.8×10². The output is a fixture, a saved expected result for comparison, for the verified environment, not a promise about every interpreter.

```python
import math
import sys

info = sys.float_info
print("model fields", (info.radix, info.mant_dig,
                       info.min_exp, info.max_exp, info.rounds))
print("epsilon", info.epsilon.hex())
print("minimum normal", info.min.hex())
print("maximum finite", info.max.hex())
print("smallest subnormal", math.ulp(0.0).hex())
print("neighbors", math.nextafter(1.0, -math.inf).hex(),
                   math.nextafter(1.0, math.inf).hex())
print("midpoint rounds", (1.0 + 2.0**-53).hex())
```

Expected output:

```text
model fields (2, 53, -1021, 1024, 1)
epsilon 0x1.0000000000000p-52
minimum normal 0x1.0000000000000p-1022
maximum finite 0x1.fffffffffffffp+1023
smallest subnormal 0x0.0000000000001p-1022
neighbors 0x1.fffffffffffffp-1 0x1.0000000000001p+0
midpoint rounds 0x1.0000000000000p+0
```

Now distinguish an **oracle**, a reference calculation used to check another calculation, from three summation algorithms. The generator `(Fraction(value) for value in values)` converts each already stored value exactly as it is requested. Giving `Fraction(0)` as the second argument to sum sets its initial total to rational zero, so every addition in that calculation is rational addition. In the float loop, `total += value` computes a new float and rebinds total; it does not mutate the old float. Starting at 0.0 adds one operation compared with the proof's initialization ŝ₁=x₁, but that first addition is exact for these finite inputs. Predict the loop by tracing its intermediate totals, then compare all outputs with the exact cancellation identity.

```python
from fractions import Fraction
import math

values = [2.0**120, 2.0**60, 1.0, -(2.0**120), -(2.0**60)]
total = 0.0
for value in values:
    total += value
exact = sum((Fraction(value) for value in values), Fraction(0))
print("sequential", total.hex())
print("sum", sum(values).hex())
print("fsum", math.fsum(values).hex())
print("exact represented sum", exact)
print("decimal input error", Fraction(0.1) - Fraction(1, 10))
x = 2.0**-54
direct = math.sqrt(1.0 + x) - 1.0
rationalized = x / (math.sqrt(1.0 + x) + 1.0)
print("sqrt forms", direct.hex(), rationalized.hex())
```

Expected output:

```text
sequential -0x1.0000000000000p+60
sum 0x0.0p+0
fsum 0x1.0000000000000p+0
exact represented sum 1
decimal input error 1/180143985094819840
sqrt forms 0x0.0p+0 0x1.0000000000000p-55
```

Explain aloud why the rational oracle is exact for these inputs, why it cannot reconstruct intended decimal inputs, and why successful examples do not prove a global fsum error bound. A changed runtime may change a library result while leaving the exact identities unchanged.

## Exercises

1. Give s,k,e in the normal representation for 1.5 and −6. Why are there 53 significant bits but only 52 stored fraction bits?
2. Give the minimum positive normal and subnormal values and their ratio. Is `sys.float_info.min` the smallest positive value on this host?
3. Find the upward spacing at one, eight, and 2⁵³. Compare the upward and downward gaps at one.
4. Under nearest ties to even, round the exact reals 1+u and 1+3u. Why is epsilon different from u?
5. Reconstruct the relative rounding proof for nonzero normal-range z. Identify the hypotheses needed before applying it to a division.
6. Round the exact real 2⁻¹⁰⁷⁵. Give its absolute and relative errors, and explain why this does not contradict the normal-range bound.
7. Intended inputs are 1+2⁻⁵⁴ and one. Trace conversion and subtraction, and compute the subtraction problem's condition number. Where was information lost?
8. Intended addends are two and three, each with absolute input error at most 10⁻⁶. Give the proved absolute output-error bound under the rounding model. How does its derivation separate inherited and new error?
9. Under the summation hypotheses, bound the absolute and relative error for sequentially summing [1,−1,2] using γ₂. Must the nonzero upper bound be attained?
10. Sequentially add [2⁵³,1,−2⁵³] under the model, then reorder to [2⁵³,−2⁵³,1]. Give both results and the original sum condition number.
11. Prove the rationalized square-root identity and the stated relative error bound x/4 for the particular returned approximation x/2, x>0. Explain why the original one-input problem is not ill-conditioned as x approaches zero.
12. What do the five-term code fixture and the unrepresentable exact sum 1+2⁻⁵⁴ establish about fsum? Can either justify that every fsum result is exact, or that current built-in sum equals an explicit accumulation loop?
13. Translate “the stored-input subtraction is exact, but the intended-input answer has relative error one” into mathematical statements and a Python expression for the example in exercise 7. Repair the claim “a zero computed difference proves subtraction rounded badly.”

## Worked solutions

1. For 1.5 use s=0,k=2⁵¹,e=0. For −6 use s=1,k=2⁵¹,e=2. The normal leading one is implicit, so the 52 stored fraction bits contribute alongside that additional significant bit.
2. They are 2⁻¹⁰²² and 2⁻¹⁰⁷⁴; their ratio is 2⁵². `float_info.min` describes the normal boundary, while positive subnormals lie below it.
3. The upward gaps are 2⁻⁵², 2⁻⁴⁹, and two. The predecessor gap at one is 2⁻⁵³, half the upward gap, because the predecessor belongs to the previous binade.
4. They round to one and 1+4u. Their midpoint candidates are resolved by the final significand bit. Epsilon is the adjacent gap 2⁻⁵², while u=2⁻⁵³ bounds nearest-rounding relative error under the normal finite hypotheses.
5. In binade e, half the grid spacing is 2ᵉ⁻⁵³ and |z|≥2ᵉ, so their ratio is at most 2⁻⁵³. Division additionally needs a nonzero stored denominator, correctly rounded arithmetic, and an exact nonzero quotient in the specified normal finite range, or an exact-zero result handled separately.
6. The value is halfway between zero and 2⁻¹⁰⁷⁴ and rounds to zero. Absolute error is 2⁻¹⁰⁷⁵ and relative error is one. Its magnitude violates the normal-range hypothesis.
7. Both inputs become one, and their subtraction is exactly zero. The true difference is 2⁻⁵⁴, giving relative error one. The condition number is `(2+2⁻⁵⁴)/2⁻⁵⁴=2⁵⁵+1`. The final arithmetic was exact; conversion of the first input removed the distinguishing information.
8. The bound is `2(1+u)10⁻⁶+5u`. The first term accounts for the two input errors, including their subsequent rounding factor, while 5u is the new error scale associated with the intended sum. This is a bound, not an assertion that both errors align maximally.
9. The sum is two and the sum of magnitudes is four, so absolute error is at most 4γ₂ and relative error at most 2γ₂, with γ₂=2u/(1−2u). The actual operations here are exact, including the zero intermediate, so the observed error is zero.
10. The first order loses the unit at the midpoint above 2⁵³, rounds back to 2⁵³, and returns zero after cancellation. The second order cancels first and then returns one. The exact sum is one and κ_sum=2⁵⁴+1. This concerns the specified sequential algorithm, not an assumption about built-in sum.
11. Multiply numerator and denominator by sqrt(1+x)+1 to obtain x divided by that positive denominator. The relative error of x/2 is `(sqrt(1+x)−1)/2`; the inequality sqrt(1+x)≤1+x/2 bounds it by x/4. The relative derivative factor tends to one, so small relative perturbations of x are not intrinsically amplified without bound near zero.
12. The fixture shows fsum matching the exact represented-input sum on that case. The unrepresentable example prevents a universal exact-real-sum claim for a single float result. Neither proves a platform-independent rounding guarantee. The verified outputs already distinguish current sum from the loop; Python's documented algorithm change also prevents identifying them by assumption.
13. The stored operands are x̂=ŷ=1, so fl(x̂−ŷ)=x̂−ŷ=0; its arithmetic rounding error is zero. The intended result r=2⁻⁵⁴ is nonzero, so |0−r|/|r|=1. Python `(1.0 + 2.0**-54) - 1.0` evaluates to `0.0`: the addition stores one before subtraction begins. The repaired claim is “a zero computed difference may result from input information lost earlier; inspect the stored operands and the exact reference before attributing error to subtraction.”

## Checkpoint

State the representation and rounding hypotheses before using u or γₘ. Derive the sum bound, name its exact reference value, and diagnose whether a discrepancy came from input conversion, poor conditioning, an unstable evaluation, or ordinary bounded rounding. Use the verified software contracts when choosing a routine, while keeping general array-library execution as a separate future task.

[Previous lesson](062_broadcasting_reductions_and_matrix_derivatives.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a floating-point number surprises you: a test that fails by one digit, a loss that becomes `nan`, two runs that should agree and do not.

1. **Which format is each value in?** binary64, float32, float16 or bfloat16. Write down its number of significant bits `p`, its unit roundoff `2^(−p)` and its largest finite value.
2. **Which of the three objects am I looking at?** The number I intended, the float that is stored, or the text that was printed. To see the stored one, use `Fraction(x)`, `Decimal(x)` or `x.hex()`.
3. **What is the gap in the direction of the update?** Inspect the neighbour with `math.nextafter` or `np.nextafter` in the target format. `math.ulp` gives a positive spacing; `np.spacing` can be negative. At powers of two the two directional gaps can differ.
4. **Am I adding something small to something large?** If its magnitude is below half the gap in its direction, it is absorbed. At half the gap, check the tie rule.
5. **Am I subtracting nearly equal quantities?** Compute `κ = (|x| + |y|)/|x − y|`. Each power of ten in `κ` permits the loss of one decimal digit through amplification of input errors; it does not require that loss. Then ask whether the whole problem is ill-conditioned or only this formula.
6. **Can an intermediate leave the range although the answer does not?** exponentials near the approximate overflow thresholds 709.78 (binary64), 88.72 (float32) or 11.09 (float16); a product of many factors; a square of a large number. Rearrange so that the intermediate stays in range.
7. **How many operations accumulate, and in what format is the accumulator?** For a sum of `n` terms the bound is about `n u Σ|xᵢ|`. Name the summation routine and its documented promise.
8. **What is my reference, and what tolerance follows from the analysis?** State "error against the exact result of the stored inputs" or "against the intended inputs". Use a tolerance for approximate agreement. Use `==` deliberately when asking whether two stored values are identical, as in the absorption check.
9. **Did a result become `inf` or `nan`?** Find the first operation that produced it. Trace the computations that depend on it; an infinity does not make every later operation invalid.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The same three fields for the formats used in training.** [Chapter 40, section 40.1](../../../tutorial/40_numerics_and_mixed_precision.md), and [code/numerics/float_formats.py](../../../code/numerics/float_formats.py), whose function `fields` (line 7) splits a value into sign, exponent and fraction bits.
- **Rounding, accumulation and cancellation measured.** [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md), and [code/numerics/error_experiments.py](../../../code/numerics/error_experiments.py): `kahan` on line 9 is a compensated sum, and `gamma` on line 27 returns `n*unit/(1-n*unit)`, the `γₙ` of this lesson.
- **Overflow and the float16 ceiling.** [Chapter 40, section 40.3](../../../tutorial/40_numerics_and_mixed_precision.md); the function `overflow` on line 81 of the same program.
- **Absorption of small updates, and why optimizer state stays in 32 bits.** [Chapter 40, section 40.4](../../../tutorial/40_numerics_and_mixed_precision.md), under "Why the optimizer stays wide".
- **A finite stand-in for minus infinity.** [code/transformer.py](../../../code/transformer.py), line 63: `scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)`. The comment above it explains the choice: a fully masked row then gives a uniform distribution and not NaN.
- **Log-softmax computed as one operation.** [code/transformer.py](../../../code/transformer.py), line 342: `logp = logits.log_softmax(dim=-1).view(-1, V)`.
- **A small constant in a denominator.** [code/transformer.py](../../../code/transformer.py), line 327: `torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)`. Problem 6 below asks what happens to such a constant in a 16-bit format.
- **Stopping at the first nonfinite value.** [Chapter 40, section 40.9](../../../tutorial/40_numerics_and_mixed_precision.md), and [code/numerics/nan_hunter.py](../../../code/numerics/nan_hunter.py), function `check_finite` (line 7).
- **The next lesson.** [Lesson 064](064_numpy_dtypes_ownership_and_numerical_contracts.md) applies this lesson to NumPy arrays: which dtype an operation produces, and what a conversion between dtypes does to the stored values.

### A small investigation

**Question.** A sum has terms of very different sizes, all positive. Does the order of adding them matter in float32, and by how much?

**Setup.** The terms are `1/k²` for `k = 1, ..., 1,000,000`, each stored as a float32. Their exact real sum is close to `π²/6 ≈ 1.6449`. Add them in float32 in two orders: largest first (`k = 1, 2, 3, ...`) and smallest first (`k = 1,000,000, ..., 2, 1`). The reference is the exact sum of the *stored* float32 terms, computed with `Fraction`.

**Prediction, written before running.** Largest first: the running total passes 1 after the first term and stays between 1 and 2, where the float32 gap is `2⁻²³` and half the gap is `2⁻²⁴`. A term `1/k²` is below half the gap when `k² > 2²⁴`, that is, when `k > 2¹² = 4096`. So from about `k = 4096` on, every term should be absorbed and the total should stop changing. The lost tail is about `Σ_{k>4096} 1/k² ≈ 1/4096 ≈ 2.4 × 10⁻⁴` (the tail of this series is close to `1/N`). So I predict: (a) the last term that changes the forward total has `k` between 4000 and 4096; (b) the forward error is between `10⁻⁴` and `10⁻³` in size, and negative; (c) the backward sum, which adds the small terms to each other while the total is still small, has an error below `10⁻⁶` in size.

**By hand, every step.** Why is the missing tail about `1/N`? The positive function `1/t²` decreases as `t` grows. Compare its area with unit-width rectangles of heights `1/k²` (integration from lesson 043).

1. On `[k, k + 1]`, `1/t² ≤ 1/k²`; on `[k − 1, k]`, `1/t² ≥ 1/k²`.
2. Add these inequalities for integers `k = N + 1, ..., M`, with `1 ≤ N < M`: `∫ from N+1 to M+1 of t⁻² dt ≤ Σ from k=N+1 to M of 1/k² ≤ ∫ from N to M of t⁻² dt`.
3. An antiderivative is `−1/t`, since its derivative is `1/t²`. Evaluate the endpoints: `1/(N+1) − 1/(M+1) ≤ tail ≤ 1/N − 1/M`.
4. Let `M` grow without bound. The infinite tail lies between `1/(N+1)` and `1/N`, so it is approximately `1/N` for large `N`.
5. Here the list stops at `M = 1,000,000`. For `N = 4096`, the finite-tail bounds are approximately `0.000243081036` and `0.000243140625` (12 decimal places), rather than the infinite-tail estimate `1/4096`. Each stored float32 term is also rounded; the snippet below sums those stored terms exactly with `Fraction`. Its tail rounds to the same `2.43 × 10⁻⁴` at three significant digits.

**Criterion, decided before running.** The prediction is confirmed if all of (a), (b) and (c) hold. Any one failure refutes it.

<!-- run:063-22 -->
```python
from fractions import Fraction
import numpy as np

N = 1_000_000
terms = (1.0 / np.arange(1, N + 1, dtype=np.float64) ** 2).astype(np.float32)   # float32(1/k**2), k = 1..N
exact = sum(Fraction(float(t)) for t in terms)          # exact sum of the stored float32 terms

forward_totals = np.cumsum(terms)                       # largest term first, running total in float32
backward_totals = np.cumsum(terms[::-1])                # smallest term first
forward, backward = forward_totals[-1], backward_totals[-1]

changed = np.nonzero(np.diff(forward_totals) != 0)[0]   # places where adding a term changed the total
last_k = int(changed[-1]) + 2                           # diff index i compares totals after k = i+1 and k = i+2
print("exact sum of the stored terms :", float(exact))
print("forward  (largest first)      :", forward, " error", float(Fraction(float(forward)) - exact))
print("backward (smallest first)     :", backward, " error", float(Fraction(float(backward)) - exact))
print("last k that changed the forward total:", last_k)
print("float32(1/4096**2) == 2**-24  :", terms[4095] == np.float32(2.0**-24))
print("half the float32 gap in [1, 2):", float(np.spacing(np.float32(1.0))) / 2)
print("sum of the terms after k = 4096, exactly:", float(sum(Fraction(float(t)) for t in terms[4096:])))
```
<!-- out:063-22 -->
```text
exact sum of the stored terms : 1.6449330662692434
forward  (largest first)      : 1.6447253  error -0.0002077435458548261
backward (smallest first)     : 1.644933  error -8.096345736517078e-08
last k that changed the forward total: 4096
float32(1/4096**2) == 2**-24  : True
half the float32 gap in [1, 2): 5.960464477539063e-08
sum of the terms after k = 4096, exactly: 0.00024311082559789652
```

**Result.** All three parts hold. (a) The last term that changed the forward total is `k = 4096`: the term `1/4096² = 2⁻²⁴` is exactly half the gap, a tie, and that tie happened to go up; no later term changed anything. (b) The forward error is `−2.08 × 10⁻⁴`: the fifth significant digit of the sum is wrong (`1.6447` against `1.6449`). (c) The backward error is `−8.1 × 10⁻⁸`, about 2,600 times smaller. The exact sum of the terms after `k = 4096` is `2.43 × 10⁻⁴`; the forward error is somewhat smaller than that in size because roundings before `k = 4096` did not all go the same way. In the snippet, `np.cumsum` gives every running total, `np.diff(forward_totals) != 0` marks where a total changed, and `np.nonzero(...)[0]` returns the positions of those marks.

**What would have changed my mind.** If the forward total had kept changing well beyond `k = 4096`, the absorption argument (half the gap of the running total) would be wrong or the accumulator would not be float32. If the backward error had been as large as the forward error, order would not be the cause. What this investigation does not show: that "smallest first" is best for every list. For terms of mixed sign it is not a remedy for cancellation, and sorting costs time; a float64 accumulator (`np.sum(terms, dtype=np.float64)`) is the simpler repair.

### Say it in one minute

"A float is one number from a finite grid: a sign bit, an exponent and a fixed count of significand bits, fifty-three for binary64. In the normal range the gap doubles at each power of two; in the subnormal range it stays fixed. A correctly rounded basic addition, subtraction, multiplication or division has relative error at most u, two to the minus fifty-three, when its exact nonzero result lies in the normal finite range. The proof does not cover underflow, overflow or arbitrary library functions. Zero point one is not on the grid; what is stored is a nearby fraction with a power-of-two denominator. Four things go wrong in practice. A small number added to a large one vanishes when it is under half the gap in the update's direction; ties need the even-neighbour rule. Subtracting nearly equal numbers exposes the rounding of the inputs: the condition number bounds the possible amplification of input errors, and a rewritten formula often avoids it. The exponential overflows past about seven hundred nine, so I subtract the maximum first: that is log-sum-exp. And a long sum accumulates one rounding for each term, so I name my summation method and my accumulator's format. In thirty-two and sixteen bits everything is the same with a coarser grid: float sixteen has little range, bfloat sixteen shares float thirty-two's normal exponent range, with different finite endpoints and only eight significant bits. Before I trust a number I ask: which format, what gap, what reference, and which of these four failures could have touched it."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Write the 64 bits of `−0.15625` in binary64: the sign bit, the eleven exponent bits and the first four fraction bits. Give its `float.hex()` text.

**Worked solution.**

1. The number is negative: `s = 1`.
2. `0.15625 = 15625/100000`. Divide numerator and denominator by 3125: `5/32`. (`3125 × 5 = 15625` and `3125 × 32 = 100000`.)
3. `5` in base two is `101` (`4 + 1`). `32 = 2⁵`, and dividing by `2⁵` moves the binary point five places to the left: `5/32 = 0.00101` in base two.
4. Move the point to stand after the first `1`: `0.00101 = 1.01 × 2⁻³`. (Three places to the right, so multiply by `2⁻³`.) So `e = −3`.
5. `E = e + 1023 = 1020`. In binary: `1023` is `01111111111`; subtracting 3 clears the two lowest bits (worth 2 and 1): `01111111100`.
6. The significand is `1.01`. Drop the leading 1. The fraction field is `01` followed by 50 zeros. Its first four bits are `0100`.
7. As a whole number, `k` has its second-highest bit set: `k = 2⁵⁰`.
8. Hex text: the first four fraction bits `0100` are the hex digit `4`, and the other twelve digits are `0`: `-0x1.4000000000000p-3`.

Check: `(−1)¹ × (1 + 2⁵⁰/2⁵²) × 2⁻³ = −(1 + 1/4)/8 = −1.25/8 = −0.15625`. The snippet after Problem 2 prints the same fields.

### Problem 2 (by hand, the gap at a magnitude)

What is the gap between floats at `1000.0`? What does `1000.0 + 1e-13` return, and what does `1000.0 + 5e-14` return? By how much does the first result differ from the sum you intended?

**Worked solution.**

1. `2⁹ = 512 ≤ 1000 < 1024 = 2¹⁰`, so `e = 9`.
2. Gap: `2^(9−52) = 2⁻⁴³`. `2⁻⁴⁰ ≈ 9.09 × 10⁻¹³`, and dividing by 8 gives `2⁻⁴³ ≈ 1.137 × 10⁻¹³`.
3. Half the gap: about `5.68 × 10⁻¹⁴`.
4. `1e-13` is more than half the gap and less than one gap. The exact sum `1000 + 10⁻¹³` lies between the floats `1000` and `1000 + 2⁻⁴³`, nearer to the upper one. So the result is `1000 + 2⁻⁴³`.
5. You intended to add `1.000 × 10⁻¹³`; the total moved by `1.137 × 10⁻¹³`. The result is about `1.4 × 10⁻¹⁴` too large: the addition delivered 13.7 percent more than the increment you asked for.
6. `5e-14` is less than half the gap. The sum rounds back to `1000.0`: absorbed, 100 percent of the increment lost.

<!-- run:063-23 -->
```python
import math
import struct

x = -0.15625
bits = format(int.from_bytes(struct.pack(">d", x), "big"), "064b")
print("sign     :", bits[0])
print("exponent :", bits[1:12], "=", int(bits[1:12], 2))
print("fraction :", bits[12:16], "then", bits[16:].count("0"), "zeros;  k == 2**50:", int(bits[12:], 2) == 2**50)
print("hex      :", x.hex())

gap = math.ulp(1000.0)
print("gap at 1000.0        :", gap, " == 2**-43:", gap == 2.0**-43)
print("half the gap         :", gap / 2)
print("1000.0 + 1e-13       :", repr(1000.0 + 1e-13))
print("moved up by one gap  :", 1000.0 + 1e-13 == 1000.0 + gap)
print("1000.0 + 5e-14       :", repr(1000.0 + 5e-14))
```
<!-- out:063-23 -->
```text
sign     : 1
exponent : 01111111100 = 1020
fraction : 0100 then 48 zeros;  k == 2**50: True
hex      : -0x1.4000000000000p-3
gap at 1000.0        : 1.1368683772161603e-13  == 2**-43: True
half the gap         : 5.684341886080802e-14
1000.0 + 1e-13       : 1000.0000000000001
moved up by one gap  : True
1000.0 + 5e-14       : 1000.0
```

The first four lines confirm Problem 1. The rest confirm Problem 2: the gap is `2⁻⁴³`; `1000.0 + 1e-13` prints `1000.0000000000001` and equals `1000.0 + gap`; `1000.0 + 5e-14` prints `1000.0`. The lesson to carry: near a value `x`, increments are delivered in whole gaps of `x`, so a small increment is either lost or rounded to a quite different size.

### Problem 3 (find and repair the error)

A program is meant to step `x` from 0 to 1 in steps of one tenth:

```text
x = 0.0
while x != 1.0:
    x += 0.1
```

It never stops. Explain why, and repair it in two ways.

**Worked solution.**

1. `0.1` is stored as a float slightly above one tenth, and each `x += 0.1` rounds its result. After ten additions the total is the float `0.9999999999999999`, one float below `1.0`. (The table of the summation section showed this total for `n = 10`.)
2. `0.9999999999999999 != 1.0` is true, so the loop continues. The eleventh total is `1.0999999999999999`, and `x` never returns to 1. Eventually additions are absorbed, so the loop continues at an unchanged value. For example, at `x = 2⁵⁰` the upward gap is `2^(50−52) = 1/4`; the stored `0.1` is less than half that gap, `1/8`, and `2.0**50 + 0.1 == 2.0**50` is true.
3. The error is the test `!=` on a computed float. Equality asks whether two floats are the same grid point; the loop's total and the literal `1.0` are different grid points.
4. Repair 1: count with an integer and compute the float from the count. Integers are exact, so `count < 10` is reliable, and `x = count / 10` is one correctly rounded division with no accumulation.
5. Repair 2: test with an inequality or a stated tolerance, for example `math.isclose(x, 1.0, rel_tol=1e-9)`. The tolerance `1e-9` is far above the accumulated error (about `1e-16`) and far below the step (0.1), so it cannot stop early or late.

<!-- run:063-24 -->
```python
import math

x = 0.0
steps = 0
while x != 1.0 and steps < 20:          # the cap of 20 is here only so that the demonstration stops
    x += 0.1
    steps += 1
    if steps in (9, 10, 11):
        print(f"after {steps} additions x = {x!r}")
print("stopped because of the cap:", steps == 20)

count = 0                               # repair 1: count with an integer, compute the float from it
while count < 10:
    count += 1
x = count / 10
print("integer counter: count =", count, " x =", x)

x = 0.0                                 # repair 2: compare with a stated tolerance
steps = 0
while not math.isclose(x, 1.0, rel_tol=1e-9, abs_tol=0.0) and steps < 20:
    x += 0.1
    steps += 1
print("tolerance test : steps =", steps, " x =", repr(x))
```
<!-- out:063-24 -->
```text
after 9 additions x = 0.8999999999999999
after 10 additions x = 0.9999999999999999
after 11 additions x = 1.0999999999999999
stopped because of the cap: True
integer counter: count = 10  x = 1.0
tolerance test : steps = 10  x = 0.9999999999999999
```

The first run uses a cap of 20 steps so that the demonstration ends; it prints the totals after 9, 10 and 11 additions and confirms that the loop was stopped by the cap, not by its own test. Repair 1 ends with `x = 1.0` exactly. Repair 2 ends after 10 steps with `x = 0.9999999999999999`, which is within the tolerance. Prefer repair 1 whenever the quantity is a count in disguise.

### Problem 4 (explain aloud)

Without writing, explain to a colleague why `0.1 + 0.2 == 0.3` is `False` in Python, and why this is not a bug. Speak for about forty seconds. Then compare with the model answer.

**Model answer.** "Python floats are binary: each one is a whole number times a power of two, with fifty-three significant bits. One tenth, two tenths and three tenths have a factor of five in the denominator, so none of them is such a number, and each literal is rounded to the nearest float when it is read. That is three separate roundings, and they do not have to be consistent with each other. The addition then takes the two stored values, forms their exact sum, and rounds once more. In this case the exact sum of the two stored values falls exactly halfway between two floats, the tie goes to the even one, and that is the float one step above the float nearest to three tenths. So the left side and the right side are neighbouring floats, about five and a half times ten to the minus seventeen apart, and `==` correctly reports that they differ. Every step followed the rule 'round to nearest'. The arithmetic is doing what it is specified to do; the surprise comes from reading the printed text 'zero point three' as if it were the stored number. If I need equality for decimal quantities I use integers, fractions or the decimal module, and if I am comparing computed floats I use a stated tolerance."

Check your spoken answer against five points: it said the literals are rounded on input; it said the addition rounds once more; it said the two sides are different floats (ideally, neighbours); it did not say "floats are random" or "floats are approximate" without saying where the approximation enters; it gave a correct alternative.

### Problem 5 (coding)

Write a function `next_up(x)` that returns the next float above a positive finite float `x` without using `math.nextafter`. Use the fact that for positive floats, the next float has the next bit pattern when the 64 bits are read as a whole number. Refuse inputs that are not positive and finite. Test it against `math.nextafter`, including at a power of two, at the top of a binade, on a subnormal and on the largest subnormal.

**Worked solution.** Why the fact holds. For a positive float the 64 bits, read as a whole number, are `E × 2⁵² + k`. Adding 1 raises `k` by one: the next float in the same binade. If `k` was at its largest value `2⁵² − 1`, adding 1 carries into the exponent field: `E` rises by one and `k` becomes 0, which is the bottom of the next binade, again the next float. The same carry takes the largest subnormal (`E = 0`, `k = 2⁵² − 1`) to the smallest normal (`E = 1`, `k = 0`), and the largest finite float to infinity (`E = 2047`, `k = 0`).

<!-- run:063-25 -->
```python
import math
import struct

def to_integer(x):
    return int.from_bytes(struct.pack(">d", x), "big")

def from_integer(n):
    return struct.unpack(">d", n.to_bytes(8, "big"))[0]

def next_up(x):
    """The next float above a positive finite float x: add one to its bit pattern."""
    if not (x > 0.0 and x < math.inf):
        raise ValueError("next_up here handles positive finite floats only")
    return from_integer(to_integer(x) + 1)

for x in [1.0, 0.1, 1.9999999999999998, 2.0**53, 5e-324, 2.2250738585072009e-308]:
    mine = next_up(x)
    theirs = math.nextafter(x, math.inf)
    print(f"{x!r:>23} -> {mine!r:<23} same as math.nextafter: {mine == theirs}  gap {mine - x!r}")
print("next_up(largest finite):", next_up(1.7976931348623157e308))
try:
    next_up(-1.0)
except ValueError as error:
    print("ValueError:", error)
```
<!-- out:063-25 -->
```text
                    1.0 -> 1.0000000000000002      same as math.nextafter: True  gap 2.220446049250313e-16
                    0.1 -> 0.10000000000000002     same as math.nextafter: True  gap 1.3877787807814457e-17
     1.9999999999999998 -> 2.0                     same as math.nextafter: True  gap 2.220446049250313e-16
     9007199254740992.0 -> 9007199254740994.0      same as math.nextafter: True  gap 2.0
                 5e-324 -> 1e-323                  same as math.nextafter: True  gap 5e-324
 2.225073858507201e-308 -> 2.2250738585072014e-308 same as math.nextafter: True  gap 5e-324
next_up(largest finite): inf
ValueError: next_up here handles positive finite floats only
```

- `to_integer(x)` packs the float into 8 bytes and reads them as a whole number; `from_integer(n)` writes a whole number into 8 bytes (`n.to_bytes(8, "big")`) and unpacks them as a float. `struct.unpack` returns a tuple, and `[0]` takes its only element.
- `next_up` first checks the input: `x > 0.0 and x < math.inf` is false for zero, negatives, infinity and NaN (both ordered comparisons here are false for NaN; equality with NaN is false, while `!=` is true). `raise ValueError(...)` stops the function with an error that names the reason.
- The loop compares `next_up(x)` with `math.nextafter(x, math.inf)` on six inputs and prints the gap. All six agree. Read the gaps: `2.22e-16` above `1.0`; `1.39e-17` above `0.1`; `2.22e-16` from the top of the binade `[1, 2)` to `2.0`; `2.0` above `2⁵³`; `5e-324` between subnormals and from the largest subnormal to the smallest normal.
- `next_up` of the largest finite float is `inf`, by the carry described above.
- The call with `-1.0` shows the refusal.

What the tests do not show: that the function is right for every float. The argument about bit patterns does that; the six cases check that the code implements the argument.

### Problem 6 (connects to machine learning)

The Adam optimizer divides a running average `m` of the gradient by the square root of a running average `v` of the squared gradient, plus a small constant: `m / (sqrt(v) + eps)`. The constant `eps` is there so that the denominator is never zero. A common value is `1e-8`. A colleague moves all optimizer state to float16 to save memory. What happens when a parameter's gradients have been zero or tiny so far? Use the limits of float16 from this lesson.

**Worked solution.**

1. The smallest positive float16 is the smallest subnormal, `2⁻²⁴ ≈ 5.96 × 10⁻⁸` (worked out by hand in the part on other formats).
2. `1e-8` is less than half of that (`2.98 × 10⁻⁸`). So `float16(1e-8)` rounds to `0.0`. The guard constant no longer exists.
3. Case `m = 0`, `v = 0` (no gradient yet): the direction is `0/(0 + 0) = 0/0`, which is NaN. The parameter becomes NaN at the first update and stays NaN.
4. Case of a tiny gradient, `m = 10⁻⁵`, `v = 10⁻¹⁰`: `v` is also below half the smallest float16, so it is stored as `0`. `m` is stored as a subnormal near `10⁻⁵`. The direction is `m/(0 + 0)`, a nonzero number divided by zero: infinity.
5. In float32 both cases are fine: `eps` is stored as about `1e-08`; case 3 gives `0/(0 + 1e-8) = 0`; case 4 gives `10⁻⁵/(10⁻⁵ + 10⁻⁸) ≈ 0.999`.
6. Repairs: keep optimizer state in float32 (the usual practice, and the subject of Chapter 40, section 40.4); or, if state must be narrow, choose `eps` well above the format's resolution at the values it guards, for example `1e-4` in float16, and accept that this changes the optimizer's behaviour for small gradients.

<!-- run:063-26 -->
```python
import numpy as np

eps = 1e-8
print("eps stored as float16:", np.float16(eps), " as float32:", np.float32(eps))
print("smallest positive float16:", float(np.finfo(np.float16).smallest_subnormal))

def adam_direction(m, v, eps, kind):
    """The direction m / (sqrt(v) + eps) with every quantity stored in the given format."""
    m, v, eps = kind(m), kind(v), kind(eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        return m / (np.sqrt(v) + eps)

for kind in [np.float16, np.float32]:
    print(kind.__name__)
    print("  zero gradient so far (m = 0, v = 0):", adam_direction(0.0, 0.0, eps, kind))
    print("  tiny gradient (m = 1e-5, v = 1e-10):", adam_direction(1e-5, 1e-10, eps, kind))
print("float16 with eps = 1e-4               :", adam_direction(0.0, 0.0, 1e-4, np.float16))
print("float16(1e-10), the stored v          :", np.float16(1e-10))
```
<!-- out:063-26 -->
```text
eps stored as float16: 0.0  as float32: 1e-08
smallest positive float16: 5.960464477539063e-08
float16
  zero gradient so far (m = 0, v = 0): nan
  tiny gradient (m = 1e-5, v = 1e-10): inf
float32
  zero gradient so far (m = 0, v = 0): 0.0
  tiny gradient (m = 1e-5, v = 1e-10): 0.999001
float16 with eps = 1e-4               : 0.0
float16(1e-10), the stored v          : 0.0
```

The output confirms each step: `eps stored as float16: 0.0`; in float16 the two cases give `nan` and `inf`; in float32 they give `0.0` and `0.999001`; float16 with `eps = 1e-4` gives `0.0` for the first case. The function `adam_direction` converts each quantity with `kind(...)` before computing, and `np.errstate(divide="ignore", invalid="ignore")` silences NumPy's warnings for the divisions by zero so that only the values are printed. The lesson to carry: a constant in a formula has a format too. The main tutorial's Transformer uses `eps=1e-9` ([code/transformer.py](../../../code/transformer.py), line 327) with float32 state, where `1e-9` is far above the smallest float32 value (about `1.4e-45`).

### Problem 7 (hard: thresholds from the format)

(a) Prove that `16,777,217` is the smallest positive whole number that float32 cannot store. (b) A float32 weight has the value `1.0`. Store the positive update magnitude `d` in float32 and perform the addition or subtraction in float32, with nearest rounding and ties to even. What is the smallest `d` that raises the weight when added? What is the smallest `d` that lowers it when subtracted? (c) Give the threshold for raising a weight in `[1, 2)` in each of binary64, float32, float16 and bfloat16.

**Worked solution.**

(a)

1. float32 has `p = 24` significant bits. A positive whole number `n` is a float32 exactly when its binary numeral, from its first `1` to its last `1`, spans at most 24 bits (and its size is within range, which is no restriction here).
2. Every whole number from 1 to `2²⁴ − 1` has at most 24 binary digits in total, so it fits. `2²⁴` itself is a single `1` followed by zeros: one significant bit. It fits.
3. `2²⁴ + 1 = 16,777,217` is, in binary, a `1`, then 23 zeros, then a `1`: its first and last ones span 25 bits. It does not fit.
4. So every positive whole number up to `16,777,216` is a float32 and `16,777,217` is not: it is the smallest that fails. (`2²⁴ = 16,777,216`.)

Check by the gap rule: at `2²⁴`, `e = 24` and the gap is `2^(24−23) = 2`, so the next float32 after `16,777,216` is `16,777,218`.

(b)

1. Above `1.0` the float32 gap is `2⁻²³`. To leave `1.0` upward, the exact sum `1 + d` must pass the midpoint to the next float. Thus `d > 2⁻²⁴`, half the upward gap; larger updates can move farther than one neighbour. Exactly `2⁻²⁴` is a tie between `1` (even) and `1 + 2⁻²³` (odd) and goes to `1`.
2. So the threshold for raising is: `d > 2⁻²⁴ ≈ 5.96 × 10⁻⁸`.
3. Below `1.0` the gap is `2⁻²⁴`, half as large. An update that subtracts `d` lowers the weight if `d` is above half of that, `2⁻²⁵ ≈ 2.98 × 10⁻⁸` (and a subtraction of exactly `2⁻²⁴` lands on the neighbouring float exactly).
4. At the downward half-gap `d = 2⁻²⁵`, the exact difference is also a tie and rounds back to `1.0`, whose retained last bit is even.
5. Over real update magnitudes, neither strict inequality has a smallest solution: between its threshold `h` and any proposed `d > h` lies the smaller valid `(h + d)/2`. Our question instead specifies float32 updates, so take the next float32 above each half-gap.
6. At `2⁻²⁴`, float32's own gap is `2^(−24−23) = 2⁻⁴⁷`. The smallest raising update is therefore `2⁻²⁴ + 2⁻⁴⁷ ≈ 5.960465188081798 × 10⁻⁸`. It gives weight `1 + 2⁻²³`.
7. At `2⁻²⁵`, that gap is `2^(−25−23) = 2⁻⁴⁸`. The smallest lowering magnitude is `2⁻²⁵ + 2⁻⁴⁸ ≈ 2.980232594040899 × 10⁻⁸`. Subtracting it gives weight `1 − 2⁻²⁴`.
8. Both the threshold and its successor are twice as large upward as downward: a consequence of standing on a power of two.

(c) For an upward update of a stored weight in `[1, 2)`, the gap is `2^(1−p)` and the threshold is half of it, `2^(−p)`, the unit roundoff: binary64 `2⁻⁵³ ≈ 1.11 × 10⁻¹⁶`; float32 `2⁻²⁴ ≈ 5.96 × 10⁻⁸`; float16 `2⁻¹¹ ≈ 4.88 × 10⁻⁴`; bfloat16 `2⁻⁸ ≈ 3.91 × 10⁻³`. For a positive normal weight in another binade, the upward half-gap is `u × 2ᵉ`, with `2ᵉ` the binade's start. This is an absolute threshold; dividing by the weight gives a relative threshold between `u/2` and `u`. Use the gap in the update direction for a negative weight or a decrease, and exclude an infinite neighbour. A decrease from a power of two can have half the upward threshold, as in (b). Equality with half a gap is a tie and can move or stay. In bfloat16 these relative half-gaps are about 0.2 to 0.4 percent for normal weights; the subnormal range has fixed absolute spacing.

<!-- run:063-27 -->
```python
import numpy as np

print("float32(16777216) + 1 :", np.float32(16777216) + np.float32(1))
print("float32(16777217)     :", np.float32(16777217))
print("float32(16777218)     :", np.float32(16777218))
count = np.float32(0)
for _ in range(5):
    count = np.float32(16777214) if count == 0 else count + np.float32(1)
    print("counting in float32   :", count)

w = np.float32(1.0)
half_gap = np.float32(2.0**-24)                   # half the float32 gap above 1.0
print("1 - 2**-24 == 1       :", w - half_gap == w, "(the gap below 1.0 is 2**-24, so this step lands on a float)")
print("1 + 2**-24 == 1       :", w + half_gap == w, "(a tie above 1.0, rounded to the even neighbour, 1.0)")
print("1 + 1.5 * 2**-24 == 1 :", w + np.float32(1.5 * 2.0**-24) == w)
down_half = np.float32(2.0**-25)
up_min = np.nextafter(half_gap, np.float32(np.inf))
down_min = np.nextafter(down_half, np.float32(np.inf))
print("1 - 2**-25 == 1       :", w - down_half == w)
print("smallest float32 upward update:", float(up_min), "weight:", float(w + up_min))
print("smallest float32 downward size:", float(down_min), "weight:", float(w - down_min))
for name, sig_bits in [("float64", 53), ("float32", 24), ("float16", 11), ("bfloat16", 8)]:
    print(f"{name:<9} absolute upward update < 2**-{sig_bits} (about {2.0**-sig_bits:.3g}) is absorbed for w in [1, 2)")
```
<!-- out:063-27 -->
```text
float32(16777216) + 1 : 1.6777216e+07
float32(16777217)     : 1.6777216e+07
float32(16777218)     : 1.6777218e+07
counting in float32   : 1.6777214e+07
counting in float32   : 1.6777215e+07
counting in float32   : 1.6777216e+07
counting in float32   : 1.6777216e+07
counting in float32   : 1.6777216e+07
1 - 2**-24 == 1       : False (the gap below 1.0 is 2**-24, so this step lands on a float)
1 + 2**-24 == 1       : True (a tie above 1.0, rounded to the even neighbour, 1.0)
1 + 1.5 * 2**-24 == 1 : False
1 - 2**-25 == 1       : True
smallest float32 upward update: 5.960465188081798e-08 weight: 1.0000001192092896
smallest float32 downward size: 2.980232594040899e-08 weight: 0.9999999403953552
float64   absolute upward update < 2**-53 (about 1.11e-16) is absorbed for w in [1, 2)
float32   absolute upward update < 2**-24 (about 5.96e-08) is absorbed for w in [1, 2)
float16   absolute upward update < 2**-11 (about 0.000488) is absorbed for w in [1, 2)
bfloat16  absolute upward update < 2**-8 (about 0.00391) is absorbed for w in [1, 2)

```

The first three lines confirm (a): `16777216 + 1` stays `1.6777216e+07`, the literal `16777217` is stored as `1.6777216e+07`, and `16777218` is stored. The counting loop starts at `16,777,214` and adds one four times: it reaches `1.6777216e+07` and stays there. The conditional expression `A if condition else B` gives the start value on the first pass and adds one on later passes. The next three lines confirm (b): subtracting `2⁻²⁴` changes the weight; adding `2⁻²⁴` does not (the tie); adding `1.5 × 2⁻²⁴` does. `np.nextafter` then takes the float32 successor of each half-gap; both arguments are float32 so the update stays in that format. The next three lines check the downward tie and print the two smallest update magnitudes and the resulting weights. The last four lines print the thresholds of (c).

What this means for training: with learning rate `η` and gradient `g`, the signed update is `d = −ηg`. If the magnitude of the stored `d` is strictly below half the gap from `w` to its finite neighbour in the direction of `d`, nearest rounding of `w + d` returns `w`. Repeating that same stored update in that format still changes nothing (failure one). At a tie, the even-neighbour rule decides. For example, with bfloat16 `w = 1.9375`, the upward half-gap is `0.00390625`. An exact update `0.005` is below `u|w| = 0.007568359375` but rounds the new weight upward to `1.9453125`; `u|w|` is therefore not a general absorption cutoff. This is why the weights that are *updated* are kept in float32 while the copies used for fast arithmetic can be 16-bit.

## Notebook

The companion notebook is [pq063_floating_point_rounding_and_error.ipynb](../../../notebooks/prereq_steps/pq063_floating_point_rounding_and_error.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the float to take apart, the number of fraction bits of the toy format, the magnitudes at which the gap is measured, the small number that is absorbed, the `x` of the cancellation example, the scores of the log-sum-exp example, and the addend and length of the long sum. The notebook draws this lesson's figures live from your settings, adds a plot of the gap against magnitude that you can change, and ends with five "Try it" exercises with worked answers that run. It uses the standard library, NumPy and Matplotlib only; the bfloat16 cell rounds float32 bit patterns by hand so that `torch` is not needed. Its source of truth is the paired file `notebooks/prereq_steps/pq063_floating_point_rounding_and_error.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The IEEE 754 standard itself is sold by the IEEE and was not opened; statements about the standard are taken from the documentation and articles below, which describe it.

**Primary sources**

1. Python Software Foundation, "sys — System-specific parameters and functions: `sys.float_info`", Python 3.13 documentation, <https://docs.python.org/3.13/library/sys.html#sys.float_info>, accessed 2026-12-08. Defines `epsilon` as the "difference between 1.0 and the least value greater than 1.0 that is representable as a float", `mant_dig`, `min` ("the minimum representable positive normalized float"), `min_exp` ("the minimum integer e such that `radix**(e-1)` is a normalized float"), `max_exp`, `radix` and `rounds` (1: "to nearest"). Used in the step-by-step part of "State the observed environment and the mathematical model separately" (snippet 063-02).
2. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. States that "most decimal fractions cannot be represented exactly as binary fractions"; that for 1/10 "the binary fraction is `3602879701896397 / 2 ** 55`"; the 55-digit decimal expansion of the stored value; that Python is "able to choose the shortest of these and simply display `0.1`"; and that "IEEE 754 binary64 values contain 53 bits of precision". Used in the step-by-step part of "A displayed decimal is not the stored rational number".
3. Python Software Foundation, "math — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. Source for `math.ulp` ("the value of the least significant bit of the float x", with the cases for zero and for the largest float), `math.nextafter` (and "Changed in version 3.12: Added the steps argument"), `math.fsum` ("avoids loss of precision by tracking multiple intermediate partial sums", and the note on double rounding), `math.log1p` ("accurate for x near zero"), `math.expm1`, `math.frexp`, `math.isclose` (defaults `rel_tol=1e-09`, `abs_tol=0.0`), and the statement that the implementation raises `OverflowError` "for results that overflow (for example, `exp(1000.0)`)" and `ValueError` for `log(0.0)`. Used in the parts on neighbours, cancellation, overflow and summation.
4. Python Software Foundation, "Built-in Functions: `sum`", Python 3.13 documentation, <https://docs.python.org/3.13/library/functions.html#sum>, accessed 2026-12-08. "Changed in version 3.12: Summation of floats switched to an algorithm that gives higher accuracy and better commutativity on most builds." Used in "Summation algorithms need their own contracts".
5. Python Software Foundation, "struct — Interpret bytes as packed binary data", Python 3.13 documentation, <https://docs.python.org/3.13/library/struct.html>, accessed 2026-12-08. States that for the `'f'`, `'d'` and `'e'` codes "the packed representation uses the IEEE 754 binary32, binary64 or binary16 format ... regardless of the floating-point format used by the platform", and that `>` is big-endian. Used in snippets 063-03, 063-06, 063-13, 063-23 and 063-25.
6. Python Software Foundation, "Built-in Types", Python 3.13 documentation, <https://docs.python.org/3.13/library/stdtypes.html>, accessed 2026-12-08. Source for `float.hex()` and its format `[sign] ['0x'] integer ['.' fraction] ['p' exponent]`, `float.as_integer_ratio()` ("a pair of integers whose ratio is exactly equal to the original float"), `int.from_bytes`, `int.to_bytes`, and "Integers have unlimited precision". Used wherever a float is taken apart.
7. Python Software Foundation, "fractions — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that a `Fraction` built from a `float` has "exactly the same value", and that `Fraction(1.1)` is therefore not `Fraction(11, 10)`. Used in every snippet that reads the exact value of a float.
8. Python Software Foundation, "decimal — Decimal fixed-point and floating-point arithmetic", Python 3.13 documentation, <https://docs.python.org/3.13/library/decimal.html>, accessed 2026-12-08. States that a float given to `Decimal` "is losslessly converted to its exact decimal equivalent", that the precision is user alterable ("defaulting to 28 places"), and that `sqrt` returns "the square root of the argument to full precision". Used in snippets 063-07 and 063-14 and in the cancellation figure.
9. NumPy Developers, "`numpy.finfo`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.finfo.html>, accessed 2026-12-08. Defines `eps` ("for 64-bit binary floats in the IEEE-754 standard, `eps = 2**-52`"), `nmant`, `tiny`/`smallest_normal`, `smallest_subnormal` and `max`. Used in snippet 063-12.
10. NumPy Developers, "`numpy.sum`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.sum.html>, accessed 2026-12-08. States that "often numpy will use a numerically better approach (partial pairwise summation)", that "the exact precision may vary depending on other parameters", and that for many low-precision numbers "it can be advisable to use dtype=np.float64". Used in snippet 063-20 and in the part on contracts.
11. NumPy Developers, "`numpy.cumsum`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html>, accessed 2026-12-08. States that "`cumsum(a)[-1]` may not be equal to `sum(a)` for floating-point values since `sum` may use a pairwise summation routine". Used in snippets 063-20 and 063-22.
12. NumPy Developers, "`numpy.spacing`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.spacing.html>, accessed 2026-12-08. "Return the distance between x and the nearest adjacent number." Used in snippets 063-10, 063-12 and 063-22.
13. PyTorch Contributors, "Tensor Attributes: `torch.dtype`", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/tensor_attributes.html>, accessed 2026-12-08. Table rows: `torch.float16` "16-bit floating point, as defined in https://en.wikipedia.org/wiki/IEEE_754, S-E-M 1-5-10" and `torch.bfloat16` "16-bit floating point, sometimes referred to as Brain floating point, S-E-M 1-8-7". Used in the part on float32, float16 and bfloat16 (snippet 063-13).

14. Takeshi Ogita, Siegfried M. Rump and Shin'ichi Oishi, "Accurate Sum and Dot Product", *SIAM Journal on Scientific Computing* 26(6), 1955–1988, 2005, <https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf>, accessed 2026-12-08. Algorithm 1.1 gives FastTwoSum and its exact residual for inputs ordered by magnitude under binary nearest rounding. Used to explain the recovery step of compensated summation.

15. NumPy Developers, "`numpy.nextafter`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.nextafter.html>, accessed 2026-12-08. "Return the next floating-point value after x1 towards x2, element-wise." Used in Problem 7 to find the smallest float32 updates above the strict half-gap thresholds.

**Secondary sources to expand with**

- David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic", *Computing Surveys*, March 1991, reprinted at <https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html>: the standard long introduction. It separates catastrophic from benign cancellation ("Catastrophic cancellation occurs when the operands are subject to rounding errors"), explains rounding to even, and treats gradual underflow. Note that it uses the name "machine epsilon" for a bound on relative error, the quantity this lesson calls `u`.
- Nicholas J. Higham, *Accuracy and Stability of Numerical Algorithms*, second edition, SIAM, 2002; the author's page is <https://nhigham.com/accuracy-and-stability-of-numerical-algorithms/>: the reference text for the `fl(z) = z(1 + δ)` model, the `γ` notation and the analysis of summation used in this lesson.
- Wikipedia, "Double-precision floating-point format", <https://en.wikipedia.org/wiki/Double-precision_floating-point_format>: the bit layout ("Sign bit: 1 bit", "Exponent: 11 bits", "Significand precision: 53 bits (52 explicitly stored)"), the reserved exponents `0x000` and `0x7ff`, and the range of exactly representable integers.
- Wikipedia, "IEEE 754", <https://en.wikipedia.org/wiki/IEEE_754>: the history of the standard (first version 1985, current version IEEE 754-2019), the rounding rules ("Round to nearest, ties to even" as the default for binary floating point), the five exceptions, and the table of formats with significand digits 11, 24 and 53 for binary16, binary32 and binary64.
- Wikipedia, "Kahan summation algorithm", <https://en.wikipedia.org/wiki/Kahan_summation_algorithm>: compensated summation, Neumaier's variant (which "also covers the case when the next term to be added is larger in absolute value than the running sum"), and the statement that CPython "uses the Neumaier summation in the builtin `sum()` function starting with CPython 3.12". The Python documentation itself does not name the algorithm, so this lesson treats that statement as a secondary report.
- SciPy Developers, "`scipy.special.logsumexp`", SciPy v1.18.0 Manual, <https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html>: a library implementation of the log-sum-exp of this lesson ("Compute the log of the sum of exponentials of input elements"). SciPy is not used by this lesson's code.

**Unverified**

- Chapter numbers inside Higham's book (the chapters on floating-point arithmetic and on summation) were not confirmed from an opened page; only the title, author, edition, publisher and year were.
- That CPython's `sum` is Neumaier's method is reported by the Wikipedia article above and was not checked against the CPython source. The lesson's text relies only on the official sentence "an algorithm that gives higher accuracy".
- The lesson's original text names CPython 3.14.8 on another host and links the Python 3.14 documentation; those links were left as they are. The added text was run on Python 3.13.5 and cites the 3.13 pages. The two code blocks of the original "Translation practice" section print the same lines on 3.13.5.

[Previous lesson](062_broadcasting_reductions_and_matrix_derivatives.md) · [Course map](../../COURSE_MAP.md)
