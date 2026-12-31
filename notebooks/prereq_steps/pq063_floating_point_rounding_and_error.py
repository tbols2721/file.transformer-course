# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Prereq 063 workbench: floating point, rounding and error
#
# Companion to [lesson 063](../../prereq/lessons/07_scientific_python/063_floating_point_rounding_and_error.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the float to take apart, the size of the toy format, the magnitudes where the gap is measured, the small number that is absorbed, the `x` of the cancellation example, the scores of the log-sum-exp example, and the addend and length of the long sum. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy and Matplotlib. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `struct` turns a float into its bytes. `Fraction` and `Decimal` read the exact value of a float. The lesson's figures are drawn by `code/prereq_steps/figures/f063.py`; the cell loads that file by its path so that the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "import struct" makes the module `struct` available; "from fractions import Fraction" makes the name `Fraction` available.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import math
import shutil
import struct
import sys
import tempfile
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f063.py"
spec = importlib.util.spec_from_file_location("f063", script)
f063 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f063)

TMP = Path(tempfile.mkdtemp(prefix="pq063_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f063)
             if name.startswith("_") and not name.startswith("__") and callable(getattr(f063, name))
             and name != "_bits"))

# %% [markdown]
# **What to notice.** Seven figure functions. `show(f063._bit_fields, values=(1.0, 0.1))` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: write a number in base two
#
# The cell converts a nonnegative exact fraction to a binary numeral the way the lesson does by hand: the whole part by repeated division by two, the part after the point by repeated doubling.
#
# **Say it aloud:** "six point two five is one one zero point zero one, base two: one four, one two, no ones, no halves, one quarter."
#
# **Predict first:** which of `25/4`, `5/8` and `1/10` have a binary numeral that ends? What decides it?

# %%
def binary_digits(value, places):
    whole = int(value)
    rest = value - whole
    left = ""
    while whole > 0:
        left = str(whole % 2) + left
        whole = whole // 2
    right = ""
    for _ in range(places):
        rest = rest * 2
        digit = int(rest)
        right = right + str(digit)
        rest = rest - digit
        if rest == 0:
            break
    return (left or "0") + "." + right, rest


numbers = [Fraction(25, 4), Fraction(5, 8), Fraction(1, 10)]   # <- edit me: any positive fractions
for value in numbers:
    digits, left_over = binary_digits(value, 20)
    print(f"{str(value):>5} = {digits} (base two), left over {left_over}")

# %% [markdown]
# **What to notice.** `25/4` and `5/8` end with `left over 0`: their denominators are powers of two. `1/10` does not end: after twenty bits something is still left over, and the bits `0011` repeat. A fraction in lowest terms has a finite binary numeral only when its denominator is a power of two.

# %% [markdown]
# ## Step 2: take a float apart
#
# The cell packs a float into its 8 bytes, reads the 64 bits, and splits them into the sign bit, the 11 exponent bits and the 52 fraction bits. Then it rebuilds the value from the formula `(-1)^s (1 + k/2^52) 2^e` in exact arithmetic and draws the bits.
#
# **Say it aloud:** "the value is minus one to the s, times one plus k over two to the fifty-two, times two to the e, where e is the stored exponent minus ten twenty-three."
#
# **Predict first:** for `x = 0.1`, is the true exponent `e` positive or negative? Between which two powers of two does one tenth lie?

# %%
def take_apart(x):
    bits = format(int.from_bytes(struct.pack(">d", x), "big"), "064b")
    s, E, k = int(bits[0], 2), int(bits[1:12], 2), int(bits[12:], 2)
    return bits, s, E, k


x = 0.1   # <- edit me: any normal float, for example 1.0, 1.5, -6.0, 0.3, 1e16
bits, s, E, k = take_apart(x)
e = E - 1023
rebuilt = (-1) ** s * (1 + Fraction(k, 2**52)) * Fraction(2) ** e
print("sign     :", bits[0])
print("exponent :", bits[1:12], " E =", E, " e =", e)
print("fraction :", bits[12:])
print("k        :", k)
print("rebuilt  :", rebuilt)
print("equals the stored float:", rebuilt == Fraction(x), "  hex:", x.hex())
show(f063._bit_fields, values=(1.0, x))

# %% [markdown]
# **What to notice.** For `0.1`: `E = 1019`, so `e = -4`, and one tenth lies between `1/16` and `1/8`. The fraction bits repeat `1001` and end in `1010`: the last group was rounded up. The rebuilt value is `3602879701896397/36028797018963968`, not `1/10`. In the picture the top row is `1.0` for comparison: ten exponent bits set, all fraction bits clear.

# %% [markdown]
# ## Step 3: the number you typed, the number stored, the text printed
#
# The cell shows the exact stored value of a float three ways, its distance from the fraction you intended, and the distances of its two neighbours. `math.ulp(x)`, said "math dot ulp of x", means unit in the last place. For positive finite `x` below the maximum it gives the upward gap; at the maximum it gives the downward gap; at zero it gives the smallest positive subnormal. For negative `x` it equals `math.ulp(-x)`.
#
# **Say it aloud:** "the text zero point one is converted to the nearest float, which is slightly more than one tenth."
#
# **Predict first:** is the stored `0.1` above or below one tenth? Is the stored `0.3` above or below three tenths?

# %%
typed = "0.3"   # <- edit me: a decimal text such as "0.1", "0.3", "0.7", "2.675"
stored_float = float(typed)
intended = Fraction(typed)            # Fraction of a text is the exact decimal you typed
stored = Fraction(stored_float)       # Fraction of a float is the exact stored value
print("printed by default :", repr(stored_float))
print("all stored digits  :", Decimal(stored_float))
print("stored - intended  :", stored - intended)
gap = Fraction(math.ulp(stored_float))
print("error in gaps      :", float((stored - intended) / gap))
below = Fraction(math.nextafter(stored_float, -math.inf))
above = Fraction(math.nextafter(stored_float, math.inf))
print("neighbour below is", float(abs(below - intended) / gap), "gaps away; neighbour above is",
      float(abs(above - intended) / gap), "gaps away")

# %% [markdown]
# **What to notice.** The stored `0.3` is *below* three tenths (the difference is negative), by 0.2 of a gap; the stored `0.1` is *above* one tenth, by 0.4 of a gap. The error is never more than half a gap, and both neighbours are farther away than the stored float. That is "round to nearest".

# %% [markdown]
# ## Step 4: the gap between floats in a toy format
#
# The cell draws every positive value of a toy float format `(1 + k/2^b) x 2^e` for `e` from -1 to 2, where `b` is the number of fraction bits.
#
# **Say it aloud:** "inside one binade the values are equally spaced; at each power of two the gap doubles."
#
# **Predict first:** with 2 fraction bits there are 4 values between 1 and 2. How many are there between 4 and 8? With 3 fraction bits?

# %%
fraction_bits = 2   # <- edit me: 1, 2 or 3
show(f063._toy_number_line, fraction_bits=fraction_bits)
for e in range(-1, 3):
    values = [(1 + Fraction(k, 2**fraction_bits)) * Fraction(2) ** e for k in range(2**fraction_bits)]
    print(f"e = {e:>2}:", "  ".join(str(v) for v in values), "  gap", values[1] - values[0] if len(values) > 1 else "-")

# %% [markdown]
# **What to notice.** Every binade holds the same number of values, `2^b`. A wider binade spreads the same count over more room, so the gap is `2^(e - b)`. binary64 is the same picture with `b = 52`.

# %% [markdown]
# ## Step 5: the gap in binary64, measured and plotted
#
# The cell computes the gap `2^(e-52)` at several magnitudes, compares it with `math.ulp`, and then plots the gap against magnitude for formats with different numbers of significant bits.
#
# **Say it aloud:** "the gap at x is two to the e minus fifty-two, where two to the e is the power of two at or below x."
#
# **Predict first:** what is the gap at `1e6`? At what magnitude does the gap of binary64 reach 1?

# %%
magnitudes = [1.0, 8.0, 1e6, 2.0**52, 2.0**53, 1e16, 1e-5]   # <- edit me
for value in magnitudes:
    m, exponent = math.frexp(value)
    e = exponent - 1
    print(f"x = {value:<22} e = {e:>4}  2**(e-52) = {2.0 ** (e - 52):<24} math.ulp = {math.ulp(value)}")

significant_bits = [53, 24, 11, 8]   # <- edit me: binary64, float32, float16, bfloat16; try your own, e.g. 4
styles = ["-", "--", "-.", ":"]
fig, ax = plt.subplots(figsize=(9, 5))
for p, style in zip(significant_bits, styles * 3):
    xs, ys = [], []
    for e in range(-10, 41):
        xs += [2.0**e, 2.0 ** (e + 1)]
        ys += [2.0 ** (e - (p - 1))] * 2
    ax.plot(xs, ys, linestyle=style, linewidth=2, label=f"{p} significant bits")
ax.axhline(1.0, color="grey", linewidth=1)
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)
ax.set_xlabel("magnitude of x (log scale, base 2)")
ax.set_ylabel("gap to the next float (log scale, base 2)")
ax.set_title("Gap against magnitude: a staircase that doubles at each power of two")
ax.legend()
ax.grid(True, alpha=0.3)
plt.show()

# %% [markdown]
# **What to notice.** At `1e6` the gap is `2^(19-52)`, about `1.16e-10`. The gap reaches 1 at `2^52` and 2 at `2^53`, so `2^53 + 1` is not a float. In the plot every format is the same staircase; fewer significant bits lift it. Where a staircase crosses the grey line (gap 1), that format stops being able to count.

# %% [markdown]
# ## Step 6: round to nearest, ties to even
#
# The cell adds small multiples of `u = 2^-53` to `1.0` and shows which float comes back, then draws the lesson's picture of the rule.
#
# **Say it aloud:** "an exact midpoint goes to the neighbour whose last fraction bit is zero."
#
# **Predict first:** `1 + u` is exactly halfway between `1` and `1 + 2u`. Which one is returned? And for `1 + 3u`, halfway between `1 + 2u` and `1 + 4u`?

# %%
u = 2.0**-53
multiples = [1, 2, 3, 5, 1.5, 2.5]   # <- edit me: how many u to add to 1.0
for multiple in multiples:
    exact = Fraction(1) + Fraction(multiple) * Fraction(u)
    nearest = float(exact)             # converting an exact fraction to a float rounds it to the nearest float
    landed = (Fraction(nearest) - 1) / Fraction(u)
    print(f"exact 1 + {multiple}u  ->  1 + {landed}u")
show(f063._ties_to_even)

# %% [markdown]
# **What to notice.** `1 + u` returns `1` (tie, down to the even neighbour). `1 + 3u` returns `1 + 4u` (tie, up to the even neighbour). `1 + 5u` returns `1 + 4u`. `1 + 1.5u` and `1 + 2.5u` are not ties and go to the nearer float, `1 + 2u`. Successive midpoints on an equally spaced grid alternate down and up. A program may repeatedly encounter the same midpoint, so ties to even does not guarantee balanced errors.

# %% [markdown]
# ## Step 7: failure one, absorption
#
# The cell adds a small number to a large one, many times, and compares with adding the small numbers together first. This example uses a positive `big` and positive `small`: `math.ulp(big)` is the upward gap here. For other signs or directions, inspect the relevant neighbour. With finite inputs in the same format, `small != 0 and big + small == big` directly checks whether the update is absorbed.
#
# **Say it aloud:** "if the increment's magnitude is under half the gap in its direction, the sum rounds back to the starting value; at half the gap, the tie rule decides."
#
# **Predict first:** the gap at `1e16` is 2. What is `1e16 + 1.0`? What is `1e16 + 1.5`?

# %%
big = 1e16      # <- edit me
small = 1.0     # <- edit me: try 1.0, 1.5, 0.9, 3.0
times = 1000
print("gap at big          :", math.ulp(big), " half the gap:", math.ulp(big) / 2)
total = big
for _ in range(times):
    total = total + small
print("big + small, repeated:", total - big)
print("small summed first   :", (big + times * small) - big)
print("what you intended    :", times * small)

# %% [markdown]
# **What to notice.** With `small = 1.0` (exactly half the gap, a tie that goes back to `1e16`) a thousand additions change nothing. With `small = 1.5` each addition moves the total by a full gap, 2.0: more than you added. Only adding the small numbers together first gives what you intended. The order of additions matters.

# %% [markdown]
# ## Step 8: the same design with fewer bits
#
# The cell prints the limits of float16, float32 and float64 with NumPy, and rounds a float32 to bfloat16 by hand: keep the top 16 of its 32 bits, rounding to nearest with ties to even.
#
# **Say it aloud:** "float sixteen has eleven significant bits and a small range; b-float sixteen has eight significant bits and float thirty-two's normal exponent range, but a slightly smaller maximum and a larger smallest subnormal."
#
# **Predict first:** which of `0.1`, `6.5`, `1.003` and `70000` survive unchanged in bfloat16? In float16?

# %%
for kind in [np.float16, np.float32, np.float64]:
    info = np.finfo(kind)
    print(f"{kind.__name__:<8} significant bits {info.nmant + 1:>2}  gap above 1 {float(info.eps):<10.4g} "
          f"largest {float(info.max):.6g}")


def to_bfloat16(value):
    """Round a number to bfloat16: the top 16 bits of its float32 pattern, nearest, ties to even."""
    n = int(np.float32(value).view(np.uint32))
    kept, dropped = n >> 16, n & 0xFFFF
    if dropped > 0x8000 or (dropped == 0x8000 and kept % 2 == 1):
        kept += 1
    return float(np.uint32(kept << 16).view(np.float32)), format(kept, "016b")


test_values = [0.1, 6.5, 1.003, 70000.0]   # <- edit me
for value in test_values:
    as_bf16, pattern = to_bfloat16(value)
    with np.errstate(over="ignore"):
        as_f16 = float(np.float16(value))
    print(f"{value:<8} bfloat16 {as_bf16:<14} bits {pattern[0]} {pattern[1:9]} {pattern[9:]}   float16 {as_f16}")

# %% [markdown]
# **What to notice.** Only `6.5` survives in both: its normalized binary form `1.101 x 2^2` needs three fraction-bit positions, including the zero. `0.1` becomes `0.10009765625` in bfloat16 (0.1 percent off) and `0.0999755859375` in float16. `1.003` becomes exactly `1.0` in bfloat16, whose gap above 1 is `1/128`. `70000` overflows to `inf` in float16 (largest value 65504) and becomes `70144.0` in bfloat16. Range and resolution are separate limits.

# %% [markdown]
# ## Step 9: failure two, catastrophic cancellation
#
# The cell evaluates `sqrt(1 + x) - 1` directly and in the rationalized form `x / (sqrt(1 + x) + 1)`, against a reference evaluated at 60-digit working precision, and draws the error of both over sixteen powers of ten.
#
# **Say it aloud:** "the same function, two formulas; the direct one subtracts two nearly equal numbers."
#
# **Predict first:** for `x = 1e-12`, about how many correct significant digits does the direct formula keep? (The gap near 1 is about `2.2e-16`.)

# %%
x = 1e-12   # <- edit me: try 1e-4, 1e-8, 1e-15, 1e-17
getcontext().prec = 60
reference = (Decimal(1) + Decimal(x)).sqrt() - Decimal(1)
direct = math.sqrt(1.0 + x) - 1.0
rationalized = x / (math.sqrt(1.0 + x) + 1.0)
print("direct       :", repr(direct), " relative error", float(abs(Decimal(direct) - reference) / reference))
print("rationalized :", repr(rationalized), " relative error", float(abs(Decimal(rationalized) - reference) / reference))
print("what 1 + x kept of x:", float((Fraction(1.0 + x) - 1) / Fraction(x)), "times x")
show(f063._cancellation)

# %% [markdown]
# **What to notice.** The reference also loses digits to cancellation: at `x = 1e-18`, about 42 significant digits remain from the 60-digit working precision. At `x = 1e-12` the direct formula has a relative error near `9e-5`: about four correct digits out of sixteen. The third line shows why: the float `1 + x` holds, in place of `x`, a number that is `x` times about `1.00009`. The subtraction is exact; it exposes that earlier rounding. In the picture the direct error grows irregularly until it reaches 1 and stays there as the computed result becomes zero, while the rationalized formula stays near the unit roundoff or below. At `x = 2^-52`, `1 + x` is still greater than one, but its square root rounds to one: `(1 + 2^-53)^2 > 1 + 2^-52` puts the exact square root below the midpoint. The direct result is zero, and the rationalized result is `x/2`, whose relative error is at most `x/4`.

# %% [markdown]
# ## Step 10: failure three, overflow in exp, and log-sum-exp
#
# The cell computes the log of a sum of exponentials naively and with the shift by the maximum, and the softmax both ways.
#
# **Say it aloud:** "log-sum-exp of z equals m plus the log of the sum of e to the quantity z minus m, where m is the largest z."
#
# **Predict first:** `exp(710)` is too large for a float. Is the *answer* `log(exp(1000) + exp(1001) + exp(1002))` too large for a float?

# %%
scores = [1000.0, 1001.0, 1002.0]   # <- edit me: try [1.0, 2.0, 3.0], [-1000.0, -1001.0], [0.0, 800.0]


def logsumexp_naive(values):
    return math.log(sum(math.exp(v) for v in values))


def logsumexp_stable(values):
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


try:
    print("naive  :", logsumexp_naive(scores))
except (OverflowError, ValueError) as error:
    print("naive  :", type(error).__name__, "-", error)
print("stable :", logsumexp_stable(scores))
z = np.array(scores)
shifted = np.exp(z - z.max())
print("stable softmax:", shifted / shifted.sum())
show(f063._exp_overflow)

# %% [markdown]
# **What to notice.** The naive formula fails with `OverflowError` although the answer, about `1002.41`, is an ordinary float. Only the intermediate `exp(1000)` is out of range. After the shift every exponential is between 0 and 1. With `[-1000.0, -1001.0]` the naive formula fails the other way: every `exp` underflows to 0 and `log(0)` is an error.

# %% [markdown]
# ## Step 11: failure four, a long sum drifts
#
# The cell adds one float to a running total `n` times in a loop, and compares with `math.fsum` and with the exact sum of the stored inputs. Then it draws the error against `n`.
#
# **Say it aloud:** "each addition rounds; n additions accumulate; the bound is about n times u times the sum."
#
# **Predict first:** after adding `0.1` ten times, is the total exactly `1.0`? After a million times, in which digit does the total first differ from `100000`?

# %%
addend = 0.1     # <- edit me: try 0.1, 0.25, 1/3
n = 1_000_000    # <- edit me: up to a few million
total = 0.0
for _ in range(n):
    total += addend
exact = n * Fraction(addend)
u_exact = Fraction(1, 2**53)
bound = (n - 1) * u_exact / (1 - (n - 1) * u_exact) * abs(exact)
print("loop total :", repr(total))
print("fsum       :", repr(math.fsum([addend] * n)))
print("loop error :", float(Fraction(total) - exact))
print("fsum error :", float(Fraction(math.fsum([addend] * n)) - exact))
print("bound      :", float(bound))
show(f063._sum_error, addend=addend, largest_power=5)

# %% [markdown]
# **What to notice.** With `addend = 0.1` the loop total is `100000.00000133288`: wrong in the twelfth significant digit, with an error about one eighth of the bound. On these inputs `fsum` agrees with rounding the exact sum once. The documented possible double-rounding exception on some builds still applies. With `addend = 0.25` both errors are exactly zero: every partial sum is a float, so nothing is ever rounded. The error comes from rounding, not from the length of the loop as such.

# %% [markdown]
# ## Step 12: three ways to add a list
#
# The cell adds one list with an explicit loop, with the built-in `sum`, and with `math.fsum`.
#
# **Say it aloud:** "the loop, built-in sum and f-sum are three different algorithms with three different promises."
#
# **Predict first:** the exact sum of `[1e16, 1.0, -1e16]` is 1. What does the loop return?

# %%
values = [1e16, 1.0, -1e16]   # <- edit me: try [2.0**120, 2.0**60, 1.0, -(2.0**120), -(2.0**60)]
total = 0.0
for value in values:
    total += value
print("loop       :", total)
print("built-in   :", sum(values))
print("math.fsum  :", math.fsum(values))
print("exact      :", sum((Fraction(v) for v in values), Fraction(0)))

# %% [markdown]
# **What to notice.** The loop returns `0.0`: the `1.0` was absorbed by `1e16`, and the subtraction then exposed the loss. The built-in `sum` and `math.fsum` return `1.0` here. On the second list the built-in `sum` returns `0.0` and only `fsum` returns `1.0`. Name the summation you used when you report a result.

# %% [markdown]
# ## Try it 1
#
# By hand, find the sign bit, the true exponent `e`, the stored exponent `E` and the first two fraction bits of `0.75`. Then run the cell.

# %%
bits, s, E, k = take_apart(0.75)
print("sign", s, " E", E, " e", E - 1023, " fraction starts", bits[12:16], " hex", (0.75).hex())
assert (s, E - 1023, bits[12:14]) == (0, -1, "10")

# %% [markdown]
# **Worked answer.** `0.75 = 3/4` is `0.11` in base two, which is `1.1 x 2^-1`. So `s = 0`, `e = -1`, `E = 1022`, and the fraction field is `1` followed by zeros: it starts `10`. The hex form `0x1.8000000000000p-1` says the same: `8` is `1000`.

# %% [markdown]
# ## Try it 2
#
# What is the gap between floats at `1e6`? Predict whether `1e6 + 1e-11` equals `1e6`, and whether `1e6 + 1e-10` does.

# %%
gap = math.ulp(1e6)
print("gap at 1e6:", gap, " half:", gap / 2)
print("1e6 + 1e-11 == 1e6:", 1e6 + 1e-11 == 1e6)
print("1e6 + 1e-10 == 1e6:", 1e6 + 1e-10 == 1e6)
assert gap == 2.0**-33

# %% [markdown]
# **Worked answer.** `2^19 = 524288 <= 1e6 < 2^20`, so `e = 19` and the gap is `2^(19-52) = 2^-33`, about `1.16e-10`. Half the gap is about `5.8e-11`. `1e-11` is below half the gap: absorbed, so the first comparison is `True`. `1e-10` is above half the gap: the sum moves up one whole gap, so the second is `False`.

# %% [markdown]
# ## Try it 3
#
# The function `(1 - cos(x)) / x**2` is close to `1/2` for small `x`. Evaluate it at `x = 1e-8` directly. Then repair it with the identity `1 - cos(x) = 2 sin(x/2)**2`.

# %%
x = 1e-8
direct = (1.0 - math.cos(x)) / x**2
repaired = 2.0 * math.sin(x / 2) ** 2 / x**2
print("cos(x) == 1.0:", math.cos(x) == 1.0)
print("direct  :", direct)
print("repaired:", repaired)
assert direct == 0.0 and abs(repaired - 0.5) < 1e-15

# %% [markdown]
# **Worked answer.** The exact cosine of `1e-8` is approximately `1 - 5e-17`, and `5e-17` is less than half the gap below 1 (`5.6e-17`), so the float result is exactly `1.0`. The subtraction then gives `0`, an error of 100 percent. The repaired formula never forms a number near 1: `sin(x/2)` is about `5e-9` with full relative precision, and the result is `0.5`.

# %% [markdown]
# ## Try it 4
#
# Compute `log(exp(-1000) + exp(-1000))` by hand with the shift, then check.

# %%
values = [-1000.0, -1000.0]
answer = logsumexp_stable(values)
print("stable:", answer, "  -1000 + log(2):", -1000.0 + math.log(2.0))
print("exp(-1000):", math.exp(-1000.0))
assert answer == -1000.0 + math.log(2.0)

# %% [markdown]
# **Worked answer.** `m = -1000`. The shifted values are `0, 0`; their exponentials are `1, 1`; the sum is `2`; the result is `-1000 + log 2`, about `-999.3069`. The naive formula would compute `exp(-1000) = 0.0` twice and then `log(0)`, which is an error.

# %% [markdown]
# ## Try it 5
#
# Find, by a loop, the smallest positive whole number `n` for which float16 cannot tell `n` from `n + 1`. Predict it from the number of significant bits (11) first.

# %%
n = 1
while np.float16(n) + np.float16(1) != np.float16(n):
    n = n * 2
print("first power of two where adding 1 does nothing:", n)
print("float16 gap there:", float(np.spacing(np.float16(n))))
assert n == 2**11

# %% [markdown]
# **Worked answer.** float16 has 11 significant bits, so every whole number up to `2^11 = 2048` is stored exactly, and at 2048 the gap becomes 2. `2048 + 1` is a tie between 2048 and 2050 and goes to the even neighbour, 2048. The same rule gives `2^24` for float32 and `2^53` for binary64.

# %% [markdown]
# ## Clean up
#
# The cell removes the temporary folder that held the pictures.
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/07_scientific_python/063_floating_point_rounding_and_error.md) and work its "More practice, fully worked" section on paper.
