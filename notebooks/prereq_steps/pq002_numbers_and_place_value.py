# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Prereq 002 workbench: numbers and place value
#
# Companion to [lesson 002](../../prereq/lessons/01_foundations/002_numbers_and_place_value.md) and its step-by-step layer. The notebook follows the lesson's order: digits and places, comparing, adding with carries, subtracting with regrouping, multiplying with the distributive law, dividing with quotient and remainder, estimating, and the worked example of records in boxes.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell (Shift+Enter). After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value you can change is marked `# <- edit me`. Change it, predict again, rerun.
#
# **Run time:** a few seconds. Standard library, NumPy and Matplotlib only. Nothing is written to disk.

# %% [markdown]
# ## Step 0: load the tools
#
# The cell fetches the libraries and loads the lesson's figure script, `code/prereq_steps/figures/f002.py`.
#
# **Say it aloud:** "import" is "fetch this module so I can use it".
#
# **Predict first:** this cell only loads tools; it prints the names of the drawing functions. How many pictures does the lesson have?

# %%
import importlib.util
import math
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
# %matplotlib inline

script = Path("../../code/prereq_steps/figures/f002.py")
spec = importlib.util.spec_from_file_location("f002", script)
f002 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f002)
print([name for name in dir(f002) if name.startswith("fig_")])

# %% [markdown]
# **What to notice.** Ten drawing functions, one per picture of the lesson. Each takes the numbers of its picture as inputs.

# %% [markdown]
# ## Step 1: take a numeral apart by place
#
# The cell reads the digits of a numeral from right to left. Each digit is multiplied by the value of its place, and the place value is multiplied by ten after every digit.
#
# **Say it aloud:** "nine thousand forty-five is nine thousands, zero hundreds, four tens, five ones".
#
# **Predict first:** write the four contributions for `9045`. What does the digit 0 contribute, and why does it still matter?

# %%
numeral = "9045"      # <- edit me (keep it in quotation marks)

place_value = 1
total = 0
for digit_character in reversed(numeral):
    digit = int(digit_character)
    contribution = digit * place_value
    print("digit", digit, "in the place worth", place_value, "contributes", contribution)
    total = total + contribution
    place_value = place_value * 10
print("sum of the contributions:", total, " equals int(numeral)?", total == int(numeral))

# %% [markdown]
# **What to notice.** The zero contributes 0, but it used one turn of the loop, so the 9 met the place value 1000. Remove the zero (`"945"`) and rerun: the 9 now meets 100.

# %% [markdown]
# ## Step 2: the picture of place value
#
# The cell draws a three-digit number as hundreds squares, tens rods and single squares.
#
# **Say it aloud:** "three hundred forty-seven: three hundreds, four tens, seven ones".
#
# **Predict first:** how many blocks of each kind for 347? For 307?

# %%
number = 347      # <- edit me (100 to 999 draws best; try 307)
fig = f002.fig_place_value(number)

# %% [markdown]
# **What to notice.** The three digits are three counts of blocks. With 307 there are no rods at all, yet the 3 still counts large squares: the zero keeps it in the hundreds place.

# %% [markdown]
# ## Step 3: build a number from the left
#
# The cell reads digits from left to right; at each digit it multiplies the value so far by ten and adds the digit.
#
# **Say it aloud:** "multiply by ten, add the next digit".
#
# **Predict first:** the value so far after each of the four digits of `9045`.

# %%
value_so_far = 0
for digit_character in numeral:
    value_so_far = value_so_far * 10 + int(digit_character)
    print("after reading", digit_character, "the value so far is", value_so_far)

# %% [markdown]
# **What to notice.** Each new digit pushes everything already read one place to the left, which makes it ten times larger. This is the same rule as Step 1, seen from the other end.

# %% [markdown]
# ## Step 4: digits as text are not numbers
#
# The cell applies `+` to strings and to numbers.
#
# **Say it aloud:** "plus between strings joins; plus between numbers adds".
#
# **Predict first:** all four lines.

# %%
print("3" + "7")
print(3 + 7)
print(int("3" + "0" + "7"))
print(int("0307"))

# %% [markdown]
# **What to notice.** `"3" + "7"` is the text `37`; no arithmetic happened. `int` turns text into a number and ignores a leading zero.

# %% [markdown]
# ## Step 5: compare two whole numbers the way you do by hand
#
# The cell compares digit counts, then digits from the left, and stops at the first difference. Then it draws both numbers on a number line.
#
# **Say it aloud:** "three hundred forty-seven is less than three hundred fifty-two".
#
# **Predict first:** at which position will the loop stop? Which number is further left on the line?

# %%
first_number = 347      # <- edit me
second_number = 352     # <- edit me

first = str(first_number)
second = str(second_number)
print("digit counts:", len(first), len(second))
if len(first) != len(second):
    print("different lengths: the numeral with more digits names the larger number")
else:
    for position in range(len(first)):
        print("position", position, "digits", first[position], second[position])
        if first[position] != second[position]:
            print("first difference at position", position)
            break
print("first_number < second_number:", first_number < second_number)

fig = f002.fig_compare(first_number, second_number)

# %% [markdown]
# **What to notice.** For 347 and 352 the loop never looked at the ones digits: the leftmost differing place decides. If the lengths match and every corresponding digit matches, the loop reaches its end with no first difference: the numbers are equal. They are neither less than nor greater than each other. On the line, equal numbers occupy the same position; "less than" is "further left". Try 98 and 102 (different lengths).

# %% [markdown]
# Compare a number with itself, then draw both markers at its position.
#
# **Say it aloud:** "three hundred forty-seven equals three hundred forty-seven; neither number is smaller".
#
# **Predict first:** what will equality, less-than, greater-than and the difference give? How many positions will the two markers occupy?

# %%
equal_number = 347      # <- edit me (whole number, at least zero)
print("equal:", equal_number == equal_number)
print("less:", equal_number < equal_number, " greater:", equal_number > equal_number)
print("difference:", equal_number - equal_number)
fig = f002.fig_compare(equal_number, equal_number)

# %% [markdown]
# **What to notice.** Equality is true; both strict comparisons are false; the difference is zero. The circle surrounds the square at one position. The two labels point to that same position; neither marker is further left.

# %% [markdown]
# ## Step 6: comparing text goes wrong
#
# The cell compares and sorts numbers, then the same numbers as text.
# A **list** is an ordered collection. Write its entries between square brackets, separated by commas. `sorted` returns a new list in increasing order.
#
# **Say it aloud:** "as text, nine comes after one, so ninety-eight sorts after one hundred two".
#
# **Predict first:** the order of `["step_1000", "step_200", "step_30"]` after sorting.

# %%
print(98 < 102, "98" < "102")
print(sorted([1000, 200, 30]))
print(sorted(["step_1000", "step_200", "step_30"]))

# %% [markdown]
# **What to notice.** Text is compared character by character from the left, and the digit count is never used. Convert to numbers with `int` before comparing.

# %% [markdown]
# ## Step 7: add in columns and watch the carries
#
# The cell splits two numbers into digits, then adds column by column from the right, printing what is written and what is carried. `str(n).zfill(width)` writes a number as text padded with zeros on the left; the square-bracket expression builds the list of its digits.
#
# **Say it aloud:** "six plus eight is fourteen: write four, carry one ten".
#
# **Predict first:** for 276 + 548, the digit written and the carry for each of the three columns.

# %%
first_number = 276      # <- edit me
second_number = 548     # <- edit me

width = max(len(str(first_number)), len(str(second_number)))
top = [int(ch) for ch in str(first_number).zfill(width)]
bottom = [int(ch) for ch in str(second_number).zfill(width)]
print("top digits:", top, " bottom digits:", bottom)

carry = 0
answer_digits = []
for position in range(width - 1, -1, -1):
    column_total = top[position] + bottom[position] + carry
    if column_total >= 10:
        written = column_total - 10
        new_carry = 1
    else:
        written = column_total
        new_carry = 0
    print("column", position, ":", top[position], "+", bottom[position], "+ carry", carry,
          "=", column_total, "-> write", written, "carry", new_carry)
    answer_digits.insert(0, written)
    carry = new_carry
if carry == 1:
    answer_digits.insert(0, 1)
print("answer digits:", answer_digits, " Python's sum:", first_number + second_number)

# %% [markdown]
# **What to notice.** `range(width - 1, -1, -1)` counts down, so the loop goes from the right-hand column to the left-hand one. A carry is never more than 1. Try 999 + 1: every column carries and a new leading digit appears.

# %% [markdown]
# ## Step 8: the picture of a carry
#
# The cell draws a two-digit addition with blocks, before and after any needed regrouping. Use whole numbers from 10 to 99 for both inputs.
#
# **Say it aloud:** "fifteen ones is one ten and five ones".
#
# **Predict first:** how many rods and singles before regrouping, and after?

# %%
a = 28      # <- edit me (whole number, 10 to 99 inclusive)
b = 17      # <- edit me (whole number, 10 to 99 inclusive)
fig = f002.fig_carry(a, b)

# %% [markdown]
# **What to notice.** No small square is added or removed between the panels. For the starting inputs, ten singles became one rod. If the tens total reaches ten, ten rods become one hundreds square too. Try 99 + 99 to see both trades. Try 23 + 14: nothing is traded, because neither column reaches ten.

# %% [markdown]
# ## Step 9: grouping matters once numbers are rounded
#
# The cell adds three numbers in two groupings, first whole numbers, then numbers with a decimal point.
#
# **Say it aloud:** "the quantity a plus b, plus c" against "a plus the quantity b plus c".
#
# **Predict first:** will the two groupings agree for the whole numbers? For 0.1, 0.2, 0.3?

# %%
print((28 + 17) + 2, 28 + (17 + 2))
x, y, z = 0.1, 0.2, 0.3      # <- edit me
print((x + y) + z)
print(x + (y + z))
print("equal?", (x + y) + z == x + (y + z))

# %% [markdown]
# **What to notice.** Whole-number sums agree in any grouping. These float sums differ in the last digit. Floats store binary approximations to many decimal fractions, and each addition can round. Some values, such as 0.5, fit exactly.

# %% [markdown]
# ## Step 10: subtract in columns and watch the regrouping
#
# The cell subtracts column by column, for whole numbers with the first at least as large as the second. When a column is short it adds ten and records that the next column owes one. The `assert` checks the allowed input range; it stops with an error if that condition is false.
#
# **Say it aloud:** "three ones, remove eight: open a ten".
#
# **Predict first:** for 403 - 178, which columns need regrouping?

# %%
first_number = 403      # <- edit me (the larger number)
second_number = 178     # <- edit me
assert 0 <= second_number <= first_number, "Use whole numbers with first >= second >= 0"

width = len(str(first_number))
top = [int(ch) for ch in str(first_number).zfill(width)]
bottom = [int(ch) for ch in str(second_number).zfill(width)]

owed = 0
answer_digits = []
for position in range(width - 1, -1, -1):
    available = top[position] - owed
    if available < bottom[position]:
        available = available + 10
        new_owed = 1
    else:
        new_owed = 0
    written = available - bottom[position]
    print("column", position, ": have", available, "; remove", bottom[position], "-> write", written, "; owe", new_owed)
    answer_digits.insert(0, written)
    owed = new_owed
print("answer digits:", answer_digits, " Python's difference:", first_number - second_number)
print("inverse check:", (first_number - second_number) + second_number, "should be", first_number)

# %% [markdown]
# **What to notice.** The tens column of 403 had 0 and owed 1; adding ten made it 9. That is "open a hundred, then open a ten" in one move. The inverse check adds back what was removed.

# %% [markdown]
# ## Step 11: the picture of regrouping
#
# The cell draws a two-digit subtraction with blocks: as written, regrouped, and with the removed blocks crossed out.
#
# **Say it aloud:** "fifty-two is four tens and twelve ones".
#
# **Predict first:** how many rods and singles remain uncrossed?

# %%
a = 52      # <- edit me (two-digit, larger)
b = 28      # <- edit me (two-digit, smaller)
fig = f002.fig_regroup(a, b)

# %% [markdown]
# **What to notice.** The first two panels hold the same number of small squares. Regrouping prepares the number; crossing out removes.

# %% [markdown]
# ## Step 12: the distributive law as a cut rectangle
#
# The cell evaluates both sides of the law and draws the rectangle. The two products of the separate parts are called **partial products**; their sum counts the whole rectangle.
#
# **Say it aloud:** "a times the quantity b plus c equals a times b plus a times c".
#
# **Predict first:** the two partial products and their sum.

# %%
a, b, c = 7, 10, 3      # <- edit me
print("a * (b + c) =", a * (b + c))
print("a * b + a * c =", a * b, "+", a * c, "=", a * b + a * c)
fig = f002.fig_area(a, b, c)

# %% [markdown]
# **What to notice.** The whole rectangle and the two parts count the same small squares. Try `a, b, c = 6, 20, 5` for 6 times 25.

# %% [markdown]
# ## Step 13: two-digit times two-digit has four parts
#
# The cell splits both factors by place value, prints the four partial products and draws them.
#
# **Say it aloud:** "tens by tens, tens by ones, ones by tens, ones by ones".
#
# **Predict first:** the four partial products of 24 times 36 and their sum.

# %%
first_factor = 24       # <- edit me (two digits)
second_factor = 36      # <- edit me (two digits)

t1, o1 = (first_factor // 10) * 10, first_factor % 10
t2, o2 = (second_factor // 10) * 10, second_factor % 10
parts = [t1 * t2, t1 * o2, o1 * t2, o1 * o2]
print("split:", first_factor, "=", t1, "+", o1, "  and", second_factor, "=", t2, "+", o2)
print("four partial products:", parts, " sum:", sum(parts), " Python's product:", first_factor * second_factor)
print("the usual mistake (two parts only):", t1 * t2 + o1 * o2)
fig = f002.fig_four_parts(first_factor, second_factor)

# %% [markdown]
# **What to notice.** `first_factor // 10` is the count of tens and `first_factor % 10` the ones digit: quotient and remainder by ten are how a program reads digits. The mistake leaves out the two mixed rectangles. A partial product can be zero: a factor ending in zero still gives four terms, but some parts contain no squares.

# %% [markdown]
# ## Step 14: divide by taking groups away
#
# The cell removes one group at a time and counts the groups, then compares with `//` and `%` and draws the grouping. Use a whole-number dividend at least zero (a **nonnegative** count), and a whole-number divisor at least one. Both quotient and remainder are whole-number counts.
#
# **Say it aloud:** "seventeen divided by five: quotient three, remainder two".
#
# **Predict first:** how many lines will the loop print? What is left at the end?

# %%
dividend = 17      # <- edit me (whole number, at least zero)
divisor = 5        # <- edit me (whole number, at least one)

remaining = dividend
groups = 0
while remaining >= divisor:
    remaining = remaining - divisor
    groups = groups + 1
    print("removed one group of", divisor, "-> groups so far:", groups, " items left:", remaining)
print("quotient:", groups, " remainder:", remaining)
print("Python:", dividend // divisor, dividend % divisor, " ordinary division:", dividend / divisor)
print("reconstruction:", divisor * groups + remaining, " remainder in range:", 0 <= remaining < divisor)

fig = f002.fig_groups(dividend, divisor)

# %% [markdown]
# **What to notice.** The loop stops when fewer than one group remains, which is why the remainder is always less than the divisor. Try dividend 3, divisor 5: the loop prints nothing, the quotient is 0 and everything is left over.

# %% [markdown]
# ## Step 15: the staircase and the sawtooth (a plot to change)
#
# The cell draws the quotient and the remainder for every dividend from 0 up to `largest`. For this picture, use a whole-number divisor from 1 to 20 and a whole-number `largest` from 0 to 40, inclusive. These limits keep the labels readable; division itself allows larger counts.
#
# **Say it aloud:** "a floor-divided by b"; "a mod b".
#
# **Predict first:** for divisor 5, at which dividends does the quotient step up? What is the largest remainder?

# %%
divisor = 5       # <- edit me (whole number, 1 to 20 inclusive; try 1, 2, 7)
largest = 22      # <- edit me (whole number, 0 to 40 inclusive)

fig = f002.fig_quotient_remainder(b=divisor, largest=largest)
values = np.arange(0, largest + 1)
print("a:     ", values)
print("a // b:", values // divisor)
print("a % b: ", values % divisor)

# %% [markdown]
# **What to notice.** At dividend zero, both counts start at zero. For a divisor greater than one, the quotient steps up where the remainder falls back to zero: at the positive multiples of the divisor. These are the divisor times positive whole numbers: 5, 10, 15, ... for divisor 5. For divisor 1, every step raises the quotient and the remainder stays zero. The remainder never reaches the dashed line. With NumPy, `//` and `%` act on the whole row at once.

# %% [markdown]
# ## Step 16: what cannot be divided
#
# The cell tries the three divisions by zero and shows the error each raises.
#
# **Say it aloud:** "zero-division error".
#
# **Predict first:** will any of the three give a number?

# %%
for expression in ["17 // 0", "17 % 0", "17 / 0"]:
    try:
        eval(expression)
    except ZeroDivisionError as e:
        print(expression, "->", type(e).__name__ + ":", e)

# %% [markdown]
# **What to notice.** No quotient satisfies `a = 0 * q + r` with `r` less than zero, so Python refuses all three.

# %% [markdown]
# ## Step 17: estimate first, then exact, then explain the gap
#
# The cell compares a product with its round-number estimate and computes the gap from the rounding. Then it shows Python's `round` on ties. For this picture, use whole numbers: `n` from 10 to 1000, `k` from 1 to 12, and `rounded` from `n` to `2 * n`, all inclusive. Choose a nearby multiple of ten for `rounded`; equality is allowed. These limits keep the picture readable.
#
# **Say it aloud:** "one hundred ninety-eight times six is approximately two hundred times six".
#
# **Predict first:** estimate, exact value and the gap. Then: what does `round(45, -1)` give?

# %%
n = 198           # <- edit me (whole number, 10 to 1000 inclusive)
k = 6             # <- edit me (whole number, 1 to 12 inclusive)
rounded = 200     # <- edit me (multiple of ten, n <= rounded <= 2 * n)

print("estimate:", rounded * k, " exact:", n * k, " gap:", rounded * k - n * k)
print("gap from the rounding:", (rounded - n) * k)
fig = f002.fig_estimate(n, k, rounded)
print(round(35, -1), round(45, -1), round(55, -1))

# %% [markdown]
# **What to notice.** The gap is itself a small product: what the rounding added, times the other factor. `round(number, -1)` rounds to tens; `-2` rounds to hundreds. A nonnegative second input specifies places after the decimal point, with 0 for ones. A tie goes to the even count of rounding units: 45 goes to 4 tens (40), not 5 tens (50). An even count divides into pairs with none left over; an odd count leaves one. The whole numbers 40 and 50 are both even, so it is the count of tens that decides.

# %% [markdown]
# ## Step 18: records in boxes
#
# The cell answers the two questions of the worked example and draws how full each box is.
#
# **Say it aloud:** "complete boxes: eleven; boxes needed: twelve".
#
# **Predict first:** quotient, remainder and boxes needed for 134 records and 12 per box. Then for 132 records.

# %%
records = 134      # <- edit me (try 132 and 144)
box_size = 12      # <- edit me

complete = records // box_size
left_over = records % box_size
if left_over == 0:
    needed = complete
else:
    needed = complete + 1
print("complete boxes:", complete, " left over:", left_over, " boxes needed:", needed)
print("whole-number formula:", (records + box_size - 1) // box_size, " ceiling:", math.ceil(records / box_size))
fig = f002.fig_boxes(records, box_size)

# %% [markdown]
# **What to notice.** Bars that reach the dashed line are complete boxes; all bars together are the boxes needed. With 132 records the two counts are equal, because nothing is left over.

# %% [markdown]
# ## Step 19: the investigation, with seeds you can change (a plot to change)
#
# For each seed the cell draws `trials` triples of decimal numbers between 0 and 1 and counts how often `(x + y) + z` differs from `x + (y + z)`. It plots the failure rate per seed. Use 1 to 10,000 trials and one to five distinct whole-number seeds from 0 to 10,000, inclusive. These limits keep the run short and the bars readable.
#
# `rates = []` starts an empty list. `rates.append(value)` adds one value at its end. `rates[-1]` reads the last value: a negative index counts from the end, with -1 meaning the last entry. `enumerate(rates)` gives each position and its rate together, starting at position 0; `for i, rate` assigns them to two names. `max` selects the largest value. `top` leaves space above the bars; it is at least 1 even when every rate is zero. Labels sit two hundredths of that height above their bars. `round(rate, 2)` keeps each label to two decimal places; the printed line above keeps the unrounded rate.
#
# **Say it aloud:** "rate per hundred: failures times one hundred, divided by trials".
#
# **Predict first:** roughly what rate per hundred? Will the rate change much from seed to seed?

# %%
seeds = [0, 1, 2, 3, 4]      # <- edit me (1 to 5 distinct whole numbers, 0 to 10000)
trials = 10000               # <- edit me (whole number, 1 to 10000 inclusive)

rates = []
for seed in seeds:
    random.seed(seed)
    failures = 0
    for trial in range(trials):
        x, y, z = random.random(), random.random(), random.random()
        if (x + y) + z != x + (y + z):
            failures = failures + 1
    rates.append(100 * failures / trials)
    print("seed", seed, ": failures", failures, "of", trials, "-> rate per hundred", rates[-1])

fig, ax = plt.subplots(figsize=(7.5, 4.0))
ax.bar([str(s) for s in seeds], rates, color="#BBD9EE", edgecolor="#0072B2", hatch="//")
top = max(max(rates) * 1.25, 1.0)
for i, rate in enumerate(rates):
    ax.text(i, rate + top * 0.02, str(round(rate, 2)), ha="center")
ax.set_ylim(0, top)
ax.set_xlabel("seed of the random number generator")
ax.set_ylabel("triples where grouping changes the sum (per hundred)")
ax.set_title("How often (x + y) + z differs from x + (y + z) for decimals between 0 and 1")
fig.tight_layout()

# %% [markdown]
# **What to notice.** With the starting seeds and 10,000 trials, the observed rates are similar and far from "rare". This supports repeatability across these samples; it does not prove a rate for every input. With few trials, a rate can be zero or vary widely between seeds. A zero bar means no differing sums were observed in that sample; it does not establish that float addition is associative. (The lesson's snippet 002-21 shows 1,759 of 10,000 for seed 0; this cell draws only decimal numbers, so its random numbers and its count for seed 0 are different.)

# %% [markdown]
# ## Try it 1: place value
#
# Take the numeral `7080` apart by place with a loop, as in Step 1, and say which zeros could be removed without changing the number.

# %%
# your attempt here

# %% [markdown]
# **Worked answer.** `7080 = 7 x 1000 + 0 x 100 + 8 x 10 + 0 x 1`. Neither zero can be removed: `780` and `708` are different numbers.

# %%
place_value = 1
total = 0
for digit_character in reversed("7080"):
    digit = int(digit_character)
    print("digit", digit, "x", place_value, "=", digit * place_value)
    total = total + digit * place_value
    place_value = place_value * 10
print("total:", total, "| without the hundreds zero:", int("780"), "| without the ones zero:", int("708"))

# %% [markdown]
# ## Try it 2: carries
#
# Add `457 + 368` by hand in columns. Write the digit and the carry of each column. Then check with a program.

# %%
# your attempt here

# %% [markdown]
# **Worked answer.** Ones: `7 + 8 = 15`, write 5, carry 1. Tens: `5 + 6 + 1 = 12`, write 2, carry 1. Hundreds: `4 + 3 + 1 = 8`. Sum 825. Inverse check: `825 - 368 = 457`.

# %%
top, bottom = [4, 5, 7], [3, 6, 8]
carry = 0
digits = []
for position in [2, 1, 0]:
    column_total = top[position] + bottom[position] + carry
    if column_total >= 10:
        written = column_total - 10
        carry = 1
    else:
        written = column_total
        carry = 0
    digits.insert(0, written)
    print("column", position, "total", column_total, "write", written, "carry", carry)
print(digits, 457 + 368, "inverse check:", 825 - 368)

# %% [markdown]
# ## Try it 3: four partial products
#
# Calculate `23 x 17` by splitting both factors by place value. List all four partial products.

# %%
# your attempt here

# %% [markdown]
# **Worked answer.** `20 x 10 = 200`, `20 x 7 = 140`, `3 x 10 = 30`, `3 x 7 = 21`. Sum: `200 + 140 = 340`, `340 + 30 = 370`, `370 + 21 = 391`.

# %%
parts = [20 * 10, 20 * 7, 3 * 10, 3 * 7]
print(parts, sum(parts), 23 * 17)
print("two parts only (the mistake):", 20 * 10 + 3 * 7)

# %% [markdown]
# ## Try it 4: batches
#
# A dataset has 250 examples and the batch size is 32. How many complete batches, how many examples left over, and how many batches to process every example?

# %%
# your attempt here

# %% [markdown]
# **Worked answer.** Seven batches hold `32 x 7 = 224`; `250 - 224 = 26`, which is less than 32. Quotient 7, remainder 26, and because the remainder is not zero, 8 batches are needed.

# %%
examples, batch_size = 250, 32
q, r = divmod(examples, batch_size)
print("complete:", q, " left over:", r, " needed:", (examples + batch_size - 1) // batch_size)
print("reconstruction:", batch_size * q + r, " range ok:", 0 <= r < batch_size)

# %% [markdown]
# ## Try it 5: which head counts divide the vector evenly?
#
# A **vector** here is an ordered collection of numbers. A model's vectors have 96 numbers. For which numbers of heads from 1 to 16 can the vector be split with nothing left over? What does each head get?

# %%
# your attempt here

# %% [markdown]
# **Worked answer.** A head count works exactly when the remainder of 96 by it is zero. Test each one.

# %%
for heads in range(1, 17):
    if 96 % heads == 0:
        print("heads", heads, "-> each head gets", 96 // heads, "numbers")
    else:
        print("heads", heads, "-> not even: quotient", 96 // heads, "remainder", 96 % heads)
