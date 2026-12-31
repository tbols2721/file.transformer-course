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
# # Prereq 005 workbench: ratios, percentages and measurement units
#
# Companion to [lesson 005](../../prereq/lessons/01_foundations/005_ratios_percentages_and_units.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`, within the range stated beside it: the fraction for long division, a decimal to round, a ratio and a total, the old and new values of a change, the group counts of a weighted mean, the records and seconds of two runs, and a byte count. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f005.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from fractions import Fraction" makes the name `Fraction` available.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import shutil
import tempfile
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f005.py"
spec = importlib.util.spec_from_file_location("f005", script)
f005 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f005)

TMP = Path(tempfile.mkdtemp(prefix="pq005_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    TMP.mkdir(exist_ok=True)
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def comparison(value, places, percent=False):
    """Compare an exact fraction with the decimal actually displayed."""
    scaled = value * 100 if percent else value
    shown = f"{scaled:.{places}f}"
    relation = "=" if Fraction(shown) == scaled else "≈"
    suffix = "%" if percent else ""
    return f"{value} {relation} {shown}{suffix}"


print(sorted(name.strip("_") for name in dir(f005) if name.startswith("_") and not name.startswith("__")))

# %% [markdown]
# **What to notice.** Seven figure functions. `show(f005._ratio_bar, red=3, blue=2)` draws one of them with the numbers you give. Nothing was drawn yet.
#
# `comparison` prepares a printed comparison for later cells. It multiplies by 100 only for a percentage, formats the exact fraction to the requested number of places, then reads that displayed decimal back as a fraction. It chooses `=` if the displayed value is exact and `≈` otherwise. An expression `a if condition else b` chooses `a` when the condition is true and `b` otherwise; here `"%" if percent else ""` adds a percent sign only when requested. `places` inside the format sets the number of decimal places; `suffix` supplies that final sign.

# %% [markdown]
# ## Step 1: decimal place value, one zoom per digit
#
# The cell draws the three number lines for one decimal. Each line magnifies one tenth of the line above it.
#
# **Say it aloud:** "two point three seven five is two ones, three tenths, seven hundredths and five thousandths."
#
# **Predict first:** on the middle line, between which two labelled ticks will the triangle sit?

# %%
value = 2.375   # <- edit me: 0.000 to 9.999, with at most three decimal places
show(f005._decimal_zoom, value=value)

# %% [markdown]
# **What to notice.** For 2.375, the top line highlights 2.3 to 2.4 and the middle line highlights 2.37 to 2.38. The bottom line places the triangle on the 2.375 tick. The bands, ticks and decomposition now follow your value. Try 2.301: the bottom line runs from 2.300 to 2.310 and the triangle is one thousandth past its left end. At an exact boundary, such as 2.300, the next zoom starts there.

# %% [markdown]
# ## Step 2: long division, one digit at a time
#
# Use a nonnegative integer numerator, a positive integer denominator and a positive integer number of places.
# The cell divides a numerator by a denominator the way the lesson does by hand: hold the remainder, exchange it for ten of the next smaller place, hand out complete rounds, keep the new remainder.
#
# **Say it aloud:** `held // denominator` is "held floor-divided by denominator": the number of complete rounds. `held % denominator` is "held modulo denominator": what is left.
#
# **Predict first:** for 3/8, write the three digits and the three remainders before you run. For 1/7, how many places pass before a remainder returns?

# %%
def long_division(numerator, denominator, places):
    whole = numerator // denominator
    remainder = numerator % denominator
    print(f"{numerator}/{denominator}: whole part {whole}, remainder {remainder}")
    digits = ""
    seen = {remainder: 0}
    for place in range(1, places + 1):
        held = remainder * 10
        digit = held // denominator
        remainder = held % denominator
        digits = digits + str(digit)
        print(f"  place {place}: hold {held}, digit {digit}, remainder {remainder}")
        if remainder == 0:
            print("  remainder 0: the decimal terminates")
            break
        if remainder in seen:
            print(f"  remainder {remainder} was already the remainder after place {seen[remainder]} (place 0 is the start): the digits repeat")
            break
        seen[remainder] = place
    print(f"  digits found: {whole}.{digits}")


long_division(3, 8, 12)    # <- edit me
long_division(1, 3, 12)    # <- edit me
long_division(1, 7, 12)    # <- edit me

# %% [markdown]
# **What to notice.** `3/8` ends with remainder 0 after three places. `1/3` returns to remainder 1 at once. `1/7` uses all six nonzero remainders before one returns, so its repeating block has six digits. This version stops by itself when a remainder returns: that is the lesson's argument ("the next step depends only on the current remainder") written as code.

# %% [markdown]
# ## Step 3: exact, approximate and rounded
#
# The cell compares one third with its three-digit approximation, then rounds with three tools. A float stores a number in binary (base two): each place is worth twice the place to its right, and a bit is one digit, 0 or 1. Binary fractional places are halves, quarters and eighths. A fixed number of bits cannot store every decimal exactly.
#
# **Say it aloud:** "one third is approximately zero point three three three" (never "equals").
#
# **Predict first:** what is `1/3 - 333/1000` as a fraction? What does `round(2.5)` print? What does `round(2.675, 2)` print?

# %%
print("error of 0.333:", Fraction(1, 3) - Fraction(333, 1000))
print("three times 0.333:", 3 * Fraction(333, 1000))
print("ties with round():", round(0.5), round(1.5), round(2.5), round(3.5))
print("round(2.675, 2):", round(2.675, 2))
print("the float 2.675 stores:", Decimal(2.675))

text = "2.665"   # <- edit me: a decimal written as text
cent = Decimal("0.01")
print("half up:  ", Decimal(text).quantize(cent, rounding=ROUND_HALF_UP))
print("half even:", Decimal(text).quantize(cent, rounding=ROUND_HALF_EVEN))

# %% [markdown]
# `cent` holds an exact hundredth. The dot calls the decimal's `quantize` method; `rounding=` names the input that chooses the rounding rule.
#
# **What to notice.** The error is exactly `1/3000`. Python's `round` sends an exact tie to the even neighbour (`round(2.5)` is 2). `round(2.675, 2)` is `2.67` for a different reason: the stored float is slightly below 2.675, so it was never a tie. `Decimal` with text input is exact, and the rounding rule is named in the call.

# %% [markdown]
# ## Step 4: a ratio against a share
#
# The cell splits a total by a ratio and draws the bar. For this small drawing, use integer ratio terms from 1 to 5 and an integer total from 1 to 10,000. Both colours must be present because the cell divides red by blue. Fractional resulting counts describe the arithmetic split; they do not describe a possible collection of whole examples.
#
# **Say it aloud:** "three to two" is part compared with part. "Three fifths" is part compared with whole.
#
# **Predict first:** with ratio 3:2 and 40 examples, how many are red? What is the red share?

# %%
red, blue = 3, 2     # <- edit me: integers, 1 <= red <= 5, 1 <= blue <= 5
examples = 40        # <- edit me: integer, 1 <= examples <= 10_000

parts = red + blue
per_part = Fraction(examples, parts)
print("one part:", per_part)
print("red count:", red * per_part, " blue count:", blue * per_part)
print("ratio red to blue:", Fraction(red, blue), " red share of all:", Fraction(red, parts))
show(f005._ratio_bar, red=red, blue=blue)

# %% [markdown]
# **What to notice.** The ratio divides by the blue count; the share divides by the total. The share is never above 1. If `examples` is not divisible by `red + blue`, `per_part` is not a whole number. Check the two resulting counts separately: for ratio `2:2` and total `2`, one part is `1/2` but each count is `1`. The lesson's `3:0` example has a defined red share and an undefined red-to-blue quotient, so it is outside this cell's range.

# %% [markdown]
# ## Step 5: percent means per hundred
#
# The cell turns "correct out of total" into a percentage and draws both grids.
#
# **Say it aloud:** "eighteen out of twenty-four is seventy-five percent of the twenty-four questions."
#
# **Predict first:** simplify 18/24 in your head, then scale it to a denominator of 100.

# %%
correct, total = 18, 24   # <- edit me: integer counts, 0 <= correct <= total, total > 0
share = Fraction(correct, total)
print("share:", share, " percent:", float(share * 100))
print(f"formatted: {float(share):.1%}")
show(f005._percent_grid, correct=correct, total=total)

# %% [markdown]
# **What to notice.** Try `correct, total = 3, 4` and `750, 1000`: the percentage is the same each time. For a whole-number percentage the right-hand grid shows the exact share, but it has lost the sample size. For other percentages it shades only complete hundredths and labels the omitted fraction of a square. With `1, 3`, the exact percentage is `(33 + 1/3)%`; 33 full squares show only `33/100` of the grid. The omitted share is `1/3 - 33/100 = 1/300`, which is one third of one hundredth. Do not read the shaded area alone as the exact share.

# %% [markdown]
# ## Step 6: percentage points against relative change
#
# The cell describes one change three ways.
#
# **Say it aloud:** "the quantity new minus old, divided by old."
#
# **Predict first:** from 60 percent to 75 percent: how many points? What relative increase in accuracy? What relative reduction in error?

# %%
old, new = 60, 75   # <- edit me: whole-number percentages, 0 < old < 100, 0 <= new <= 100

points = new - old
relative_accuracy = Fraction(new - old, old)
relative_error = Fraction((100 - new) - (100 - old), 100 - old)
print("percentage points:", points)
print("relative change in accuracy:", comparison(relative_accuracy, 1, percent=True))
print("relative change in error:", comparison(relative_error, 1, percent=True))
show(f005._change_two_ways, old=old, new=new)

# %% [markdown]
# **What to notice.** The first number is the accuracy change in points. Each relative change divides its signed change by its own old value. When accuracy rises, error falls, so their changes have opposite signs. A negative relative error change is an error reduction. Try `old, new = 98, 99`: one point, about 1 percent relative increase in accuracy, 50 percent relative reduction in error.

# %% [markdown]
# ## Step 7: time, speedup and throughput
#
# **Say it aloud:** "eighty seconds divided by sixty seconds is a speedup factor of four thirds."
#
# **Predict first:** if the time falls by 25 percent, by what percent does throughput rise?

# %%
old_seconds, new_seconds = 80, 60   # <- edit me: positive whole seconds for the same work

time_change = Fraction(new_seconds - old_seconds, old_seconds)
speedup = Fraction(old_seconds, new_seconds)
print("relative change in time:", time_change)
print("speedup factor:", comparison(speedup, 4))
print("relative change in throughput:", comparison(speedup - 1, 1, percent=True))

# %% [markdown]
# **What to notice.** Hold the amount of work fixed and both times positive. Dividing each term by the old throughput gives `(new - old)/old = new/old - 1`; here `new/old` is the speedup. A cut of one quarter in time is a rise of one third in throughput. Halve the time (`80, 40`) and the throughput doubles: minus 50 percent against plus 100 percent.

# %% [markdown]
# ## Step 8: pooled rate, equal-group average, weighted mean
#
# The cell computes both statistics for a list of groups, prints the weighted-mean trace, and draws the balance beam.
#
# **Say it aloud:** "the sum over i of w sub i times x sub i, divided by the sum over i of w sub i."
#
# **Predict first:** group A has 9 of 10, group B has 30 of 100. Is the pooled accuracy nearer 30 percent or 90 percent? Why?

# %%
groups = ((9, 10, "A"), (30, 100, "B"))   # <- edit me: two groups; integer counts, 0 <= correct <= count, count > 0

rates = [Fraction(c, n) for c, n, _ in groups]
sizes = [n for _, n, _ in groups]
weighted_sum = Fraction(0)
for (c, n, name), x in zip(groups, rates):
    weighted_sum = weighted_sum + n * x
    print(f"group {name}: weight {n} times rate {x} = {n * x}; running sum {weighted_sum}")
pooled = weighted_sum / sum(sizes)
equal = sum(rates) / len(rates)
print("pooled:", comparison(pooled, 6))
print("equal-group average:", comparison(equal, 6))
print("NumPy check:", round(float(np.average([float(x) for x in rates], weights=sizes)), 6))
show(f005._weighted_balance, groups=groups)

# %% [markdown]
# **What to notice.** Each product "weight times rate" is that group's count of correct answers, so the weighted mean with size weights is total correct over total questions. The balance point sits near the heavy group. Make the sizes equal (for example `(9, 10, "A"), (3, 10, "B")`) and the two statistics agree.

# %% [markdown]
# ## Step 9: a plot you can change: the gap as one group grows
#
# The cell keeps group A fixed and changes group B's size. It plots the pooled rate and the equal-group average on a logarithmic horizontal axis (equal distances multiply the size by the same factor). Use `Fraction` rates from 0 to 1, inclusive, and integer sizes from 1 to 10,000. Supply 1 to 20 sizes for B, in any order; the cell sorts them for the line plot. Choose sizes for which rate times size is a whole count of correct answers in each group.
#
# **Say it aloud:** "the pooled rate moves toward the rate of the group that holds most of the records."
#
# **Predict first:** which line stays flat? Which value does the other line approach?

# %%
rate_a, size_a = Fraction(9, 10), 10      # <- edit me: Fraction in [0, 1]; integer size in [1, 10_000]
rate_b = Fraction(3, 10)                  # <- edit me: Fraction in [0, 1]
sizes_b = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]   # <- edit me: 1 to 20 integer sizes in [1, 10_000]

plot_sizes = sorted(sizes_b)
pooled_exact = [(rate_a * size_a + rate_b * n) / (size_a + n) for n in plot_sizes]
equal = (rate_a + rate_b) / 2
pooled_line = [float(value) for value in pooled_exact]
equal_line = [float(equal)] * len(plot_sizes)

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(plot_sizes, pooled_line, marker="o", color="#0072B2", label="pooled rate")
ax.plot(plot_sizes, equal_line, marker="s", linestyle="--", color="#D55E00", label="equal-group average")
ax.axhline(float(rate_b), color="#777777", linestyle=":", label="group B's own rate")
ax.set_xscale("log")
ax.set_xlabel("size of group B (records, logarithmic scale)")
ax.set_ylabel("accuracy (fraction correct)")
ax.set_title("Pooled rate and equal-group average as group B's size changes")
ax.legend()
plt.show()
print("gap at the largest size, in points:", f"{(equal - pooled_exact[-1]) * 100:.2f}")

# %% [markdown]
# **What to notice.** `sorted` arranges sizes from smallest to largest without changing your input list, so `[-1]` now selects the largest plotted size. The gap is computed exactly before the final rounding. The dashed line with squares is flat: the equal-group average ignores size. With the default unequal rates, the solid line with circles falls toward group B's own rate. If B's rate is higher than A's, it rises instead. Set `rate_b = Fraction(9, 10)` and both lines are flat and lie on top of each other: with equal rates, the weights do not matter.

# %% [markdown]
# ## Step 10: rates over time
#
# The cell combines two runs three ways and draws the timeline. Markers are spaced evenly to illustrate each run's average rate; their positions are not measured completion times.
#
# **Say it aloud:** "twenty records divided by ten seconds is two records per second."
#
# **Predict first:** run 1 does 10 records in 1 second and run 2 does 10 records in 9 seconds. Is the combined rate nearer 10 or nearer 1.11 records per second?

# %%
runs = ((10, 1), (10, 9))   # <- edit me: two runs; each has 0 to 100 integer records and 1 to 10_000 whole seconds

run_rates = [Fraction(r, s) for r, s in runs]
pooled_rate = Fraction(sum(r for r, _ in runs), sum(s for _, s in runs))
mean_rate = sum(run_rates) / len(run_rates)
time_weighted = sum(s * x for (_, s), x in zip(runs, run_rates)) / sum(s for _, s in runs)
print("run rates:", [str(x) for x in run_rates])
print("pooled:", pooled_rate, " time-weighted mean:", time_weighted)
print("plain mean of run rates:", comparison(mean_rate, 3))
show(f005._rates_timeline, runs=runs)

# %% [markdown]
# The expression inside `sum` supplies products one at a time. It is a generator expression, so it needs no list brackets; as the only argument of `sum`, it needs no extra parentheses.
# The input limits keep this drawing small. For longer durations the axis labels selected times rather than every second. The rate calculation still uses all the elapsed seconds.
#
# **What to notice.** Total over total and the time-weighted mean agree. For these unequal rates and durations, the plain mean differs. Equal rates would make both means agree even with unequal durations. The pooled rate describes the recorded interval; predicting future time assumes the same average throughput for the remaining work.

# %% [markdown]
# ## Step 11: unit conversion and the two prefix families
#
# The cell converts a duration and a byte count, and draws the prefix gap. `TB` is terabyte (1,000,000,000,000 bytes); `TiB` is tebibyte (1,099,511,627,776 bytes), the fourth decimal/binary pair.
#
# **Say it aloud:** "two point five minutes times sixty seconds per minute; the minutes cancel."
#
# **Predict first:** is 40,000 bytes more or fewer than 40 KiB? Is 1 GiB larger or smaller than 1 GB, and by about what percent?

# %%
minutes = Fraction("2.5")    # <- edit me
total_bytes = 40_000         # <- edit me

print("seconds:", minutes * 60)
reciprocal_coefficient = minutes / 60
print("reciprocal orientation (min * min / s):", reciprocal_coefficient)
print("same duration after simplifying to s:", reciprocal_coefficient * 60 * 60)
print("kB:", Fraction(total_bytes, 1000), " KiB:", float(Fraction(total_bytes, 1024)))
print("MB:", float(Fraction(total_bytes, 1000 * 1000)), " MiB:", float(Fraction(total_bytes, 1024 * 1024)))
print("1 GiB / 1 GB:", float(Fraction(1024 * 1024 * 1024, 1000 * 1000 * 1000)))
gb, gib = 1000 * 1000 * 1000, 1024 * 1024 * 1024
print(f"GB: {Fraction(total_bytes, gb):.2f}  GiB: {Fraction(total_bytes, gib):.2f} (rounded to two decimal places)")
print(f"GB smaller than GiB (GiB base): {Fraction(gib - gb, gib):.2%}")
show(f005._prefix_gap)

# %% [markdown]
# **What to notice.** The reciprocal orientation still represents the same duration, but its coefficient has unit `min * min / s`. Replacing each minute by 60 seconds recovers the seconds count. The KiB count is smaller than the kB count because a KiB is the larger unit. Each bar measures the binary unit's excess relative to the decimal unit: 2.4 percent, approximately 4.86 percent, 7.37 percent and 9.95 percent (the last three rounded to two decimal places). With a GiB as the base instead, a GB is about 6.87 percent smaller. Try `total_bytes = 130_661_138_432`, the memory total recorded in the main tutorial's Chapter 28.

# %% [markdown]
# ## Try it 1
#
# Convert `0.875` to a simplified fraction and a percentage by hand. Then check.

# %%
answer = Fraction("0.875")
print("fraction:", answer, " percent:", float(answer * 100))
print("steps: 875/1000 -> 175/200 -> 35/40 -> 7/8")
assert answer == Fraction(7, 8)

# %% [markdown]
# **Worked answer.** Three decimal places, so `875/1000`. Divide by 5 three times: `175/200`, `35/40`, `7/8`. As a percentage, `875/1000 = 87.5/100 = 87.5%`.

# %% [markdown]
# ## Try it 2
#
# The error rate falls from 20 percent to 15 percent. Give the change in percentage points, the relative change in error, and the relative change in accuracy.

# %%
old_error, new_error = 20, 15
print("points:", new_error - old_error)
print("relative change in error:", Fraction(new_error - old_error, old_error))
print("relative change in accuracy:", Fraction((100 - new_error) - (100 - old_error), 100 - old_error))
assert Fraction(new_error - old_error, old_error) == Fraction(-1, 4)

# %% [markdown]
# **Worked answer.** Minus 5 percentage points. Relative change in error: `-5/20 = -1/4`, a 25 percent reduction. Accuracy goes from 80 to 85: `5/80 = 1/16`, a 6.25 percent relative increase.

# %% [markdown]
# ## Try it 3
#
# Three batches have sizes 32, 32 and 6, and 24, 24 and 0 correct answers. Find the mean of the batch accuracies and the accuracy over all examples.

# %%
batch_sizes = [32, 32, 6]
batch_correct = [24, 24, 0]
batch_rates = [Fraction(c, n) for c, n in zip(batch_correct, batch_sizes)]
mean_of_batches = sum(batch_rates) / len(batch_rates)
over_examples = Fraction(sum(batch_correct), sum(batch_sizes))
print("mean of batch accuracies:", mean_of_batches)
print("over all examples:", over_examples, "≈", round(float(over_examples), 4))
assert over_examples == Fraction(24, 35)

equal_rate_correct = [16, 16, 3]
equal_rates = [Fraction(c, n) for c, n in zip(equal_rate_correct, batch_sizes)]
print("equal-rate control, batch mean:", sum(equal_rates) / len(equal_rates))
print("equal-rate control, pooled:", Fraction(sum(equal_rate_correct), sum(batch_sizes)))

# %% [markdown]
# **Worked answer.** Batch accuracies are `3/4`, `3/4` and `0`; their mean is `1/2`. Over the 70 examples, `48/70 = 24/35`, about 68.57 percent. The small last batch was over-weighted by the mean of means. Unequal sizes do not force disagreement: the control uses correct counts 16, 16 and 3, so all three rates and both means are `1/2`.

# %% [markdown]
# ## Try it 4
#
# A run processes 600 tokens in 2 seconds, then 600 tokens in 10 seconds. Find the throughput of the whole run in tokens per second, and the (misleading) mean of the two run rates.

# %%
tokens = [600, 600]
secs = [2, 10]
whole_run = Fraction(sum(tokens), sum(secs))
mean_of_rates = sum(Fraction(t, s) for t, s in zip(tokens, secs)) / len(tokens)
print("whole run:", whole_run, "tokens/s")
print("mean of run rates:", mean_of_rates, "tokens/s")
assert whole_run == 100

# %% [markdown]
# **Worked answer.** Total over total: `1200/12 = 100` tokens per second. The run rates are 300 and 60; their plain mean is 180, which would predict 2160 tokens in 12 seconds, not the 1200 that were processed.

# %% [markdown]
# ## Try it 5
#
# A model has 50,000,000 parameters of 4 bytes each. Report the parameter storage in MB and in MiB, rounded to two decimal places.

# %%
param_bytes = 50_000_000 * 4
print("bytes:", f"{param_bytes:,}")
print("MB:", round(param_bytes / 1000 / 1000, 2))
print("MiB:", round(param_bytes / 1024 / 1024, 2))
assert param_bytes == 200_000_000

# %% [markdown]
# **Worked answer.** `50,000,000 × 4 = 200,000,000` bytes. Divide by 1,000,000 for MB: 200. Divide by 1,048,576 for MiB: about 190.73. Same storage, two numbers; always write the unit.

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
# **What to notice.** `True`: the temporary pictures have been removed; the notebook keeps its displayed outputs. If you return to an earlier plot cell, `show` recreates the temporary folder. Run this cleanup cell again after that experiment. Go back to the [lesson](../../prereq/lessons/01_foundations/005_ratios_percentages_and_units.md) and work its "More practice, fully worked" section on paper.
