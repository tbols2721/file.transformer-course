# 043 Integrals as limits of sums

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete lessons 037–042. You need real-number completeness, limits, continuity, uniform continuity on a closed bounded interval, and finite sums. This lesson constructs the integral before using antiderivatives. Python examples use Fraction, loops, and comprehensions from the existing programming sequence.

**A correction to the text above.** “Before using antiderivatives” needs a definition. An **antiderivative** of `f` on an interval is a differentiable function `F` whose derivative satisfies `F′(x) = f(x)` there. Say: “capital F prime of x equals little f of x”; by meaning, “differentiating F gives f”. For example, the power rule gives `(x³/3)′ = (1/3) × 3x² = x²`, so `F(x) = x³/3` is an antiderivative of `f(x) = x²`. An antiderivative is a function; a definite integral with fixed bounds is one number. This lesson will prove `∫_0^1 x² dx = 1/3` from sums. [Lesson 044](044_fundamental_theorem_and_integration_methods.md) proves the link to antiderivatives.

## Learning goals

Turn an accumulation question into a sum with units. Define lower and upper sums, explain when they determine one number, and calculate an integral directly from these bounds. Distinguish a definite integral from an antiderivative, a signed accumulation from geometric area, and a mathematical limit from a finite numerical approximation.

## Accumulation begins with a partition

Suppose a pump's flow rate at time t is f(t) liters per minute. If the rate were constant at c for Δt minutes, the amount delivered would be cΔt liters. For a changing rate, divide the time interval into short pieces and use one rate per piece. This produces an approximation whose accuracy must be justified; calling the pieces small is not yet a proof.

A **partition** P of [a,b], with a<b, is a finite ordered list `a=x₀<x₁<...<x_n=b`. Its i-th width is `Δx_i=x_i−x_{i−1}>0`. Its **mesh** is the largest width, `max_i Δx_i`. Nonuniform partitions are allowed: n does not by itself tell you the mesh. A thousand tiny pieces plus one large piece can still have a large mesh.

Choose a **tag** ξ_i in each subinterval [x_{i−1},x_i]. The **tagged Riemann sum** is `Σ_i f(ξ_i)Δx_i`. The Greek letter ξ, pronounced “xi,” simply names the sample point. Left endpoints, right endpoints, and midpoints are different tagging rules; none is automatically the exact accumulated amount.

For rate units liters/minute and width units minutes, each product has units liters. For a density in kilograms/meter integrated over length, the result has units kilograms. Do not add raw rates when the intended quantity is an amount: the widths carry both mathematical and physical meaning.

### Step by step: from a rate to a tagged sum

This part takes the section above one idea at a time: a constant rate multiplied by a time, cutting an interval into pieces, the largest piece, choosing one sample point in each piece, and adding the products. The integral itself is not defined yet. Everything here is a finite sum that you can compute with the arithmetic of [lesson 004](../01_foundations/004_fractions.md).

#### Idea 1: a constant rate times a width is an amount

**Say it aloud.** Read `cΔt` symbol by symbol as "c times delta t". The Greek capital letter Δ, "delta", is not a number that multiplies `t`. The two characters `Δt` together are one name, and the name means "a change in t" or "a width along the t axis". Read `cΔt` by meaning as "the amount delivered at the constant rate c during a time interval of length delta t". Do not say "c delta times t".

**How to think about it.** Ask these questions in order.

1. *What kind of object is each symbol?* `c` is a rate: a number with a "per" unit, here litres per minute. `Δt` is a length of time: a positive number of minutes. The product is an amount: a number of litres.
2. *What happens to the units?* Multiply them as you multiply the numbers: `(litres/minute) × minutes = litres`. The minutes cancel. [Lesson 005](../01_foundations/005_ratios_percentages_and_units.md) taught this cancellation.
3. *What is fixed and what varies?* In this first idea the rate is fixed during the whole interval. Multiplying that constant rate by the interval length gives the exact amount. A changing rate also gives the exact amount through one multiplication if we use its average rate over the interval. Idea 3 below checks this for `f(t) = 2 + t` on `[0, 4]`: the average rate is 4 litres per minute and `4 × 4 = 16` litres. Finding that average for a general changing rate is the problem of integration.
4. *What is the smallest example?* 3 litres per minute for 2 minutes delivers `3 × 2 = 6` litres.
5. *What is it not saying?* It does not say how to handle a rate that changes. That is the problem the rest of the lesson solves.

**Picture.** On a graph with time on the horizontal axis and rate on the vertical axis, a constant rate `c` held for a width `Δt` is a rectangle: its base is `Δt`, its height is `c`, and its area is `cΔt`. This is why sums of "rate times width" are drawn as rectangles in every figure of this lesson. The area of a rectangle on such a graph has the unit of the vertical axis times the unit of the horizontal axis. The first figure below (under Idea 3) shows four such rectangles.

#### Idea 2: a partition, its widths and its mesh

**Say it aloud.** Read `a=x₀<x₁<...<x_n=b` as "a equals x zero, which is less than x one, and so on, up to x n, which equals b". By meaning: "a list of cut points that starts at the left end a, ends at the right end b, and strictly increases". Read `Δx_i=x_i−x_{i−1}` as "delta x sub i equals x sub i minus x sub i-minus-one" (say "sub i-minus-one" as one unit, because "x i minus x i minus one" sounds like `x_i − x_i − 1`), and by meaning as "the width of piece number i is its right end minus its left end". Read `max_i Δx_i` as "the maximum over i of delta x i", and by meaning as "the width of the widest piece".

**How to think about it.**

1. *What kind of object is a partition?* A finite ordered list of numbers. It is not a function and not a single number. With `n` pieces the list has `n + 1` points, because every piece needs a left end and a right end and neighbouring pieces share one point. Counting pieces and counting points are different counts; many programming errors in this topic are that one mistake.
2. *What are the pieces?* Piece number `i` is the closed interval from `x_{i−1}` to `x_i`. The index of a piece is the index of its right end. Pieces are numbered 1 to `n`; points are numbered 0 to `n`.
3. *What must always be true?* The widths are positive (the list strictly increases), and the widths add up to `b − a` (the pieces cover the interval once, with no gap and no overlap except the shared end points).
4. *What is the mesh for?* It is the one number that says how coarse the partition is. A sufficiently small mesh guarantees accuracy for a continuous function, as proved below. The number of pieces alone does not tell you how narrow every piece is; the widest piece does. Some functions also give exact sums on wide pieces; the constant rate in Idea 1 is one example.
5. *What is it not saying?* It does not say the pieces are equal. Equal pieces are one special choice, called a **uniform partition**: each width is `(b − a)/n`, and then the mesh is also `(b − a)/n`.

**By hand, every step.** Take the interval of time from 0 to 4 minutes and the partition `0 < 1 < 3/2 < 3 < 4`.

1. Count the points: `0, 1, 3/2, 3, 4`. There are 5 points, numbered `x₀` to `x₄`. So `n = 4` pieces. (Number of pieces = number of points − 1.)
2. Width of piece 1: `Δx₁ = x₁ − x₀ = 1 − 0 = 1`. (Definition of the width.)
3. Width of piece 2: `Δx₂ = x₂ − x₁ = 3/2 − 1 = 3/2 − 2/2 = 1/2`. (Common denominator 2, then subtract the numerators.)
4. Width of piece 3: `Δx₃ = x₃ − x₂ = 3 − 3/2 = 6/2 − 3/2 = 3/2`.
5. Width of piece 4: `Δx₄ = x₄ − x₃ = 4 − 3 = 1`.
6. Mesh: the largest of `1, 1/2, 3/2, 1` is `3/2`. (Compare as halves: `2/2, 1/2, 3/2, 2/2`.)

Check by a different route: the widths must add up to the length of the whole interval. `1 + 1/2 + 3/2 + 1 = 4`, and `b − a = 4 − 0 = 4`. The check agrees. This check works for every partition, because when the widths are added each inner point appears once with a plus sign and once with a minus sign: `(x₁ − x₀) + (x₂ − x₁) + (x₃ − x₂) + (x₄ − x₃) = x₄ − x₀`. A sum in which neighbouring terms cancel like this is called a **telescoping sum**.

#### Idea 3: tags and the tagged Riemann sum

**Say it aloud.** Read `Σ_i f(ξ_i)Δx_i` symbol by symbol as "the sum over i of f of xi i times delta x i". The letter ξ is the Greek letter "xi", said "ksee" or "zye"; it is a different letter from x and it names the sample point. By meaning: "for each piece, take the height of the function at that piece's sample point, multiply by that piece's width, and add the results for all pieces". Do not say "the sum of f"; a sum of heights without widths is a different quantity with a different unit.

**How to think about it.**

1. *What kind of object is the tagged sum?* One number. It is built from three inputs: the function `f`, the partition, and the choice of tags.
2. *What is a tag?* One point `ξ_i` chosen inside piece `i`, with `x_{i−1} ≤ ξ_i ≤ x_i`. The end points are allowed. "Left tags" means `ξ_i = x_{i−1}`; "right tags" means `ξ_i = x_i`; "midpoint tags" means `ξ_i = (x_{i−1} + x_i)/2`.
3. *What does one term mean?* `f(ξ_i)Δx_i` pretends that the rate stays at the value `f(ξ_i)` during the whole of piece `i`. It is the area of one rectangle.
4. *What is fixed and what varies?* The function and the interval are given. You choose the partition and the tags, and different choices give different numbers.
5. *What is it not saying?* It does not say that any of these numbers is the exact accumulated amount. It is an approximation, and so far nothing has measured how good it is. The next section supplies bounds.

**By hand, every step.** A pump's rate at time `t` minutes is `f(t) = 2 + t` litres per minute. Use the partition of Idea 2 and left tags.

1. List the tags. Left tags are the left ends of the four pieces: `ξ₁ = 0`, `ξ₂ = 1`, `ξ₃ = 3/2`, `ξ₄ = 3`. (Definition of a left tag.)
2. Evaluate the rate at each tag. `f(0) = 2 + 0 = 2`. `f(1) = 2 + 1 = 3`. `f(3/2) = 2 + 3/2 = 4/2 + 3/2 = 7/2`. `f(3) = 2 + 3 = 5`. (Substitute the tag for `t`.)
3. Multiply each rate by the width of its own piece. Piece 1: `2 × 1 = 2`. Piece 2: `3 × 1/2 = 3/2`. Piece 3: `7/2 × 3/2 = 21/4`. Piece 4: `5 × 1 = 5`. (Each product is litres per minute times minutes, so each is in litres.)
4. Add the four products with the common denominator 4: `8/4 + 6/4 + 21/4 + 20/4 = 55/4`. (Equivalent fractions, then add the numerators.)
5. Convert: `55/4 = 13.75` litres.

Now use right tags on the same partition.

1. Tags: `ξ₁ = 1`, `ξ₂ = 3/2`, `ξ₃ = 3`, `ξ₄ = 4`.
2. Rates: `f(1) = 3`, `f(3/2) = 7/2`, `f(3) = 5`, `f(4) = 6`.
3. Products: `3 × 1 = 3`, `7/2 × 1/2 = 7/4`, `5 × 3/2 = 15/2`, `6 × 1 = 6`.
4. Sum: `12/4 + 7/4 + 30/4 + 24/4 = 73/4 = 18.25` litres.

Now use midpoint tags.

1. Tags: `ξ₁ = (0 + 1)/2 = 1/2`, `ξ₂ = (1 + 3/2)/2 = 5/4`, `ξ₃ = (3/2 + 3)/2 = 9/4`, `ξ₄ = (3 + 4)/2 = 7/2`.
2. Rates: `f(1/2) = 5/2`, `f(5/4) = 13/4`, `f(9/4) = 17/4`, `f(7/2) = 11/2`.
3. Products: `5/2 × 1 = 5/2`, `13/4 × 1/2 = 13/8`, `17/4 × 3/2 = 51/8`, `11/2 × 1 = 11/2`.
4. Sum: `20/8 + 13/8 + 51/8 + 44/8 = 128/8 = 16` litres.

Three tagging rules gave three answers: 13.75, 18.25 and 16 litres. Check by a different route. The rate is a straight line that rises from 2 at `t = 0` to 6 at `t = 4`. The region under a straight line is a trapezium, and its area from geometry is the mean of the two parallel sides times the width: `(2 + 6)/2 × 4 = 16`. The midpoint sum agrees with it exactly, the left sum is below it and the right sum is above it. That ordering is not an accident: the rate increases, so the left end of each piece has the smallest rate on the piece and the right end has the largest. The next section turns this observation into a method that works for every bounded function.

**In Python, line by line.** The snippet uses plain Python and `fractions.Fraction`, the exact fraction type from lesson 004. No value is rounded until the last column, which prints the decimal form.

<!-- run:043-01 -->
```python
from fractions import Fraction as F

points = [F(0), F(1), F(3, 2), F(3), F(4)]      # minutes: a partition of [0, 4]
widths = []
for i in range(1, len(points)):
    width = points[i] - points[i - 1]
    widths.append(width)
    print(f"piece {i}: from {points[i - 1]} to {points[i]}, width {width} min")
print("sum of widths:", sum(widths), "min")
print("mesh (largest width):", max(widths), "min")


def rate(t):
    return 2 + t                                 # litres per minute at time t


for name in ("left", "right", "middle"):
    total = F(0)
    for i in range(1, len(points)):
        lo, hi = points[i - 1], points[i]
        tag = {"left": lo, "right": hi, "middle": (lo + hi) / 2}[name]
        total = total + rate(tag) * (hi - lo)
    print(f"{name:>6} tags: {total} litres = {float(total)}")
```
<!-- out:043-01 -->
```text
piece 1: from 0 to 1, width 1 min
piece 2: from 1 to 3/2, width 1/2 min
piece 3: from 3/2 to 3, width 3/2 min
piece 4: from 3 to 4, width 1 min
sum of widths: 4 min
mesh (largest width): 3/2 min
  left tags: 55/4 litres = 13.75
 right tags: 73/4 litres = 18.25
middle tags: 16 litres = 16.0
```

- Line 1 imports the exact fraction type under the short name `F`. Say: "from fractions import Fraction as F."
- Line 3 builds the partition as a list of five fractions. `F(3, 2)` is three halves. After this line `points` holds `[0, 1, 3/2, 3, 4]`.
- Line 4 makes an empty list that will receive the widths.
- Line 5 starts a loop. `range(1, len(points))` is `range(1, 5)`, so `i` takes the values 1, 2, 3, 4: one value per piece, and `i` is the index of the piece's right end. Say: "for i from one up to but not including the number of points."
- Line 6 computes one width, right end minus left end: `points[i] - points[i - 1]`. In the first round this is `points[1] - points[0] = 1 − 0`.
- Line 7 stores the width; line 8 prints the piece. The four printed widths are the four hand results `1, 1/2, 3/2, 1`.
- Line 9 prints the sum of the widths, 4: the length of the interval, as the telescoping check predicted.
- Line 10 prints the mesh. `max(widths)` returns the largest item, `3/2`.
- Lines 13 and 14 define the rate as a function. `rate(F(3, 2))` returns `7/2`.
- Line 17 loops over the three tagging rules by name.
- Line 18 starts the running total at an exact zero. Line 19 loops over the pieces again.
- Line 20 names the two ends of the piece. `lo, hi = points[i - 1], points[i]` assigns two names in one statement.
- Line 21 builds a dictionary that holds the three possible tags for this piece and immediately looks up the one called `name`. After it `tag` holds one fraction.
- Line 22 adds one rectangle: the rate at the tag times the width. Say: "total becomes total plus rate of tag times the width."
- Line 23 prints the total as an exact fraction and as a decimal. The format `{name:>6}` right-aligns the name in six characters.

The three totals are the three hand results: `55/4`, `73/4` and `16`.

**Picture.** Look first at the black line: it is the rate, rising from 2 to 6 litres per minute. Then look at the tick marks on the horizontal axis: they are the five partition points, and they are not evenly spaced. Each striped rectangle stands on one piece. Its height is the rate at the red dot, which is the tag (here the left end of the piece), and the label inside gives height times width. The arrows under the axis are the widths; the widest one is the mesh and is printed in bold. Notice the white triangles between the tops of the rectangles and the line: they are the amount the left-tag sum misses. Conclude that a tagged sum is a sum of rectangle areas, that the error lives in the space between the rectangles and the graph, and that the widest piece has the largest missed triangle.

![A rising straight line for the flow rate with four striped rectangles of unequal width under it, a red dot at the left end of each piece, and arrows marking each width with the widest labelled mesh](../../figures/043_partition_tags.png)

**Common mistake.** Two wrong moves are common, and both are in the next snippet. The first is to count pieces and believe the sum is accurate: a partition with a thousand tiny pieces and one wide piece still has a large mesh. The second is to add the sampled rates and forget the widths.

<!-- run:043-02 -->
```python
from fractions import Fraction as F

tiny = [F(k, 2000) for k in range(1001)]         # 0, 1/2000, ..., 1000/2000 = 1/2
points = tiny + [F(1)]                           # then one jump from 1/2 to 1
widths = [points[i] - points[i - 1] for i in range(1, len(points))]
print("number of pieces:", len(widths))
print("smallest width:", min(widths))
print("mesh:", max(widths))

rates = [F(3), F(3), F(5), F(4)]                 # litres per minute on four pieces
minutes = [F(1), F(1, 2), F(3, 2), F(1)]         # the width of each piece
wrong = sum(rates)
right = sum(r * w for r, w in zip(rates, minutes))
print("sum of rates alone:", wrong, "(litres per minute; not an amount)")
print("sum of rate times width:", right, "litres")
```
<!-- out:043-02 -->
```text
number of pieces: 1001
smallest width: 1/2000
mesh: 1/2
sum of rates alone: 15 (litres per minute; not an amount)
sum of rate times width: 16 litres
```

The first partition has 1001 pieces. A thousand of them have width `1/2000`, and the last one runs from `1/2` to `1` and has width `1/2`. The mesh is `1/2`, the same as a partition with two equal pieces, so half of the interval is still covered by one rectangle. How to notice: print `max(widths)`, never only `len(widths)`. The second part adds four rates and gets 15, but 15 what? The unit is litres per minute, so the number cannot be an amount of water. The repair is to multiply each rate by the width of its own piece before adding, which gives 16 litres. How to notice: do the unit check of Idea 1 on one term of the sum. If the unit of one term is not the unit of the answer you want, a factor is missing.

**Why a researcher cares.** Three places where this exact sum, with unequal widths, appears in machine-learning work.

*Energy from power samples.* A telemetry recorder reads a graphics card's power in watts at sample times that are not evenly spaced, and energy in joules is the accumulated "watts times seconds". The speech-to-text chapter of the main tutorial does this: its recorder "integrates adjacent power samples using the trapezoid rule" ([tutorial/00_speech_to_text_on_spark.md](../../../tutorial/00_speech_to_text_on_spark.md), in the paragraph that begins "The telemetry recorder samples"). The chapter also states what the sum omits: energy outside the first and last samples. Problem 5 in "More practice" below computes such a sum.

*The area under a ROC curve.* This is the most common "area under a curve" in machine-learning papers, and it is a sum of height times width over pieces that the data chooses for you. The terms are taught here because the course has not met them yet.

A **binary classifier** is a model that gives each example a **score**: a number that is higher when the model believes the example is positive. Each example also has a true **label**: positive (1) or negative (0). To turn scores into decisions you pick a **threshold** and mark every example whose score is at least the threshold as positive. Two rates then describe the result. An example whose label is positive and that is marked positive is a **true positive**; an example whose label is negative but that is marked positive is a **false positive**. The **true positive rate**, TPR, is the number of true positives divided by the number of examples whose label is positive: the share of the positives that the model found. The **false positive rate**, FPR, is the number of false positives divided by the number of examples whose label is negative: the share of the negatives that the model wrongly flagged. A high threshold marks almost nothing (both rates near 0). A low threshold marks almost everything (both rates near 1). The **ROC curve** records the points `(FPR, TPR)` as the threshold is lowered from above the highest score to below the lowest one. For the trapezoid area used here, join successive points with straight segments. At a tied score, all tied examples cross together; interior points of a diagonal segment are interpolated, not outcomes of a deterministic threshold (Problem 6 works this case). (ROC stands for "receiver operating characteristic", a name from radar engineering.) The **area under the ROC curve**, written AUC or ROC-AUC, is the area between that path and the horizontal axis.

The area is computed with the **trapezoid rule**: on each piece of the horizontal axis, use the mean of the heights at the two ends as the height. This sum has the same form as a tagged sum, height times width added over the pieces, but the height `(f(x_{i−1}) + f(x_i))/2` replaces `f(ξ_i)`. It is not in general a tagged sum: it is the mean of the left-tag sum and the right-tag sum, and the mean of the two end heights need not be a value that the function takes anywhere on the piece. The steps of FPR are not quite a partition in the sense of this section either. Some steps have width zero (where the curve moves straight up), and a partition's widths are positive; at such an FPR value the curve has several heights, so it is not the graph of a function there. A step of width zero adds zero to the sum, so leaving those steps out gives a true partition of `[0, 1]` (the distinct FPR values) and the same total.

Eight examples are sorted by score from highest to lowest, with labels `1, 1, 0, 1, 0, 1, 0, 0`. There are 4 positives and 4 negatives. Lower the threshold past one example at a time. Passing a positive raises TPR by `1/4` and leaves FPR alone: the path moves straight up, the piece has width 0 and adds no area. Passing a negative raises FPR by `1/4`: the path moves right, and the piece has width `1/4`. The four pieces of width `1/4` have heights equal to the TPR reached when each negative is passed: `1/2`, `3/4`, `1` and `1`.

1. Piece from FPR 0 to 1/4: height `1/2`, area `1/2 × 1/4 = 1/8 = 2/16`.
2. Piece from 1/4 to 1/2: height `3/4`, area `3/4 × 1/4 = 3/16`.
3. Piece from 1/2 to 3/4: height `1`, area `1 × 1/4 = 4/16`.
4. Piece from 3/4 to 1: height `1`, area `4/16`.
5. Total: `2/16 + 3/16 + 4/16 + 4/16 = 13/16`.

<!-- run:043-03 -->
```python
from fractions import Fraction as F

scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]   # the model's scores, highest first
labels = [1, 1, 0, 1, 0, 1, 0, 0]                   # 1 = truly positive, 0 = truly negative
n_pos = sum(labels)
n_neg = len(labels) - n_pos

fpr = [F(0)]                                        # x values of the curve
tpr = [F(0)]                                        # y values of the curve
tp = fp = 0
for score, label in zip(scores, labels):
    if label == 1:
        tp += 1
    else:
        fp += 1
    fpr.append(F(fp, n_neg))
    tpr.append(F(tp, n_pos))
    print(f"mark positive when score >= {score}: FPR {fpr[-1]}, TPR {tpr[-1]}")

area = F(0)
for i in range(1, len(fpr)):
    width = fpr[i] - fpr[i - 1]
    mean_height = (tpr[i - 1] + tpr[i]) / 2
    area += mean_height * width
print("area by the trapezoid rule:", area)

wins = 0
for s_pos, l_pos in zip(scores, labels):
    for s_neg, l_neg in zip(scores, labels):
        if l_pos == 1 and l_neg == 0 and s_pos > s_neg:
            wins += 1
print("positive-negative pairs ranked correctly:", wins, "of", n_pos * n_neg, "=", F(wins, n_pos * n_neg))
```
<!-- out:043-03 -->
```text
mark positive when score >= 0.9: FPR 0, TPR 1/4
mark positive when score >= 0.8: FPR 0, TPR 1/2
mark positive when score >= 0.7: FPR 1/4, TPR 1/2
mark positive when score >= 0.6: FPR 1/4, TPR 3/4
mark positive when score >= 0.5: FPR 1/2, TPR 3/4
mark positive when score >= 0.4: FPR 1/2, TPR 1
mark positive when score >= 0.3: FPR 3/4, TPR 1
mark positive when score >= 0.2: FPR 1, TPR 1
area by the trapezoid rule: 13/16
positive-negative pairs ranked correctly: 13 of 16 = 13/16
```

- Lines 3 and 4 hold the data, already sorted by score. Lines 5 and 6 count the positives (the sum of the labels, 4) and the negatives (8 − 4 = 4).
- Lines 8 and 9 start the curve at the point (0, 0): with the threshold above every score nothing is marked positive.
- Line 10 sets two counters to zero in one statement: `tp`, true positives marked so far, and `fp`, false positives marked so far.
- Lines 11 to 18 lower the threshold past one example per round. A positive adds one to `tp`; a negative adds one to `fp`. Lines 16 and 17 append the new point as exact fractions, and line 18 prints it.
- Lines 20 to 24 are the trapezoid rule. `width` is the step in FPR, `mean_height` is the mean of the TPR at the two ends, and their product is added to `area`. When the path moves straight up the width is 0, so the product is 0 whatever the heights are.
- Lines 27 to 31 compute a different quantity by brute force: over all 16 pairs made of one positive and one negative, count the pairs in which the positive has the higher score.

Both routes print `13/16`. That agreement has a reason, and it is the meaning of the number. Each negative contributes one column of width `1/n_neg`. The height of its column is the TPR at the moment the threshold passes that negative: the share of the positives that have a higher score than this negative. So the column's area is (the number of positives that outrank this negative) divided by `n_pos × n_neg`, and adding the columns counts every correctly ordered pair once. **The area under the ROC curve is the share of positive–negative pairs that the model ranks in the right order.** A model that ranks every positive above every negative scores 1; a model whose scores carry no information scores about 1/2. The main tutorial states the same sweep in [section 27 of the classical machine-learning chapter](../../../tutorial/00_classical_ml_foundations.md#metrics), including the half credit that the trapezoid gives to tied scores (Problem 6 below works a tie).

![A staircase ROC curve from the origin to the top right corner with four striped columns under it labelled with their heights times their widths, and a dashed diagonal for a model that guesses](../../figures/043_roc_trapezoids.png)

Look first at the black staircase: each dot is the point reached after lowering the threshold past one more example. The horizontal axis is the false positive rate and the vertical axis is the true positive rate, and both run from 0 to 1. The four striped columns are the pieces of the sum, labelled height × width. The dashed diagonal is the curve of a model that guesses. Conclude that "AUC" is a finite sum of height times width over pieces whose end points the data chose.

What goes wrong in research when this is misunderstood: areas computed with different rules are compared as if they were the same quantity. The tutorial's section 27 warns that the stepwise sum used for average precision and a trapezoid sum over the precision–recall curve are different interpolations and give different numbers. When you read or report an "area under the curve", name the curve, the partition (which thresholds) and the rule.

## Bounds avoid guessing the right sample point

Assume f is bounded on [a,b]. On each subinterval define `m_i=inf f` and `M_i=sup f`, the greatest lower and least upper bounds of its values there. They exist by completeness because the interval is nonempty and f is bounded. The bounds need not be attained if f is discontinuous. For continuous f on a closed interval they are attained by the extreme-value theorem.

The **lower sum** and **upper sum** are:

```text
L(f,P) = Σ_i m_i Δx_i
U(f,P) = Σ_i M_i Δx_i.
```

Every tagged sum for P lies between them. The inequality remains true for negative values: multiplying `m_i≤f(ξ_i)≤M_i` by positive Δx_i preserves order, and then we add. Lower and upper refer to numerical bounds, not the absolute sizes of rectangles.

A **refinement** adds partition points. It cannot lower L or raise U. To see this for a split interval, both new lower bounds are at least its old lower bound, and the new widths sum to the old width. The analogous upper-bound argument reverses the comparison. Repeating this reasoning handles multiple added points.

Two unrelated partitions have a common refinement obtained by taking the union of their points. Consequently, every lower sum is at most every upper sum, even if they came from different partitions. If P and Q have common refinement R, then `L(f,P)≤L(f,R)≤U(f,R)≤U(f,Q)`.

### Step by step: lower sums, upper sums and refinement

A tagged sum depends on which sample points you happened to choose. This section removes the choice. On each piece it uses the smallest possible height and the largest possible height, and so it produces two numbers that every tagged sum must lie between. There are five ideas: the bounds `m_i` and `M_i` on one piece, the two sums, the proof that every tagged sum lies between them, what happens when a point is added, and how to compare two unrelated partitions.

#### Idea 1: the greatest lower bound and the least upper bound on one piece

**Say it aloud.** Read `m_i=inf f` as "m i equals the infimum of f on piece i", and by meaning as "the greatest number that is less than or equal to every value f takes on piece i". Read `M_i=sup f` as "capital M i equals the supremum of f on piece i", and by meaning as "the least number that is greater than or equal to every value f takes on piece i". Say "inf" as "inf" and "sup" as "soup" or "sup". Do not read them as "minimum" and "maximum" unless you know the value is reached: a minimum must be one of the function's values, and an infimum need not be.

**How to think about it.**

1. *What kind of object is `m_i`?* One number for each piece. It belongs to the pair (function, piece), not to any single point.
2. *Why does it exist?* [Lesson 037](037_real_numbers_sequences_and_completeness.md) stated the completeness axiom: every nonempty set of real numbers that has an upper bound has a least upper bound, and the same holds for lower bounds. The set here is the set of values `f(x)` for `x` in the piece. It is nonempty because the piece contains points. It is bounded because the section assumes `f` is bounded. This is the place where the hypothesis "f is bounded" is used. If `f` is unbounded, every finite partition has a piece with no finite supremum or no finite infimum, so the corresponding upper or lower sum is unavailable. For example, let `f(0) = 0` and `f(x) = −1/x` for `0 < x ≤ 1`. On `[0, 1]` its supremum is 0, so the one-piece upper sum is 0. But `f(1/n) = −n` has no finite lower bound, so there is no lower sum.
3. *When is the bound a value of the function?* When `f` is continuous on the closed piece, the extreme value theorem of [lesson 038](038_limits_and_continuity.md) says a largest and a smallest value are reached. Then `m_i` is the minimum and `M_i` is the maximum.
4. *What is the smallest example where it is not reached?* Take `f(x) = x` for `0 ≤ x < 1` and `f(1) = 0`, on the piece `[0, 1]`. The values are all numbers in `[0, 1)`. The supremum is 1, and no point has the value 1.
5. *How do you find the bounds in practice?* For a function that increases on the piece, the smallest value is at the left end and the largest at the right end. For a function that decreases, the other way round. For a function that turns around inside the piece, the ends are not enough: you must also look at the turning point (see the common mistake at the end of this part).

#### Idea 2: the lower sum and the upper sum

**Say it aloud.** Read `L(f,P) = Σ_i m_i Δx_i` as "L of f and P equals the sum over i of m i times delta x i", and by meaning as "the lower sum of the function f for the partition P: on each piece use the greatest lower bound as the height, multiply by the width, and add". Read `U(f,P) = Σ_i M_i Δx_i` the same way with "upper" and "least upper bound". The two letters in the brackets are a reminder that the number depends on the function and on the partition, and on nothing else. No tags appear.

**How to think about it.**

1. *What kind of object is `L(f,P)`?* One number, fully determined by `f` and `P`.
2. *What are the pictures?* When `f` is positive, `L` is the total area of the tallest rectangles that fit under the graph, one per piece, and `U` is the total area of the shortest rectangles that cover the graph.
3. *What is it not saying?* "Lower" and "upper" describe the order of the two numbers, `L ≤ U`. They do not describe rectangle sizes. For a negative function the lower sum is the one whose rectangles are longer (the example below shows this).

**By hand, every step.** Take `f(x) = x²` on `[0, 1]` with four equal pieces. The function increases on `[0, 1]`: if `0 ≤ x < y` then `x² < y²`. So on each piece the infimum is the value at the left end and the supremum is the value at the right end.

1. The partition points are `0, 1/4, 1/2, 3/4, 1`, and every width is `1/4`.
2. Left-end values: `0² = 0`, `(1/4)² = 1/16`, `(1/2)² = 1/4`, `(3/4)² = 9/16`. These are `m₁, m₂, m₃, m₄`.
3. Right-end values: `(1/4)² = 1/16`, `(1/2)² = 1/4`, `(3/4)² = 9/16`, `1² = 1`. These are `M₁, M₂, M₃, M₄`.
4. Lower products `m_i × 1/4`: `0`, `1/64`, `1/16 = 4/64`, `9/64`.
5. Lower sum: `0 + 1/64 + 4/64 + 9/64 = 14/64 = 7/32`. (Add the numerators; divide numerator and denominator by 2.)
6. Upper products `M_i × 1/4`: `1/64`, `4/64`, `9/64`, `1/4 = 16/64`.
7. Upper sum: `1/64 + 4/64 + 9/64 + 16/64 = 30/64 = 15/32`.
8. Gap: `U − L = 15/32 − 7/32 = 8/32 = 1/4`.

Check by a different route. Subtract piece by piece instead of sum by sum: `U − L = Σ (M_i − m_i)Δx_i = (1/16 − 0 + 1/4 − 1/16 + 9/16 − 1/4 + 1 − 9/16) × 1/4`. Inside the bracket each inner value appears once with a plus sign and once with a minus sign (a telescoping sum), which leaves `1 − 0 = 1`. So the gap is `1 × 1/4 = 1/4`. The check agrees.

As decimals: `L = 0.21875` and `U = 0.46875`. Whatever number deserves to be called the accumulated amount of `x²` over `[0, 1]`, it is between these two.

Now a negative function, to see what "lower" means. Take `g(x) = −x²` on `[0, 1]` with two equal pieces of width `1/2`.

1. On `[0, 1/2]` the values of `g` run from `g(0) = 0` down to `g(1/2) = −1/4`. So `m₁ = −1/4` and `M₁ = 0`.
2. On `[1/2, 1]` the values run from `−1/4` down to `g(1) = −1`. So `m₂ = −1` and `M₂ = −1/4`.
3. Lower sum: `(−1/4)(1/2) + (−1)(1/2) = −1/8 − 4/8 = −5/8`.
4. Upper sum: `(0)(1/2) + (−1/4)(1/2) = −1/8`.
5. Order: `−5/8 < −1/8`, so `L < U` as always. The lower sum is the number further to the left on the number line. Its rectangles are the longer ones.

**In Python, line by line.** Plain Python with exact fractions. The snippet prints, for each piece, the three heights `m`, `f(tag)` and `M` and the two products, so you can compare each line with the hand table.

<!-- run:043-04 -->
```python
from fractions import Fraction as F


def f(x):
    return x * x


n = 4
lower = upper = tagged = F(0)
for i in range(1, n + 1):
    left, right = F(i - 1, n), F(i, n)
    width = right - left
    m_i = f(left)                 # x*x increases on [0, 1]: smallest value at the left end
    M_i = f(right)                # largest value at the right end
    tag = (left + right) / 2
    lower += m_i * width
    upper += M_i * width
    tagged += f(tag) * width
    print(f"piece {i}: [{left}, {right}]  m={m_i}  f(tag)={f(tag)}  M={M_i}  "
          f"m*w={m_i * width}  M*w={M_i * width}")
print("L =", lower, " tagged sum =", tagged, " U =", upper)
print("L <= tagged <= U:", lower <= tagged <= upper)
print("U - L =", upper - lower)
```
<!-- out:043-04 -->
```text
piece 1: [0, 1/4]  m=0  f(tag)=1/64  M=1/16  m*w=0  M*w=1/64
piece 2: [1/4, 1/2]  m=1/16  f(tag)=9/64  M=1/4  m*w=1/64  M*w=1/16
piece 3: [1/2, 3/4]  m=1/4  f(tag)=25/64  M=9/16  m*w=1/16  M*w=9/64
piece 4: [3/4, 1]  m=9/16  f(tag)=49/64  M=1  m*w=9/64  M*w=1/4
L = 7/32  tagged sum = 21/64  U = 15/32
L <= tagged <= U: True
U - L = 1/4
```

- Lines 4 and 5 define `f`. `x * x` is used instead of `x ** 2`; both give the same exact fraction.
- Line 8 sets the number of pieces. Line 9 sets three running totals to an exact zero in one statement. Say: "lower, upper and tagged all start at zero."
- Line 10 loops over the pieces, `i` from 1 to 4.
- Line 11 computes the two ends of piece `i` as `(i − 1)/n` and `i/n`. `F(i - 1, n)` builds the fraction directly from two whole numbers.
- Line 13 takes the infimum at the left end and line 14 the supremum at the right end. The comments state why this is allowed: the function increases on `[0, 1]`. For another function these two lines would be wrong.
- Line 15 picks the midpoint as the tag.
- Lines 16 to 18 add one rectangle to each of the three totals.
- Lines 19 and 20 print the piece. The f-string is split over two lines; Python joins two neighbouring string literals into one.
- Line 21 prints the three sums; line 22 prints the result of the chained comparison `lower <= tagged <= upper`, which is `True` exactly when both inequalities hold. Line 23 prints the gap.

The lower sum `7/32`, the upper sum `15/32` and the gap `1/4` match the hand calculation. The midpoint tagged sum is `21/64`. As a fraction over 64 the three numbers are `14/64 ≤ 21/64 ≤ 30/64`.

**Picture.** Look at the left panel first, `n = 4`. The black curve is `x²`. The striped blue rectangles are the lower sum: on each piece, the tallest rectangle that stays under the curve. The dotted orange blocks on top of them are what the upper sum adds: on each piece the upper rectangle is the blue one plus the orange one. The title of each panel gives `L`, `U` and the gap as exact fractions. Now move to the middle and right panels, `n = 8` and `n = 16`. The orange blocks get thinner. Their total area is the gap `U − L`, and it halves each time: `1/4`, `1/8`, `1/16`. Conclude two things. The curve's accumulated amount is trapped between the blue total and the blue-plus-orange total. And the trap closes as the pieces get narrower.

![Three panels for four, eight and sixteen equal pieces: striped rectangles under the curve x squared for the lower sum, with dotted blocks on top that complete the upper sum; the dotted blocks get thinner from left to right](../../figures/043_lower_upper_4_8_16.png)

#### Idea 3: every tagged sum lies between the lower sum and the upper sum

**Say it aloud.** Read `L(f,P) ≤ Σ_i f(ξ_i)Δx_i ≤ U(f,P)` as "the lower sum is less than or equal to the tagged sum, which is less than or equal to the upper sum". By meaning: "no choice of sample points can produce a sum outside the two bounds".

**By hand, every step.** This is a proof. *To show:* for a bounded `f`, a partition `P` and any tags, `L ≤ tagged sum ≤ U`. *May be assumed:* the definitions of `m_i`, `M_i`, and that every width is positive.

1. Fix a piece `i` and its tag `ξ_i`. The tag is a point of the piece. (Definition of a tag.)
2. `m_i ≤ f(ξ_i)`, because `m_i` is a lower bound of all values of `f` on the piece and `f(ξ_i)` is one of those values. (Definition of a lower bound.)
3. `f(ξ_i) ≤ M_i`, for the same reason with the upper bound.
4. Multiply the chain `m_i ≤ f(ξ_i) ≤ M_i` by the width `Δx_i`. The width is positive, and multiplying an inequality by a positive number keeps its direction ([lesson 007](../01_foundations/007_expressions_equations_and_inequalities.md)). Result: `m_iΔx_i ≤ f(ξ_i)Δx_i ≤ M_iΔx_i`. This is the one place where the positivity of the widths is used. A negative width would reverse both inequalities.
5. Add the chains for `i = 1, …, n`. Adding inequalities that point the same way gives an inequality that points the same way. Result: `Σ m_iΔx_i ≤ Σ f(ξ_i)Δx_i ≤ Σ M_iΔx_i`, which is the claim.

Notice what the proof did not use. It did not use that `f` is positive, continuous or increasing. Step 4 multiplies by the width, which is positive, never by a height, which may be negative. That is why the result holds for negative values.

Check with numbers: for `x²` and four pieces the three tagged sums with left, midpoint and right tags are `7/32`, `21/64` and `15/32`, and all three satisfy `7/32 ≤ sum ≤ 15/32`. The left-tag sum equals `L` and the right-tag sum equals `U` here because the function increases.

#### Idea 4: refinement can only tighten the bounds

**Say it aloud.** "A refinement of P is a partition that contains every point of P and possibly more." The claim `L(f,P) ≤ L(f,R)` and `U(f,R) ≤ U(f,P)` reads: "refining cannot lower the lower sum and cannot raise the upper sum".

**How to think about it.** The key question is: what happens to the bound on a piece when the piece gets smaller? A smaller piece contains fewer values of `f`. With fewer values to stay below, the greatest lower bound can only stay the same or rise. With fewer values to stay above, the least upper bound can only stay the same or fall. Everything else is bookkeeping with widths.

**By hand, every step.** *To show:* adding one point `c` inside one piece `[x_{i−1}, x_i]` does not lower `L`. *May be assumed:* the definitions.

1. Before the split, the piece contributes `m_i (x_i − x_{i−1})` to `L`.
2. After the split there are two pieces, `[x_{i−1}, c]` and `[c, x_i]`. Call their infima `m′` and `m″`. Together they contribute `m′(c − x_{i−1}) + m″(x_i − c)`.
3. `m′ ≥ m_i`. Reason: `m_i` is a lower bound for the values of `f` on the whole old piece, so it is also a lower bound for the values on the left part; `m′` is the greatest lower bound on the left part, so it is at least as large as any lower bound there. The same argument gives `m″ ≥ m_i`.
4. Multiply each inequality by its positive width and add: `m′(c − x_{i−1}) + m″(x_i − c) ≥ m_i(c − x_{i−1}) + m_i(x_i − c)`. (Positive widths keep the direction.)
5. Factor `m_i` out of the right side: `m_i[(c − x_{i−1}) + (x_i − c)] = m_i(x_i − x_{i−1})`. (Distributive law; the two widths add to the old width because `c` cancels.)
6. So the new contribution is at least the old contribution. All other pieces are unchanged. Therefore `L` did not fall.
7. For `U`, repeat with suprema: `M′ ≤ M_i` and `M″ ≤ M_i`, so the new contribution is at most the old one and `U` did not rise.
8. A refinement that adds several points is a chain of single additions, so the result holds for every refinement.

Now the same thing with numbers. Take `f(x) = x²` and the partition `P = (0, 1/2, 1)`. Add the point `3/4`.

1. Before: `L = 0 × 1/2 + 1/4 × 1/2 = 1/8 = 8/64`, and `U = 1/4 × 1/2 + 1 × 1/2 = 5/8 = 40/64`.
2. After, the piece `[1/2, 1]` becomes `[1/2, 3/4]` with `m = 1/4`, `M = 9/16`, and `[3/4, 1]` with `m = 9/16`, `M = 1`. Each has width `1/4`.
3. New `L = 0 × 1/2 + 1/4 × 1/4 + 9/16 × 1/4 = 0 + 4/64 + 9/64 = 13/64`. It rose by `13/64 − 8/64 = 5/64`.
4. New `U = 1/4 × 1/2 + 9/16 × 1/4 + 1 × 1/4 = 8/64 + 9/64 + 16/64 = 33/64`. It fell by `40/64 − 33/64 = 7/64`.
5. The gap went from `40/64 − 8/64 = 32/64` to `33/64 − 13/64 = 20/64`.

Check by a different route: the gain in `L` is one rectangle, of width `1 − 3/4 = 1/4` and height `9/16 − 1/4 = 5/16`, with area `5/64`. The loss in `U` is one rectangle of width `3/4 − 1/2 = 1/4` and height `1 − 9/16 = 7/16`, with area `7/64`. Both agree with steps 3 and 4.

**Picture.** The left panel shows the lower sum on the piece `[1/2, 1]`. The striped blue rectangle is the old lower rectangle, of height `f(1/2) = 1/4`. The dashed vertical line is the new point `3/4`. To the right of it, the lower bound rises to `f(3/4) = 9/16`, and the cross-hatched green rectangle is the area gained, `5/64 = 0.078125`. The right panel shows the upper sum on the same piece. The dotted orange rectangle is the old upper rectangle of height 1. To the left of the new point the upper bound falls to `9/16`, and the cross-hatched red rectangle is the area removed, `7/64 = 0.109375`. Conclude that one extra point moves the two bounds toward each other and never apart.

![Two panels for the piece from one half to one of the curve x squared: on the left a cross-hatched rectangle is gained by the lower sum after a new point at three quarters; on the right a cross-hatched rectangle is removed from the upper sum](../../figures/043_refinement.png)

#### Idea 5: any lower sum is at most any upper sum

**Say it aloud.** "For any two partitions P and Q of the same interval, the lower sum for P is less than or equal to the upper sum for Q." The chain `L(f,P)≤L(f,R)≤U(f,R)≤U(f,Q)` reads: "L of P is at most L of R, which is at most U of R, which is at most U of Q", where `R` is the common refinement.

**How to think about it.** For one partition, `L ≤ U` is Idea 3. The new question is about two unrelated partitions: could a lower sum from one of them be larger than an upper sum from the other? The method is to build a third partition that refines both, and to walk through it. The **common refinement** `R` of `P` and `Q` is the partition whose points are all the points of `P` together with all the points of `Q`, sorted, with repeats removed. `R` refines `P` (it contains every point of `P`) and it refines `Q`.

**By hand, every step.** With `f(x) = x²`, `P = (0, 1/2, 1)` and `Q = (0, 1/3, 2/3, 1)`.

1. Union of the points, sorted: `R = (0, 1/3, 1/2, 2/3, 1)`. Its widths are `1/3, 1/6, 1/6, 1/3`.
2. `L(P) = 0 × 1/2 + 1/4 × 1/2 = 1/8`.
3. `U(Q) = 1/9 × 1/3 + 4/9 × 1/3 + 1 × 1/3 = 1/27 + 4/27 + 9/27 = 14/27`.
4. `L(R) = 0 × 1/3 + 1/9 × 1/6 + 1/4 × 1/6 + 4/9 × 1/3`. With the common denominator 216: `0 + 4/216 + 9/216 + 32/216 = 45/216 = 5/24`.
5. `U(R) = 1/9 × 1/3 + 1/4 × 1/6 + 4/9 × 1/6 + 1 × 1/3 = 8/216 + 9/216 + 16/216 + 72/216 = 105/216 = 35/72`.
6. The exact chain is `1/8 ≤ 5/24 ≤ 35/72 ≤ 14/27`. To four decimal places the values are `0.1250`, `0.2083`, `0.4861`, `0.5185`; the last three are rounded.
7. The first inequality is Idea 4 (R refines P). The middle one is Idea 3 (one partition). The last one is Idea 4 (R refines Q).

**In Python, line by line.** The snippet handles `x²` on any interval, including intervals that contain 0, where the function turns around.

<!-- run:043-05 -->
```python
from fractions import Fraction as F


def inf_sup_square(lo, hi):
    """Smallest and largest value of x*x on [lo, hi]."""
    ends = [lo * lo, hi * hi]
    smallest = F(0) if lo <= 0 <= hi else min(ends)
    return smallest, max(ends)


def lower_upper(points):
    lower = upper = F(0)
    for i in range(1, len(points)):
        m_i, M_i = inf_sup_square(points[i - 1], points[i])
        width = points[i] - points[i - 1]
        lower += m_i * width
        upper += M_i * width
    return lower, upper


P = [F(0), F(1, 2), F(1)]
Q = [F(0), F(1, 3), F(2, 3), F(1)]
R = sorted(set(P) | set(Q))
for name, points in (("P", P), ("Q", Q), ("R", R)):
    lower, upper = lower_upper(points)
    print(name, [str(x) for x in points], " L =", lower, " U =", upper)
LP, UP = lower_upper(P)
LQ, UQ = lower_upper(Q)
LR, UR = lower_upper(R)
print("L(P) <= L(R) <= U(R) <= U(Q):", LP <= LR <= UR <= UQ)
print("L(Q) <= L(R) <= U(R) <= U(P):", LQ <= LR <= UR <= UP)

S = [F(-1), F(-1, 2), F(1, 4), F(1)]
for i in range(1, len(S)):
    smallest, largest = inf_sup_square(S[i - 1], S[i])
    print(f"on [{S[i - 1]}, {S[i]}]: inf {smallest}, sup {largest}")
```
<!-- out:043-05 -->
```text
P ['0', '1/2', '1']  L = 1/8  U = 5/8
Q ['0', '1/3', '2/3', '1']  L = 5/27  U = 14/27
R ['0', '1/3', '1/2', '2/3', '1']  L = 5/24  U = 35/72
L(P) <= L(R) <= U(R) <= U(Q): True
L(Q) <= L(R) <= U(R) <= U(P): True
on [-1, -1/2]: inf 1/4, sup 1
on [-1/2, 1/4]: inf 0, sup 1/4
on [1/4, 1]: inf 1/16, sup 1
```

- Lines 4 to 8 return the infimum and the supremum of `x²` on `[lo, hi]`. Line 6 squares the two ends. Line 7 is the important one: if `lo ≤ 0 ≤ hi`, the smallest value is `0`, attained at `x = 0`. This point is interior when `lo < 0 < hi`, and an endpoint when `lo = 0` or `hi = 0`. For example, on the first piece of `P`, `[0, 1/2]`, the minimum is at the left endpoint. If the piece does not contain 0, the smallest value is the smaller end value. The largest value of `x²` on an interval is always at an end, so line 8 returns `max(ends)`.
- Lines 11 to 18 compute `L` and `U` for a list of partition points, one piece per round.
- Lines 21 and 22 are the two partitions. Line 23 builds the common refinement: `set(P) | set(Q)` is the union of the two sets of points (repeats disappear in a set), and `sorted` puts them in increasing order.
- Lines 24 to 26 print the three partitions with their sums. `[str(x) for x in points]` turns each fraction into text such as `'1/3'` so that the list prints compactly.
- Lines 27 to 31 test the chain both ways round.
- Lines 33 to 36 print the bounds of `x²` on three pieces of `[−1, 1]`.

The printed values match the hand results: `L(P) = 1/8`, `U(Q) = 14/27`, `L(R) = 5/24`, `U(R) = 35/72`.

**Common mistake.** Taking the infimum of a piece from its two end values when the function is not monotone on the piece. Look at the last three lines of the output above. On `[−1/2, 1/4]` the end values of `x²` are `1/4` and `1/16`, and the smaller of them is `1/16`. The true infimum is `0`, reached at `x = 0` inside the piece, and the function prints `inf 0, sup 1/4`. A program that used `min(ends)` there would give a "lower sum" that is too large, and it might even exceed the true integral, which destroys the meaning of a bound. How to notice: ask whether the function increases or decreases on the whole piece. If you cannot prove that it does, the end values are only two samples, not bounds. The repair is to find where the function turns (for a differentiable function, where the derivative is zero, [lesson 042](042_mean_value_and_taylor_theorems.md)) and include those points, or to cut the partition at those points so that the function is monotone on every piece.

**Why a researcher cares.** A lower sum and an upper sum are a certificate: the true value is provably inside the interval `[L, U]`, whatever it is. A single tagged sum, or a single number printed by a numerical integrator, carries no such guarantee. The habit of asking "do I have a two-sided bound or only an estimate?" transfers directly to evaluation. A mean validation loss computed from a sample is an estimate, not a bound; [Chapter 42](../../../tutorial/42_evaluation.md) of the main tutorial treats an accuracy as an estimate from a sample of items and attaches an uncertainty to it. In numerical work the same habit shows up as checking an approximation from both sides before trusting its digits.

## Integrability asks whether the bounds meet

Define the **lower integral** as the supremum of all lower sums and the **upper integral** as the infimum of all upper sums. These are finite: if |f|≤C, all sums are bounded in magnitude by C(b−a). The common-refinement argument gives lower integral≤upper integral.

The bounded function is **Riemann integrable** when these two numbers agree. Their common value is the **definite integral**, written `∫_a^b f(x) dx`. Read it as “the integral from a to b of f of x, with respect to x.” The symbol dx identifies the integration variable and the widths whose limit is being taken. At this stage it is not a separately defined nonzero infinitesimal number.

An equivalent test is: for every ε>0 there is a partition P with `U(f,P)−L(f,P)<ε`. One direction follows because the integral bounds lie between every lower and upper sum. In the other direction, if both integral bounds equal I, choose a lower sum greater than I−ε/2 and an upper sum less than I+ε/2 using the definitions of supremum and infimum. A common refinement brings their gap below ε. This supplies a usable approximation criterion, not merely a new name for an answer.

Not every bounded function is integrable under this definition. Boundedness prevents infinite heights; it does not force upper and lower sums to approach each other. More general integration theories will arrive in the analysis track, with their own definitions and assumptions.

### Step by step: when do the bounds meet?

The last section produced, for one function, a whole collection of lower sums (one for each partition) and a whole collection of upper sums. This section asks what the best lower sum and the best upper sum are, and defines the integral as their common value when there is one. There are four ideas: the lower and upper integrals, the definition and its notation, the ε test, and a bounded function that fails the test.

#### Idea 1: the lower integral and the upper integral

**Say it aloud.** "The lower integral of f over a to b is the supremum of the lower sums, taken over all partitions of the interval." "The upper integral is the infimum of the upper sums, taken over all partitions." A common way to write them is `sup_P L(f,P)` and `inf_P U(f,P)`, read "the sup over P of L of f and P" and "the inf over P of U of f and P".

**How to think about it.**

1. *What kind of object is the lower integral?* One number. It is the least upper bound of the set of lower-sum values from all possible partitions. There are infinitely many partitions, but different partitions can give the same value, so this set need not be infinite. For the constant function `f(x) = 3` on `[0, 1]`, every partition gives `L(f,P) = Σ 3Δx_i = 3Σ Δx_i = 3`. The set of lower-sum values is then the singleton `{3}`: a set with one member.
2. *Why "supremum" of the lower sums and not "infimum"?* Every lower sum is an underestimate. Refining makes lower sums rise (Idea 4 of the last part). The best underestimate is the largest one, and if no single partition reaches a largest value, the least upper bound stands in for it.
3. *Why does the supremum exist?* By completeness (lesson 037) a nonempty set of real numbers with an upper bound has a least upper bound. The set of lower sums is nonempty (any partition gives one). It has an upper bound: by Idea 5 of the last part, every lower sum is at most any one upper sum you care to fix. The original text gives another bound: if `|f| ≤ C` then every sum has size at most `C(b − a)`, because each height has size at most `C` and the widths add to `b − a`.
4. *Which is larger?* Lower integral ≤ upper integral. Reason: fix any partition `Q`. Every lower sum is at most `U(f,Q)`, so `U(f,Q)` is an upper bound of the set of lower sums, so the least upper bound (the lower integral) is at most `U(f,Q)`. That holds for every `Q`, so the lower integral is a lower bound of the set of upper sums, so it is at most their greatest lower bound (the upper integral).
5. *What is it not saying?* It does not say the two are equal. Whether they are equal is exactly the question of integrability.

#### Idea 2: the definition of the integral and how to read `∫_a^b f(x) dx`

**Say it aloud.** Read `∫_a^b f(x) dx` symbol by symbol as "the integral from a to b of f of x, d x". By meaning: "the single number that every lower sum of f on the interval from a to b stays below or equal to, and every upper sum stays above or equal to". The sign ∫ is a stretched letter S, for "sum". Say the bounds bottom first: "from a to b". Do not say "f of x times d x" as if `dx` were a number being multiplied; at this stage `dx` is punctuation. It closes the expression, and it names the variable whose widths `Δx` were used in the sums.

**How to think about it.**

1. *What kind of object is `∫_a^b f(x) dx`?* A number, when `a`, `b` and `f` are given. It is not a function of `x`. The letter `x` is a **dummy variable**: it is used inside the expression and has no value outside it, in the same way that `k` is used up inside `Σ_{k=1}^{n} k²` ([lesson 015](../02_algebra/015_sequences_sums_and_recurrences.md)). `∫_0^1 x² dx` and `∫_0^1 t² dt` are the same number.
2. *What are its inputs?* A function and an interval. Its unit is the unit of `f` times the unit of `x`.
3. *What is the definition, precisely?* A bounded function `f` on `[a, b]` is **Riemann integrable** when the lower integral equals the upper integral. The common value is the **definite integral**.
4. *What would break it?* An unbounded function has no upper sums or no lower sums, so the definition does not apply to it. A bounded function can still fail, if the lower and upper integrals differ (Idea 4 gives one).
5. *What is it not saying?* The definition does not mention antiderivatives, areas or limits of one particular rule. The link to derivatives is a theorem proved in [lesson 044](044_fundamental_theorem_and_integration_methods.md), not part of the meaning.

How the pieces of the notation correspond to the pieces of a sum:

| In the sum `Σ_{i=1}^{n} f(ξ_i) Δx_i` | In the integral `∫_a^b f(x) dx` |
|---|---|
| `Σ`, a Greek S for "sum" | `∫`, a stretched S |
| the index runs over the pieces from 1 to n | the bounds a and b say where the pieces start and end |
| `f(ξ_i)`, the height at a sample point | `f(x)`, the height at a point |
| `Δx_i`, the width of a piece | `dx`, a reminder of the widths |

#### Idea 3: the ε test for integrability

**Say it aloud.** Read "for every ε>0 there is a partition P with `U(f,P)−L(f,P)<ε`" as "for every positive epsilon there is a partition P such that the upper sum minus the lower sum is less than epsilon". By meaning: "you can make the two bounds as close as anyone demands by choosing the partition well". The order of the words matters: the tolerance ε is named first, and the partition is chosen afterwards and may depend on ε. [Lesson 038](038_limits_and_continuity.md) made the same point about the order of "for every" and "there is".

**How to think about it.** The definition compares the supremum of all lower sums with the infimum of all upper sums, taking all partitions into account. This is hard to check directly. The test replaces it with a task you can do: exhibit one good partition for each tolerance. The statement is an "if and only if": integrable implies the test, and the test implies integrable. Each direction needs its own argument.

**By hand, every step.** *Direction 1. To show:* if for every ε > 0 some partition has `U − L < ε`, then the lower integral equals the upper integral. Write `I_low` for the lower integral and `I_up` for the upper integral.

1. Take any ε > 0 and a partition `P` with `U(f,P) − L(f,P) < ε`. (Hypothesis.)
2. `L(f,P) ≤ I_low`, because `I_low` is an upper bound of all lower sums. (Definition of supremum.)
3. `I_up ≤ U(f,P)`, because `I_up` is a lower bound of all upper sums. (Definition of infimum.)
4. `I_low ≤ I_up`. (Idea 1, point 4.)
5. Chain steps 2, 4 and 3: `L(f,P) ≤ I_low ≤ I_up ≤ U(f,P)`.
6. So the distance `I_up − I_low` is at least 0 and at most `U(f,P) − L(f,P)`, which is less than ε. (Two numbers that both lie between `L` and `U` are no further apart than `L` and `U` are.)
7. The number `I_up − I_low` does not depend on ε, and it is less than every positive ε and at least 0. The only such number is 0. (If it were a positive number `d`, choosing `ε = d` would give `d < d`, which is false.)
8. Therefore `I_low = I_up`, and `f` is integrable.

*Direction 2. To show:* if `I_low = I_up = I`, then for every ε > 0 some partition has `U − L < ε`.

1. Take any ε > 0. The number `I − ε/2` is smaller than `I`, and `I` is the least upper bound of the lower sums, so `I − ε/2` is not an upper bound of them. Therefore some partition `P₁` has `L(f,P₁) > I − ε/2`. (Lesson 037: a supremum has members of the set arbitrarily close below it.)
2. In the same way `I + ε/2` is not a lower bound of the upper sums, so some partition `P₂` has `U(f,P₂) < I + ε/2`.
3. `P₁` and `P₂` are usually different partitions. Let `R` be their common refinement.
4. `L(f,R) ≥ L(f,P₁) > I − ε/2`. (Refinement does not lower the lower sum.)
5. `U(f,R) ≤ U(f,P₂) < I + ε/2`. (Refinement does not raise the upper sum.)
6. Subtract: `U(f,R) − L(f,R) < (I + ε/2) − (I − ε/2) = ε`. (Subtracting a larger number gives a smaller result; then `I` cancels.)
7. `R` is the required partition.

Where each ingredient was used: completeness gave the supremum of the lower sums and the infimum of the upper sums. Lower sums arbitrarily close to their supremum gave `P₁`; upper sums arbitrarily close to their infimum gave `P₂`. The refinement result made one partition out of two. The split into two halves of ε is a standard device: when two errors will be added, give each half of the budget.

Now the test with numbers. For `f(x) = x²` on `[0, 1]` with `n` equal pieces the gap is `U − L = 1/n` (computed for `n = 4` above and proved for every `n` in the section after next). Make the gap less than `ε = 1/100`.

1. Requirement: `1/n < 1/100`.
2. Both sides are positive, so taking reciprocals reverses the inequality: `n > 100`. (Lesson 007.)
3. The smallest whole number that works is `n = 101`. With `n = 100` the gap equals `1/100`, and the test asks for strictly less.

The partition depends on ε: a smaller ε needs a larger `n`. That is allowed, and it is the reason the tolerance is named first.

#### Idea 4: a bounded function whose bounds never meet

The original text says that not every bounded function is integrable and gives no example. Here is the standard one. Define `D(x) = 1` when `x` is a rational number and `D(x) = 0` when `x` is irrational, for `x` in `[0, 1]`. (A **rational** number is a quotient `p/q` of two integers with `q ≠ 0`, such as `3/4`, `−5/2` or `7 = 7/1`; an **irrational** number is a real number that is not. [Lesson 010](../02_algebra/010_proofs_and_counterexamples.md) proved that `√2` is irrational.) This function is known as the Dirichlet function.

**Say it aloud.** "D of x is one if x is rational and zero if x is irrational." By meaning: "an indicator that tells the two kinds of real number apart."

**How to think about it.** `D` is bounded: every value is 0 or 1. The question is what `m_i` and `M_i` are on a piece. That depends on which kinds of number the piece contains, and the answer is: both kinds, however narrow the piece is.

*Every interval of positive width contains a rational number.* Let the interval be `[c, d]` with `d − c > 0`. By the Archimedean property (lesson 037) there is a positive whole number `N` with `1/N < d − c`. The numbers `0, 1/N, 2/N, 3/N, …` advance in steps of `1/N`, which is shorter than the interval, so they cannot jump over it: one of them lands inside. It is a quotient of whole numbers. (This uses `c ≥ 0`, which holds for every piece of a partition of `[0, 1]`, the only intervals needed here. For an interval to the left of 0, such as `[−2, −1]`, the numbers `0, 1/N, 2/N, …` never enter it; use the negative multiples `0, −1/N, −2/N, …` instead, which with `N = 2` reach `−3/2` inside `[−2, −1]`. So the statement holds for every interval.)

*Every interval of positive width contains an irrational number.* Take a rational `r` in the left half of the interval, and a positive whole number `M` so large that `√2/M` is less than half the width. Then `r + √2/M` is inside the interval. It is irrational: if it were a rational number `s`, then `√2 = M(s − r)` would be rational, which contradicts lesson 010.

Why `r + √2/M` is inside, one inequality at a time. Write `w = d − c` for the width.

1. `r` is in the left half: `c ≤ r ≤ c + w/2`. (A rational in the left half exists by the previous paragraph, applied to the interval `[c, c + w/2]`, which has positive width `w/2`.)
2. `M` is positive, so `√2/M > 0`. Add it to `c ≤ r`: `c < r + √2/M`. (Adding a positive number makes a number larger.) This is where `M` must be positive; a negative `M` would move the point to the left, possibly out of the interval.
3. `M` was chosen with `√2/M < w/2`. Add this to `r ≤ c + w/2`: `r + √2/M < c + w/2 + w/2 = c + w = d`. (Adding two inequalities, one of them strict, gives a strict inequality.)
4. Steps 2 and 3 together: `c < r + √2/M < d`. The point is strictly inside the interval.
5. Such an `M` exists by the Archimedean property: choose a whole number `M > 2√2/w`; then `√2/M < w/2`. (Multiply `M > 2√2/w` by the positive number `w/(2M)`.)

**By hand, every step.** Lower and upper sums of `D` for an arbitrary partition of `[0, 1]`.

1. Fix any piece. It contains an irrational number, where `D` is 0, and no value of `D` is below 0. So `m_i = 0`.
2. The piece contains a rational number, where `D` is 1, and no value is above 1. So `M_i = 1`.
3. `L(D,P) = Σ 0 × Δx_i = 0`.
4. `U(D,P) = Σ 1 × Δx_i = Σ Δx_i = 1`. (The widths add to the length of `[0, 1]`.)
5. This holds for every partition. So the set of lower sums is `{0}` and its supremum is 0. The set of upper sums is `{1}` and its infimum is 1.
6. The lower integral is 0 and the upper integral is 1. They differ, so `D` is not Riemann integrable. No partition has a gap below 1, so the ε test fails for `ε = 1/2`.

**In Python, line by line.** A **float** is Python's built-in approximate number type ([lesson 005](../01_foundations/005_ratios_percentages_and_units.md) introduced it): it stores a binary fraction near the intended value, with a fixed number of bits. A float cannot tell rational from irrational: every finite float is a rational number ([lesson 010](../02_algebra/010_proofs_and_counterexamples.md) converted the float nearest `√2` to the exact fraction it stores). So the snippet stores numbers exactly, as pairs `(a, b)` that mean `a + b√2` with `a` and `b` fractions. Such a number is rational exactly when `b` is zero. (If `b ≠ 0` and `a + b√2` were a rational `s`, then `√2 = (s − a)/b` would be rational.) The last three lines are the ε test for `x²`.

<!-- run:043-06 -->
```python
from fractions import Fraction as F


def is_rational(number):
    """A number is stored as a pair (a, b) that means a + b*sqrt(2), with a and b fractions."""
    a, b = number
    return b == 0


def dirichlet(number):
    return 1 if is_rational(number) else 0


for n in (4, 8, 1000):
    width = F(1, n)
    rational_tags = [(F(k, n), F(0)) for k in range(n)]              # k/n + 0*sqrt(2)
    irrational_tags = [(F(k, n), F(1, 2 * n)) for k in range(n)]     # k/n + sqrt(2)/(2n)
    sum_rational = sum(dirichlet(tag) * width for tag in rational_tags)
    sum_irrational = sum(dirichlet(tag) * width for tag in irrational_tags)
    print(f"n={n}: tags all rational -> {sum_rational}; tags all irrational -> {sum_irrational}")

print("upper sum for every partition: 1   lower sum for every partition: 0   gap: 1")

for eps in (F(1, 10), F(1, 100), F(1, 1000)):
    n = int(1 / eps) + 1                      # the first whole number greater than 1/eps
    print(f"x*x, eps={eps}: n={n} gives U-L = {F(1, n)} < eps: {F(1, n) < eps}")
```
<!-- out:043-06 -->
```text
n=4: tags all rational -> 1; tags all irrational -> 0
n=8: tags all rational -> 1; tags all irrational -> 0
n=1000: tags all rational -> 1; tags all irrational -> 0
upper sum for every partition: 1   lower sum for every partition: 0   gap: 1
x*x, eps=1/10: n=11 gives U-L = 1/11 < eps: True
x*x, eps=1/100: n=101 gives U-L = 1/101 < eps: True
x*x, eps=1/1000: n=1001 gives U-L = 1/1001 < eps: True
```

- Lines 4 to 7 decide whether a stored number is rational: unpack the pair into `a` and `b` and test `b == 0`.
- Lines 10 and 11 are the Dirichlet function on this exact number type.
- Line 14 loops over three numbers of pieces. Line 15 is the common width `1/n`.
- Line 16 builds the left ends `k/n` as tags; each is stored as `(k/n, 0)`, a rational number.
- Line 17 builds tags `k/n + √2/(2n)`, stored as `(k/n, 1/(2n))`. Because `√2/2` is about 0.707, each of these lies inside its piece `[k/n, (k+1)/n]`, and each is irrational.
- Lines 18 and 19 are two tagged sums over the same partition.
- Line 20 prints them: 1 with rational tags and 0 with irrational tags, for every `n`.
- Line 22 states the values of the lower and upper sums from the hand argument. This snippet does not calculate infima and suprema over whole intervals; this line reports the proof rather than a result established by sampling.
- Lines 24 to 26 run the ε test for `x²`. `int(1 / eps) + 1` is the first whole number greater than `1/ε` when `1/ε` is a whole number, as it is here. The printed gaps `1/11`, `1/101`, `1/1001` are below `1/10`, `1/100`, `1/1000`.

**Common mistake.** Concluding that a function is integrable because one family of tagged sums settles down. For the Dirichlet function, the left-tag sums with equal pieces are 1 for every `n`: a perfectly steady sequence. A program that only ever samples at points `k/n` reports "the integral is 1". The other tag choice reports 0. How to notice: compare two different tagging rules, or better, bound the sum from both sides. If the bounds do not close, the steady sequence means nothing. The repair is the ε test: integrability is a statement about `U − L`, not about one rule.

**Why a researcher cares.** Every list of float values that you integrate numerically is a set of samples at particular points, like the rational tags above. The numerical answer is a statement about the function only if the function is known to be tame between the samples. For a machine-learning function that is a composition of continuous operations on the whole closed interval, the next section supplies a convergence guarantee as the mesh shrinks. It does not certify an arbitrary fixed grid. The same structure, "a best lower bound meets a best upper bound", returns later in the course as the pattern of a tight bound; for example, [Chapter 16](../../../tutorial/16_probability_and_information_theory.md) of the main tutorial shows that expected cross-entropy cannot fall below the entropy of the data, with equality exactly when the model matches the data.

## Why continuous functions are integrable

For a continuous f on [a,b], uniform continuity says that for any η>0 there is δ>0 such that `|f(x)−f(y)|<η` whenever |x−y|<δ, for all points in the interval. Choose η=ε/[2(b−a)] and a partition with mesh<δ. The oscillation M_i−m_i on every subinterval is at most η, so:

```text
U(f,P)−L(f,P)
 = Σ_i (M_i−m_i)Δx_i
 ≤ η Σ_i Δx_i
 = η(b−a) = ε/2 < ε.
```

Thus continuous functions are Riemann integrable. The uniform part matters: one δ works across the entire interval. A continuity radius chosen independently at each point would not immediately control every subinterval of one partition.

The argument also proves convergence of arbitrary tagged sums for continuous f as mesh tends to zero. Both the sum and the integral lie between L and U, whose gap tends to zero. You need not choose a lucky set of tags. This is the precise statement behind approximating smooth accumulations with sufficiently fine rectangles.

### Step by step: the proof that continuous functions are integrable

The section above is a proof in four lines. This part restates it with every step and every hypothesis visible, then runs it with numbers. There are three ideas: what uniform continuity supplies, the proof itself, and the consequence that any tags work.

#### Idea 1: oscillation on a piece, and what uniform continuity promises

**Say it aloud.** "The oscillation of f on piece i is capital M i minus m i": the least upper bound minus the greatest lower bound on that piece. By meaning: "how far the function's values spread on that piece". Read the uniform continuity statement, "for any η>0 there is δ>0 such that `|f(x)−f(y)|<η` whenever |x−y|<δ", as "for any positive eta there is a positive delta such that the absolute value of f of x minus f of y is less than eta whenever the absolute value of x minus y is less than delta". The letter η is the Greek "eta". By meaning: "name any tolerance for the outputs; there is one distance for the inputs that works everywhere in the interval at once".

**How to think about it.**

1. *What is the goal?* By the ε test it is enough to make `U − L` small. And `U − L = Σ (M_i − m_i)Δx_i`: the sum of oscillation times width. The widths add to `b − a` whatever the partition is. Making every oscillation small is one sufficient way to make the sum small. Another is to confine large oscillations to pieces whose total width is small. For example, the continuous triangular spike later in this lesson has oscillations `0, 1, 0` on the partition `(0, 0.2993, 0.3013, 1)`. Its gap is `0 + 1 × 0.002 + 0 = 0.002 < 0.01`, although its largest oscillation is 1.
2. *What makes the oscillation on a narrow piece small?* Continuity says nearby inputs give nearby outputs. But "nearby" could mean a different distance at each point. One partition has one mesh, so one distance is needed that works at every point. That is **uniform continuity**, and [lesson 038](038_limits_and_continuity.md) proved that a continuous function on a closed bounded interval `[a, b]` has it.
3. *Where is each hypothesis used?* "Continuous" and "closed bounded interval" together give uniform continuity and, through the extreme value theorem, the fact that `m_i` and `M_i` are values of the function. Drop "closed": `f(x) = 1/x` is continuous on `(0, 1]`, but it is unbounded there, so there are no upper sums. Drop "continuous": the Dirichlet function of the last part is defined on a closed bounded interval and is not integrable.
4. *What is it not saying?* The theorem says continuity is sufficient. It does not say continuity is necessary; the last section of this lesson integrates a function with a jump.

#### Idea 2: the proof, one step at a time

**By hand, every step.** *To show:* if `f` is continuous on `[a, b]` then for every ε > 0 there is a partition `P` with `U(f,P) − L(f,P) < ε`. *May be assumed:* uniform continuity of `f` on `[a, b]`, and the extreme value theorem on each closed piece (both from lesson 038).

1. Take any ε > 0. (The tolerance is named first.)
2. Set `η = ε/[2(b − a)]`. This is a positive number, because ε > 0 and `b − a > 0`. (The choice is made by working backwards from step 9: the total will be `η(b − a)`, and we want that to be `ε/2`.)
3. Uniform continuity gives a δ > 0 such that `|f(x) − f(y)| < η` for every pair of points of `[a, b]` with `|x − y| < δ`. (Definition of uniform continuity, applied with the tolerance η.)
4. Choose a partition `P` whose mesh is less than δ. One exists: take `n` equal pieces with `n` so large that `(b − a)/n < δ`, which is possible by the Archimedean property. (Every piece is then narrower than δ.)
5. Fix a piece `i`. `f` is continuous on this closed piece, so by the extreme value theorem there are points `p` and `q` in the piece with `f(p) = m_i` and `f(q) = M_i`. (The bounds are attained.)
6. `p` and `q` are in the same piece, so `|p − q| ≤ Δx_i ≤ mesh < δ`. (Two points of an interval are no further apart than its width.)
7. By step 3, `M_i − m_i = f(q) − f(p) = |f(q) − f(p)| < η`. (The oscillation on every piece is below η.)
8. Multiply by the positive width and add over the pieces: `U − L = Σ (M_i − m_i)Δx_i ≤ η Σ Δx_i`. (Each term is at most `ηΔx_i`; then η is a common factor.)
9. `Σ Δx_i = b − a`, so `U − L ≤ η(b − a) = ε/2`. (Telescoping sum of the widths; then the choice of η in step 2.)
10. `ε/2 < ε`. So `U − L < ε`, and by the ε test `f` is integrable.

The word "uniform" is used in step 3 and nowhere else, and the proof cannot do without it. With only pointwise continuity, each point would bring its own δ, and there might be no single mesh below all of them.

Now run the proof with numbers for `f(x) = x²` on `[0, 1]`, where a δ can be written down. For `x` and `y` in `[0, 1]`:

1. `x² − y² = (x + y)(x − y)`. (Difference of squares, [lesson 011](../02_algebra/011_polynomials_factoring_and_domains.md).)
2. `|x² − y²| = |x + y| × |x − y|`. (The absolute value of a product is the product of the absolute values.)
3. `|x + y| ≤ 2`, because both numbers are between 0 and 1.
4. So `|x² − y²| ≤ 2|x − y|`.
5. To make this less than η it is enough that `|x − y| < η/2`. So `δ = η/2` works, at every point of the interval at once.

Take `ε = 1/10`.

1. `η = ε/[2(b − a)] = (1/10)/2 = 1/20`.
2. `δ = η/2 = 1/40`.
3. Need `1/n < 1/40`, so `n > 40`; take `n = 41`. The mesh is `1/41`.
4. The largest oscillation is on the last piece, `[40/41, 1]`, because `x²` is steepest there: `1 − (40/41)² = 1 − 1600/1681 = 81/1681`.
5. Compare with η: `81/1681 ≈ 0.0482` and `1/20 = 0.05`. So the largest oscillation is below η, as step 7 of the proof promised.
6. `U − L = 1/41 ≈ 0.0244`, and `ε/2 = 0.05`. The gap is within the budget.

The proof's budget is generous: it guaranteed a gap of at most 0.05 and the real gap is `1/41 ≈ 0.0244` (four decimal places). A proof needs a bound that is true, not the best possible one.

**In Python, line by line.** The snippet follows the proof for three tolerances, in exact fractions.

<!-- run:043-07 -->
```python
from fractions import Fraction as F

a, b = F(0), F(1)
for eps in (F(1, 10), F(1, 100), F(1, 1000)):
    eta = eps / (2 * (b - a))          # the oscillation each piece is allowed
    delta = eta / 2                    # for x*x on [0, 1]: |x*x - y*y| <= 2*|x - y|
    n = int((b - a) / delta) + 1       # enough equal pieces that the mesh is below delta
    mesh = (b - a) / n
    worst = F(0)
    gap = F(0)
    for i in range(1, n + 1):
        left, right = a + (i - 1) * mesh, a + i * mesh
        oscillation = right * right - left * left      # M_i - m_i for the increasing x*x
        worst = max(worst, oscillation)
        gap += oscillation * mesh
    print(f"eps={eps}: eta={eta}, delta={delta}, n={n}, mesh={mesh}")
    print(f"   largest oscillation {worst} <= eta: {worst <= eta};  U-L = {gap} <= eps/2: {gap <= eps / 2}")
```
<!-- out:043-07 -->
```text
eps=1/10: eta=1/20, delta=1/40, n=41, mesh=1/41
   largest oscillation 81/1681 <= eta: True;  U-L = 1/41 <= eps/2: True
eps=1/100: eta=1/200, delta=1/400, n=401, mesh=1/401
   largest oscillation 801/160801 <= eta: True;  U-L = 1/401 <= eps/2: True
eps=1/1000: eta=1/2000, delta=1/4000, n=4001, mesh=1/4001
   largest oscillation 8001/16008001 <= eta: True;  U-L = 1/4001 <= eps/2: True
```

- Line 3 fixes the interval. Line 4 loops over three tolerances ε.
- Line 5 is step 2 of the proof: `eta = eps / (2 * (b - a))`.
- Line 6 is the δ found above for `x²` on `[0, 1]`.
- Line 7 picks the number of pieces: the first whole number above `(b − a)/δ`. Line 8 is the mesh.
- Lines 9 and 10 start two trackers: the largest oscillation seen, and the running value of `U − L`.
- Lines 11 to 15 visit each piece. Line 13 computes the oscillation as right-end value minus left-end value, which is `M_i − m_i` because `x²` increases. Line 14 keeps the largest. Line 15 adds oscillation times width.
- Lines 16 and 17 print the choices and the two checks.

For `ε = 1/10` the output shows `n = 41`, largest oscillation `81/1681` and gap `1/41`, as in the hand calculation. For each ε both checks print `True`.

**Picture.** The black curve is `f(x) = 0.5 + 0.35 sin(7x) + 0.1x`, with `x` on the horizontal axis and `f(x)` on the vertical axis. It goes up and down, so an extreme value can occur inside a piece. Each dotted orange box spans one piece horizontally. Its bottom and top are the smallest and largest of 400 sampled function values on that piece. Its height therefore approximates the oscillation `M_i − m_i`, and the total orange area approximates `U − L`; these sampled extrema are not certified bounds. The left panel has 5 pieces and the right panel has 20. To three decimal places the tallest boxes are 0.471 and 0.125, and their total areas are 0.319 and 0.082. The boxes illustrate the shrinking oscillation. The proof above, rather than finite sampling, guarantees that the true oscillations become small as the mesh tends to zero.

![Two panels with the curve 0.5 plus 0.35 sin(7x) plus 0.1x and dotted boxes spanning sampled extrema; the boxes approximate oscillation and are shorter with twenty pieces than with five](../../figures/043_oscillation_boxes.png)

#### Idea 3: any choice of tags converges

**Say it aloud.** "As the mesh tends to zero, every tagged sum of a continuous function tends to the integral, whatever the tags are."

**How to think about it.** Two numbers are trapped in the same interval. By Idea 3 of the previous part, any tagged sum for `P` lies in `[L(f,P), U(f,P)]`. The integral `I` lies there too: `L(f,P) ≤ I ≤ U(f,P)`, because `I` is the supremum of the lower sums and the infimum of the upper sums. Two numbers in the same interval differ by at most its length. So `|tagged sum − I| ≤ U(f,P) − L(f,P)`. The proof above shows that the right side is below ε as soon as the mesh is below δ. Therefore left tags, right tags, midpoints or tags chosen at random all give sums within ε of `I` once the mesh is small enough.

What it is not saying: it gives no rate. It does not say how small the mesh must be for three correct digits. That depends on δ, which depends on the function. Rates need more hypotheses (bounds on derivatives), and the next part measures them.

**Why a researcher cares.** This theorem is the licence for numerical integration of the functions used in machine learning. A probability density, a loss along a parameter line, or a learning-rate schedule is covered by this theorem if it is continuous throughout the chosen closed bounded interval. Then its integral exists and any tagged sum converges to it as the mesh shrinks. The name of the application does not supply continuity. For example, a schedule equal to 1 before time `1/2` and `1/2` from then on has a jump. Its integral on `[0, 1]` is `1 × 1/2 + (1/2) × (1/2) = 3/4`, justified by the later jump argument. The test suite of this repository relies on this when it checks that a density integrates to one: [code/nn/test_nn_nn3.py](../../../code/nn/test_nn_nn3.py), line 83, applies `torch.trapezoid` to a bell-shaped density (a Gaussian, defined in the probability lessons) sampled at 20,001 points and asserts that the result is 1 within `1e-10`. What goes wrong when the hypothesis is forgotten: a sum over a grid is trusted for a function with a discontinuity or a spike between the grid points, and the theorem never promised anything for a fixed grid.

## Compute a curved example without an antiderivative

Let f(x)=x² on [0,1] and divide it into n equal subintervals. The function increases there, so the left endpoint gives each lower height and the right endpoint gives each upper height. The width is 1/n:

```text
L_n = (1/n³) Σ_{k=0}^{n−1} k²
    = 1/3 − 1/(2n) + 1/(6n²)
U_n = (1/n³) Σ_{k=1}^{n} k²
    = 1/3 + 1/(2n) + 1/(6n²).
```

The finite identity used here is `Σ_{k=1}^n k²=n(n+1)(2n+1)/6`. Prove it by induction: at n=0 both sides are zero. If it holds at n, adding (n+1)² gives `(n+1)[n(2n+1)+6(n+1)]/6`. The bracket factors as `(n+2)(2n+3)`, giving precisely the claimed formula with n replaced by n+1. Substituting n−1 or n into this identity gives the two displayed bounds. Both bounds tend to 1/3, and their gap is exactly 1/n. Therefore `∫_0^1 x² dx=1/3`. We have established the integral from sums, without assuming that integrating means reversing differentiation.

The following Python block keeps the finite sums exact. It does not calculate the infinite limit. Predict the lower bound, upper bound, and gap for each n.

```python
from fractions import Fraction as F

for n in (2, 4, 8):
    lower = sum((F(k, n)**2) * F(1, n) for k in range(n))
    upper = sum((F(k, n)**2) * F(1, n) for k in range(1, n + 1))
    print(n, lower, upper, upper - lower)
```

Expect `2 1/8 5/8 1/2`, `4 7/32 15/32 1/4`, and `8 35/128 51/128 1/8`. Each pair encloses 1/3. More partitions improve this bound, but no finite list of observations alone proves the limit; the displayed formulas do that work.

### Step by step: the integral of x² from sums alone

This is the lesson's central calculation. It has five ideas: writing the lower and upper sums for a general number of pieces, the sum-of-squares formula and its proof by induction, simplifying to see the limit, running the sums in exact fractions and in floats, and measuring how fast different rules approach the answer.

#### Idea 1: write `L_n` and `U_n` for n equal pieces

**Say it aloud.** Read `L_n = (1/n³) Σ_{k=0}^{n−1} k²` as "L sub n equals one over n cubed times the sum, for k from zero to n minus one, of k squared". By meaning: "the lower sum with n equal pieces: the squares of the left-end numerators, added, then scaled". Read `U_n = (1/n³) Σ_{k=1}^{n} k²` the same way with "k from one to n". The only difference between the two is which values of `k` are included: `L_n` has `k = 0` and not `k = n`; `U_n` has `k = n` and not `k = 0`.

**How to think about it.**

1. *What kind of object is `L_n`?* For each whole number `n ≥ 1`, one number. So `L₁, L₂, L₃, …` is a sequence, and the question "what happens as n grows" is a question about the limit of a sequence ([lesson 037](037_real_numbers_sequences_and_completeness.md)).
2. *What is fixed and what varies?* The function `x²` and the interval `[0, 1]` are fixed. `n` varies. Inside one sum, `k` runs over the pieces and is a dummy variable.
3. *Why are left ends the lower heights?* `x²` increases on `[0, 1]`, so on each piece the smallest value is at the left end and the largest at the right end (Idea 1 of the lower-sum part).

**By hand, every step.** Build `L_n`.

1. With `n` equal pieces of `[0, 1]` the width is `1/n` and the partition points are `0/n, 1/n, 2/n, …, n/n`. (Uniform partition.)
2. Number the pieces by their left end: piece `k` is `[k/n, (k+1)/n]` for `k = 0, 1, …, n − 1`. (There are `n` values of `k`, one per piece.)
3. The lower height on piece `k` is the value at the left end: `(k/n)² = k²/n²`. (A fraction is squared by squaring numerator and denominator.)
4. One rectangle: `(k²/n²) × (1/n) = k²/n³`. (Multiply the fractions.)
5. Add the rectangles: `L_n = Σ_{k=0}^{n−1} k²/n³`.
6. The factor `1/n³` does not depend on `k`, so it comes out of the sum: `L_n = (1/n³) Σ_{k=0}^{n−1} k²`. (Constant-multiple rule for finite sums, lesson 015.)

For `U_n`, the upper height on piece `k` is the value at the right end, `((k+1)/n)²`. As `k` runs from 0 to `n − 1`, `k + 1` runs from 1 to `n`. Renaming `k + 1` as `k` gives `U_n = (1/n³) Σ_{k=1}^{n} k²`.

Check with `n = 4`: `L₄ = (0 + 1 + 4 + 9)/64 = 14/64 = 7/32` and `U₄ = (1 + 4 + 9 + 16)/64 = 30/64 = 15/32`, the values found by hand earlier.

#### Idea 2: the sum of the first n squares, proved by induction

**Say it aloud.** Read `Σ_{k=1}^n k²=n(n+1)(2n+1)/6` as "the sum for k from one to n of k squared equals n, times the quantity n plus one, times the quantity two n plus one, all over six". The words "the quantity" mark the brackets: without them, "n times n plus one times two n plus one, all over six" sounds like `(n·n + 1·2n + 1)/6`, which at `n = 3` is `16/6`, not the `14` that `1 + 4 + 9` gives. By meaning: "there is a closed formula for one squared plus two squared up to n squared, so the sum can be evaluated without adding n terms".

**How to think about it.** The formula is a statement about every whole number `n ≥ 0`: infinitely many cases. Checking some cases is evidence, not proof. Induction ([lesson 010](../02_algebra/010_proofs_and_counterexamples.md)) proves all cases with two finite tasks: prove the first case, and prove that each case forces the next.

**By hand, every step.** First, evidence. For `n = 3`: left side `1 + 4 + 9 = 14`; right side `3 × 4 × 7/6 = 84/6 = 14`. They agree.

*Base case, `n = 0`.* The left side is a sum with no terms, which is 0 (the empty sum, lesson 015). The right side is `0 × 1 × 1/6 = 0`. Equal.

*Induction step.* Assume the formula holds for one particular `n`: `Σ_{k=1}^{n} k² = n(n+1)(2n+1)/6`. Show it for `n + 1`, which means showing `Σ_{k=1}^{n+1} k² = (n+1)(n+2)(2n+3)/6`. (The right side is the formula with every `n` replaced by `n + 1`: `n + 1`, then `(n+1) + 1 = n + 2`, then `2(n+1) + 1 = 2n + 3`.)

1. Split off the last term: `Σ_{k=1}^{n+1} k² = Σ_{k=1}^{n} k² + (n+1)²`. (Definition of the sum.)
2. Replace the sum by the assumed formula: `= n(n+1)(2n+1)/6 + (n+1)²`. (Induction hypothesis.)
3. Write the second term over 6: `(n+1)² = 6(n+1)²/6`. (Multiply and divide by 6.)
4. Combine: `= [n(n+1)(2n+1) + 6(n+1)²]/6`. (Common denominator.)
5. Both terms in the bracket contain the factor `(n+1)`. Take it out: `= (n+1)[n(2n+1) + 6(n+1)]/6`. (Distributive law, read backwards.)
6. Expand inside the bracket: `n(2n+1) = 2n² + n` and `6(n+1) = 6n + 6`. Their sum is `2n² + 7n + 6`. (Distributive law; collect like terms.)
7. Factor the quadratic: `2n² + 7n + 6 = (n+2)(2n+3)`. Verify by expanding: `n × 2n = 2n²`, `n × 3 = 3n`, `2 × 2n = 4n`, `2 × 3 = 6`; total `2n² + 7n + 6`. (Lesson 011.)
8. So `Σ_{k=1}^{n+1} k² = (n+1)(n+2)(2n+3)/6`, which is the formula for `n + 1`.

The base case and the step together prove the formula for every whole number `n ≥ 0`.

#### Idea 3: simplify, and take the limit

**By hand, every step.** Substitute the formula into `U_n`.

1. `U_n = (1/n³) × n(n+1)(2n+1)/6`. (The formula with upper limit `n`.)
2. Cancel one factor `n`: `U_n = (n+1)(2n+1)/(6n²)`. (`n/n³ = 1/n²`; allowed because `n ≥ 1` is not zero.)
3. Expand the numerator: `(n+1)(2n+1) = 2n² + n + 2n + 1 = 2n² + 3n + 1`.
4. Divide each term by `6n²`: `2n²/(6n²) + 3n/(6n²) + 1/(6n²) = 1/3 + 1/(2n) + 1/(6n²)`.

For `L_n` the sum stops at `n − 1`, so use the formula with `n` replaced by `n − 1`: `Σ_{k=1}^{n−1} k² = (n−1)(n)(2n−1)/6`. (The term `k = 0` adds nothing.)

1. `L_n = (1/n³) × (n−1)n(2n−1)/6 = (n−1)(2n−1)/(6n²)`.
2. Expand: `(n−1)(2n−1) = 2n² − n − 2n + 1 = 2n² − 3n + 1`.
3. Divide: `L_n = 1/3 − 1/(2n) + 1/(6n²)`.

The gap: `U_n − L_n = [1/3 + 1/(2n) + 1/(6n²)] − [1/3 − 1/(2n) + 1/(6n²)] = 1/(2n) + 1/(2n) = 1/n`.

Check with `n = 4`: `L₄ = 1/3 − 1/8 + 1/96 = 32/96 − 12/96 + 1/96 = 21/96 = 7/32`. It agrees with the direct sum.

Now the limit, and why it settles the integral. Write `I_low` and `I_up` for the lower and upper integrals of `x²` on `[0, 1]`.

1. As `n` grows, `1/(2n)` and `1/(6n²)` tend to 0. So `L_n → 1/3` and `U_n → 1/3`. (Limit laws for sequences, lesson 037.)
2. `L_n < 1/3` for every `n ≥ 1`, because `1/(2n) > 1/(6n²)` (multiply both by `6n²`: `3n > 1`). And `U_n > 1/3`.
3. `I_low ≥ L_n` for every `n`, because `I_low` is an upper bound of all lower sums. A number that is at least `L_n` for every `n` is at least the limit of the `L_n`: `I_low ≥ 1/3`.
4. `I_up ≤ U_n` for every `n`, so in the same way `I_up ≤ 1/3`.
5. `I_low ≤ I_up` always (previous part).
6. Chain: `1/3 ≤ I_low ≤ I_up ≤ 1/3`. So both equal `1/3`.
7. Therefore `x²` is integrable on `[0, 1]` and `∫_0^1 x² dx = 1/3`.

Notice what the argument used: the formulas for `L_n` and `U_n` for every `n`, not a table of values. A table for `n = 4, 8, 16` shows a trend. The formula proves where the trend ends.

**Picture.** The gap `U_n − L_n = 1/n` can be seen without algebra. The left panel shows the 8 dotted gap pieces for `n = 8`, numbered. Each has width `1/8`. Because the function increases, the top of each piece is at the height where the next piece's bottom starts. Slide every piece sideways to the left edge, as in the right panel: they stack into one column with no overlap and no hole. The column's width is `1/8` and its height runs from `f(0) = 0` to `f(1) = 1`. Its area is `1/8 × 1`. Conclude that for any increasing function with `n` equal pieces the gap is `(f(b) − f(a)) × (b − a)/n`. Problem 7 below proves it with a telescoping sum.

![On the left the eight dotted gap pieces along the curve x squared; on the right the same pieces stacked in one column of width one eighth and height one](../../figures/043_gap_column.png)

**Moving picture.** [Rectangles become an integral](../../viz/pages/043_riemann_sums.html) shows this squeeze in motion: the lower and the upper rectangles for `n = 4`, the gap between them, and then `n` growing to 200 while both sums close in on `1/3`. Open the file in a browser (double-click it; it needs no server and no internet). It has six steps with a line to say aloud at each, a slider for `n`, two questions to answer before you look, and a Python program that prints the same sums. Do the hand calculation above first.

#### Idea 4: the sums in exact fractions, then in floats

**In Python, line by line.** First with exact fractions, plain Python. Predict the three gaps before you run it.

<!-- run:043-08 -->
```python
from fractions import Fraction as F

for n in (4, 8, 16):
    width = F(1, n)
    lower = sum(F(k, n) ** 2 * width for k in range(n))
    upper = sum(F(k, n) ** 2 * width for k in range(1, n + 1))
    lower_formula = F(1, 3) - F(1, 2 * n) + F(1, 6 * n * n)
    upper_formula = F(1, 3) + F(1, 2 * n) + F(1, 6 * n * n)
    print(f"n={n:2d}  L={lower}  U={upper}  gap={upper - lower}")
    print(f"      formulas agree: {lower == lower_formula and upper == upper_formula}"
          f"   L < 1/3 < U: {lower < F(1, 3) < upper}")
    print(f"      as decimals: {float(lower):.6f} < 0.333333 < {float(upper):.6f}")

ok = all(sum(k * k for k in range(1, n + 1)) == n * (n + 1) * (2 * n + 1) // 6 for n in range(0, 201))
print("sum of squares formula holds for n = 0..200:", ok)
```
<!-- out:043-08 -->
```text
n= 4  L=7/32  U=15/32  gap=1/4
      formulas agree: True   L < 1/3 < U: True
      as decimals: 0.218750 < 0.333333 < 0.468750
n= 8  L=35/128  U=51/128  gap=1/8
      formulas agree: True   L < 1/3 < U: True
      as decimals: 0.273438 < 0.333333 < 0.398438
n=16  L=155/512  U=187/512  gap=1/16
      formulas agree: True   L < 1/3 < U: True
      as decimals: 0.302734 < 0.333333 < 0.365234
sum of squares formula holds for n = 0..200: True
```

- Line 3 loops over `n = 4, 8, 16`. Line 4 is the width.
- Line 5 is `L_n`: `range(n)` gives `k = 0, …, n − 1`, the left ends. `F(k, n) ** 2 * width` is `(k/n)² × (1/n)`. The power is applied before the multiplication.
- Line 6 is `U_n`: `range(1, n + 1)` gives `k = 1, …, n`, the right ends.
- Lines 7 and 8 evaluate the closed formulas. `F(1, 2 * n)` is `1/(2n)`.
- Line 9 prints the two sums and the gap. `{n:2d}` prints `n` in two characters.
- Lines 10 and 11 print two checks: the direct sums equal the formulas, and `1/3` lies strictly between them.
- Line 12 prints decimals with six places.
- Line 14 tests the sum-of-squares formula for every `n` from 0 to 200 with whole-number arithmetic (`//` is exact here because the product is always divisible by 6). `all(...)` is `True` when every test is.

The lower sums `7/32`, `35/128`, `155/512` rise; the upper sums `15/32`, `51/128`, `187/512` fall; the gaps are `1/4`, `1/8`, `1/16`. Line 14's check on 201 cases is evidence that the algebra was copied correctly. It is not the proof; the induction is.

Now the same sum three ways: exact fractions, a plain Python loop with floats, and NumPy. A **float** is Python's built-in approximate number type; it stores a nearby binary fraction instead of the exact value (lesson 005 showed the consequences). **NumPy** is a library for arithmetic on whole arrays of numbers at once.

<!-- run:043-09 -->
```python
from fractions import Fraction as F
import numpy as np

n = 16
exact = sum(F(k, n) ** 2 * F(1, n) for k in range(n))       # plain Python, exact fractions
total = 0.0
for k in range(n):                                           # plain Python, floats
    total = total + (k / n) ** 2 * (1 / n)
print("exact fraction:", exact)
print("float loop    :", total)
print("float(exact)  :", float(exact))

x = np.arange(n) / n                                         # NumPy: all left ends at once
print("first four left ends:", x[:4])
print("NumPy         :", np.sum(x ** 2) * (1 / n))

for n in (10, 1000, 100000, 10000000):
    x = np.arange(n) / n
    lower = np.sum(x ** 2) / n
    print(f"n={n:>8}: L={lower:.10f}  1/3 - L={1 / 3 - lower:.3e}  1/(2n)={1 / (2 * n):.3e}")
```
<!-- out:043-09 -->
```text
exact fraction: 155/512
float loop    : 0.302734375
float(exact)  : 0.302734375
first four left ends: [0.     0.0625 0.125  0.1875]
NumPy         : 0.302734375
n=      10: L=0.2850000000  1/3 - L=4.833e-02  1/(2n)=5.000e-02
n=    1000: L=0.3328335000  1/3 - L=4.998e-04  1/(2n)=5.000e-04
n=  100000: L=0.3333283334  1/3 - L=5.000e-06  1/(2n)=5.000e-06
n=10000000: L=0.3333332833  1/3 - L=5.000e-08  1/(2n)=5.000e-08
```

- Lines 4 to 8 compute `L₁₆` exactly and then with floats. In line 8, `k / n` uses the float division operator `/`, so every intermediate value is a float.
- Lines 9 to 11 print the three results. They agree to every printed digit: `155/512 = 0.302734375` exactly. This is a special case. The denominator 512 is a power of two, so every number in this sum is a binary fraction that a float stores exactly. For `n = 10` that would not hold.
- Line 13 is NumPy. `np.arange(n)` is the array `0, 1, …, n − 1`, and dividing the array by `n` divides every item: all the left ends at once. No loop is written.
- Line 14 prints the first four left ends.
- Line 15 squares every item (`x ** 2`), adds them (`np.sum`) and multiplies by the width.
- Lines 17 to 20 repeat for much larger `n`. The column `1/3 - L` is the distance from the lower sum to the limit, and the column `1/(2n)` is the leading term of the exact formula `1/3 − L_n = 1/(2n) − 1/(6n²)`. The format `:.3e` prints a number in **scientific notation** with one digit before the point and three after: `4.833e-02` means `4.833 × 10⁻²` (that is, `0.04833`), and `5.000e-08` means `5.000 × 10⁻⁸`. The part after `e` is the power of ten.

At ten million pieces the displayed lower sum is `0.3333332833`, with an error of about `5 × 10⁻⁸` below `1/3`. In the displayed table, each tenfold increase in `n` buys about one more correct digit. For this example, every finite exact lower sum remains below `1/3`: the gap is `(3n − 1)/(6n²) > 0` for every integer `n ≥ 1`. A finite table alone does not prove the limit; the formula and the limit argument do. A finite sum can equal an integral exactly: the constant function 3 on `[0, 1]` gives `Σ 3Δx_i = 3` for every partition and every choice of tags.

**Common mistake.** Writing the height as `k / n ** 2`. In Python, as in mathematics, the power binds more tightly than division, so `k / n ** 2` means `k/(n²)`, not `(k/n)²`.

<!-- run:043-18 -->
```python
n = 4
wrong = sum(k / n ** 2 * (1 / n) for k in range(n))        # means k / (n ** 2)
right = sum((k / n) ** 2 * (1 / n) for k in range(n))      # means (k / n) ** 2
print("k / n ** 2 with k=3, n=4:", 3 / 4 ** 2)
print("(k / n) ** 2 with k=3, n=4:", (3 / 4) ** 2)
print("wrong lower sum:", wrong)
print("right lower sum:", right, "= 7/32 =", 7 / 32)
```
<!-- out:043-18 -->
```text
k / n ** 2 with k=3, n=4: 0.1875
(k / n) ** 2 with k=3, n=4: 0.5625
wrong lower sum: 0.09375
right lower sum: 0.21875 = 7/32 = 0.21875
```

With `k = 3` and `n = 4` the wrong expression gives `0.1875` (which is `3/16`) and the intended one gives `0.5625` (which is `9/16`). The wrong lower sum is `0.09375`; the right one is `0.21875 = 7/32`. No error is raised: the program runs and prints a plausible small number. How to notice: test the code on a case you computed by hand, here `L₄ = 7/32`. The repair is the pair of brackets in `(k / n) ** 2`.

#### Idea 5: how fast do different rules approach 1/3?

The lower and upper sums prove the value. They are slow as approximations: the gap is `1/n`. Two other rules do far better for this example. For `n` pieces, the midpoint rule uses `n` function values, as the left rule does. The composite trapezoid rule uses `n + 1` distinct endpoint values; the implementation below makes `2n` calls because it evaluates shared endpoints again. With four pieces that means five distinct endpoints but eight calls. This idea compares their errors at the same number of pieces.

- The **left rule** uses the left end of each piece as the tag. For `x²` on `[0, 1]` it is the lower sum `L_n`.
- The **midpoint rule** uses the midpoint of each piece as the tag.
- The **trapezoid rule** uses the mean of the two end heights as the height on each piece. With equal pieces it equals the mean of the left-tag sum and the right-tag sum.

**Say it aloud.** "The error of a rule with n pieces is the absolute value of the rule's sum minus the true integral." "A rule has order p when its error behaves like a constant divided by n to the power p." Read `error ≈ C/n^p` as "the error is approximately C over n to the p".

**How to think about it.** The useful question is not "how large is the error at n = 16" but "what happens to the error when n doubles?" If `error = C/n^p`, doubling `n` multiplies the error by `1/2^p`: by `1/2` when `p = 1`, by `1/4` when `p = 2`.

To see `p` in a picture, use logarithms ([lesson 014](../02_algebra/014_exponentials_and_logarithms.md)). Take the logarithm of both sides of `error = C/n^p`:

1. `log(error) = log(C/n^p)`.
2. `= log C − log(n^p)`. (The logarithm of a quotient is the difference of the logarithms.)
3. `= log C − p log n`. (The logarithm of a power is the exponent times the logarithm.)

So if you plot `log(error)` on the vertical axis against `log n` on the horizontal axis, the points lie on a straight line, and the slope of the line is `−p`. A graph whose two axes are both logarithmic is called a **log–log plot**. On it, equal distances mean equal ratios: each step to the right multiplies `n` by the same factor. Read the order of a method from the slope: slope −1 is order 1, slope −2 is order 2. Between two rows of a table where `n` doubles, the measured slope is `log₂(new error / old error)`, because `log₂` of the ratio of the `n` values is `log₂ 2 = 1`.

**By hand, every step.** The trapezoid sum for `x²`, exactly.

1. With equal pieces, the trapezoid height on a piece is `(left value + right value)/2`. Adding over the pieces gives `T_n = (L_n + U_n)/2`, because for this increasing function the left-tag sum is `L_n` and the right-tag sum is `U_n`. (The mean of two sums is the sum of the means, term by term.)
2. `L_n + U_n = [1/3 − 1/(2n) + 1/(6n²)] + [1/3 + 1/(2n) + 1/(6n²)] = 2/3 + 2/(6n²)`. (The terms `1/(2n)` cancel.)
3. `T_n = 1/3 + 1/(6n²)`. (Divide by 2.)
4. Error: `T_n − 1/3 = 1/(6n²)`. Order 2, and the trapezoid sum is above the integral.
5. For the left rule: `1/3 − L_n = 1/(2n) − 1/(6n²)`. The leading term is `1/(2n)`: order 1.

Check with `n = 4`: `T₄ = (7/32 + 15/32)/2 = 11/32`, and `11/32 − 1/3 = 33/96 − 32/96 = 1/96 = 1/(6 × 16)`. It agrees. For the midpoint rule the table below shows the errors `1/12, 1/48, 1/192, …`, which are `1/(12n²)`: also order 2, half the size of the trapezoid error and on the other side of `1/3`. The table prints sizes only (the snippet takes `abs` of each error), so the sign is not visible in it. It comes from the formulas: Problem 2 below derives the midpoint sum `M_n = 1/3 − 1/(12n²)` by hand, which is below `1/3`, while step 4 above gives `T_n = 1/3 + 1/(6n²)`, above `1/3`.

**In Python, line by line.** Exact fractions for the sums; `math.log2` (a float function) only for the slope.

<!-- run:043-10 -->
```python
from fractions import Fraction as F
import math


def f(x):
    return x * x


def rule_sum(rule, n):
    width = F(1, n)
    total = F(0)
    for k in range(n):
        left, right = k * width, (k + 1) * width
        if rule == "left":
            height = f(left)
        elif rule == "midpoint":
            height = f((left + right) / 2)
        else:                                   # trapezoid: the mean of the two end heights
            height = (f(left) + f(right)) / 2
        total += height * width
    return total


exact = F(1, 3)
print("  n   left error   midpoint error   trapezoid error")
previous = None
for n in (1, 2, 4, 8, 16, 32, 64):
    errors = [abs(rule_sum(rule, n) - exact) for rule in ("left", "midpoint", "trapezoid")]
    print(f"{n:3d}   {str(errors[0]):>10}   {str(errors[1]):>14}   {str(errors[2]):>15}")
    if previous is not None:
        slopes = [math.log2(float(new / old)) for new, old in zip(errors, previous)]
        print("      slope on log-log axes: " + "  ".join(f"{s:+.3f}" for s in slopes))
    previous = errors
```
<!-- out:043-10 -->
```text
  n   left error   midpoint error   trapezoid error
  1          1/3             1/12               1/6
  2         5/24             1/48              1/24
      slope on log-log axes: -0.678  -2.000  -2.000
  4        11/96            1/192              1/96
      slope on log-log axes: -0.862  -2.000  -2.000
  8       23/384            1/768             1/384
      slope on log-log axes: -0.936  -2.000  -2.000
 16      47/1536           1/3072            1/1536
      slope on log-log axes: -0.969  -2.000  -2.000
 32      95/6144          1/12288            1/6144
      slope on log-log axes: -0.985  -2.000  -2.000
 64    191/24576          1/49152           1/24576
      slope on log-log axes: -0.992  -2.000  -2.000
```

- Lines 5 and 6 define the function. Lines 9 to 21 compute one rule's sum for `n` equal pieces.
- Line 10 is the width; line 11 starts the total; line 12 loops over the pieces.
- Line 13 names the two ends of piece `k`.
- Lines 14 to 19 choose the height by the rule's name: the left value, the value at the midpoint, or the mean of the two end values.
- Line 20 adds height times width.
- Line 24 is the exact value. Line 26 keeps the previous row's errors; `None` is Python's "nothing yet" value.
- Line 27 loops over `n = 1, 2, 4, …, 64`: each row doubles `n`.
- Line 28 builds a list of three exact errors, one per rule.
- Line 29 prints them. `str(errors[0])` turns the fraction into text so that it can be right-aligned with `:>10`.
- Lines 30 to 32 compute the slope between this row and the row above for each rule: `log₂(new/old)`. `zip` pairs each new error with the old error of the same rule. `{s:+.3f}` prints three decimals with the sign shown.
- Line 33 remembers this row for the next round.

Read the table. The midpoint errors are `1/12, 1/48, 1/192, …`: each is a quarter of the one above, and the slope is `−2.000` in every row. The trapezoid errors are `1/6, 1/24, 1/96, …`: also slope `−2.000`, and each is twice the midpoint error. The left-rule errors are `1/3, 5/24, 11/96, …`; their slope starts at `−0.678` and approaches `−1`: `−0.862, −0.936, −0.969, −0.985, −0.992`. It is not exactly −1 because the error is `1/(2n) − 1/(6n²)`, and the second term matters while `n` is small.

**Picture.** Both axes are logarithmic. The horizontal axis is the number of pieces, doubling at each tick from 1 to 256. The vertical axis is the error, with each gridline ten times smaller than the one above. Look at the blue solid line with circles first: the left rule. It falls one gridline (a factor of ten) in about three and a third doublings; its slope approaches −1 as `n` grows. Now look at the green dashed line with squares (midpoint) and the red dotted line with triangles (trapezoid). They are parallel to each other and twice as steep: slope −2. The trapezoid line sits a fixed distance above the midpoint line, the distance that means "twice as large". At `n = 256` the left rule's error is about `2 × 10⁻³`, and the midpoint rule's is about `1.3 × 10⁻⁶`. Conclude that the order of a rule is the negative of its asymptotic slope on a plot of `log(error)` against `log(n)` (the slope approached as `n` grows), and that for this smooth function a rule of order 2 with 16 pieces already beats the left rule with 256.

![Log-log plot of the error of three rules against the number of pieces: the left rule approaches slope minus one, and the midpoint and trapezoid rules fall along two parallel lines with slope minus two](../../figures/043_error_loglog.png)

**Why a researcher cares.** The log–log plot of error against resolution is a standard instrument, and you will use it far outside integration: error against step size for a numerical derivative, loss against the number of training examples, error against the number of random samples (the last section of this lesson). Reading a slope tells you what a tenfold increase in cost buys. The main tutorial's own integral example, [section 25 of Math Foundations 3](../../../tutorial/00_math_foundations_3_calculus_optimization.md#integrals), computes the same two sums, `7/32` and `15/32`, with `np.mean`. What goes wrong when the order is not understood: a researcher reports four digits from a first-order rule at a resolution that supports two, or concludes that a method "converged" because two successive values agree, when for a first-order rule the remaining error is as large as the last change. For the left rule above, the change from `n = 32` to `n = 64` is `95/6144 − 191/24576 ≈ 0.0077`, and the error still remaining at `n = 64` is `191/24576 ≈ 0.0078`.

## Signed accumulation and basic integral rules

For a constant c, every tagged sum equals c(b−a), so its integral is exactly that value. For continuous f and g, tagged sums satisfy the same addition and scalar-multiplication identities as finite sums. Passing to their limits gives `∫(αf+βg)=α∫f+β∫g`. This **linearity** does not say the integral of a product equals the product of integrals.

If f≤g pointwise, corresponding sums preserve that inequality, so `∫f≤∫g`. In particular, if m≤f≤M then `m(b−a)≤∫f≤M(b−a)`. Since −|f|≤f≤|f|, one obtains `|∫f|≤∫|f|`. The latter compares the magnitude of a net accumulation with the total unsigned accumulation.

An integral can be negative or zero. On [−1,1], f(x)=x has equal negative and positive triangular contributions; its integral is zero, while the integral of |x| is one. Zero net displacement need not mean zero distance traveled. For a velocity v(t), ∫v is displacement and ∫|v| is distance under the stated one-dimensional motion model.

Splitting an interval at c separates the finite sums on its two parts. Refining to include c and taking limits gives `∫_a^b f=∫_a^c f+∫_c^b f`. We define `∫_b^a f=−∫_a^b f` and `∫_a^a f=0`, preserving this additivity for either orientation. Reversing the limits changes the sign, not the function's values.

### Step by step: signed accumulation and the basic rules

Every rule in this section is a rule about finite sums that survives the passage to the integral. There are five ideas: the integral of a constant, linearity, order and bounds, sign, and splitting or reversing the interval. Then the rules are used to compute a normalising constant and an expectation.

#### Idea 1: the integral of a constant

**Say it aloud.** "The integral from a to b of the constant c equals c times the quantity b minus a." (Without "the quantity" the sentence sounds like `cb − a`.) By meaning: "a constant rate accumulates to rate times total width".

**By hand, every step.** Let `f(x) = c` for every `x` in `[a, b]`.

1. Take any partition and any tags. Every height is `f(ξ_i) = c`. (The function is constant.)
2. The tagged sum is `Σ c Δx_i = c Σ Δx_i`. (Constant-multiple rule for sums.)
3. `Σ Δx_i = b − a`. (Telescoping sum of the widths.)
4. So every tagged sum, every lower sum and every upper sum equals `c(b − a)`. The lower and upper integrals are both `c(b − a)`.

Example: `∫_2^5 3 dx = 3 × (5 − 2) = 9`. With units, 3 litres per minute for 3 minutes is 9 litres, the answer to Exercise 1.

#### Idea 2: linearity

**Say it aloud.** Read `∫(αf+βg)=α∫f+β∫g` as "the integral of the quantity alpha f plus beta g equals alpha times the integral of f plus beta times the integral of g", with α "alpha" and β "beta" fixed numbers. The interval is the same in all three integrals; the short form leaves out the bounds and the `dx`. By meaning: "scaling a function scales its accumulation, and the accumulation of a sum is the sum of the accumulations".

**How to think about it.**

1. *What kind of statement is it?* An identity between numbers, true for every pair of continuous functions on the interval and every pair of constants.
2. *Why is it true?* For one partition and one set of tags, `Σ [αf(ξ_i) + βg(ξ_i)]Δx_i = α Σ f(ξ_i)Δx_i + β Σ g(ξ_i)Δx_i`. That is the distributive law and a reordering of a finite sum. As the mesh tends to zero, the left side tends to `∫(αf + βg)` and the two sums on the right tend to `∫f` and `∫g` (tagged sums of continuous functions converge, previous part). Limits respect sums and constant multiples (lesson 037).
3. *What is it NOT saying?* It says nothing about products of functions. `∫ f·g` is in general not `(∫f)(∫g)`. The snippet below shows the two numbers for `f = g = x` on `[0, 1]`: `1/3` against `1/4`.

#### Idea 3: order and bounds

**Say it aloud.** "If f is less than or equal to g at every point, then the integral of f is less than or equal to the integral of g." Read `m(b−a)≤∫f≤M(b−a)` as "m times the width is at most the integral, which is at most capital M times the width". Read `|∫f|≤∫|f|` as "the absolute value of the integral of f is at most the integral of the absolute value of f".

**By hand, every step.** Derive `|∫f| ≤ ∫|f|` from the order rule.

1. For every real number `y`, `−|y| ≤ y ≤ |y|`. (If `y ≥ 0` then `|y| = y`; if `y < 0` then `−|y| = y`.) Apply it to `y = f(x)` at each point: `−|f(x)| ≤ f(x) ≤ |f(x)|`.
2. Integrate the right inequality with the order rule: `∫f ≤ ∫|f|`. Two conditions make this step allowed. First, `∫|f|` must exist: `f` is continuous (the original text's assumption), the absolute value is continuous (`||x| − |y|| ≤ |x − y|`, so `δ = ε` works), and a composition of continuous functions is continuous ([lesson 038](038_limits_and_continuity.md)), so `|f|` is continuous and therefore integrable by the previous part. Second, the order rule is about integrals from `a` to `b` with `a < b`, where every width `Δx_i` is positive; that is the only kind of integral defined so far. (Idea 5 below defines integrals with the bounds reversed, and for those the inequality flips, because the sign of the integral flips.)
3. Integrate the left inequality: `∫(−|f|) ≤ ∫f`. By linearity with `α = −1`, the left side is `−∫|f|`. So `−∫|f| ≤ ∫f`.
4. Steps 2 and 3 say that `∫f` lies between `−∫|f|` and `∫|f|`. A number `y` with `−c ≤ y ≤ c` satisfies `|y| ≤ c`. So `|∫f| ≤ ∫|f|`.

Numbers for the bound rule (Exercise 6): if `−2 ≤ f ≤ 3` on `[1, 5]` then the width is `5 − 1 = 4`, so `−2 × 4 ≤ ∫f ≤ 3 × 4`, that is `−8 ≤ ∫f ≤ 12`. The interval contains negative numbers, zero and positive numbers, so these bounds cannot decide the sign.

#### Idea 4: an integral is signed

**Say it aloud.** "The integral of x from minus one to one is zero; the integral of the absolute value of x from minus one to one is one."

**How to think about it.** In a tagged sum the widths are positive and the heights carry their own signs. A piece where the function is negative contributes a negative product. So the integral adds the area above the axis and subtracts the area below it. To get the total unsigned area you must integrate `|f|`, which is a different function. What it is not saying: an integral of zero does not mean the function is zero.

**By hand, every step.** `∫_{−1}^{1} x dx` from midpoint sums with `n` equal pieces, `n` even.

1. The interval `[−1, 1]` has width 2, so each piece has width `2/n`.
2. The pieces come in mirror pairs: for each piece `[c, d]` with `0 ≤ c < d` there is the piece `[−d, −c]`. Their midpoints are `(c + d)/2` and `−(c + d)/2`.
3. The function is `f(x) = x`, so the two heights are `(c + d)/2` and `−(c + d)/2`. Their products with the common width `2/n` are opposite numbers, and they add to 0.
4. Every piece is in exactly one pair, so the whole midpoint sum is 0, for every even `n`.
5. `f(x) = x` is continuous, so the midpoint sums tend to the integral as `n` grows (previous part). A sequence that is always 0 has limit 0. Therefore `∫_{−1}^{1} x dx = 0`.

`∫_{−1}^{1} |x| dx`:

1. First `∫_0^1 x dx`. With `n` equal pieces the lower sum is `Σ_{k=0}^{n−1} (k/n)(1/n) = (1/n²)(0 + 1 + … + (n−1)) = (1/n²) × (n−1)n/2 = (n−1)/(2n)`. (Sum of the first `n − 1` whole numbers, lesson 015.)
2. The upper sum is `(1/n²)(1 + 2 + … + n) = (1/n²) × n(n+1)/2 = (n+1)/(2n)`.
3. `(n−1)/(2n) = 1/2 − 1/(2n)` and `(n+1)/(2n) = 1/2 + 1/(2n)`. Both tend to `1/2`, from below and from above. So `∫_0^1 x dx = 1/2`, by the same squeeze as for `x²`.
4. On `[0, 1]`, `|x| = x`, so `∫_0^1 |x| dx = 1/2`.
5. On `[−1, 0]`, `|x| = −x`, whose graph is the mirror image of the graph on `[0, 1]`; the sums are the same numbers in reverse order. So `∫_{−1}^0 |x| dx = 1/2`.
6. Add the two parts (Idea 5): `∫_{−1}^{1} |x| dx = 1/2 + 1/2 = 1`.

Check by a different route: geometry. The region under `|x|` is two right triangles with base 1 and height 1, each of area `1/2 × 1 × 1 = 1/2`. Total 1. And check the inequality of Idea 3: `|∫x| = 0 ≤ 1 = ∫|x|`.

As motion: if `v(t) = t` is a velocity in metres per second from `t = −1` to `t = 1` second, the object moves backwards for one second and forwards for one second. Its displacement (where it ends relative to where it began) is `∫v = 0` metres. The distance it covered is `∫|v| = 1` metre.

**Picture.** Left panel: the line `f(x) = x`. The triangle below the axis is hatched one way and counts `−1/2`; the triangle above the axis is hatched the other way and counts `+1/2`. They cancel. Right panel: `|x|`. Both triangles are above the axis, both count `+1/2`, and the total is 1. Conclude that the integral is net accumulation, and that total size needs the absolute value inside the integral.

![Two panels: on the left the line y equals x with a triangle below the axis labelled minus one half and a triangle above labelled plus one half; on the right the absolute value of x with two triangles above the axis each labelled plus one half](../../figures/043_signed_area.png)

#### Idea 5: splitting and reversing the interval

**Say it aloud.** Read `∫_a^b f=∫_a^c f+∫_c^b f` as "the integral from a to b of f equals the integral from a to c plus the integral from c to b". Read `∫_b^a f=−∫_a^b f` as "the integral from b to a is minus the integral from a to b". By meaning: "accumulation over an interval is the sum of the accumulations over its two parts" and "running the interval backwards changes the sign".

**How to think about it.** The first statement comes from sums: if `c` is a partition point, the sum over `[a, b]` is the sum over the pieces left of `c` plus the sum over the pieces right of `c`. Any partition can be refined to include `c`. The second statement is a definition, not a theorem. It is chosen so that the first formula stays true whatever the order of `a`, `b`, `c`. For example with `a = b`: `∫_a^a f = ∫_a^c f + ∫_c^a f` must be 0, which forces `∫_c^a f = −∫_a^c f`. In sum language, moving from `b` down to `a` gives widths `x_i − x_{i−1}` that are negative. What it is not saying: reversing the bounds does not replace `f` by `−f` or by `|f|`; the function's values are untouched.

**In Python, line by line.** Exact midpoint sums check the statements of Ideas 2, 4 and 5 for one fixed `n`. A finite sum need not equal the integral, but these identities hold for the sums themselves, provided the sums use matching partitions. For linearity all three sums use the same `n` pieces of `[0, 1]`. For splitting, the 100 pieces of `[−1, 1]` (width `1/50`) are split at 0 into 50 pieces of `[−1, 0]` and 50 pieces of `[0, 1]`, so each half gets `n // 2` pieces of the same width. With 100 pieces on each half the widths would be `1/100`, a different partition, and the split would hold for `x` only because the midpoint rule happens to be exact for a straight line; for `x²` the whole interval would give `2/3 − 1/15000` and the two halves `2/3 − 1/60000`.

<!-- run:043-11 -->
```python
from fractions import Fraction as F


def midpoint_sum(f, a, b, n):
    width = (b - a) / n
    return sum(f(a + (k + F(1, 2)) * width) * width for k in range(n))


def identity(x):
    return x


n = 100
net = midpoint_sum(identity, F(-1), F(1), n)
total = midpoint_sum(abs, F(-1), F(1), n)
print("sum for x on [-1, 1]:", net)
print("sum for |x| on [-1, 1]:", total)
print("|net| <= total:", abs(net) <= total)

left_part = midpoint_sum(identity, F(-1), F(0), n // 2)    # the 50 pieces of the whole that lie left of 0
right_part = midpoint_sum(identity, F(0), F(1), n // 2)    # the 50 pieces that lie right of 0
print("x on [-1, 0]:", left_part, "  x on [0, 1]:", right_part, "  together:", left_part + right_part)

alpha, beta = F(3), F(-2)
combined = midpoint_sum(lambda x: alpha * x + beta * x * x, F(0), F(1), n)
separate = alpha * midpoint_sum(identity, F(0), F(1), n) + beta * midpoint_sum(lambda x: x * x, F(0), F(1), n)
print("sum of 3x - 2x*x:", combined, "  3*(sum of x) - 2*(sum of x*x):", separate, "  equal:", combined == separate)

product = midpoint_sum(lambda x: x * x, F(0), F(1), n)
sum_x = midpoint_sum(identity, F(0), F(1), n)
print("sum of x times x:", float(product), "  (sum of x) times (sum of x):", float(sum_x * sum_x))
```
<!-- out:043-11 -->
```text
sum for x on [-1, 1]: 0
sum for |x| on [-1, 1]: 1
|net| <= total: True
x on [-1, 0]: -1/2   x on [0, 1]: 1/2   together: 0
sum of 3x - 2x*x: 16667/20000   3*(sum of x) - 2*(sum of x*x): 16667/20000   equal: True
sum of x times x: 0.333325   (sum of x) times (sum of x): 0.25
```

- Lines 4 to 6 define a midpoint sum for any function on `[a, b]`. Line 5 is the width `(b − a)/n`. In line 6, `a + (k + F(1, 2)) * width` is the midpoint of piece `k`: the left end `a + k·width` plus half a width.
- Lines 9 and 10 define the function `f(x) = x` under the name `identity`.
- Lines 14 and 15 compute the sums for `x` and for `|x|` on `[−1, 1]`. `abs` is Python's built-in absolute value, passed as a function.
- Lines 16 to 18 print them, with the check `|net| ≤ total`.
- Lines 20 to 22 split the interval at 0. `n // 2` is whole-number division, `100 // 2 = 50`, so each half gets 50 pieces of width `1/50`: exactly the pieces of the whole interval that lie on that side of 0. The two parts are `−1/2` and `1/2`, and they add to the whole, 0.
- Lines 24 to 27 check linearity with `α = 3` and `β = −2`. A `lambda` is a short way to write a small function in place: `lambda x: alpha * x + beta * x * x` is the function that sends `x` to `3x − 2x²`.
- Lines 29 to 31 compare the sum for the product `x·x` with the product of the sums, all on the same 100 pieces of `[0, 1]`.

The output shows `0` and `1` for the signed and unsigned sums, equality in the linearity check (`16667/20000` both ways), and `0.333325` against `0.25` for the product: the sum of a product is not the product of the sums.

**Common mistake.** Computing "the area between the curve and the axis" by integrating the function itself. For `f(x) = x` on `[−1, 1]` that gives 0, as the first output line shows, although the two triangles together have area 1. No error is raised and 0 is a legitimate integral; it answers a different question. How to notice: check the sign of the function on the interval before you interpret an integral as an area. If the function changes sign, decide whether you want the net amount or the total size. The repair for total size is `abs` inside the sum (second output line). Or split the interval into pieces where the sign is constant, negate each negative piece's integral, and add the resulting nonnegative contributions. Splitting alone still gives `−1/2 + 1/2 = 0`; the sign correction gives `−(−1/2) + 1/2 = 1`.

**Why a researcher cares.** Probability with continuous values is built from exactly these rules. The terms are defined here because the probability lessons come later in the course ([lesson 057](../06_probability/057_continuous_laws_densities_and_transformations.md)).

A **density** on an interval is a function `p` with `p(x) ≥ 0` everywhere and `∫ p(x) dx = 1` over the interval. It describes a random quantity `X`: the probability that `X` lands between `c` and `d` is `∫_c^d p(x) dx`. The height `p(x)` is not a probability; the integral over an interval is. Models often produce a nonnegative **unnormalised weight** `q(x)` whose integral is not 1. If the integral `Z = ∫ q(x) dx` exists and satisfies `0 < Z < ∞`, it is a valid **normalising constant**, and `p(x) = q(x)/Z` is a density. Here `0 < Z < ∞` says that `Z` is positive and finite; infinity is not a possible normalising value. Positivity gives `p ≥ 0`, and linearity gives `∫p = (1/Z)∫q = Z/Z = 1`. Nonnegativity of `q` alone is not enough: `q(x) = 0` on `[0, 1]` gives `Z = 0` and the undefined division `0/0`. The **expectation** (or mean) of `X` is `E[X] = ∫ x p(x) dx`: every value `x` weighted by the density near it.

Take `q(x) = x` on `[0, 1]`.

1. `Z = ∫_0^1 x dx = 1/2`. (Computed in Idea 4.)
2. `p(x) = q(x)/Z = x/(1/2) = 2x`. (Dividing by one half multiplies by two.)
3. Check that `p` is a density: `∫_0^1 2x dx = 2 ∫_0^1 x dx = 2 × 1/2 = 1`. (Linearity with `α = 2`.)
4. `E[X] = ∫_0^1 x × 2x dx = ∫_0^1 2x² dx = 2 ∫_0^1 x² dx = 2 × 1/3 = 2/3`. (Linearity, then the integral of `x²` from the previous section.)

The mean `2/3` is to the right of the middle of the interval, as it should be: the density `2x` is larger near 1 than near 0. The main tutorial works the same example in [section 25 of Math Foundations 3](../../../tutorial/00_math_foundations_3_calculus_optimization.md#integrals) ("an unnormalized nonnegative density q(x)=x on [0,1] has Z=∫q=1/2"), defines densities in [section 7 of Math Foundations 4](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#density), and meets a normalising constant that cannot be computed exactly in [the section on energy-based models](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#energy), where `Z` is an integral over all inputs.

<!-- run:043-12 -->
```python
from fractions import Fraction as F


def lower_upper_increasing(f, n):
    """Lower and upper sums on [0, 1] with n equal pieces, for a function that increases."""
    width = F(1, n)
    lower = sum(f(F(k, n)) * width for k in range(n))
    upper = sum(f(F(k, n)) * width for k in range(1, n + 1))
    return lower, upper


for n in (10, 100, 1000):
    z_low, z_high = lower_upper_increasing(lambda x: x, n)                # Z = integral of q(x) = x
    one_low, one_high = lower_upper_increasing(lambda x: 2 * x, n)        # integral of p(x) = 2x
    mean_low, mean_high = lower_upper_increasing(lambda x: x * 2 * x, n)  # integral of x * p(x)
    print(f"n={n}")
    print(f"   Z between {float(z_low):.4f} and {float(z_high):.4f}")
    print(f"   integral of p between {float(one_low):.4f} and {float(one_high):.4f}")
    print(f"   E[X] between {float(mean_low):.4f} and {float(mean_high):.4f}")
p_low, p_high = lower_upper_increasing(lambda x: 2 * x, 1000)
print("exact bounds at n=1000 for the integral of p:", p_low, "and", p_high)
```
<!-- out:043-12 -->
```text
n=10
   Z between 0.4500 and 0.5500
   integral of p between 0.9000 and 1.1000
   E[X] between 0.5700 and 0.7700
n=100
   Z between 0.4950 and 0.5050
   integral of p between 0.9900 and 1.0100
   E[X] between 0.6567 and 0.6767
n=1000
   Z between 0.4995 and 0.5005
   integral of p between 0.9990 and 1.0010
   E[X] between 0.6657 and 0.6677
exact bounds at n=1000 for the integral of p: 999/1000 and 1001/1000
```

- Lines 4 to 9 return the lower and upper sums on `[0, 1]` for an increasing function: left ends for the lower sum, right ends for the upper sum.
- Line 12 loops over three numbers of pieces.
- Line 13 bounds `Z`, the integral of `q(x) = x`. Line 14 bounds the integral of `p(x) = 2x`. Line 15 bounds the integral of `x·p(x) = 2x²`. All three functions increase on `[0, 1]`, which is what the helper needs.
- Lines 16 to 19 print the bounds as decimals. Line 20 and 21 print one pair of bounds exactly.

At `n = 1000` the output brackets `Z` between `0.4995` and `0.5005`, the integral of `p` between `0.9990` and `1.0010` (exactly `999/1000` and `1001/1000`), and `E[X]` between `0.6657` and `0.6677`. The exact values `1/2`, `1` and `2/3` are inside their brackets.

![Two panels: on the left the unnormalised weight q of x equals x with area one half; on the right the density two x with area one and a dashed vertical line at the mean two thirds](../../figures/043_density_mean.png)

Left panel: the weight `q(x) = x`, with dotted area `Z = 1/2`. Right panel: the density `p(x) = 2x`, the same shape stretched vertically by `1/Z = 2` so that its striped area is 1. The dashed vertical line marks the mean `2/3`. Note the vertical scale: the density reaches the height 2. A density may exceed 1; only its integral is constrained.

What goes wrong in research when linearity and the meaning of an integral are misapplied: an expectation of a product is replaced by a product of expectations, or a density's height is reported as a probability. The first is the error named in Idea 2: linearity says nothing about products. The second forgets the width: a probability is an integral over an interval, height times width added up, as the definition of a density above says, and the first section warned against adding heights without widths.

**By hand, every step.** For the density `p(x) = 2x`, compare `E[X·X]` with `E[X]E[X]`. The first needs `∫_0^1 x³ dx`. Here is that integral from sums, without using lesson 044's antiderivative method.

1. `x³` increases on `[0, 1]`. On `n` equal pieces, the lower heights are `(k/n)³` for `k = 0, …, n − 1`; the upper heights use `k = 1, …, n`.
2. Multiply each height by the width `1/n`. Thus `L_n = (1/n⁴) Σ_{k=0}^{n−1} k³` and `U_n = (1/n⁴) Σ_{k=1}^{n} k³`. Here `L_n` and `U_n` refer to `x³`.
3. Use the sum-of-cubes identity `Σ_{k=1}^n k³ = [n(n+1)/2]²`. Its induction proof starts at `n = 0`, where both sides are 0. For the step, add `(n+1)³` to the assumed formula: `[n(n+1)/2]² + (n+1)³ = (n+1)²[n² + 4(n+1)]/4 = (n+1)²(n+2)²/4`. This is the formula at `n + 1`.
4. For the lower sum use that identity at `n − 1`; the term `0³` adds nothing. Then `L_n = [(n−1)n/2]²/n⁴ = (n−1)²/(4n²)`. Cancel `n²`, which is nonzero because `n ≥ 1`.
5. For the upper sum use it at `n`: `U_n = [n(n+1)/2]²/n⁴ = (n+1)²/(4n²)`.
6. Expand the squares and divide each term: `L_n = 1/4 − 1/(2n) + 1/(4n²)` and `U_n = 1/4 + 1/(2n) + 1/(4n²)`.
7. Both tend to `1/4`. The same lower-integral/upper-integral squeeze used for `x²` therefore gives `∫_0^1 x³ dx = 1/4`.
8. Now `E[X·X] = ∫_0^1 x² × 2x dx = 2∫_0^1 x³ dx = 2 × 1/4 = 1/2`. But `E[X]E[X] = (2/3)² = 4/9`. They differ.

**In Python, line by line.** Check the cube sums against the two formulas using exact fractions. With two pieces, the direct lower sum is `0³ × 1/2 + (1/2)³ × 1/2 = 1/16`; the upper sum is `(1/2)³ × 1/2 + 1³ × 1/2 = 9/16`.

<!-- run:043-24 -->
```python
from fractions import Fraction as F

for n in (2, 4, 8):
    width = F(1, n)
    lower = sum(F(k, n) ** 3 * width for k in range(n))
    upper = sum(F(k, n) ** 3 * width for k in range(1, n + 1))
    lower_formula = F((n - 1) ** 2, 4 * n * n)
    upper_formula = F((n + 1) ** 2, 4 * n * n)
    print(f"n={n}: L={lower}, U={upper}, formulas agree: "
          f"{lower == lower_formula and upper == upper_formula}, "
          f"L < 1/4 < U: {lower < F(1, 4) < upper}")
print("E[X*X] =", 2 * F(1, 4), "; E[X]*E[X] =", F(2, 3) ** 2)
```
<!-- out:043-24 -->
```text
n=2: L=1/16, U=9/16, formulas agree: True, L < 1/4 < U: True
n=4: L=9/64, U=25/64, formulas agree: True, L < 1/4 < U: True
n=8: L=49/256, U=81/256, formulas agree: True, L < 1/4 < U: True
E[X*X] = 1/2 ; E[X]*E[X] = 4/9
```

- Line 1 imports exact fractions under the short name `F`.
- Line 3 repeats the calculation with 2, 4 and 8 equal pieces. Line 4 sets their width to `1/n`.
- Lines 5 and 6 form each rectangle as height times width, then add. The lower sum uses left endpoints `k = 0, …, n − 1`; the upper sum uses right endpoints `k = 1, …, n`.
- Lines 7 and 8 evaluate the simplified formulas by a second route.
- Lines 9 to 11 print the sums, check that both formulas agree with them, and check that `1/4` lies strictly between them.
- Line 12 prints the second moment `2 × 1/4 = 1/2` beside the square of the mean `(2/3)² = 4/9`.

Every comparison prints `True`. These checks cover the three selected values of `n`. The limit argument above establishes the integral as `n` tends to infinity.

## A discontinuity need not prevent integration

Consider f(x)=0 for x<1/2 and f(x)=1 for x≥1/2 on [0,1]. Away from the jump, upper and lower bounds agree. Put partition points arbitrarily close to the jump on each side; the total width of subintervals touching the jump can be made smaller than ε. Their heights differ by at most one, so U−L<ε. The function is integrable, and its value is 1/2.

Changing only the value at the jump to any other finite value leaves the integral unchanged. Enclose that point in subintervals of arbitrarily small total width; the change in upper/lower contributions is bounded by a fixed height change times that width. The same argument handles finitely many changed points. This does not establish that arbitrary infinite sets of changed values are harmless; that question needs more structure.

For practical numerical work, continuity proves eventual convergence but does not alone give a cheap error estimate. A narrow peak can be missed by a coarse grid. Later quadrature lessons will derive bounds involving derivatives, compare adaptive methods, and distinguish deterministic quadrature from random sampling. An integrable mathematical function and a sufficiently accurate computational procedure are different objects.

### Step by step: a jump, a changed point, a narrow spike and random sampling

This section has three claims: the bounded step function above is integrable despite its jump; changing an integrable function at finitely many points to finite values preserves its integral; and a convergent rule can still be badly wrong on a fixed grid. The last paragraph of the section mentions random sampling, and this part measures it. There are four ideas.

#### Idea 1: one jump costs at most height times width

**Say it aloud.** "f of x is zero for x less than one half and one for x greater than or equal to one half." By meaning: "a switch that turns on at one half". The claim reads: "the integral from zero to one of this step function is one half".

**How to think about it.**

1. *What kind of function is it?* Bounded (values 0 and 1) and not continuous at `1/2`. The theorem of the earlier section does not apply, so integrability must be checked with the ε test directly.
2. *Where is the difficulty?* Only on a piece that contains the jump. On any piece entirely to the left, the function is the constant 0, so `m_i = M_i = 0`. On any piece entirely to the right it is the constant 1, so `m_i = M_i = 1`. A piece that contains `1/2` and points to its left has `m_i = 0` and `M_i = 1`.
3. *What can be controlled?* Not the height of the jump: the oscillation on that piece is 1 however narrow the piece is. The width can be controlled. The contribution to `U − L` is oscillation times width, and the width is yours to choose.
4. *What is it not saying?* It is not saying that the function is continuous "almost". It says that the ε test only asks for the total of oscillation times width to be small, and a large oscillation on a narrow piece is affordable.

**By hand, every step.** Use the partition `0 < 1/2 − δ < 1/2 + δ < 1` with a small `δ` in `0 < δ < 1/2`. (The upper limit matters: with `δ ≥ 1/2` the point `1/2 − δ` is at or below 0 and `1/2 + δ` is at or above 1, and the list is no longer a partition of `[0, 1]`.)

1. Piece 1 is `[0, 1/2 − δ]`, width `1/2 − δ`. The function is 0 on it. `m₁ = M₁ = 0`.
2. Piece 2 is `[1/2 − δ, 1/2 + δ]`, width `2δ`. It contains points left of `1/2` (value 0) and points from `1/2` on (value 1). `m₂ = 0`, `M₂ = 1`.
3. Piece 3 is `[1/2 + δ, 1]`, width `1/2 − δ`. The function is 1 on it. `m₃ = M₃ = 1`.
4. `L = 0 × (1/2 − δ) + 0 × 2δ + 1 × (1/2 − δ) = 1/2 − δ`.
5. `U = 0 × (1/2 − δ) + 1 × 2δ + 1 × (1/2 − δ) = 1/2 + δ`.
6. `U − L = 2δ`. Given ε > 0, choose `δ = min(ε/4, 1/4)`, the smaller of `ε/4` and `1/4`. Then `0 < δ ≤ 1/4 < 1/2`, so the partition is valid, and `U − L = 2δ ≤ 2 × ε/4 = ε/2 < ε`. The function is integrable. (The plain choice `δ = ε/4` fails for large ε: with `ε = 4` it gives `δ = 1`, and the "partition" would be `0 < −1/2 < 3/2 < 1`, which is not increasing. The `min` is the same device as `δ = min(1, ε/7)` in lesson 038.)
7. The integral lies between `1/2 − δ` and `1/2 + δ` for every small δ. The only such number is `1/2`.

With `δ = 1/10`: `L = 1/2 − 1/10 = 4/10 = 2/5` and `U = 6/10 = 3/5`, gap `1/5`.

Check by a different route: additivity. `∫_0^1 f = ∫_0^{1/2} f + ∫_{1/2}^1 f`. On the right half the function is the constant 1, so that part is `1 × 1/2 = 1/2`. On the left half the function is 0 except at the single end point `1/2`; by Idea 2 below, one point does not matter, so that part is 0. Total `1/2`.

**Picture.** The thick black lines are the function: 0 up to `1/2`, then 1. The open circle at height 0 and the filled circle at height 1 show that the value at `1/2` itself is 1. The dashed vertical lines are the two partition points next to the jump. Between them stands the dotted orange rectangle: the only piece where the lower and upper heights differ. Its width is `2δ` (drawn with `δ = 0.1`) and its height is 1. To the right, the striped blue rectangle is where the lower and upper rectangles coincide. Conclude that `U − L` is the orange area, and that moving the dashed lines toward each other makes it as small as you like without changing its height.

![A step function that jumps from zero to one at one half, with a dotted rectangle of width two delta around the jump and a striped rectangle to its right](../../figures/043_step_jump.png)

#### Idea 2: changing the value at one point changes nothing

**Say it aloud.** "If a bounded function is integrable and a second bounded function differs from it at only finitely many points, then the second function is also integrable and has the same integral." Do not drop the word "integrable": two bounded functions that differ at one point can both fail to be integrable. The Dirichlet function `D` and the function equal to `D` except that its value at 0 is 7 differ at one point, and on every piece both still have `m_i = 0` and `M_i ≥ 1`, so neither has an integral.

**How to think about it.** A single point has width zero, but a partition piece cannot have width zero. So the argument encloses the point in a piece of small positive width `2δ`, bounds the damage by (size of the change) × `2δ`, and lets δ shrink. What it is not saying: the original text is careful here. The argument handles finitely many changed points. It does not show that changing infinitely many points is harmless, and it cannot: the Dirichlet function differs from the constant 0 only at rational points, and it is not even integrable.

**By hand, every step.** Change the step function's value at `1/2` from 1 to 7 and use the same partition.

1. Pieces 1 and 3 do not contain `1/2`, so their bounds are unchanged: 0 and 0 on piece 1, 1 and 1 on piece 3.
2. Piece 2 now contains the values 0, 1 and 7. `m₂ = 0`, `M₂ = 7`.
3. `L = 0 + 0 × 2δ + (1/2 − δ) = 1/2 − δ`. Unchanged.
4. `U = 0 + 7 × 2δ + (1/2 − δ) = 1/2 + 13δ`.
5. `U − L = 14δ`, which is below any ε once `δ < ε/14` (and, as before, `δ < 1/2`, so that the three pieces have positive width; `δ = min(ε/15, 1/4)` satisfies both). The function is still integrable.
6. The integral lies between `1/2 − δ` and `1/2 + 13δ` for every small δ, so it is still `1/2`.

With `δ = 1/10`: `U = 1/2 + 13/10 = 18/10 = 9/5` and the gap is `14/10 = 7/5`. With `δ = 1/1000`: `U = 513/1000` and the gap is `7/500`.

**In Python, line by line.** Exact fractions. On the middle piece the snippet takes the bounds from the set of all values the function takes there, which is how the hand calculation found them.

<!-- run:043-13 -->
```python
from fractions import Fraction as F


def lower_upper_step(delta, value_at_jump=1):
    """Partition 0 < 1/2 - delta < 1/2 + delta < 1. On the middle piece inf and sup come from all values seen."""
    points = [F(0), F(1, 2) - delta, F(1, 2) + delta, F(1)]
    lower = upper = F(0)
    for i in range(1, 4):
        lo, hi = points[i - 1], points[i]
        values = {0} if hi < F(1, 2) else {1} if lo > F(1, 2) else {0, 1, value_at_jump}
        lower += min(values) * (hi - lo)
        upper += max(values) * (hi - lo)
    return lower, upper


for delta in (F(1, 10), F(1, 100), F(1, 1000)):
    lower, upper = lower_upper_step(delta)
    print(f"delta={delta}: L={lower}, U={upper}, U-L={upper - lower}")

print("value at the jump changed to 7:")
for delta in (F(1, 10), F(1, 100), F(1, 1000)):
    lower, upper = lower_upper_step(delta, value_at_jump=7)
    print(f"delta={delta}: L={lower}, U={upper}, U-L={upper - lower}")
```
<!-- out:043-13 -->
```text
delta=1/10: L=2/5, U=3/5, U-L=1/5
delta=1/100: L=49/100, U=51/100, U-L=1/50
delta=1/1000: L=499/1000, U=501/1000, U-L=1/500
value at the jump changed to 7:
delta=1/10: L=2/5, U=9/5, U-L=7/5
delta=1/100: L=49/100, U=63/100, U-L=7/50
delta=1/1000: L=499/1000, U=513/1000, U-L=7/500
```

- Lines 4 to 13 define a function that returns `L` and `U` for the partition with a given δ and a given value at the jump.
- Line 6 builds the four partition points.
- Line 8 loops over the three pieces. Line 9 names the ends.
- Line 10 is a chained conditional expression. If the piece ends before `1/2`, the set of values is `{0}`. Otherwise, if it starts after `1/2`, the set is `{1}`. Otherwise the piece contains the jump and the set is `{0, 1, value_at_jump}`. (With the default value 1 the set is `{0, 1}`: a set keeps one copy of a repeated item.)
- Lines 11 and 12 add the smallest value times the width to `L` and the largest times the width to `U`.
- Lines 16 to 18 print the sums for three values of δ; lines 20 to 23 repeat with the value 7 at the jump.

The output matches the hand results: `L = 2/5, U = 3/5` at `δ = 1/10`, and with the value 7, `U = 9/5` with gap `7/5`, shrinking to `7/500` at `δ = 1/1000`. In both tables `L` and `U` close in on `1/2`.

**By hand, every step.** Now prove the claim for any integrable `f` on `[a, b]`, not only the step function. Let `g` differ from `f` at `k` points, with finite values there. If `k = 0` the functions are identical. Otherwise:

1. Choose `B ≥ 1` with `|f(x)| ≤ B` and `|g(x)| ≤ B` everywhere. Such a bound exists because `f` is bounded and there are only finitely many new values. Every oscillation of either function is at most `2B`.
2. Given ε > 0, integrability of `f` supplies a partition `P` with `U(f,P) − L(f,P) < ε/2`. This is where the assumption that `f` is integrable is used.
3. Enclose each changed point in an interval of width less than `ε/(4Bk)`. Put an interior changed point strictly inside its interval; use a one-sided interval for `a` or `b`. Choose the other endpoints away from the changed points. Their total width `w` is less than `ε/(4B)`. Add all these endpoints to `P` to get a refinement `R`. Every piece of `R` that touches a changed point is inside these intervals, even if that point was already a partition point. The total width of those pieces is at most `w`.
4. On every other piece, `f = g`, so the oscillations agree. On the pieces that touch a changed point, the oscillation of `g` is at most `2B`. Thus `U(g,R) − L(g,R) ≤ [U(f,R) − L(f,R)] + 2Bw < ε/2 + ε/2 = ε`. Refinement gives the first error bound from step 2. The ε test proves that `g` is integrable.
5. On each changed piece, the lower heights for `f` and `g` differ by at most `2B`, and so do their upper heights. On every other piece they agree. Hence `L(g,R) ≥ L(f,R) − 2Bw` and `U(g,R) ≤ U(f,R) + 2Bw`.
6. Write `I_f = ∫_a^b f` and `I_g = ∫_a^b g`. Both integrals lie between their own lower and upper sums. Step 5 therefore gives `I_g − I_f ≤ U(f,R) − L(f,R) + 2Bw < ε` and `I_f − I_g ≤ U(f,R) − L(f,R) + 2Bw < ε`. So `|I_g − I_f| < ε` for every ε > 0, which forces `I_g = I_f`.

The two halves of the error budget control different things: the variation of the original function and the small total width around the changes. Finitely many points let us make that total width small.

#### Idea 3: an integrable function and an accurate computation are different things

**Say it aloud.** "Convergence as the mesh tends to zero is a statement about a limit. It says nothing about the error of one particular grid."

**How to think about it.** Ask of any numerical integral: what is the narrowest feature of the function, and is the mesh smaller than that? If a feature is narrower than the gap between sample points, the samples can all miss it. The number of pieces is not the quantity to check. The mesh, compared with the width of the narrowest feature, is.

**By hand, every step.** Let `f` be a triangular spike: zero everywhere on `[0, 1]` except on `[0.2993, 0.3013]`, where it rises in a straight line to the height 1 at the centre `0.3003` and falls back.

1. The spike is a triangle with base `0.3013 − 0.2993 = 0.002` and height 1.
2. Its area is `1/2 × base × height = 1/2 × 0.002 × 1 = 0.001`. The function is continuous, so this is its integral.
3. Use the midpoint rule with `n = 100`. The mesh is `0.01`. The sample points are `0.005, 0.015, 0.025, …`.
4. The two sample points nearest the spike are `0.295` and `0.305`. The spike occupies `0.2993` to `0.3013`. Both samples are outside it.
5. Every sample has the value 0. The midpoint sum is 0. The error is 100 percent of the true value.

**In Python, line by line.** Plain Python with floats.

<!-- run:043-14 -->
```python
def spike(x, centre=0.3003, half_width=0.001):
    """A triangle of height 1 on [centre - half_width, centre + half_width]; zero elsewhere."""
    distance = abs(x - centre)
    return max(0.0, 1.0 - distance / half_width)


exact = 0.001          # area of a triangle: half of base 0.002 times height 1
for n in (10, 100, 1000, 10000, 100000):
    width = 1 / n
    total = 0.0
    hits = 0
    for k in range(n):
        height = spike((k + 0.5) * width)
        if height > 0:
            hits += 1
        total += height * width
    print(f"n={n:>6}  mesh={width:.5f}  sample points on the spike: {hits:>3}  "
          f"midpoint sum={total:.6f}  exact={exact}")
```
<!-- out:043-14 -->
```text
n=    10  mesh=0.10000  sample points on the spike:   0  midpoint sum=0.000000  exact=0.001
n=   100  mesh=0.01000  sample points on the spike:   0  midpoint sum=0.000000  exact=0.001
n=  1000  mesh=0.00100  sample points on the spike:   2  midpoint sum=0.001000  exact=0.001
n= 10000  mesh=0.00010  sample points on the spike:  20  midpoint sum=0.001000  exact=0.001
n=100000  mesh=0.00001  sample points on the spike: 200  midpoint sum=0.001000  exact=0.001
```

- Lines 1 to 4 define the spike. `distance` is how far `x` is from the centre. `1.0 - distance / half_width` is 1 at the centre and falls to 0 at a distance of one half-width; beyond that it would be negative, and `max(0.0, ...)` replaces negative values by 0.
- Line 7 is the exact area from the triangle formula.
- Line 8 loops over five numbers of pieces, each ten times the previous one.
- Lines 9 to 11 set the width, the running total and a counter of sample points that land on the spike.
- Line 12 loops over the pieces. Line 13 evaluates the spike at the midpoint `(k + 0.5) * width`.
- Lines 14 and 15 count the sample if its height is positive. Line 16 adds height times width.
- Lines 17 and 18 print one row.

With 10 and with 100 pieces no sample lands on the spike and the sum is `0.000000`. With 1000 pieces the mesh `0.001` is half the spike's base, two samples land on it and the sum is `0.001000`. Going from 10 to 100 pieces changed nothing, and a "the value has stopped changing" test would have accepted the wrong answer 0.

**Picture.** Left panel: the whole interval. The spike is the thin vertical line near 0.3, and the red crosses along the axis are the 100 midpoint samples, all at height 0. Right panel: the same thing magnified around the spike. The dotted orange triangle is the spike, 0.002 wide. The two large red crosses are the nearest samples, at 0.295 and 0.305, and both sit on the axis outside the triangle. Conclude that the samples straddle the feature, and that the sum cannot know the triangle exists.

![Left: a function that is zero on the interval from zero to one except for a thin spike near 0.3, with one hundred sample crosses on the axis; right: a magnified view in which the two nearest sample points lie on either side of the triangular spike](../../figures/043_narrow_spike.png)

**Common mistake.** Stopping a numerical integration when two successive resolutions agree. The output above shows the failure: `n = 10` and `n = 100` agree to six decimals on a value that is wrong. How to notice: before trusting agreement, compare the mesh with what you know about the function's narrowest feature, and plot the function on a fine grid at least once. The repair is to use knowledge of the function (put partition points around known features), not more blind doubling.

#### Idea 4: random sampling, and an error that shrinks like one over the square root of N

The original text ends by distinguishing "deterministic quadrature from random sampling". **Quadrature** is the standard name for approximating an integral by a finite weighted sum of function values: the left, midpoint and trapezoid rules of this lesson are quadrature rules. **Deterministic** means that the sample points are fixed by a rule, so running it twice gives the same number. Random sampling is how most integrals in machine learning are estimated, so here it is, measured.

**Say it aloud.** "The Monte Carlo estimate of the integral of f from zero to one is the mean of f at N random points." In symbols `(1/N) Σ_{i=1}^{N} f(u_i)`, read "one over capital N times the sum for i from one to N of f of u i", where the `u_i` are independent uniform random numbers in `[0, 1]`. The method is named after the Monte Carlo casino. "For these independent samples of x squared, the RMS error shrinks like one over the square root of N."

**How to think about it.**

1. *Where is the sum-of-rectangles idea?* On `[0, 1]`, a tagged sum with `n` equal pieces is `Σ f(ξ_i) × (1/n) = (1/n) Σ f(ξ_i)`: the mean of `n` heights. So the integral over an interval of width 1 is the limit of mean heights. It is the average value of the function.
2. *What does Monte Carlo change?* It keeps "mean of heights" and replaces the regular grid by points chosen at random, each equally likely to fall anywhere in the interval. (Such a random number is called **uniform** on the interval.) The draws must also be **independent**: learning the results of any of the other draws does not change the probabilities for a remaining draw. For example, two independent uniform draws each have probability `1/2` of being below `1/2`; the probability that both are below it is `(1/2) × (1/2) = 1/4`. If you draw one `u` and copy it into every slot, each slot is still uniform but the slots are not independent. The mean of the copied heights is always `u²`, so adding copies does not reduce its error.
3. *What kind of object is the estimate?* A number that depends on which random points were drawn. Run it again with different random numbers and the answer changes. So "the error" of the method is not one number; it is a typical size over many runs.
4. *How is a typical size measured?* Repeat the whole experiment many times, record each error, square the errors, take their mean, and take the square root. This is the **root-mean-square error**, RMS error. Squaring makes every error count as positive and makes large errors count more.
5. *What is fixed and what varies?* The function and `N` are fixed for one experiment; the random points vary. A **seed** is a number that fixes the sequence that Python's random number generator produces, so that a run can be repeated exactly.
6. *What is it not saying?* "Shrinks like `1/√N`" is a statement about the typical size over many runs. A single run with more samples can be further from the truth than a run with fewer.

**In Python, line by line.** First one run, in plain Python with the standard `random` module.

<!-- run:043-15 -->
```python
import random

random.seed(0)
exact = 1 / 3
total = 0.0
for i in range(1, 100001):
    u = random.random()            # a random number, equally likely anywhere in [0, 1)
    total = total + u * u          # add the height of x*x at that random place
    if i in (1, 2, 3, 10, 100, 1000, 10000, 100000):
        estimate = total / i
        print(f"N={i:>6}  last u={u:.4f}  estimate={estimate:.5f}  error={estimate - exact:+.5f}")
```
<!-- out:043-15 -->
```text
N=     1  last u=0.8444  estimate=0.71305  error=+0.37971
N=     2  last u=0.7580  estimate=0.64377  error=+0.31044
N=     3  last u=0.4206  estimate=0.48814  error=+0.15481
N=    10  last u=0.5834  estimate=0.32307  error=-0.01027
N=   100  last u=0.4864  estimate=0.41297  error=+0.07963
N=  1000  last u=0.4804  estimate=0.33052  error=-0.00281
N= 10000  last u=0.5883  estimate=0.33347  error=+0.00014
N=100000  last u=0.9544  estimate=0.33309  error=-0.00024
```

- Line 1 imports the module. Line 3, `random.seed(0)`, fixes the sequence of random numbers so that your output matches this one.
- Line 4 is the known answer; line 5 starts a running total.
- Line 6 loops `i` from 1 to 100000.
- Line 7 draws one random float `u` with `0.0 ≤ u < 1.0`.
- Line 8 adds the height `u * u` to the total.
- Line 9 selects the values of `i` at which to print. Line 10 computes the estimate so far: total divided by the number of samples. Line 11 prints it with its signed error.

Read the error column: `+0.37971` after one sample, `−0.01027` after 10, then `+0.07963` after 100. The estimate with 100 samples is worse than the one with 10. After 1000 it is `−0.00281`, after 10000 `+0.00014`, and after 100000 it is `−0.00024`, again a little worse than the row before. A single run wanders. To see the law, measure the typical error.

The second snippet uses NumPy to run 400 independent experiments at each of four sample counts.

<!-- run:043-16 -->
```python
import numpy as np

rng = np.random.default_rng(0)
exact = 1 / 3
repeats = 400
print("     N   RMS error   RMS error * sqrt(N)   ratio to the row above")
previous = None
for N in (10, 100, 1000, 10000):
    u = rng.random((repeats, N))               # 400 separate experiments, N random numbers each
    estimates = (u ** 2).mean(axis=1)          # one estimate per experiment
    errors = estimates - exact
    rms = np.sqrt(np.mean(errors ** 2))
    ratio = "-" if previous is None else f"{rms / previous:.3f}"
    print(f"{N:>6}   {rms:.5f}     {rms * np.sqrt(N):.4f}                {ratio}")
    previous = rms
print("1/sqrt(10) =", round(1 / np.sqrt(10), 3))
```
<!-- out:043-16 -->
```text
     N   RMS error   RMS error * sqrt(N)   ratio to the row above
    10   0.09076     0.2870                -
   100   0.02884     0.2884                0.318
  1000   0.00974     0.3080                0.338
 10000   0.00299     0.2992                0.307
1/sqrt(10) = 0.316
```

- Line 3 creates a random number generator with the seed 0. `rng.random(shape)` returns an array of uniform random floats in `[0, 1)`.
- Line 5 sets the number of repeated experiments.
- Line 8 loops over `N = 10, 100, 1000, 10000`.
- Line 9 draws a table of random numbers with 400 rows and `N` columns: one row per experiment.
- Line 10 squares every entry and takes the mean along each row (`axis=1` means "across the columns, within a row"). The result is 400 estimates.
- Line 11 subtracts the exact value from each estimate: 400 errors.
- Line 12 is the RMS error: square the errors, take the mean, take the square root.
- Lines 13 and 14 build and print the row. The third column multiplies the RMS error by `√N`; the fourth divides this row's RMS error by the previous row's.

Read the table. The RMS error falls from `0.09076` to `0.00299` as `N` goes from 10 to 10000. Each tenfold increase in `N` multiplies the error by `0.318`, `0.338`, `0.307`: close to `1/√10 ≈ 0.316` (three decimal places), and not close to `1/10`. The third column, RMS error times `√N`, stays near `0.29` to `0.31`. So the measured law is `RMS error ≈ 0.3/√N`. On log–log axes that is a straight line of slope `−1/2`. One more correct decimal digit costs a hundred times more samples.

Why `1/√N`: these `N` random heights are independent and have the same distribution, with finite spread. Under these assumptions the spread of their mean is the spread of one height divided by `√N`. The course proves this in [lesson 058](../06_probability/058_concentration_and_laws_of_large_numbers.md), where it appears as `Var(bar_X_n) = σ²/n`. Read that as "the variance of the mean of n samples is sigma squared over n". The **variance** `Var` is the square of the spread: if one height has spread `σ` (its RMS distance from its mean), its variance is `σ²`. The mean of `n` heights has variance `σ²/n`, and taking the square root gives its spread, `√(σ²/n) = σ/√n`. So "variance falls like `1/n`" and "spread falls like `1/√n`" are the same statement; the main tutorial states it in [section 33 of Math Foundations 4](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#monte_carlo). Here it is a measurement, not a proof. The constant near `0.3` is the spread of the heights `u²` themselves; lesson 044's practice computes it exactly once antiderivatives are available.

**Picture.** Left panel: one run, the same run as snippet 043-15 (Python's `random` module with `random.seed(0)`). The horizontal axis is the number of samples on a logarithmic scale, from 1 to 100000. The blue line is the running mean, and the dashed line is the exact value `1/3`. The line starts at `0.71305` for `N = 1`, the first row of the snippet's output, swings widely at first (it is `0.32307` at `N = 10` and `0.41297` at `N = 100`, as in the table) and settles as `N` grows, but not steadily. The right panel uses the NumPy generator of snippet 043-16 with seed 0, so its four blue points are that snippet's RMS errors. Right panel: both axes logarithmic. The blue circles are the RMS error over 400 runs at each `N`; the dashed black line through them is a reference line proportional to `1/√N`. The green squares, far below, are the error of the midpoint rule with the same number of function values, `1/(12N²)`, with slope −2. Conclude two things. Monte Carlo error falls with slope `−1/2`. And in one dimension, for a smooth function, a regular grid is far more accurate: at `N = 10000` the midpoint error is about `8 × 10⁻¹⁰` against `3 × 10⁻³`.

![Left: the running Monte Carlo estimate against the number of samples, wandering around one third and settling; right: a log-log plot of the root-mean-square error against the number of samples lying on a line of slope minus one half, with the much smaller midpoint-rule error below it](../../figures/043_monte_carlo.png)

**Why a researcher cares.** If a grid is so much better here, why is Monte Carlo used at all? Because of dimension. A grid with 10 points along each axis has `10^d` points in `d` dimensions (the multiplication principle of [lesson 019](../02_algebra/019_counting_and_combinatorics.md)): for `d = 100` that is `10¹⁰⁰` function values, which no computer can evaluate. The formula `σ/√n` for the spread of a mean (and `σ²/n` for its variance) contains no dimension. The **population loss** is an expectation over the data distribution, which describes how examples occur. The **empirical training loss** is an average over the finite training dataset and can be evaluated using the whole dataset. Under uniform sampling of examples, a random minibatch mean estimates that empirical average. For two example losses, 1 and 3, the full average is `(1 + 3)/2 = 2`. A uniformly chosen one-example batch gives 1 or 3, each with probability `1/2`, so its expected value is also `(1/2) × 1 + (1/2) × 3 = 2`. The same averaging operation appears in [code/transformer.py](../../../code/transformer.py), line 349: `return loss[keep].mean()`. This code averages non-padding token losses. Whether a batch mean estimates a chosen dataset average depends on the sampling and weighting, including whether that average weights tokens or examples equally. [Chapter 18, section 18.1](../../../tutorial/18_optimization_deep_dive.md) of the main tutorial, under the heading "How noisy? Variance ∝ 1/B", applies the same law with the batch size `B` in the place of `N`. What goes wrong when the law is forgotten: two runs are compared by losses that differ by less than the `1/√N` noise of the evaluation set, and the difference is reported as a result. Under the independent-sampling model with the same finite variance, halving the RMS sampling error requires four times as many examples; reducing it tenfold requires a hundred times as many. Correlated examples need a different variance calculation.

## Mental model

An integral is the single accumulation forced by increasingly tight lower and upper sums. Rectangles make the bounds visible, but integration is not restricted to positive area or a particular picture. Keep the function, interval, units, partition, and approximation error in the same explanation.

## Speaking the language

Say “partition,” “largest subinterval width,” “sample tag,” “lower sum,” “upper sum,” and “their common limiting value.” Read `∫_a^b f(x) dx` with the bounds, variable, and meaning. In `∫_0^1 x² dx=∫_0^1 t² dt`, x and t are dummy variable names; changing the name consistently does not change the quantity.

## Translation practice

“Accumulate a rate over unequal time intervals” becomes `Σ_i rate_i Δt_i` before a limiting integral is justified. Repair “the integral is the sum of the sampled rates”: each rate must be multiplied by its interval width. Repair “more sample points always give the exact answer”: convergence requires a shrinking mesh and relevant assumptions, while any particular finite approximation can still have error.

## Exercises

1. A constant rate is three liters/minute from t=2 to t=5 minutes. Give the integral and its units.
2. For partition (0,0.1,0.4,1), list all widths and its mesh. Does its number of pieces determine the mesh?
3. For x² on [0,1] with two equal pieces, calculate the midpoint sum and compare it with the lower and upper sums.
4. Using U_n−L_n=1/n, choose an integer n making the bound gap strictly less than 0.001.
5. Prove that refining a partition cannot increase its upper sum. State where positivity of widths enters.
6. If f is Riemann integrable and −2≤f≤3 on [1,5], bound its integral. Can these bounds decide its sign?
7. Compare the integral of x with that of |x| on [−1,1]. Interpret them as velocity and speed.
8. A step function is one on [0,1/4) and three on [1/4,1]. Find its integral. Would changing its value only at 1/4 change that answer?
9. Why can 1000 partition pieces fail to resolve a narrow feature? Identify the missing geometric quantity.
10. Give a counterexample to `∫_0^1 f(x)g(x) dx=(∫_0^1 f)(∫_0^1 g)`.

## Worked solutions

1. `3(5−2)=9` liters. Rate multiplied by elapsed time gives an amount, not liters/minute.
2. Widths 0.1, 0.3, 0.6; mesh 0.6. Three pieces can have many different largest widths.
3. Midpoints are 1/4 and 3/4, so the sum is `(1/2)(1/16+9/16)=5/16`. The lower and upper sums are 1/8 and 5/8. The midpoint approximation lies between them but is not the exact integral 1/3.
4. Choose n>1000, for example 1001. At n=1000 the gap equals 0.001, which does not satisfy the strict inequality.
5. Splitting an interval gives new suprema no larger than the original supremum. Multiply each by its positive new width and add; the widths sum to the old width. Repeating this step proves the refinement claim, including when values are negative.
6. The interval length is four, giving −8≤∫f≤12. Both signs and zero remain possible.
7. The signed integral is zero; the unsigned integral is one. A particle can return to its starting point after traveling a positive distance.
8. `1(1/4)+3(3/4)=5/2`. A change at that one point has an arbitrarily small enclosing-width contribution, so it leaves the integral unchanged if the new value is finite.
9. One of the pieces may remain large, or the finite mesh may still exceed the feature's scale. Track the largest width and justify the required resolution rather than only counting points.
10. Take f=g=x. The left side is 1/3; each separate integral is 1/2, giving product 1/4. Linearity concerns sums and scalar multiples, not multiplication of functions.

## Checkpoint

Derive the integral of x² on [0,1] from lower and upper sums and explain why the Python output is evidence about finite approximations. Then describe an integral with negative values, a discontinuous but integrable function, and a change of units. You should be able to distinguish the integral's definition from a later computational shortcut using derivatives.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever an integral, an "area under a curve", a "total" of a rate, or an average over a continuous range appears in a paper, in a log or in your own code.

1. **What is being accumulated, over what?** Name the function (the rate, the density, the height) and the interval. Name the unit of each. The unit of the integral is their product.
2. **Is the function bounded on a closed bounded interval?** If not, the definition of this lesson does not apply and lesson 044's improper integrals are needed.
3. **Why is it integrable?** Continuous? Monotone? Continuous except for finitely many jumps? If you cannot say, you do not yet know that the number you are approximating exists.
4. **Is the quantity signed?** Does the function change sign on the interval, and do you want the net amount or the total size?
5. **What is the partition?** Equal pieces or uneven ones? What is the mesh, and how does it compare with the narrowest feature of the function?
6. **Which rule, and what is its order?** Left, midpoint, trapezoid, random samples. What does doubling the work do to the error: halve it, quarter it, or divide it by about 1.4?
7. **Do you have a bound or only an estimate?** A lower sum and an upper sum trap the answer. One sum does not. A Monte Carlo estimate needs a spread over repeated runs.
8. **Does a second route agree?** A second rule, a refinement, a geometric area, a case with a known exact value, exact fractions for a small case.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **Finite token means use the same averaging operation.** [code/transformer.py](../../../code/transformer.py), line 349: `return loss[keep].mean()` averages non-padding token losses. A uniformly sampled example mean estimates the equally weighted dataset average; token and example weighting need not coincide. [Chapter 18, section 18.1](../../../tutorial/18_optimization_deep_dive.md) explains the independent-sampling variance under "How noisy? Variance ∝ 1/B".
- **A density must integrate to one, checked with the trapezoid rule.** [code/nn/test_nn_nn3.py](../../../code/nn/test_nn_nn3.py), line 83: `assert torch.trapezoid(density,x).item()==pytest.approx(1,abs=1e-10)`.
- **The same lower and upper sums in the main tutorial.** [Math Foundations 3, section 25](../../../tutorial/00_math_foundations_3_calculus_optimization.md#integrals) computes `7/32` and `15/32` for `x²` with four pieces and normalises `q(x) = x`.
- **Densities and expectations as integrals.** [Math Foundations 4, section 7](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#density).
- **Monte Carlo and its variance.** [Math Foundations 4, section 33](../../../tutorial/00_math_foundations_4_probability_statistics_information.md#monte_carlo).
- **Area under a ROC curve with trapezoids and tie handling.** [Classical machine-learning foundations, section 27](../../../tutorial/00_classical_ml_foundations.md#metrics).
- **Energy as the integral of sampled power.** [Speech to text on the Spark](../../../tutorial/00_speech_to_text_on_spark.md), the paragraph that begins "The telemetry recorder samples".
- **A normalising constant that is an integral over all inputs.** [Neural-network foundations 3, section 17](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md#energy).

### A small investigation

**Question.** The midpoint rule had order 2 for `x²`: doubling the pieces divided the error by four. Does that survive a jump?

**Prediction, written before running.** No. Take the step function that is 0 for `x < 1/3` and 1 for `x ≥ 1/3` on `[0, 1]`; its integral is `2/3` (height 1 on a piece of width `2/3`). The midpoint rule is exact on every piece where the function is constant. The only error comes from the one piece that contains the jump, where the rule uses the height 0 or the height 1 for the whole piece. That error is at most one piece width, `1/n`. So the error should behave like a constant over `n` (order 1, not 2), its sign should depend on which side of the midpoint the jump falls, and it should be exactly zero when `1/3` is a partition point, which happens when `n` is a multiple of 3.

**Method.** Exact fractions. Compute the midpoint sum for several `n`, including multiples of 3 and powers of 2, and print `error × n`.

**Criterion, decided before running.** The prediction holds if (a) `error × n` stays bounded and does not shrink toward 0 along the powers of 2, and (b) the error is exactly 0 at `n = 3` and `n = 6`. It fails if `error × n` shrinks by half at each doubling (that would be order 2).

<!-- run:043-17 -->
```python
from fractions import Fraction as F


def step(x):
    return 0 if x < F(1, 3) else 1          # jumps from 0 to 1 at x = 1/3


exact = F(2, 3)                             # height 1 on a piece of width 2/3
print(" n   midpoint sum   error    error * n")
for n in (2, 3, 4, 5, 6, 8, 16, 32, 64, 128, 256):
    width = F(1, n)
    total = sum(step((k + F(1, 2)) * width) * width for k in range(n))
    error = total - exact
    print(f"{n:3d}   {str(total):>8}   {str(error):>8}   {str(error * n):>5}")
```
<!-- out:043-17 -->
```text
 n   midpoint sum   error    error * n
  2        1/2       -1/6    -1/3
  3        2/3          0       0
  4        3/4       1/12     1/3
  5        3/5      -1/15    -1/3
  6        2/3          0       0
  8        5/8      -1/24    -1/3
 16      11/16       1/48     1/3
 32      21/32      -1/96    -1/3
 64      43/64      1/192     1/3
128     85/128     -1/384    -1/3
256    171/256      1/768     1/3
```

**Result.** Along the powers of 2, `error × n` is `−1/3, +1/3, −1/3, +1/3, …`: constant in size, alternating in sign. The error itself is `±1/(3n)`: order 1. At `n = 3` and `n = 6` the error is exactly 0. At `n = 5` it is `−1/15`, again `−1/3` times `1/n`. Both parts of the criterion are met, so the prediction holds.

**What would have changed my mind.** A column `error × n` that halved at each doubling would have shown order 2 and refuted the argument that one piece of width `1/n` carries an error proportional to its width. The alternating sign was not predicted in detail; it comes from where `1/3` falls inside its piece, since `2^m/3` leaves a remainder that alternates between 1 and 2. The practical lesson: the order of a rule is a property of the rule together with the smoothness of the function. Put partition points on known jumps; for this step function the midpoint rule is then exact. For other functions, justify an error rate separately on the resulting pieces.

### Say it in one minute

"An integral answers the question: how much accumulates when a rate varies? I cut the interval into pieces. On each piece I multiply a height by the width, and I add. If I use the greatest lower bound of the function on each piece I get a lower sum, and with the least upper bound I get an upper sum. Every sample-point sum lies between them, and refining the partition moves them toward each other. The function is integrable when they can be made as close as I like, and the integral is the one number between all of them. Continuous functions on a closed interval are integrable because uniform continuity makes the oscillation on every piece small at once. For x squared from zero to one, the lower and upper sums with n equal pieces are one third minus and plus one over two n, plus one over six n squared, so the integral is one third, with no antiderivative used. The integral is signed and linear. The step function here is integrable despite its jump; changing finitely many values of an integrable function to finite values preserves its integral. A computed sum may have error. For x squared on zero to one, the left rule's error falls like one over n, and the midpoint and trapezoid errors fall like one over n squared. These rates depend on the function. For independent uniform random samples in this example, the RMS Monte Carlo error falls like one over the square root of N. And a grid that is coarser than the function's narrowest feature can be completely wrong."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

For `f(x) = 2x + 1` on `[0, 2]` with four equal pieces, compute the lower sum, the upper sum and their gap. Then give the integral from geometry and check that it lies between them.

**Solution.**

1. Width: `(2 − 0)/4 = 1/2`. Partition points: `0, 1/2, 1, 3/2, 2`.
2. `f` increases (its slope 2 is positive), so the lower heights are at the left ends and the upper heights at the right ends.
3. Left ends `0, 1/2, 1, 3/2` give heights `2(0) + 1 = 1`, `2(1/2) + 1 = 2`, `2(1) + 1 = 3`, `2(3/2) + 1 = 4`.
4. Lower sum: `(1 + 2 + 3 + 4) × 1/2 = 10 × 1/2 = 5`.
5. Right ends `1/2, 1, 3/2, 2` give heights `2, 3, 4, 5`.
6. Upper sum: `(2 + 3 + 4 + 5) × 1/2 = 14 × 1/2 = 7`.
7. Gap: `7 − 5 = 2`. Check with the stacking formula: `(f(2) − f(0)) × width = (5 − 1) × 1/2 = 2`.
8. Geometry: the region under the line is a trapezium with parallel sides `f(0) = 1` and `f(2) = 5` and width 2. Area `(1 + 5)/2 × 2 = 6`.
9. `5 ≤ 6 ≤ 7`. The integral is between the bounds, and here it is exactly midway, which is the trapezoid sum: for a straight line the trapezoid rule has no error.

### Problem 2 (by hand, a general n)

Show that the midpoint sum of `x²` on `[0, 1]` with `n` equal pieces is exactly `1/3 − 1/(12n²)`.

**Solution.**

1. Piece `k` (for `k = 0, …, n − 1`) is `[k/n, (k+1)/n]`. Its midpoint is `(k + 1/2)/n`.
2. Height at the midpoint: `((k + 1/2)/n)² = (k + 1/2)²/n²`.
3. Expand the square: `(k + 1/2)² = k² + 2 × k × 1/2 + 1/4 = k² + k + 1/4`. (Square of a sum.)
4. One rectangle: `(k² + k + 1/4)/n³`. The sum: `M_n = (1/n³) Σ_{k=0}^{n−1} (k² + k + 1/4)`.
5. Split the sum into three (sum rule): `Σ k² + Σ k + Σ 1/4`.
6. `Σ_{k=0}^{n−1} k² = (n−1)n(2n−1)/6`. (Sum of squares up to `n − 1`.)
7. `Σ_{k=0}^{n−1} k = (n−1)n/2`. (Sum of the whole numbers up to `n − 1`.)
8. `Σ_{k=0}^{n−1} 1/4 = n/4`. (A constant added `n` times.)
9. Take out the common factor `n` and use the denominator 12: `n × [2(n−1)(2n−1) + 6(n−1) + 3]/12`.
10. Expand the bracket: `2(2n² − 3n + 1) = 4n² − 6n + 2`; `6(n − 1) = 6n − 6`; total `4n² − 6n + 2 + 6n − 6 + 3 = 4n² − 1`.
11. So the sum is `n(4n² − 1)/12`, and `M_n = n(4n² − 1)/(12n³) = (4n² − 1)/(12n²)`.
12. Divide each term: `M_n = 4n²/(12n²) − 1/(12n²) = 1/3 − 1/(12n²)`.

Check with `n = 1`: the single midpoint is `1/2` and the sum is `(1/2)² × 1 = 1/4`; the formula gives `1/3 − 1/12 = 4/12 − 1/12 = 3/12 = 1/4`. Check with `n = 2`: Exercise 3 of the lesson found `5/16`; the formula gives `1/3 − 1/48 = 16/48 − 1/48 = 15/48 = 5/16`. The error column of the table in "Step by step: the integral of x² from sums alone" shows `1/12, 1/48, 1/192`, which is `1/(12n²)` for `n = 1, 2, 4`.

### Problem 3 (find and repair the error)

A colleague wants the left-tag sum of `x²` on `[0, 1]` and writes `sum(F(k, n) ** 2 for k in range(n + 1))`. The result grows with `n` instead of approaching `1/3`. Find every error and repair the line.

**Solution.** There are two errors.

1. *The width is missing.* The expression adds heights `(k/n)²` and never multiplies by `1/n`. A sum of `n` heights grows roughly in proportion to `n`. The unit check exposes it: a sum of heights has the unit of a height, not of height times width.
2. *The range has one item too many.* `range(n + 1)` gives `k = 0, 1, …, n`: that is `n + 1` values, one per partition point. A sum over pieces needs `n` values. Left tags are `k = 0, …, n − 1`, which is `range(n)`.

The repaired line is `sum(F(k, n) ** 2 * F(1, n) for k in range(n))`.

<!-- run:043-19 -->
```python
from fractions import Fraction as F


def buggy_sum(n):
    return sum(F(k, n) ** 2 for k in range(n + 1))                  # two errors


def repaired_sum(n):
    return sum(F(k, n) ** 2 * F(1, n) for k in range(n))            # left tags, n pieces, width 1/n


for n in (4, 8, 16):
    print(f"n={n:2d}  buggy={float(buggy_sum(n)):.4f}  repaired={float(repaired_sum(n)):.4f}")
print("pieces used by range(n + 1) when n = 4:", len(range(4 + 1)))
```
<!-- out:043-19 -->
```text
n= 4  buggy=1.8750  repaired=0.2188
n= 8  buggy=3.1875  repaired=0.2734
n=16  buggy=5.8438  repaired=0.3027
pieces used by range(n + 1) when n = 4: 5
```

The buggy values `1.8750, 3.1875, 5.8438` grow; the repaired values `0.2188, 0.2734, 0.3027` are `7/32, 35/128, 155/512` to four decimals, the lower sums found earlier. The last line confirms that `range(4 + 1)` has 5 items. How to catch such errors early: test `n = 1` by hand. One piece, left tag 0, width 1: the sum must be `0`. The buggy line gives `0² + 1² = 1`.

### Problem 4 (explain aloud)

A colleague says: "The integral is the area under the curve." Explain aloud, in under a minute, what is right about the sentence, what is incomplete, and when it gives a wrong number.

**Model answer.** "The sentence is right as a picture for a positive function: the lower sums are areas of rectangles that fit under the graph, the upper sums are areas of rectangles that cover it, and the integral is the number trapped between them. It is incomplete in three ways. First, it is not a definition, because 'area' of a curved region is the thing that needs defining; the integral is defined by lower and upper sums, and area is then one of its interpretations. Second, the integral is signed: where the function is negative the products of height and width are negative, so the integral of x from minus one to one is zero while the area between the graph and the axis is one. For the area I must integrate the absolute value. Third, the unit is the unit of the height times the unit of the width, so the integral of a flow rate over time is a volume and the integral of a probability density is a probability; neither is an area in square metres. So I say: the integral is the net accumulation of height times width, and it equals an area when the function is positive and both axes are lengths."

### Problem 5 (coding)

A recorder samples a graphics card's power at uneven times: at `0, 1, 2.5, 3, 5, 6` seconds it reads `40, 120, 200, 180, 90, 40` watts. Write a program that estimates the energy in joules with the trapezoid rule, in a plain loop and with NumPy, and the mean power over the interval. Explain why the plain mean of the six readings is not the mean power.

**Solution.** One joule is one watt for one second, so energy is the accumulated "watts times seconds". On each piece between two neighbouring samples, the trapezoid rule uses the mean of the two readings as the height.

<!-- run:043-20 -->
```python
import numpy as np

seconds = [0.0, 1.0, 2.5, 3.0, 5.0, 6.0]            # sample times, unevenly spaced
watts = [40.0, 120.0, 200.0, 180.0, 90.0, 40.0]     # power reading at each time

joules = 0.0
for i in range(1, len(seconds)):
    width = seconds[i] - seconds[i - 1]              # seconds
    mean_height = (watts[i - 1] + watts[i]) / 2      # watts
    piece = mean_height * width                      # watts * seconds = joules
    joules += piece
    print(f"{seconds[i - 1]:>3} s to {seconds[i]:>3} s: {mean_height:>5} W x {width} s = {piece:>5} J")
print("energy by the loop:", joules, "J")
print("energy by np.trapezoid:", np.trapezoid(watts, x=seconds), "J")
print("mean power:", joules / (seconds[-1] - seconds[0]), "W")
print("plain mean of the readings (ignores the spacing):", sum(watts) / len(watts), "W")
```
<!-- out:043-20 -->
```text
0.0 s to 1.0 s:  80.0 W x 1.0 s =  80.0 J
1.0 s to 2.5 s: 160.0 W x 1.5 s = 240.0 J
2.5 s to 3.0 s: 190.0 W x 0.5 s =  95.0 J
3.0 s to 5.0 s: 135.0 W x 2.0 s = 270.0 J
5.0 s to 6.0 s:  65.0 W x 1.0 s =  65.0 J
energy by the loop: 750.0 J
energy by np.trapezoid: 750.0 J
mean power: 125.0 W
plain mean of the readings (ignores the spacing): 111.66666666666667 W
```

- Lines 3 and 4 hold the sample times and the readings. Line 6 starts the total.
- Line 7 loops over the pieces: `i` from 1 to 5, one per pair of neighbouring samples.
- Line 8 is the width in seconds; line 9 the mean of the two end readings in watts; line 10 their product in joules.
- Line 11 adds the piece and line 12 prints it.
- Line 14 calls NumPy's `np.trapezoid(y, x=x)`, which computes the same sum for sample values `y` at positions `x`.
- Line 15 divides the energy by the total time to get the mean power.
- Line 16 computes the plain mean of the readings.

By hand: `80 × 1 + 160 × 1.5 + 190 × 0.5 + 135 × 2 + 65 × 1 = 80 + 240 + 95 + 270 + 65 = 750` joules. The loop and NumPy both print `750.0`. The mean power is `750/6 = 125` watts. The plain mean of the readings is `111.67` watts, which is wrong as a mean over time: it gives every reading the same weight although the readings stand for intervals of different lengths. The long piece from 3 to 5 seconds, at about 135 watts, deserves four times the weight of the short piece from 2.5 to 3 seconds. The mean of a function over an interval is its integral divided by the width of the interval, and the widths are the weights. This is the weighted mean of lesson 005 again.

What the estimate omits: any energy before the first sample and after the last, and anything the power did between samples. The trapezoid rule assumes straight lines between readings.

### Problem 6 (connects to machine learning)

Five examples have scores `0.9, 0.7, 0.7, 0.4, 0.2` and labels `1, 1, 0, 1, 0`. One positive and one negative share the score 0.7. Compute the area under the ROC curve by the trapezoid rule, and compute the share of positive–negative pairs ranked correctly, giving half credit to a tied pair. Do they agree?

**Solution.** There are 3 positives and 2 negatives. Lower the threshold through the distinct scores. Tied examples cross the threshold together, so they produce one new point. For the trapezoid AUC, join successive points with straight segments. This is **linear interpolation**: draw the straight connection between two measured points. The interior of a diagonal segment is not produced by any deterministic threshold here, because the tied positive and negative cannot cross separately.

1. Threshold 0.9: one positive is marked. TPR `1/3`, FPR `0`. Point `(0, 1/3)`.
2. Threshold 0.7: the tied positive and negative are both marked. TPR `2/3`, FPR `1/2`. Point `(1/2, 2/3)`. The straight segment from the previous point `(0, 1/3)` is diagonal. Its midpoint `(1/4, 1/2)` is an interpolated point, not a threshold outcome: FPR can only be `0`, `1/2` or `1` with two negatives.
3. Threshold 0.4: one more positive. TPR `1`, FPR `1/2`. Point `(1/2, 1)`.
4. Threshold 0.2: the last negative. TPR `1`, FPR `1`. Point `(1, 1)`.
5. Trapezoids. From `(0, 0)` to `(0, 1/3)`: width 0, area 0. From `(0, 1/3)` to `(1/2, 2/3)`: mean height `(1/3 + 2/3)/2 = 1/2`, width `1/2`, area `1/4`. From `(1/2, 2/3)` to `(1/2, 1)`: width 0. From `(1/2, 1)` to `(1, 1)`: mean height 1, width `1/2`, area `1/2`.
6. Total: `1/4 + 1/2 = 3/4`.
7. Pairs. There are `3 × 2 = 6` pairs. The negative with score 0.7 is outranked by the positive at 0.9 (credit 1), tied with the positive at 0.7 (credit 1/2), and outranks the positive at 0.4 (credit 0): `3/2`. The negative with score 0.2 is outranked by all three positives: `3`. Total credit `9/2` out of 6, which is `3/4`.

<!-- run:043-23 -->
```python
from fractions import Fraction as F

scores = [0.9, 0.7, 0.7, 0.4, 0.2]
labels = [1, 1, 0, 1, 0]
n_pos = sum(labels)
n_neg = len(labels) - n_pos

points = [(F(0), F(0))]                              # (FPR, TPR), one point per distinct threshold
for threshold in sorted(set(scores), reverse=True):
    tp = sum(1 for s, l in zip(scores, labels) if s >= threshold and l == 1)
    fp = sum(1 for s, l in zip(scores, labels) if s >= threshold and l == 0)
    points.append((F(fp, n_neg), F(tp, n_pos)))
    print(f"mark positive when score >= {threshold}: FPR {points[-1][0]}, TPR {points[-1][1]}")

area = F(0)
for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
    piece = (y0 + y1) / 2 * (x1 - x0)
    area += piece
    print(f"from FPR {x0} to {x1}: mean height {(y0 + y1) / 2}, width {x1 - x0}, piece {piece}")
print("area by trapezoids:", area)

credit = F(0)
for s_pos, l_pos in zip(scores, labels):
    for s_neg, l_neg in zip(scores, labels):
        if l_pos == 1 and l_neg == 0:
            credit += 1 if s_pos > s_neg else F(1, 2) if s_pos == s_neg else 0
print("pair credit:", credit, "of", n_pos * n_neg, "=", credit / (n_pos * n_neg))
```
<!-- out:043-23 -->
```text
mark positive when score >= 0.9: FPR 0, TPR 1/3
mark positive when score >= 0.7: FPR 1/2, TPR 2/3
mark positive when score >= 0.4: FPR 1/2, TPR 1
mark positive when score >= 0.2: FPR 1, TPR 1
from FPR 0 to 0: mean height 1/6, width 0, piece 0
from FPR 0 to 1/2: mean height 1/2, width 1/2, piece 1/4
from FPR 1/2 to 1/2: mean height 5/6, width 0, piece 0
from FPR 1/2 to 1: mean height 1, width 1/2, piece 1/2
area by trapezoids: 3/4
pair credit: 9/2 of 6 = 3/4
```

Both routes give `3/4`. On the diagonal segment the trapezoid's mean height is halfway between the height before the tie and the height after it, and that half is exactly the half credit for the tied pair. If the area were computed with left-end heights (a step rule) on that segment, it would be `1/3 × 1/2 = 1/6` instead of `1/4`, and the total would be `2/3`: the tie would count as a loss. This is why a report of an "AUC" must say which rule was used when scores can tie, as the main tutorial's [section 27](../../../tutorial/00_classical_ml_foundations.md#metrics) states.

### Problem 7 (hard: every monotone function is integrable)

Let `f` be nondecreasing on `[a, b]`: `x ≤ y` implies `f(x) ≤ f(y)`. It may have jumps, even infinitely many. (a) Prove that with `n` equal pieces `U_n − L_n = (f(b) − f(a))(b − a)/n`. (b) Conclude that `f` is Riemann integrable. (c) Test the formula on a staircase with infinitely many jumps.

**Solution.**

(a) 1. `f` is bounded: for every `x` in `[a, b]`, `f(a) ≤ f(x) ≤ f(b)`. (Monotonicity with `a ≤ x ≤ b`.) So lower and upper sums exist.

2. Let the partition points be `x_k = a + k(b − a)/n` for `k = 0, …, n`. On the piece `[x_{k−1}, x_k]`, every value satisfies `f(x_{k−1}) ≤ f(x) ≤ f(x_k)`, and both ends are reached at the end points. So `m_k = f(x_{k−1})` and `M_k = f(x_k)`. (No continuity is needed: the bounds are values at the ends.)

3. `U_n − L_n = Σ_{k=1}^{n} (M_k − m_k)(b − a)/n = [(b − a)/n] Σ_{k=1}^{n} [f(x_k) − f(x_{k−1})]`. (All widths are equal, so the width is a common factor.)

4. The sum telescopes: `[f(x₁) − f(x₀)] + [f(x₂) − f(x₁)] + … + [f(x_n) − f(x_{n−1})] = f(x_n) − f(x₀) = f(b) − f(a)`. (Each inner value appears once with each sign.)

5. Therefore `U_n − L_n = (f(b) − f(a))(b − a)/n`. This is the stacked column of the picture in the `x²` part: width `(b − a)/n`, height `f(b) − f(a)`.

(b) Given ε > 0, choose a whole number `n > (f(b) − f(a))(b − a)/ε` (Archimedean property). Then `U_n − L_n < ε`. By the ε test `f` is integrable. For unequal pieces, each oscillation `M_i − m_i` is nonnegative and each width satisfies `Δx_i ≤ mesh`. Multiplying this width inequality by the oscillation and adding gives `U − L = Σ (M_i − m_i)Δx_i ≤ mesh × Σ (M_i − m_i)`. Monotonicity still gives `M_i − m_i = f(x_i) − f(x_{i−1})`, so the last sum telescopes to `f(b) − f(a)`. Therefore `U − L ≤ (f(b) − f(a)) × mesh`.

(c) The staircase is 0 on `[0, 1/2)`, `1/2` on `[1/2, 3/4)`, `3/4` on `[3/4, 7/8)`, and so on, and 1 at `x = 1`. It jumps at `1/2, 3/4, 7/8, …`: infinitely many points.

<!-- run:043-21 -->
```python
from fractions import Fraction as F


def staircase(x):
    """Increasing, with a jump at 1/2, 3/4, 7/8, ...: the value is 0 on [0, 1/2), 1/2 on [1/2, 3/4), 3/4 on [3/4, 7/8), ..."""
    if x >= 1:
        return F(1)
    value = F(0)
    next_jump = F(1, 2)
    while x >= next_jump:
        value = next_jump
        next_jump = (next_jump + 1) / 2
    return value


for x in (F(0), F(1, 4), F(1, 2), F(5, 8), F(3, 4), F(7, 8), F(1)):
    print(f"staircase({x}) = {staircase(x)}")

for n in (4, 10, 100, 1000):
    width = F(1, n)
    lower = sum(staircase(k * width) * width for k in range(n))
    upper = sum(staircase((k + 1) * width) * width for k in range(n))
    print(f"n={n:>4}: U-L = {upper - lower}   (f(1) - f(0))/n = {(staircase(F(1)) - staircase(F(0))) / n}"
          f"   L = {float(lower):.5f}  U = {float(upper):.5f}")
```
<!-- out:043-21 -->
```text
staircase(0) = 0
staircase(1/4) = 0
staircase(1/2) = 1/2
staircase(5/8) = 1/2
staircase(3/4) = 3/4
staircase(7/8) = 7/8
staircase(1) = 1
n=   4: U-L = 1/4   (f(1) - f(0))/n = 1/4   L = 0.31250  U = 0.56250
n=  10: U-L = 1/10   (f(1) - f(0))/n = 1/10   L = 0.31250  U = 0.41250
n= 100: U-L = 1/100   (f(1) - f(0))/n = 1/100   L = 0.33234  U = 0.34234
n=1000: U-L = 1/1000   (f(1) - f(0))/n = 1/1000   L = 0.33327  U = 0.33427
```

- Lines 4 to 13 evaluate the staircase exactly. `value` starts at 0 and `next_jump` at `1/2`. While `x` is at or beyond the next jump, the value becomes that jump's position and the next jump moves halfway to 1 (`(next_jump + 1) / 2` sends `1/2` to `3/4`, then to `7/8`). The loop ends because every `x < 1` is below some jump position.
- Lines 16 and 17 print seven values to confirm the definition.
- Lines 19 to 24 compute the lower sum (left ends) and upper sum (right ends) for four values of `n` and print the gap next to the formula.

The gap equals `(f(1) − f(0))/n = 1/n` exactly in every row: `1/4, 1/10, 1/100, 1/1000`. At `n = 1000` the integral is trapped between `0.33327` and `0.33427`. A function with infinitely many discontinuities is integrable, and the proof never looked at the jumps. Compare with the Dirichlet function, which is discontinuous everywhere and not monotone on any piece: monotonicity is what made the gap pieces stack into one thin column.

## Notebook

The companion notebook is the lesson's workbench: [pq043_integrals_as_limits_of_sums.ipynb](../../../notebooks/prereq_steps/pq043_integrals_as_limits_of_sums.ipynb) (its source of truth is the paired file `pq043_integrals_as_limits_of_sums.py` in the same folder). It follows the order of this lesson. Before each code cell it says what the cell does, gives a line to say aloud and a prediction to write down; after the cell it says what to notice. Values you can change are marked `# <- edit me`: the partition and the tagging rule, the number of pieces, the function, the jump position, the spike width and the number of random samples. It draws this lesson's figures from your numbers and ends with five "Try it" exercises with worked answers that run.

## Sources

The source checks below were recorded on 2026-12-08. The numerical-integration entry was checked again on 2026-12-09.

**Primary sources**

1. Jiří Lebl, *Basic Analysis: Introduction to Real Analysis*, section 5.1 "The Riemann integral", <https://www.jirka.org/ra/html/sec_rint.html>, accessed 2026-12-08. Definition 5.1.1 (partition, lower and upper Darboux sums `L(P,f)` and `U(P,f)` with `m_i` and `M_i`), Definition 5.1.3 (lower and upper Darboux integrals as the supremum of the lower sums and the infimum of the upper sums), Proposition 5.1.7 (refinement), Definition 5.1.9 (Riemann integrable), Proposition 5.1.13 (the ε test `U(P,f) − L(P,f) < ε`), and Example 5.1.4 (the function that is 1 on the rationals and 0 elsewhere has lower integral 0 and upper integral 1). The lesson's lower and upper sums are this book's Darboux sums. Used in "Bounds avoid guessing the right sample point" and "Integrability asks whether the bounds meet" and their step-by-step parts.
2. Jiří Lebl, *Basic Analysis*, section 5.2 "Properties of the integral", <https://www.jirka.org/ra/html/sec_rintprop.html>, accessed 2026-12-08. Proposition 5.2.2 (additivity over intervals), Proposition 5.2.4 (linearity), Proposition 5.2.6 (monotonicity), Lemma 5.2.7 (a continuous function on a closed bounded interval is Riemann integrable, proved from "it is bounded and uniformly continuous"), Proposition 5.2.10 (changing a function on a finite set keeps the integral) and Proposition 5.2.11 with Exercise 5.2.14 (a monotone function is Riemann integrable). Used in "Why continuous functions are integrable", "Signed accumulation and basic integral rules", "A discontinuity need not prevent integration" and Problem 7.
3. OpenStax, *Calculus Volume 1*, section 5.1 "Approximating Areas", <https://openstax.org/books/calculus-volume-1/pages/5-1-approximating-areas>, accessed 2026-12-08. States the left-endpoint and right-endpoint approximations, the terms "upper sum" and "lower sum", and the formula for the sum of consecutive squared integers, `n(n+1)(2n+1)/6`. Used in "Compute a curved example without an antiderivative". (The lesson proves the formula by induction and does not rely on the citation for it.)
4. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that `Fraction(numerator, denominator)` "returns a new `Fraction` instance with a value equal to `numerator/denominator`" and that the module "provides support for rational number arithmetic". Used in every snippet that builds a `Fraction`.
5. Python Software Foundation, "Expressions", Python 3.13 language reference, <https://docs.python.org/3.13/reference/expressions.html>, accessed 2026-12-08. The operator precedence table lists `**` (exponentiation) above `*`, `@`, `/`, `//`, `%`. Used for the common mistake `k / n ** 2` (snippet 043-18).
6. Python Software Foundation, "`random` — Generate pseudo-random numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/random.html>, accessed 2026-12-08. `random.seed`: "Initialize the random number generator." `random.random()`: "Return the next random floating-point number in the range `0.0 <= X < 1.0`". Used in snippet 043-15.
7. NumPy Developers, "`numpy.random.Generator.random`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.random.html>, accessed 2026-12-08. "Return random floats in the half-open interval [0.0, 1.0)." Used in snippet 043-16.
8. NumPy Developers, "`numpy.trapezoid`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.trapezoid.html>, accessed 2026-12-08. "Integrate along the given axis using the composite trapezoidal rule."; the parameter `x` holds "the sample points corresponding to the y values"; new in version 2.0.0. Used in Problem 5 (snippet 043-20).
9. scikit-learn developers, "`sklearn.metrics.auc`", scikit-learn 1.9.1 documentation, <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.auc.html>, accessed 2026-12-08. "Compute Area Under the Curve (AUC) using the trapezoidal rule." Used for the statement that the area under a ROC curve is computed with the trapezoid rule. (scikit-learn is not used in any snippet.)
10. scikit-learn developers, "Metrics and scoring", section "Receiver operating characteristic (ROC)", <https://scikit-learn.org/stable/modules/model_evaluation.html>, accessed 2026-12-08. Describes the ROC curve as "plotting the fraction of true positives out of the positives (TPR = true positive rate) vs. the fraction of false positives out of the negatives (FPR = false positive rate), at various threshold settings". Used for the definitions of TPR, FPR and the ROC curve.

**Secondary sources to expand with**

- OpenStax, *Calculus Volume 1*, section 5.2 "The Definite Integral", <https://openstax.org/books/calculus-volume-1/pages/5-2-the-definite-integral>: the definite integral as a limit of Riemann sums with many worked examples, Theorem 5.1 ("If f(x) is continuous on [a,b], then f is integrable on [a,b]") and the list of properties of the definite integral. A gentler second reading of this lesson, without the supremum and infimum.
- OpenStax, *Calculus Volume 2*, section 3.6 "Numerical Integration", <https://openstax.org/books/calculus-volume-2/pages/3-6-numerical-integration>, checked again 2026-12-09: Theorem 3.5 bounds the midpoint and trapezoid absolute errors on `n` equal pieces, for a positive integer `n`. A sufficient hypothesis is that `f` is twice continuously differentiable on `[a, b]`, with `a < b`, and `|f″(x)| ≤ M` throughout it. Here `M` bounds the second derivative's magnitude, not the function's height. The bounds are `M(b−a)³/(24n²)` and `M(b−a)³/(12n²)`, respectively. For `x²` on `[0, 1]`, `f″ = 2`, so `M = 2` gives `1/(12n²)` and `1/(6n²)`, the exact errors derived here. Lesson 044 proves the first general bound. A bound alone does not guarantee that an observed error has slope −2.
- Wikipedia, "Receiver operating characteristic", <https://en.wikipedia.org/wiki/Receiver_operating_characteristic>: states that the area under the curve "is equal to the probability that a classifier will rank a randomly chosen positive instance higher than a randomly chosen negative one" (the pair-counting fact this lesson derives for eight examples) and that the ROC curve "was first used during World War II for the analysis of radar signals".
- Wikipedia, "Monte Carlo integration", <https://en.wikipedia.org/wiki/Monte_Carlo_integration>: the estimate as volume times the mean of the sampled values, the variance that "decreases asymptotically to zero as 1/N", and the remark that "this result does not depend on the number of dimensions of the integral".
- 3Blue1Brown, "Integration and the fundamental theorem of calculus" (Calculus series, chapter 11), <https://www.3blue1brown.com/lessons/integration>: an animated account of approximating a velocity "as if it was constant on a bunch of different intervals" and adding distance = velocity × time; a visual companion to the first section and a preview of lesson 044.

**Unverified**

- The `1/√N` RMS Monte Carlo error law is measured in snippet 043-16 and is not proved in this lesson; lesson 058 supplies the proof under the independent-sampling assumptions stated above. The midpoint error formula `1/(12n²)` for `x²` on `[0, 1]` with `n` equal pieces is proved in Problem 2 for every integer `n ≥ 1`; it is not only a measurement.

[Previous lesson](042_mean_value_and_taylor_theorems.md) · [Next lesson](044_fundamental_theorem_and_integration_methods.md) · [Course map](../../COURSE_MAP.md)
