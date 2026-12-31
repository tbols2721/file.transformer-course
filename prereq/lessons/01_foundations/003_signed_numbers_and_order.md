# Signed numbers and operation order

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer, added on 2026-12-08. The original text is unchanged. Each section is now followed by a "Step by step" part that slows it down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python explained line by line, a picture, a common mistake with its real output, and where a researcher meets the idea. Run every snippet yourself and predict its output first.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

Negative numbers describe direction relative to a reference point. They are essential for subtraction, coordinate systems, errors, gradients, and changes in a model's parameters. Parentheses and operation order tell us which quantity an expression actually describes.

## Prerequisites

[Lesson 002](002_numbers_and_place_value.md). You should understand addition, subtraction, multiplication, division, and the number line for nonnegative numbers.

## Learning goals

Interpret positive and negative values, add and multiply signed numbers, distinguish a negative sign from subtraction, calculate absolute values, and evaluate expressions in the correct order.

## Extending the number line

Place zero at a reference point. Positive numbers lie to its right and negative numbers to its left. Each step changes the value by one:

```text
...  -4  -3  -2  -1   0   1   2   3   4  ...
```

The negative number `-3` is the **additive inverse** of 3 because `3 + (-3) = 0`. A positive deposit and an equal negative withdrawal cancel. Negative quantities do not imply that physical objects have become negative: a signed balance describes a relationship, such as a debt or a displacement from a reference.

Ordering follows the line. `-7 < -2` because negative seven lies farther left. A magnitude of seven is larger than a magnitude of two, but a signed value of negative seven is smaller than negative two. Keep magnitude and signed order distinct.

### Step by step: the number line, the additive inverse, and two different orders

This section holds three ideas. (1) A signed number is a direction and a size measured from a chosen zero. (2) Every number has an additive inverse. (3) "Smaller" (position on the line) and "smaller in magnitude" (distance from zero) are different questions. The steps below take them one at a time.

**Say it aloud.**

- `-3` — symbol by symbol: "negative three". By meaning: "three steps to the left of the reference point". Do not say "minus three" for the number. Keep "minus" for the operation with two inputs, as in `5 - 3`, "five minus three". The two uses of the same stroke are different things, and using two words keeps them apart.
- `3 + (-3) = 0` — symbol by symbol: "three plus negative three equals zero". By meaning: "three steps right and then three steps left bring you back to the start". The parentheses are not spoken. They are there so that `+` and `-` do not sit side by side.
- `-7 < -2` — symbol by symbol: "negative seven is less than negative two". By meaning: "negative seven lies to the left of negative two on the number line".
- How not to say it: "negative seven is bigger than negative two because seven is bigger than two". That sentence compares magnitudes and reports the result as if it were signed order. Say "negative seven has the larger magnitude and the smaller value".

**How to think about it.** Ask these questions in this order.

1. *What kind of object is this?* A signed whole number, called an **integer**: zero, a positive whole number, or the negative of one. It carries two pieces of information: a **sign** (which side of zero) and a **magnitude** (how far from zero). The magnitude is never negative.
2. *Where is zero, and who chose it?* Zero is a reference that a person chose: an empty account, the freezing point of water, the sensor's starting value. If the reference changes, the signed numbers change but the distances between points do not.
3. *What does the sign mean in this problem?* Decide in words before any arithmetic: "positive means a deposit", "negative means below the reference". A sign with no stated meaning cannot be checked.
4. *What is fixed and what varies?* The line and its zero are fixed. The point you are talking about varies.
5. *What is the smallest example?* The pair `1` and `-1`: one step right, one step left, and `1 + (-1) = 0`.
6. *What is it not saying?* It is not saying that negative three objects exist. It is not saying that a negative number is "small": `-1000000` is far from zero. "Small" and "smaller" are ambiguous without context. Say "smaller in magnitude" for distance from zero, or "smaller in signed value" ("less than") for position on the line. The figure below uses "smaller" for signed value; its arrows compare magnitudes.

**By hand, every step.** Task A: put `4`, `-9`, `-3`, `0`, `1` in increasing order (left to right on the line).

1. Split the list by sign. Negative: `-9`, `-3`. Zero: `0`. Positive: `4`, `1`. (Rule: every negative number is left of zero and every positive number is right of zero.)
2. Order the positive numbers as in lesson 002: `1 < 4`. (Rule: for positive numbers a larger magnitude lies farther right.)
3. Find the magnitudes of the negative numbers: `-9` has magnitude 9, `-3` has magnitude 3.
4. Order the negative numbers. The larger magnitude lies farther *left*, so `-9 < -3`. (Rule: on the left side of zero, more steps from zero means farther left.)
5. Join the three parts, left to right: `-9 < -3 < 0 < 1 < 4`.
6. Check by a different route. Slide every point nine steps to the right, which means adding 9 to each number. Sliding all points by the same amount keeps their left-to-right order. From `-9`, nine rightward steps end at zero. From `-3`, three of the nine steps reach zero; the six remaining steps reach `6`. From `0`, `1`, and `4`, nine steps reach `9`, `10`, and `13`. Thus `-9, -3, 0, 1, 4` become `0, 6, 9, 10, 13`. The next section develops this walking rule for addition. These are nonnegative, so lesson 002 orders them: `0 < 6 < 9 < 10 < 13`. Slide back, and the order is the same as in step 5.

Task B: find the additive inverse of each of `3`, `-3` and `0`. The **additive inverse** of a number is the number that you add to it to get zero.

1. For `3`: the question is "three plus what equals zero?" Three steps right need three steps left. The answer is `-3`, because `3 + (-3) = 0`.
2. For `-3`: the question is "negative three plus what equals zero?" Three steps left need three steps right. The answer is `3`, because `-3 + 3 = 0`. So the inverse of the inverse is the number you started with. In symbols, `-(-3) = 3`.
3. For `0`: "zero plus what equals zero?" The answer is `0`. Zero is its own additive inverse, and it is the only number with that property.
4. In general symbols: for any number `a`, its additive inverse is written `-a`, and `a + (-a) = 0`. Note what the stroke means here. In front of a letter, `-a` means "the additive inverse of a". It does not mean "a negative number". If `a` is `-3`, then `-a` is `3`, which is positive.

**In Python, line by line.** This is plain Python: no imports are needed.

<!-- run:003-01 -->
```python
values = [4, -9, -3, 0, 1]
print(sorted(values))
print(-7 < -2)
print(abs(-7) > abs(-2))
print(3 + (-3))
print(-(-3))
for v in values:
    print(v, "has additive inverse", -v, "and their sum is", v + (-v))
```
<!-- out:003-01 -->
```text
[-9, -3, 0, 1, 4]
True
True
0
3
4 has additive inverse -4 and their sum is 0
-9 has additive inverse 9 and their sum is 0
-3 has additive inverse 3 and their sum is 0
0 has additive inverse 0 and their sum is 0
1 has additive inverse -1 and their sum is 0
```

- Line 1, `values = [4, -9, -3, 0, 1]`. The square brackets make a **list**: an ordered collection of values. The single `=` is **assignment**: it gives the list the name `values`. It is not the mathematical "equals". Say: "values is assigned the list four, negative nine, negative three, zero, one." After this line the name `values` refers to that list.
- Line 2, `print(sorted(values))`. `sorted` is a built-in **function**: you pass it a list and it returns a new list in increasing order. `print` displays that new list. Say: "print the sorted values." The output `[-9, -3, 0, 1, 4]` is the answer to Task A. The list named `values` itself is unchanged.
- Line 3, `print(-7 < -2)`. In Python `<` is a **comparison**. Its result is one of two **truth values**, `True` or `False`. Say: "print whether negative seven is less than negative two." The output is `True`.
- Line 4, `print(abs(-7) > abs(-2))`. `abs` is the built-in absolute value function (the section on absolute value below treats it in full); `abs(-7)` is `7` and `abs(-2)` is `2`. Say: "print whether the absolute value of negative seven is greater than the absolute value of negative two." The output is `True`. Lines 3 and 4 are both true: the value is smaller while the magnitude is larger.
- Line 5, `print(3 + (-3))`. Say: "print three plus negative three." Output `0`.
- Line 6, `print(-(-3))`. The outer `-` takes the additive inverse of `-3`. Say: "print the negative of negative three." Output `3`.
- Line 7, `for v in values:`. This starts a **loop**. Python takes the items of the list one at a time, gives the current item the name `v`, and runs the indented line below once for each item. Say: "for each v in values." The colon is required, and the body on the following lines must be indented consistently. This example uses four spaces per level; Python does not require that width. The indentation tells Python which lines belong to the loop.
- Line 8 is the loop body. `print` accepts several items separated by commas and displays them with one space between. Text in quotation marks is a **string**; it is displayed as written. `-v` is the additive inverse of the current item. The loop runs five times, so five lines appear. Look at the line for `-9`: its additive inverse is `9`. Look at the line for `0`: its additive inverse is `0`.

**Picture.**

![A number line from negative eight to eight with negative seven, negative two and three marked, and an arrow from zero to each mark that shows its distance from zero](../../figures/003_number_line_order.png)

**When to use the moving picture.** First finish "Addition as movement" and "Multiplication signs" below. Then return here, draw the arrows and calculate the product requested in the next paragraph, and open the page to check your predictions. Those sections teach the rules that this practice uses.

**Moving picture.** [Signed numbers as positions and moves](../../viz/pages/003_signed_numbers_on_the_line.html) Move from 3 to −2 by adding −5, then compare 4 + (−3) with 4 − (−3). Reflect through zero and continue the lesson’s product pattern with first factor −2. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for the start and the number to add or subtract, an operation choice and a replay button, 2 questions to answer before you look, and a Python program that prints the same numbers. First draw the arrows for 3 + (−5) and 4 − (−3), and calculate (−2) × (−3) by hand.

The bars in `|x|` mean the **absolute value** of `x`: its distance from zero. Say "the absolute value of x"; the section "Absolute value and distance" below develops this notation. In the static picture above the moving-picture paragraphs, look first at the three marks on the line: a square at `-7`, a circle at `-2`, a triangle at `3`. Their left-to-right positions give the signed order `-7 < -2 < 3`. Then look at the three double-headed arrows above the line. Each one runs from zero to a mark, and its length is that number's magnitude. The longest arrow belongs to the leftmost mark. Conclude: the horizontal position answers "which is less?", the arrow length answers "which is farther from zero?", and for negative numbers these two answers run in opposite directions.

**Common mistake.** The wrong move is to compare negative numbers by their digits, as if the stroke were not there. A person does it by saying "seven is more than two, so negative seven is more". A program does it when numbers have been read from a file as text and nobody converted them. Run this:

<!-- run:003-02 -->
```python
as_text = ["-7", "-2", "3", "10"]
print(sorted(as_text))
as_numbers = [int(t) for t in as_text]
print(sorted(as_numbers))
print(max(-7, -2))
print(max(-7, -2, key=abs))
```
<!-- out:003-02 -->
```text
['-2', '-7', '10', '3']
[-7, -2, 3, 10]
-2
-7
```

The first output line is wrong as an ordering of numbers: `'-2'` comes before `'-7'`, and `'10'` comes before `'3'`. Python compared the strings character by character, the way a dictionary orders words. Nothing failed and no error message appeared. How to notice: the quotation marks in the output show that the items are strings, not numbers. The repair is line 3: `int(t)` converts one string of digits to an integer, and `[int(t) for t in as_text]` builds a new list by doing that to every item `t` (this form is called a list comprehension; read it as "the list of int of t, for each t in as_text"). The second output line is then the true signed order. The last two lines show the two meanings of "largest" side by side: `max(-7, -2)` returns the greater value, `-2`; `max(-7, -2, key=abs)` returns the item whose absolute value is greatest, `-7`. Decide which of the two questions you are asking before you write `max` or `min`.

**Why a researcher cares.** Two places in this repository depend on the order of negative numbers.

- A language model scores each candidate continuation with a **log-probability** (taught in the later lessons on logarithms and probability). Log-probabilities are zero or negative. The best candidate has the *greatest* score, which is the one *closest to zero*: a score of `-2` beats a score of `-7`. Beam search in [`code/transformer.py`](../../../code/transformer.py) adds such scores (line 395) and keeps the greatest totals; [Chapter 10, section 10.8](../../../tutorial/10_training_and_inference.md) explains the procedure. A person who reads "largest" as "largest magnitude" selects the worst candidate.
- Attention must ignore some positions. The same file does this by replacing their scores with `torch.finfo(scores.dtype).min` (line 63). A **float**, short for floating-point number, stores a number with limited precision, so some values must be rounded. A **bit** is one binary digit, either 0 or 1; a 32-bit float uses 32 such digits to store one value. That value from `finfo` is the *most negative finite* number the format can hold, about `-3.4 × 10^38` for 32-bit floats (rounded to two significant digits). Here **two significant digits** means retaining the leading 3 and 4 of the magnitude after rounding; the power of ten gives its scale. This rounding is for the displayed estimate, not a claim that the stored format keeps only two digits. Here `10^38` means ten multiplied by itself 38 times, or 1 followed by 38 zeros; `^` marks a power in written mathematics, while Python uses `**`. The leading negative sign applies after the power and multiplication. The stored value `-inf` represents negative infinity and lies below every finite value. The name `tiny` instead means the smallest positive **normal** float: the lower positive limit of the usual precision of the format. Smaller positive values, called **subnormal** floats, and zero lie closer to zero. These limits are defined in the [PyTorch type information](https://docs.pytorch.org/docs/2.14/type_info.html) (opened 2026-12-08). Here the mask pushes scores far left of ordinary unmasked scores; a row with every position masked is an exception, since all scores tie. Confusing "most negative" with "smallest magnitude" would defeat the mask. [Line-by-line part 2](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md) walks through that code.

The main tutorial teaches the same idea at the same pace in [Math 1A, unit A.8](../../../tutorial/00_math_foundations_1a_arithmetic.md#negative).

## Addition as movement

To add a positive number, move right. To add a negative number, move left. Starting at three and adding negative five moves five units left to negative two:

```text
3 + (-5) = -2
```

If the signs match, add the magnitudes and retain the sign: `-4 + (-6) = -10`. If the signs differ, the movements partly cancel. Subtract the smaller magnitude from the larger and retain the sign of the larger movement: `-8 + 3 = -5`. If the magnitudes are equal, the movements cancel completely: `-3 + 3 = 0`.

Subtraction adds the additive inverse: `a - b = a + (-b)`. Therefore `4 - (-3) = 4 + 3 = 7`. Removing a negative balance increases the balance. Double negatives need interpretation, not memorization alone.

### Step by step: adding signed numbers, and subtraction as adding the inverse

This section holds four ideas: addition is a movement on the line; the two rules for the sign of a sum; subtraction is addition of the additive inverse; and the reason that rule is forced.

**Say it aloud.**

- `3 + (-5) = -2` — symbol by symbol: "three plus negative five equals negative two". By meaning: "start at three, move five to the left, finish at negative two".
- `-4 + (-6) = -10` — "negative four plus negative six equals negative ten". By meaning: "four left and then six more left is ten left".
- `a - b = a + (-b)` — symbol by symbol: "a minus b equals a plus negative b". By meaning: "to subtract a number, add its additive inverse".
- `4 - (-3) = 7` — "four minus negative three equals seven". By meaning: "taking away a movement of three to the left is the same as moving three to the right".
- How not to say it: "two minuses make a plus". The sentence does not say which two strokes, or which operation. It is true for `4 - (-3)` and false for `-4 + (-6)`, where two negative numbers give a negative sum. Say what each stroke is: "subtracting a negative number adds its magnitude".

**How to think about it.**

1. *What kind of object is `a + b`?* A number: the position you reach. `a` is the starting position. `b` is a movement: its sign is the direction and its magnitude is the number of steps.
2. *What are the inputs?* Two signed numbers. Either can be the "start"; the result is the same in both orders, because addition is commutative (lesson 002): `3 + (-5) = (-5) + 3`.
3. *Which case am I in?* Look at the two signs before you calculate. Same signs: the movements go the same way and the magnitudes add. Different signs: the movements oppose each other and the magnitudes subtract. Equal magnitudes with different signs: the result is zero.
4. *What is the sign of the answer going to be?* Predict it first: the movement with the larger magnitude wins. Then calculate the size.
5. *What would break it?* Treating the stroke in `-8 + 3` as if it applied to the whole sum, which gives `-(8 + 3) = -11`. The stroke belongs to the 8 only.
6. *What is it not saying?* It does not say that adding makes a number larger. Adding a negative number makes it smaller.

**By hand, every step.** Calculation A: `3 + (-5)`, by walking.

1. Start at `3`.
2. The number being added is `-5`: the sign is negative, so the direction is left; the magnitude is 5, so there are five steps.
3. Step 1: `3 → 2`. Step 2: `2 → 1`. Step 3: `1 → 0`. Step 4: `0 → -1`. Step 5: `-1 → -2`.
4. Finish at `-2`. So `3 + (-5) = -2`.

Calculation A again, by the sign rule (a different route).

1. The signs differ (`3` is positive, `-5` is negative), so the movements oppose each other.
2. The magnitudes are 3 and 5.
3. Subtract the smaller magnitude from the larger: `5 - 3 = 2`.
4. The larger magnitude, 5, belongs to the negative number. The answer takes that sign: `-2`.
5. Both routes give `-2`. A third check uses the inverse operation: `-2 + 5` should return to the start. Two steps right reach zero and three more reach `3`. It does.

Calculation B: `-4 + (-6)`.

1. Both signs are negative: same direction, left.
2. Add the magnitudes: `4 + 6 = 10`.
3. Keep the common sign: `-10`.
4. Check by walking: from `-4`, six steps left pass `-5, -6, -7, -8, -9, -10`. Finish at `-10`.

Calculation C: `-8 + 3`.

1. The signs differ.
2. Magnitudes: 8 and 3. Subtract: `8 - 3 = 5`.
3. The larger magnitude, 8, belongs to the negative number: the answer is `-5`.
4. Check by walking: from `-8`, three steps right pass `-7, -6, -5`. Finish at `-5`.

Calculation D: `4 - (-3)`.

1. Rewrite the subtraction as addition of the additive inverse: `4 - (-3) = 4 + (-(-3))`. (Rule: `a - b = a + (-b)`, with `a = 4` and `b = -3`.)
2. Find the inverse of `-3`: `-(-3) = 3`. So the expression is `4 + 3`.
3. Add: `4 + 3 = 7`.
4. Check with the meaning of subtraction. `4 - (-3)` is the number that gives 4 when `-3` is added to it. Test 7: `7 + (-3)`; the signs differ, `7 - 3 = 4`, the larger magnitude is positive, so the sum is `4`. It matches.

Why the rule `a - b = a + (-b)` must hold, in general symbols. *To show:* `a + (-b)` is the answer to the subtraction `a - b`. *What subtraction means:* `a - b` is the number `x` for which `x + b = a` (lesson 002 checked `52 - 28 = 24` by adding back: `24 + 28 = 52`). *What may be used:* addition is associative and commutative, `b + (-b) = 0`, and adding zero changes nothing. We also need to show that only one number solves `x + b = a`.

1. Take the candidate `x = a + (-b)` and add `b` to it: `(a + (-b)) + b`.
2. Regroup: `(a + (-b)) + b = a + ((-b) + b)`. (Associative law of addition.)
3. Reorder `(-b) + b` as `b + (-b)`. (Commutative law.) This is `0` by the definition of the additive inverse. The expression is now `a + 0`.
4. `a + 0 = a`. (Zero is the additive identity.)
5. So the candidate, with `b` added, gives `a`: it solves `x + b = a`.
6. To prove uniqueness, start with any solution `x + b = a`. Add `-b` to both sides: `(x + b) + (-b) = a + (-b)`. Regroup the left side as `x + (b + (-b))`, then replace the inner sum by zero. This leaves `x = a + (-b)`. Every solution equals the candidate, so `a - b = a + (-b)`.

Associativity, commutativity, the inverse and the identity justify the steps; step 6 establishes uniqueness. The proof did not ask whether `a` or `b` is positive or negative, so the rule holds for every pair of signs.

**In Python, line by line.** The first program walks Calculation A one step at a time, so that the screen shows every intermediate position. Plain Python.

<!-- run:003-03 -->
```python
start = 3
move = -5
position = start
print("start at", position)
if move > 0:
    step = 1
else:
    step = -1
for count in range(abs(move)):
    position = position + step
    print("step", count + 1, "-> now at", position)
print("walked result:", position)
print("Python's own sum:", start + move)
```
<!-- out:003-03 -->
```text
start at 3
step 1 -> now at 2
step 2 -> now at 1
step 3 -> now at 0
step 4 -> now at -1
step 5 -> now at -2
walked result: -2
Python's own sum: -2
```

- Lines 1 and 2 assign the two inputs to the names `start` and `move`. Say: "start is assigned three; move is assigned negative five."
- Line 3, `position = start`. The name `position` now refers to the value `3`. It will change; `start` will not.
- Line 4 prints the starting position.
- Lines 5 to 8 are an **if statement**. Python evaluates the comparison `move > 0`. If it is `True`, Python runs the indented line under `if` and skips the line under `else`. If it is `False`, it does the opposite. Here `move` is `-5`, so `move > 0` is `False` and `step` is assigned `-1`. Say: "if move is greater than zero, step is assigned one; otherwise step is assigned negative one." After these lines `step` holds the direction as a single unit step.
- Line 9, `for count in range(abs(move)):`. `abs(move)` is `5`. `range(5)` produces the five integers `0, 1, 2, 3, 4`, in that order; it starts at zero and stops before 5. So the loop body runs five times, and `count` holds `0`, then `1`, and so on. Say: "for count in range of the absolute value of move."
- Line 10, `position = position + step`. Python first evaluates the right side with the current value of `position`, then assigns the result to the name `position`. This is not an equation (no number equals itself plus negative one); it is an instruction: "position is assigned position plus step." Each pass moves one unit.
- Line 11 prints the step number and the new position. `count + 1` turns the counts `0..4` into the step numbers `1..5`.
- Lines 12 and 13 are not indented, so they run once, after the loop has finished. The walked result and Python's own `start + move` agree: `-2`.

Change `start` and `move` and run it again. Try `-8` and `3`, then `-3` and `3`, and predict the last position before each run.

The second program checks the three other calculations and then tests the subtraction rule on every pair of integers from `-5` to `5`. Plain Python.

<!-- run:003-04 -->
```python
print(-4 + (-6))
print(-8 + 3)
print(-3 + 3)
print(4 - (-3))
print(4 + 3)
mismatches = 0
for a in range(-5, 6):
    for b in range(-5, 6):
        if a - b != a + (-b):
            mismatches = mismatches + 1
print("pairs tested:", 11 * 11, "mismatches:", mismatches)
```
<!-- out:003-04 -->
```text
-10
-5
0
7
7
pairs tested: 121 mismatches: 0
```

- Lines 1 to 5 print three sums, the subtraction `4 - (-3)`, and its rewritten sum `4 + 3`. Lines 4 and 5 print the same value, `7`.
- Line 6 starts a counter at zero.
- Line 7, `for a in range(-5, 6):`. With two arguments, `range(-5, 6)` produces the integers from `-5` up to `5`: it includes the first argument and stops before the second. That is eleven values.
- Line 8 is a loop inside a loop. For each value of `a`, the name `b` takes all eleven values. The innermost lines therefore run `11 × 11 = 121` times.
- Line 9, `if a - b != a + (-b):`. `!=` is the comparison "is not equal to". The left side subtracts; the right side adds the inverse. Say: "if a minus b is not equal to a plus negative b."
- Line 10 adds one to the counter. It runs only when the two sides differ.
- Line 11 reports the number of pairs and the number of mismatches. Zero mismatches in 121 pairs is evidence for the rule on those pairs. It is not the proof; the six-step argument above is the proof, and it covers every pair, not only these.

**Picture.**

![Three number lines. On each one a dot marks the start, an arrow shows the movement, and a star marks the result: three plus negative five, negative eight plus three, and negative three plus three](../../figures/003_addition_as_movement.png)

Look first at the black dot on each line: that is the first number, the start. Then follow the arrow. Its direction is the sign of the number being added (left for negative, right for positive; the label also says "left" or "right"), and its length is the magnitude. The star at the arrow's head is the sum. In the top line the arrow crosses zero, which is why the answer changes sign. In the bottom line the arrow ends exactly at zero: equal magnitudes, opposite directions.

![Two number lines that both start at four. The first adds negative three with an arrow to the left and ends at one. The second subtracts negative three with an arrow to the right and ends at seven](../../figures/003_subtraction_as_adding_inverse.png)

This picture compares adding `-3` with subtracting `-3`, from the same start. Look at the two arrows: same length, opposite directions. Conclude: subtracting a number means "use that number's arrow, turned round". Turning round the arrow of `-3` gives the arrow of `3`.

**Common mistake.** By hand, the frequent wrong move is `-8 + 3 = -11`: the magnitudes are added and the negative sign is kept, as if the signs were the same. How to notice: predict the direction first. Starting at `-8` and moving right cannot end to the left of `-8`. The repair is the different-signs rule: `8 - 3 = 5`, sign of the larger magnitude, `-5`.

In code, the frequent wrong move is one misplaced character. Python has a shorthand, `total -= 4`, which means `total = total - 4` ("total is assigned total minus four"). Swap the two characters and Python sees something else:

<!-- run:003-05 -->
```python
total = 10
total -= 4
print(total)
total = 10
total =- 4
print(total)
print(5 - -4)
print(--5)
```
<!-- out:003-05 -->
```text
6
-4
9
5
```

The first printed value, `6`, is correct: ten minus four. The second, `-4`, is the bug: `total =- 4` is read as `total = -4`, an assignment of negative four. Ten has been thrown away, and Python reports no error because the line is valid. How to notice: print the value after the line, or read the line aloud as Python reads it: "total is assigned negative four". The repair is `-=` with the stroke first. The last two lines show how Python reads repeated strokes: in `5 - -4` the first stroke is subtraction and the second is a negative sign, giving `9`; in `--5` both are negative signs, giving `5`. Write `5 - (-4)` so that a reader does not have to work this out.

**Why a researcher cares.** Training a neural network repeats one line: *new weight = old weight − learning rate × gradient*. For one weight, the **gradient** is a signed number that describes how the loss changes near the current weight (the main tutorial teaches it in [Math 3A](../../../tutorial/00_math_foundations_3a_change_to_gradient.md)). In [`code/00_neural_net_numpy.py`](../../../code/00_neural_net_numpy.py) the line is `W1 -= lr * dW1` (line 59); [Chapter 3, section 3.7](../../../tutorial/03_neural_networks_from_zero.md) explains the loop around it. Read the stroke with this lesson's rule. Take whole numbers so that the arithmetic stays visible: old weight 5, learning rate 2, gradient `-3`. Preview two rules developed in the next sections: form the product before subtracting, and read `2 × (-3)` as two groups of `-3`. Add those groups: `(-3) + (-3) = -6`. Now subtract: `5 - (-6) = 5 + 6 = 11`. Thus `5 - 2 × (-3) = 11`. The gradient was negative, the subtraction added, and the weight went *up*. The useful learning rate depends on the loss and its scale; the sign rules are the same for whole numbers and decimals. Replacing `-=` with `+=` changes descent to the gradient-ascent direction. For a loss whose gradient changes continuously, a nonzero gradient and a sufficiently small positive learning rate make that addition raise the loss. A zero gradient gives no movement, and a large step need not raise the loss. This direction describes nearby change; it does not guarantee the result of every finite step. Check both the update sign and the step size when a loss rises.

The main tutorial's slow treatment of signed addition is [Math 1A, unit A.9](../../../tutorial/00_math_foundations_1a_arithmetic.md#signed-add).

## Multiplication signs

Three groups of negative two give negative six: `3 × (-2) = -6`. Commutativity then gives `(-2) × 3 = -6`.

Why is a negative times a negative positive? Preserve the distributive law. Since `3 + (-3) = 0`, multiplying by negative two must give:

```text
(-2) × (3 + (-3)) = (-2) × 0 = 0
(-2) × 3 + (-2) × (-3) = 0
-6 + (-2) × (-3) = 0
```

The final term must be positive six to cancel negative six. Thus `(-2) × (-3) = 6`. The sign rules follow from the arithmetic laws we already use. Division has matching sign rules because it undoes multiplication: `(-12)/(-3) = 4`, since `(-3) × 4 = -12`.

### Step by step: why the sign rules for products are forced

This section holds four ideas: a positive count of negative groups; commutativity carried over to signed numbers; the proof that a negative times a negative is positive; and the matching rules for division.

**Say it aloud.**

- `3 × (-2) = -6` — "three times negative two equals negative six". By meaning: "three movements of two to the left make one movement of six to the left".
- `(-2) × (-3) = 6` — "negative two times negative three equals six". By meaning: "the product that the distributive law forces, so that `(-2) × 3` and `(-2) × (-3)` cancel".
- `(-2) × (3 + (-3)) = (-2) × 0 = 0` — "negative two times the quantity three plus negative three, equals negative two times zero, equals zero". Say "the quantity" when you reach an opening parenthesis; it tells the listener that the sum is formed first.
- `(-12)/(-3) = 4` — "negative twelve divided by negative three equals four". By meaning: "the number that gives negative twelve when multiplied by negative three".
- How not to say it: "a minus and a minus make a plus". Say which operation: "the product of two negative numbers is positive". The sum of two negative numbers is negative.

**How to think about it.**

1. *What kind of object is a product of signed numbers?* A number. Its magnitude is the product of the magnitudes. Its sign is decided separately. So every signed product is two small problems: sizes, then sign.
2. *What does `3 × (-2)` mean?* Three groups, each a movement of `-2`. A positive whole first factor is a count of groups, as in lesson 002.
3. *What can `(-2) × 3` mean?* "Negative two groups" has no direct meaning as a count. We decide that multiplication of signed numbers keeps the laws it had for whole numbers: commutative, associative, distributive, and "anything times zero is zero". That decision is the definition. Everything else follows from it.
4. *What is fixed and what varies?* The laws are fixed. The sign rules are consequences; they are not extra rules to accept on trust.
5. *What would break it?* If `(-2) × (-3)` were `-6`, the distributive law would fail for the numbers in the proof below. One law or the other has to go, and mathematics keeps the law.
6. *What is the smallest example?* `(-1) × (-1) = 1`.
7. *What is it not saying?* It does not say that "two wrongs make a right", and it says nothing about addition.

**By hand, every step.** Calculation A: `3 × (-2)` as repeated addition.

1. Write three groups of `-2`: `(-2) + (-2) + (-2)`.
2. Add the first two: same signs, `2 + 2 = 4`, keep the sign: `-4`.
3. Add the third: `-4 + (-2)`; same signs, `4 + 2 = 6`, keep the sign: `-6`.
4. So `3 × (-2) = -6`. And because we keep the commutative law, `(-2) × 3 = 3 × (-2) = -6`.

The proof, slowed down. *To show:* `(-2) × (-3) = 6`. *What may be used:*

- (H1) `3 + (-3) = 0`: the definition of the additive inverse.
- (H2) any number times zero is zero.
- (H3) the distributive law: `a × (b + c) = a × b + a × c`, kept for signed numbers.
- (H4) `(-2) × 3 = -6`: Calculation A with the commutative law.
- (H5) a number has only one additive inverse.

1. Start from the expression `(-2) × (3 + (-3))`. We will evaluate it in two ways.
2. First way. Inside the parentheses, `3 + (-3) = 0`. (H1.) So the expression is `(-2) × 0`.
3. `(-2) × 0 = 0`. (H2.) The expression is worth `0`.
4. Second way. Distribute `-2` over the sum: `(-2) × (3 + (-3)) = (-2) × 3 + (-2) × (-3)`. (H3, with `a = -2`, `b = 3`, `c = -3`.)
5. Replace `(-2) × 3` by `-6`. (H4.) The expression is `-6 + (-2) × (-3)`.
6. The two ways evaluated the same expression, so their results are equal: `-6 + (-2) × (-3) = 0`.
7. Read step 6 as a sentence: "`(-2) × (-3)` is a number that, added to `-6`, gives zero." That is the definition of the additive inverse of `-6`.
8. The additive inverse of `-6` is `6`, and there is no other. (H5.) Therefore `(-2) × (-3) = 6`.

Where is each hypothesis used? H1 in step 2, H2 in step 3, H3 in step 4, H4 in step 5, H5 in step 8. Remove H3 and step 4 is not allowed; then nothing fixes the sign of the product. That is the precise sense in which the sign rule "follows from the arithmetic laws".

Why is H5 true? Suppose `-6 + x = 0`. Add `6` to both sides: `6 + (-6) + x = 6 + 0`. The left side is `0 + x = x`; the right side is `6`. So `x = 6`: any number that cancels `-6` equals 6.

The same proof in general symbols, for positive numbers `a` and `b`.

1. `(-a) × (b + (-b)) = (-a) × 0 = 0`. (Additive inverse, then times zero.)
2. `(-a) × (b + (-b)) = (-a) × b + (-a) × (-b)`. (Distributive law.)
3. Show why `(-a) × b = -(a × b)` without treating `b` as a count. Start with `(a + (-a)) × b`. The sum is zero, so the product is zero. Distribute over the sum (using commutativity to put `b` first if needed): `a × b + (-a) × b = 0`. Therefore `(-a) × b` is the unique additive inverse of `a × b`, namely `-(a × b)`. This argument also works when `b` is not a whole number.
4. So `-(a × b) + (-a) × (-b) = 0`.
5. So `(-a) × (-b)` is the additive inverse of `-(a × b)`, which is `a × b`.

A check by a different route: the pattern. Hold the first factor at `-2` and lower the second factor one unit at a time.

1. `(-2) × 3 = -6`.
2. `(-2) × 2 = -4`. The product rose by 2.
3. `(-2) × 1 = -2`. Rose by 2.
4. `(-2) × 0 = 0`. Rose by 2.
5. For the pattern to continue, `(-2) × (-1)` is `0 + 2 = 2`.
6. Then `(-2) × (-2) = 4`.
7. Then `(-2) × (-3) = 6`. The same value as the proof gave.

The pattern is not a proof on its own (a pattern can stop). It is the distributive law seen one row at a time: `(-2) × (n - 1) = (-2) × n + (-2) × (-1)`, so each row differs from the one above by the same amount.

Division. `(-12)/(-3)` asks: "which number times `-3` gives `-12`?"

1. Magnitudes first: `12 / 3 = 4`.
2. Try `4`: `(-3) × 4 = -12`. Correct. So `(-12)/(-3) = 4`.
3. The four cases, each checked by multiplying back: `12/3 = 4` because `3 × 4 = 12`; `(-12)/3 = -4` because `3 × (-4) = -12`; `12/(-3) = -4` because `(-3) × (-4) = 12`; `(-12)/(-3) = 4` because `(-3) × 4 = -12`.
4. The rule that these four lines show: same signs give a positive quotient, different signs give a negative quotient, exactly as for products. Division by zero stays undefined for signed numbers, for the reason lesson 002 gave.

**In Python, line by line.** The first program prints the pattern. Plain Python.

<!-- run:003-06 -->
```python
for second in [3, 2, 1, 0, -1, -2, -3]:
    this_product = -2 * second
    next_product = -2 * (second - 1)
    print("(-2) x", second, "=", this_product, "| one row down changes it by", next_product - this_product)
```
<!-- out:003-06 -->
```text
(-2) x 3 = -6 | one row down changes it by 2
(-2) x 2 = -4 | one row down changes it by 2
(-2) x 1 = -2 | one row down changes it by 2
(-2) x 0 = 0 | one row down changes it by 2
(-2) x -1 = 2 | one row down changes it by 2
(-2) x -2 = 4 | one row down changes it by 2
(-2) x -3 = 6 | one row down changes it by 2
```

- Line 1 loops over the seven second factors, from `3` down to `-3`. Say: "for each second in the list three, two, one, zero, negative one, negative two, negative three."
- Line 2 computes the product for this row. Python writes multiplication as `*`. Say: "this product is assigned negative two times second."
- Line 3 computes the product for the row below, where the second factor is one less. The parentheses make Python subtract first.
- Line 4 prints the row and the difference `next_product - this_product`. Read down the last column of the output: it is `2` in every row, above zero and below it. Read down the products: `-6, -4, -2, 0, 2, 4, 6`.

The second program evaluates both sides of the proof, then tests the distributive law on many signed triples, then prints the four quotients. Plain Python.

<!-- run:003-07 -->
```python
left = -2 * (3 + (-3))
first_term = -2 * 3
second_term = -2 * (-3)
print(left)
print(first_term)
print(second_term)
print(first_term + second_term)
count = 0
for a in range(-6, 7):
    for b in range(-6, 7):
        for c in range(-6, 7):
            if a * (b + c) != a * b + a * c:
                count = count + 1
print("triples tested:", 13 * 13 * 13, "failures of the distributive law:", count)
print(12 / 3, -12 / 3, 12 / -3, -12 / -3)
```
<!-- out:003-07 -->
```text
0
-6
6
0
triples tested: 2197 failures of the distributive law: 0
4.0 -4.0 -4.0 4.0
```

- Line 1 is the "first way" of the proof: the sum inside the parentheses, then the product. `left` holds `0`.
- Lines 2 and 3 are the two terms of the "second way". `first_term` holds `-6` and `second_term` holds `6`.
- Lines 4 to 7 print them. The last of these prints `first_term + second_term`, which is `0`, equal to `left`. Change `-2 * (-3)` in your head to `-6` and the sum would be `-12`, not `0`: the law would fail.
- Lines 8 to 13 run three nested loops. Each of `a`, `b`, `c` takes the thirteen integers from `-6` to `6`, so the test runs `13 × 13 × 13 = 2197` times. Line 12 compares the two sides of the distributive law with `!=`.
- Line 14 reports zero failures. Python's integer arithmetic obeys the distributive law for every sign combination tested.
- Line 15 prints the four quotients. For these integer inputs, `/` returns floating-point numbers (`float`). Here they print with a decimal point, so `4.0` is four. The signs follow the rule: `4.0 -4.0 -4.0 4.0`. A float is a numeric type, not a promise about how it prints.

**Picture.**

![A seven by seven multiplication table for the factors negative three to three. Positive products are on a plain background, negative products on a hatched background, and an arrow points down the left column](../../figures/003_sign_table.png)

Look first at the left column, beside the green arrow. Its header is the second factor `-3`. Read it downward: `-9, -6, -3, 0, +3, +6, +9`. Each cell is 3 more than the cell above. The step of 3 holds in the top half, where the products are familiar ("three groups of negative three"), so it must hold in the bottom half too; that puts `+9` in the bottom-left corner, where both factors are negative. Then look at the whole table: the hatched cells (negative products) sit where the factors have different signs, the plain shaded cells (positive products) where the signs agree, and a cross of zeros separates them. Conclude: the sign pattern is the only one consistent with equal steps along every row and column.

**Common mistake.** The wrong move is to carry the product rule over to sums, or to stop counting signs after two factors. Run this:

<!-- run:003-08 -->
```python
print(-4 + -6)
print(-4 * -6)
print(-1 * -2 * -3)
print(-1 * -2 * -3 * -4)
print(-2 * -3 * 0)
print(-2 * 0)
```
<!-- out:003-08 -->
```text
-10
24
-6
24
0
0
```

The first line is a *sum* of two negative numbers: `-10`, not `10`. "Two negatives make a positive" applied here gives the wrong sign. The second line is a *product* of two negative numbers: `24`. The third line has three negative factors: the first two give `2`, and `2 × (-3) = -6`. The fourth has four: `24`. How to notice an error: before multiplying, count the negative factors. First check for a zero factor: it makes the whole product zero. When every factor is nonzero, an even count of negative factors gives a positive product and an odd count gives a negative one, because the negative factors cancel in pairs. The last two output lines show the zero exception with two negative factors and with one. The repair for the first mistake is to name the operation before choosing a rule.

**Why a researcher cares.** The loss that trains the Transformer in this repository is computed by `loss = -(true_dist * logp).sum(dim=-1)` in [`code/transformer.py`](../../../code/transformer.py) (line 347). Read its signs with this section. `logp` holds log-probabilities, which are zero or negative. `true_dist` holds target weights, which are zero or positive. Each product (nonnegative times nonpositive) is zero or negative, so their sum is zero or negative. The leading `-` takes the additive inverse of that sum, so the loss is zero or positive. That is why a healthy training log never shows a negative value for this loss; [Chapter 10, section 10.2](../../../tutorial/10_training_and_inference.md) derives the formula. If a run prints a negative cross-entropy, a sign has been lost somewhere, and this three-step sign argument tells you that before any debugging tool does. Backpropagation computes gradients by following how one calculation feeds into the next. Along one chain of scalar operations (operations on single numbers), the contribution to a gradient is a product of signed factors. If a weight reaches the loss through several paths, their contributions are added. One wrong sign changes a contribution but need not reverse the whole gradient: contributions `12` and `6` sum to `18`, while `12` and `-6` still sum to a positive `6`. Check the final sum as well as each product.

The main tutorial's slow treatment is [Math 1A, unit A.10](../../../tutorial/00_math_foundations_1a_arithmetic.md#signed-product).

## Absolute value and distance

The **absolute value** of a real number is its distance from zero. Distances are nonnegative. Thus `|5| = 5`, `|-5| = 5`, and `|0| = 0`.

The distance between two points `a` and `b` on a number line is `|a - b|`. Between negative two and three it is `|-2 - 3| = |-5| = 5`. Reversing the points gives `|3 - (-2)| = |5| = 5`.

A **signed error** can be predicted value minus measured value. Prediction eight against measurement eleven gives error negative three, meaning an underprediction. Its absolute error is three, which reports the size without direction. Squaring the error will be another way to remove direction; later lessons explain what different error measures emphasize.

### Step by step: absolute value, distance, and three kinds of error

A **real number** is a point on the continuous number line. The line includes integers and points between them, such as halfway between zero and one. Fractions and decimals name such points in the next lessons.

This section holds three ideas: the absolute value of one number; the distance between two numbers; and the difference between a signed error, an absolute error and a squared error.

**Say it aloud.**

- `|-5| = 5` — symbol by symbol: "the absolute value of negative five equals five". By meaning: "negative five is five steps from zero". The two vertical bars are one symbol; they always come as a pair and are read together as "the absolute value of".
- `|a - b|` — symbol by symbol: "the absolute value of a minus b". By meaning: "the distance between a and b".
- `|-2 - 3| = |-5| = 5` — "the absolute value of the quantity negative two minus three, equals the absolute value of negative five, equals five". By meaning: "negative two and three are five steps apart".
- "predicted minus measured" — say the order of the subtraction every time you report a signed error. "The error is negative three" has no meaning until the listener knows which value was subtracted from which.
- How not to say it: "absolute value makes a number positive". Zero stays zero, so the correct word is **nonnegative** (zero or positive). And "`|-x|` equals `x`" is false when `x` is negative: for `x = -4`, `|-x| = |4| = 4`, which is not `x`.

**How to think about it.**

1. *What kind of object is `|x|`?* A number that is never negative. Absolute value is an operation with one input and one output.
2. *What does it keep and what does it discard?* It keeps the magnitude and discards the sign. Two different inputs, `5` and `-5`, give the same output. So the operation cannot be undone: from `|x| = 5` you cannot tell which of the two `x` was.
3. *How is it computed?* By cases. If `x` is zero or positive, `|x|` is `x`. If `x` is negative, `|x|` is `-x`, the additive inverse, which is then positive. For `x = -5`: `-x = -(-5) = 5`.
4. *What kind of object is `|a - b|`?* A distance between two points: a nonnegative number, in the same unit as `a` and `b`.
5. *What is fixed and what varies?* The order of `a` and `b` does not matter for the distance (see below). It does matter for the signed difference `a - b`.
6. *What would break it?* Taking the absolute values before subtracting. `|a| - |b|` is a different quantity and can be negative.
7. *What is it not saying?* A distance between endpoints is not the length of a path. The worked example later in this lesson separates the two.

**By hand, every step.** Calculation A: the distance between `-2` and `3`, as `|-2 - 3|`.

1. Work inside the bars first. They group like parentheses: `-2 - 3`.
2. Rewrite the subtraction as adding the inverse: `-2 - 3 = -2 + (-3)`. (Rule: `a - b = a + (-b)`.)
3. Same signs: add the magnitudes, `2 + 3 = 5`; keep the sign: `-5`.
4. Now apply the bars: `|-5|`. The input is negative, so the absolute value is its additive inverse: `-(-5) = 5`.
5. The distance is `5`.
6. Check by a different route: count unit steps on the line from `-2` to `3`: `-2 → -1`, `-1 → 0`, `0 → 1`, `1 → 2`, `2 → 3`. Five steps.

Calculation B: the same distance in the other order, `|3 - (-2)|`.

1. Inside the bars: `3 - (-2) = 3 + 2`. (Subtracting a negative number adds its inverse.)
2. `3 + 2 = 5`.
3. `|5| = 5`, because 5 is positive.
4. The same distance, 5.

Why the order never matters, in general symbols. *To show:* `|a - b| = |b - a|`.

1. Add the two differences: `(a - b) + (b - a)`.
2. Rewrite each subtraction: `(a + (-b)) + (b + (-a))`.
3. Reorder and regroup the four terms: `(a + (-a)) + (b + (-b))`. (Commutative and associative laws of addition.)
4. Each pair is a number plus its additive inverse: `0 + 0 = 0`.
5. So `b - a` is the additive inverse of `a - b`. In symbols, `b - a = -(a - b)`.
6. A number and its additive inverse are at the same distance from zero, on opposite sides. So `|b - a| = |a - b|`.

Calculation C: three kinds of error for a prediction of 8 against a measurement of 11.

1. Signed error, predicted minus measured: `8 - 11 = 8 + (-11)`. Different signs; `11 - 8 = 3`; the larger magnitude is negative: `-3`. The sign says the prediction was below the measurement.
2. Absolute error: `|-3| = 3`. The size of the miss, with no direction.
3. Squared error: the written `^2` means "squared", or "multiply the number by itself". Thus `(-3)^2 = (-3) × (-3) = 9`. (A negative times a negative is positive.) Also without direction, and it makes a large miss count for more: a miss of 3 becomes 9, a miss of 1 stays 1.
4. Check the convention by reversing it. Measured minus predicted: `11 - 8 = 3`. The sign flips; the absolute error and the squared error do not change.

**In Python, line by line.** First in plain Python, with a loop over four predictions.

<!-- run:003-09 -->
```python
predicted = [8, 12, 5, 9]
measured = [11, 10, 5, 13]
sum_signed = 0
sum_absolute = 0
sum_squared = 0
for i in range(4):
    error = predicted[i] - measured[i]
    print("predicted", predicted[i], "measured", measured[i],
          "| signed", error, "| absolute", abs(error), "| squared", error ** 2)
    sum_signed = sum_signed + error
    sum_absolute = sum_absolute + abs(error)
    sum_squared = sum_squared + error ** 2
print("sum of signed errors:", sum_signed)
print("sum of absolute errors:", sum_absolute)
print("sum of squared errors:", sum_squared)
```
<!-- out:003-09 -->
```text
predicted 8 measured 11 | signed -3 | absolute 3 | squared 9
predicted 12 measured 10 | signed 2 | absolute 2 | squared 4
predicted 5 measured 5 | signed 0 | absolute 0 | squared 0
predicted 9 measured 13 | signed -4 | absolute 4 | squared 16
sum of signed errors: -5
sum of absolute errors: 9
sum of squared errors: 29
```

- Lines 1 and 2 make two lists of four numbers. The items at the same place belong together: the first prediction, 8, goes with the first measurement, 11.
- Lines 3 to 5 start three running totals at zero.
- Line 6, `for i in range(4):`. `i` takes the values `0, 1, 2, 3`. These are **indices**: Python numbers the places in a list from zero, so the first item is at index 0 and the fourth is at index 3.
- Line 7, `error = predicted[i] - measured[i]`. Square brackets after a list name pick out one item: `predicted[0]` is `8`. Say: "error is assigned predicted at i minus measured at i." This is the signed error, predicted minus measured.
- Lines 8 and 9 are one `print` call split over two lines; Python allows a line break inside parentheses. `abs(error)` is the absolute error. `error ** 2` is the squared error (`**` is the power operator).
- Lines 10 to 12 add this row's three errors to the three totals.
- Lines 13 to 15 run once, after the loop. Read the three sums. The signed errors `-3, 2, 0, -4` partly cancel and sum to `-5`. The absolute errors sum to `9`. The squared errors sum to `29`. The third prediction is exact: all three of its errors are `0`.

The same calculation with NumPy. NumPy is a library (extra code that is not part of the Python language) for arithmetic on whole arrays of numbers at once; every later machine-learning lesson uses it.

<!-- run:003-10 -->
```python
import numpy as np

predicted = np.array([8, 12, 5, 9])
measured = np.array([11, 10, 5, 13])
error = predicted - measured
print(error)
print(np.abs(error))
print(error ** 2)
print(error.sum(), np.abs(error).sum(), (error ** 2).sum())
```
<!-- out:003-10 -->
```text
[-3  2  0 -4]
[3 2 0 4]
[ 9  4  0 16]
-5 9 29
```

- Line 1, `import numpy as np`, makes the library available under the short name `np`. Say: "import numpy as n p."
- Lines 3 and 4 turn each list into a NumPy **array**: a block of numbers of one kind that supports arithmetic on all its items together.
- Line 5, `error = predicted - measured`. One subtraction, applied place by place: `8 - 11`, `12 - 10`, `5 - 5`, `9 - 13`. No loop is written; NumPy runs it internally. `error` is an array of four signed errors.
- Line 6 prints it. NumPy displays arrays without commas and pads the numbers to a common width, which is why there are two spaces before the `2` and the `0`.
- Line 7, `np.abs(error)`, takes the absolute value of every item.
- Line 8, `error ** 2`, squares every item.
- Line 9: `.sum()` adds up the items of an array. The three sums match the plain Python totals: `-5 9 29`.

**Picture.**

![Left: the graph of the absolute value of x for x from negative six to six, a V shape, with the line for x itself dashed. Right: a number line with negative two and three marked and a double arrow of length five between them](../../figures/003_absolute_value.png)

Start with the left panel. The horizontal axis is the input `x`; the vertical axis is the output. The dashed grey line is `x` itself: it goes below zero on the left. The solid blue line with dots is `|x|`: on the right half it lies on top of the dashed line, and on the left half it is the dashed line folded upward. The two dotted vertical lines show that `x = -5` and `x = 5` reach the same height, 5. Then look at the right panel: the square is `a = -2`, the triangle is `b = 3`, and the double-headed arrow between them has length `|a - b| = 5`. The arrow has two heads because a distance has no direction. Conclude: absolute value answers "how far?", never "which way?".

**Common mistake.** The wrong move is to apply the bars to each number separately, or to add up signed errors and read the total as a size. Run this:

<!-- run:003-11 -->
```python
a = -2
b = 3
print(abs(a - b))
print(abs(a) - abs(b))
errors = [5, -5, 4, -4]
print(sum(errors))
print(sum(abs(e) for e in errors))
```
<!-- out:003-11 -->
```text
5
-1
0
18
```

The third line prints the true distance, `5`. The fourth prints `-1`: a "distance" that is negative, which is the sign that something is wrong. `|a| - |b|` compares how far each point is from zero; it is not a general formula for their distance from each other. If both points are on the same side of zero, taking the absolute value of that difference does give their distance: `||a| - |b|| = |a - b|`. Read the outer bars as "the absolute value of the difference between the two magnitudes". For `a = 5`, `b = 3`, both sides are `2`. The displayed points lie on opposite sides: the magnitude of `-1` is `1`, while their distance is `5`. Repair: subtract first, then take the absolute value. The last two lines show the second mistake. The built-in function `sum` adds the items of a list. The four errors sum to `0`, which looks like a perfect model, while every single prediction missed by 4 or 5. `sum(abs(e) for e in errors)` adds the absolute values instead (read it as "the sum of the absolute value of e, for each e in errors") and gives `18`. How to notice: when a total error is near zero, look at the individual errors before you believe it.

**Why a researcher cares.** Three practical points.

- *The sign convention differs between sources.* This lesson defines signed error as predicted minus measured. The main tutorial's classical machine-learning course uses the opposite order for a **residual**, target minus prediction, in the worked example of [Chapter B of the classical ML foundations](../../../tutorial/00_classical_ml_foundations.md). Both are legitimate. Reversing the convention reverses the residual, but leaves its square unchanged for every prediction. Thus the squared loss has the same rate of change with respect to the prediction, or to a model weight, under either convention. A consistent gradient calculation tracks both sign changes: the residual reverses, and so does its rate of change with respect to the prediction. Do not reverse a training update merely because you renamed the residual. State the subtraction order in words every time.
- *Absolute and squared errors are different measurements.* The mean of absolute errors and the mean of squared errors can rank models differently, because squaring gives large misses more weight relative to small misses. A **mean**, or average, is the sum divided by the number of observations; lesson 005 develops it. The rankings can also agree: errors `[1, 1]` give mean absolute error `1` and mean squared error `1`; errors `[2, 2]` give `2` and `4`. Both measures prefer the first model. Report which measure you used.
- *Cancellation describes the examples you evaluated.* The four signed errors in the last snippet sum to zero, so their mean is `0 / 4 = 0`. Each prediction still missed. This sample mean alone does not show that the predictor has no systematic direction of error on the whole collection of cases you care about. For example, suppose that collection has nine errors of `+5` and one of `-5`. Its mean signed error is `(9 × 5 + (-5)) / 10 = 40 / 10 = 4`. Selecting one error of each sign gives a sample mean of `(5 + (-5)) / 2 = 0`, which hides the positive mean of the full collection.

The main tutorial separates target, mistake and loss slowly in [NN 1A, unit A.6](../../../tutorial/00_nn_foundations_1a_prediction_and_update.md).

## Operation order

**Names used in this section.** In a division written `A / B`, the **numerator** is the whole expression `A` being divided. The **denominator** is the whole expression `B` that divides it; its value must not be zero. Here a **ratio** means that division. In `(3 + 7)/2`, the numerator is `3 + 7`, whose value is `10`, and the denominator is `2`; the quotient is `5`. In a power `3^2`, the **base** is `3` and the **exponent** is `2`. For a positive whole-number exponent, the exponent counts copies of the base multiplied together: `3^2 = 3 × 3 = 9`. In `(-3)^2`, the base is the entire number `-3`, so `(-3)^2 = (-3) × (-3) = 9`. Say "base negative three, exponent two". Lesson 006 extends powers to zero and negative exponents.

An expression needs a fixed interpretation. A **power** repeats multiplication; for example, `3^2`, read “three squared,” means `3 × 3`. Lesson 006 develops powers fully. Here `^` belongs to the written mathematical notation; Python uses `**` instead. Evaluate parentheses first, powers next, multiplication and division next, then addition and subtraction. Within the multiplication and division level, work left to right. Within the addition and subtraction level, also work left to right. More complicated chained powers are best made explicit with parentheses.

```text
2 + 3 × 4 = 2 + 12 = 14
(2 + 3) × 4 = 5 × 4 = 20
18 / 3 × 2 = 6 × 2 = 12
18 / (3 × 2) = 18 / 6 = 3
```

The order reflects how the expression is grouped. When writing a ratio, use parentheses around its full numerator and denominator. For example, the average of three and seven is `(3 + 7)/2`, not `3 + 7/2`.

For powers, a negative sign without parentheses is not part of the base: `-3^2` means the negative of three squared, which is negative nine. `(-3)^2` squares negative three and gives positive nine. In Python, use `**` for a power:

```python
print(2 + 3 * 4)
print((2 + 3) * 4)
print(-3 ** 2)
print((-3) ** 2)
print(abs(8 - 11))
```

The results are 14, 20, -9, 9, and 3. The [Python expression reference](https://docs.python.org/3.12/reference/expressions.html#operator-precedence) specifies precedence for Python; explicit parentheses make an intended grouping easier to review.

### Step by step: how an expression is grouped

This section holds five ideas: precedence and the unary negative sign; left-to-right grouping for multiplication/division and addition/subtraction; parentheses around a numerator or a denominator; the negative sign in front of a power; and how Python's rules match or differ from the written ones.

**Say it aloud.**

- `2 + 3 × 4` — symbol by symbol: "two plus three times four". By meaning: "two plus the product of three and four". The second reading tells the listener the grouping; the first does not.
- `(2 + 3) × 4` — "the quantity two plus three, times four". By meaning: "four times the sum of two and three".
- `18 / 3 × 2` — "eighteen divided by three, then times two". `18 / (3 × 2)` — "eighteen divided by the quantity three times two", or "eighteen over the product of three and two".
- `(3 + 7)/2` — "the quantity three plus seven, over two", or by meaning "the average of three and seven".
- `-3^2` — "the negative of three squared". `(-3)^2` — "the square of negative three", or "negative three, all squared".
- How not to say it: "negative three squared", with no pause and no extra word, for either of the last two. The listener cannot tell which one you mean, and the two differ by 18.
- In Python: `-3 ** 2` is read "the negative of, three to the power two"; `(-3) ** 2` is "negative three, in parentheses, to the power two".

**How to think about it.**

1. *What kind of object is an expression?* A recipe with a shape. Every operation has inputs, and an input can itself be the result of another operation. Drawn out, this is a tree: the operation performed last is at the top, and the numbers are at the bottom.
2. *What do the precedence rules do?* They choose the tree when parentheses do not. Evaluate grouped expressions in parentheses first. A power binds before a negative sign on its left: `-3^2 = -(3^2)`. Next apply unary signs (signs with one input), then multiplication/division, then addition/subtraction. Thus `-2 × 3` groups as `(-2) × 3`. A sign on the right of a power belongs to its exponent: Python reads `2 ** -1` as `2 ** (-1)`, meaning one half (lesson 006).
3. *What happens inside one level?* Multiplication/division group from left to right, as do addition/subtraction. Chained powers group from the right: `2 ** 3 ** 2 = 2 ** (3 ** 2) = 512`, whereas `(2 ** 3) ** 2 = 64`. `18 / 3 × 2` is `(18 / 3) × 2`, and `10 - 4 - 3` is `(10 - 4) - 3`.
4. *What is the last operation?* Ask this of every expression before calculating. In `2 + 3 × 4` the last operation is the addition, so the expression is a sum. In `(2 + 3) × 4` it is the multiplication, so the expression is a product. Knowing what kind of thing the whole expression is prevents most mistakes.
5. *What would break it?* Reading strictly left to right (`2 + 3 = 5`, then `× 4 = 20`), or assuming that a calculator or a programming language uses the grouping you had in mind.
6. *What is it not saying?* The order of operations is a convention about writing, not a fact about numbers. Parentheses can express any grouping. When in doubt, add them: redundant parentheses cost nothing and remove a question.

**By hand, every step.** Evaluate `7 - 2 × (1 - 4)^2 + 12 / 4 × 3`.

1. Parentheses first: `1 - 4 = 1 + (-4) = -3`. The expression is now `7 - 2 × (-3)^2 + 12 / 4 × 3`.
2. Powers next: `(-3)^2 = (-3) × (-3) = 9`. The parentheses make `-3` the base. The expression is now `7 - 2 × 9 + 12 / 4 × 3`.
3. Multiplication and division, left to right. The first one from the left is `2 × 9 = 18`. Now: `7 - 18 + 12 / 4 × 3`.
4. The next is `12 / 4 = 3`. Now: `7 - 18 + 3 × 3`.
5. The next is `3 × 3 = 9`. Now: `7 - 18 + 9`.
6. Addition and subtraction, left to right. First `7 - 18 = 7 + (-18)`; different signs, `18 - 7 = 11`, the larger magnitude is negative: `-11`. Now: `-11 + 9`.
7. `-11 + 9`: different signs, `11 - 9 = 2`, the larger magnitude is negative: `-2`.
8. The value is `-2`.
9. Check by a different route. Rewrite step 5's line with every subtraction as an added inverse: `7 + (-18) + 9`. Addition can be reordered: `(7 + 9) + (-18) = 16 + (-18) = -2`. The same value.

Four short contrasts, each one a place where the level rule or the left-to-right rule decides.

1. `18 / 3 × 2`: same level, left to right: `18 / 3 = 6`, then `6 × 2 = 12`. With parentheses, `18 / (3 × 2) = 18 / 6 = 3`.
2. `10 - 4 - 3`: left to right: `10 - 4 = 6`, then `6 - 3 = 3`. With parentheses, `10 - (4 - 3) = 10 - 1 = 9`.
3. `(3 + 7)/2`: `10 / 2 = 5`, the average. Without parentheses, `3 + 7/2`: the division is done first, `7/2` is three and a half, and the sum is six and a half.
4. `-3^2`: the power is done first, `3^2 = 9`; then the negative: `-9`. `(-3)^2 = (-3) × (-3) = 9`.

**In Python, line by line.** Plain Python. The first six lines redo the long calculation one operation per line, so each intermediate value has a name.

<!-- run:003-12 -->
```python
inner = 1 - 4
squared = inner ** 2
doubled = 2 * squared
quotient = 12 / 4
tripled = quotient * 3
result = 7 - doubled + tripled
print(inner, squared, doubled, quotient, tripled, result)
print(7 - 2 * (1 - 4) ** 2 + 12 / 4 * 3)
print(18 / 3 * 2, 18 / (3 * 2))
print(10 - 4 - 3, 10 - (4 - 3))
print(-3 ** 2, (-3) ** 2)
print(2 ** 3 ** 2, (2 ** 3) ** 2)
print(2 ** -1)
print((3 + 7) / 2, 3 + 7 / 2)
large_quotient = 10 ** 20 / 1
print(large_quotient, type(large_quotient).__name__)
```
<!-- out:003-12 -->
```text
-3 9 18 3.0 9.0 -2.0
-2.0
12.0 3.0
3 9
-9 9
512 64
0.5
5.0 6.5
1e+20 float
```

- Line 1: `inner` holds `-3` (hand step 1).
- Line 2: `squared` holds `9`. `inner ** 2` squares the value that `inner` refers to, which is `-3` as a whole. A name behaves like a parenthesised value: there is no way for the `**` to reach "inside" it.
- Line 3: `doubled` holds `18`.
- Line 4: `quotient` holds `3.0`. For these integer inputs, `/` returns a floating-point number even when the division is exact. Its printed form need not contain a decimal point; the last two lines demonstrate that distinction.
- Line 5: `tripled` holds `9.0`.
- Line 6: `result` holds `-2.0`, the hand answer stored as a float because the calculation includes the float `tripled`.
- Line 7 prints all six, in order. Compare them with hand steps 1 to 8.
- Line 8 gives Python the whole expression at once. It prints `-2.0`: Python's grouping agrees with the hand grouping.
- Line 9 prints `12.0 3.0`: left to right, then with parentheses.
- Line 10 prints `3 9`: the same contrast for subtraction.
- Line 11 prints `-9 9`. Python's rule is the written rule: the power binds more tightly than the negative sign on its left.
- Line 12 prints `512 64`. A chain of powers is the one exception to "left to right": Python groups `2 ** 3 ** 2` from the right, as `2 ** (3 ** 2) = 2 ** 9 = 512`. With parentheses, `(2 ** 3) ** 2 = 8 ** 2 = 64`. This is the case for which the section says "best made explicit with parentheses".
- Line 13 prints `0.5`. A negative sign on the *right* of `**` belongs to the exponent, so `2 ** -1` is two to the power negative one, which lesson 006 shows to be one half. The same stroke binds differently on the two sides of `**`.
- Line 14 prints `5.0 6.5`: the average, and the expression that is not the average.
- Lines 15 and 16 divide `10 ** 20` by `1`, then print the result and its type name. `type(large_quotient).__name__` asks for that name as text. The output `1e+20 float` shows a float with no decimal point. Here `1e+20` means `1 × 10^20`; this is scientific notation, developed in lesson 006.

You can ask Python to show the tree it built. The standard library module `ast` (short for "abstract syntax tree") turns a piece of source text into that tree without running it.

<!-- run:003-13 -->
```python
import ast

for text in ["2 + 3 * 4", "(2 + 3) * 4", "-3 ** 2", "(-3) ** 2",
             "2 + 3 * 4 + 5", "(2 + 3) * 4 + 5"]:
    tree = ast.parse(text, mode="eval").body
    print(text)
    print("   ", ast.dump(tree))
```
<!-- out:003-13 -->
```text
2 + 3 * 4
    BinOp(left=Constant(value=2), op=Add(), right=BinOp(left=Constant(value=3), op=Mult(), right=Constant(value=4)))
(2 + 3) * 4
    BinOp(left=BinOp(left=Constant(value=2), op=Add(), right=Constant(value=3)), op=Mult(), right=Constant(value=4))
-3 ** 2
    UnaryOp(op=USub(), operand=BinOp(left=Constant(value=3), op=Pow(), right=Constant(value=2)))
(-3) ** 2
    BinOp(left=UnaryOp(op=USub(), operand=Constant(value=3)), op=Pow(), right=Constant(value=2))
2 + 3 * 4 + 5
    BinOp(left=BinOp(left=Constant(value=2), op=Add(), right=BinOp(left=Constant(value=3), op=Mult(), right=Constant(value=4))), op=Add(), right=Constant(value=5))
(2 + 3) * 4 + 5
    BinOp(left=BinOp(left=BinOp(left=Constant(value=2), op=Add(), right=Constant(value=3)), op=Mult(), right=Constant(value=4)), op=Add(), right=Constant(value=5))
```

- Line 1 imports the module.
- Lines 3 and 4 loop over six pieces of text. Each is a string that contains an expression.
- Line 5: `ast.parse(text, mode="eval")` reads the string as one expression and builds its tree; `.body` picks out the expression itself. Nothing is calculated.
- Lines 6 and 7 print the text and then a one-line description of the tree, from `ast.dump`.
- How to read the output: the outermost word is the operation done *last*. `BinOp` is an operation with two inputs, `left` and `right`; `UnaryOp` is an operation with one input, `operand`; `Constant` is a number; `Add`, `Mult`, `Pow` and `USub` are plus, times, power and the negative sign. For `2 + 3 * 4` the outermost operation is `Add`, and its right input is a `Mult`: the product is formed first. For `-3 ** 2` the outermost operation is `UnaryOp(op=USub()...)`: the negative is applied last, to the result of the `Pow`. For `(-3) ** 2` the outermost is the `Pow`, and its left input is the `UnaryOp`. The parentheses do not appear in the tree; they have done their work by changing its shape.

**Picture.**

![Four expression trees: two plus three times four, the quantity two plus three times four, the negative of three squared, and the square of negative three. In each tree the operation done last is at the top](../../figures/003_expression_trees.png)

Each tree is one expression. Circles are operations; boxes are numbers. Read a tree from the bottom up: an operation can be performed once the things below it are numbers. Look first at the two trees on the left. They contain the same numbers and the same two operations, but in the first the `×` is low (done first) and the `+` is on top, while in the second the parentheses have pushed the `+` low. Then look at the two trees on the right, where `neg` means "the negative of": in `-3^2` the power is below the negative; in `(-3)^2` the negative is below the power. The results under each tree come from following it upward. Conclude: precedence rules and parentheses determine the grouping of operations and inputs throughout the tree. The last two expressions printed above have the same top operation, addition of `5`, but different left branches. By hand, `2 + 3 × 4 + 5 = 2 + 12 + 5 = 19`, while `(2 + 3) × 4 + 5 = 5 × 4 + 5 = 25`. The top operation alone does not tell you the whole grouping.

**Common mistake.** Two wrong moves, both silent. The first is to type the written power symbol `^` into Python. The second is to write a denominator with two factors and no parentheses. Run this:

<!-- run:003-14 -->
```python
print(3 ^ 2)
print(3 ** 2)
x = 4
print(1 / 2 * x)
print(1 / (2 * x))
```
<!-- out:003-14 -->
```text
1
9
2.0
0.125
```

Line 1 prints `1`, not `9`. In Python `^` is a different operation on the binary digits of integers (called "exclusive or"; you do not need it yet). No error appears, because `3 ^ 2` is valid Python. How to notice: test a line with numbers whose answer you know. The repair is `**`, which prints `9`. Lines 4 and 5 show the second mistake. Someone means "one over two x" and types `1 / 2 * x`. Division and multiplication are on one level and go left to right, so Python computes `(1 / 2) * x`, which is `2.0` for `x = 4`. The intended value is `1 / (2 * x) = 0.125`. The repair is a pair of parentheses around the whole denominator, always.

**Why a researcher cares.** Three lines of [`code/transformer.py`](../../../code/transformer.py) depend on the rules of this section.

- Line 345: `eps / (V - 1)`. This shares a small amount `eps` equally among the `V - 1` wrong tokens ([Chapter 10, section 10.3](../../../tutorial/10_training_and_inference.md)). Without the parentheses, `eps / V - 1` would divide first and then subtract one, giving a number close to `-1`: a negative "probability". The program would still run.
- Line 321: `d_model ** -0.5`, part of the learning-rate schedule ([section 10.5](../../../tutorial/10_training_and_inference.md)). The negative sign is on the right of `**`, so it belongs to the exponent. This is the `2 ** -1` case, not the `-3 ** 2` case.
- Line 57: `q @ k.transpose(-2, -1) / math.sqrt(d_k)`. The matrix product `@` and the division `/` share a precedence level in Python, so this is grouped left to right: the product is formed, then divided. The formula in the paper is written with the same meaning.

When a formula from a paper becomes one line of code, most of the risk is in the grouping. A misplaced parenthesis in a normalisation changes every number downstream and raises no error. The working habit: for each line that implements a formula, say aloud which operation is last, and test the line with small numbers that you can check by hand.

The main tutorial's slow treatment is [Math 1A, unit A.11](../../../tutorial/00_math_foundations_1a_arithmetic.md#order).

## Floor division with negatives

Python's `//` uses the **floor**, the greatest integer less than or equal to the exact quotient. Since `-9 < -7 < -6`, dividing by positive three gives `-3 < -7/3 < -2`. The quotient lies between negative three and negative two, so its floor is negative three. You do not need its decimal expansion to establish this. With positive divisor three, the remainder is two:

```text
-7 = 3 × (-3) + 2
```

```python
print(-7 // 3)
print(-7 % 3)
print(3 * (-7 // 3) + (-7 % 3))
```

This is why the complete group interpretation in lesson 002 explicitly used nonnegative counts. For ordinary counts it remains appropriate; signed arithmetic needs the floor definition.

### Step by step: floor, quotient and remainder when the dividend is negative

This section holds three ideas: the floor of a number; the quotient and remainder that Python's `//` and `%` return; and why they differ from "drop the part after the decimal point" for negative inputs.

**Say it aloud.**

- `-7 // 3` — symbol by symbol: "negative seven floor-divided by three". By meaning: "the greatest integer that is less than or equal to negative seven over three".
- `-7 % 3` — symbol by symbol: "negative seven modulo three" (or "negative seven mod three"). By meaning: "what is left of negative seven after removing the floor quotient's worth of threes".
- `-3 < -7/3 < -2` — "negative seven over three is greater than negative three and less than negative two". By meaning: "the exact quotient lies between negative three and negative two on the line".
- `-7 = 3 × (-3) + 2` — "negative seven equals three times negative three, plus two". By meaning: "dividend equals divisor times quotient, plus remainder".
- How not to say it: "integer division chops off the decimals" or "rounds toward zero". Both describe a different operation, called truncation, which gives `-2` here. Floor always goes to the left. Also do not read `%` as "percent"; in Python it is the remainder operator.

**How to think about it.**

1. *What kind of object is the floor of a number?* An integer. The **floor** of `x` is the greatest integer that is less than or equal to `x`. On the number line: stay where you are if `x` is an integer; otherwise move left to the nearest integer.
2. *What are the names of the parts?* In `a // b` and `a % b`, `a` is the **dividend** (the number being divided), `b` is the **divisor**, the result of `//` is the **quotient** and the result of `%` is the **remainder**.
3. *What ties them together?* One identity: `a = b × q + r`. For a positive divisor `b`, the remainder also satisfies `0 ≤ r < b`. Together with the requirement that `q` is an integer, these conditions pick out exactly one pair `q`, `r`. The floor definition above supplies that requirement. Without it, `q = -2.5`, `r = 0.5` also give `3 × q + r = -7` and `0 ≤ r < 3`, but `q` is not an integer quotient.
4. *What is fixed and what varies?* For lesson 002's nonnegative counts, floor and truncation agree, so the distinction was invisible. It appears only when the exact quotient is negative and not an integer.
5. *What would break it?* Assuming that every language uses the same convention. They do not: for `-7` and `3`, Python gives quotient `-3` and remainder `2`; C's convention, which Python's `math.fmod` and `int()` follow, gives `-2` and `-1`.
6. *What is the smallest example?* `-1 // 2`. The exact quotient is negative one half, between `-1` and `0`. The floor is `-1`, and the remainder is `-1 - 2 × (-1) = 1`.
7. *What is it not saying?* `//` does not round to the nearest integer. `8 // 3` is `2` although the nearest integer is `3`; `-7 // 3` is `-3` although the nearest integer is `-2`. Each exact quotient is two thirds of a unit from its floor and only one third from the other neighbouring integer. Unlike division by two with odd dividends, these examples have no halfway tie.

**By hand, every step.** Find `-7 // 3` and `-7 % 3` without a decimal expansion.

1. List the multiples of the divisor 3 around the dividend: `..., -12, -9, -6, -3, 0, 3, ...`. These are `3 × (-4)`, `3 × (-3)`, `3 × (-2)`, `3 × (-1)`, `3 × 0`, `3 × 1`.
2. Find the two neighbouring multiples that enclose `-7`: `-9 < -7 < -6`. That is, `3 × (-3) < -7 < 3 × (-2)`.
3. Divide all three parts by 3. Dividing every number in a chain by the same *positive* number keeps the order (it rescales the line without turning it round; lesson 007 treats this rule and its exception for negative divisors). Result: `-3 < -7/3 < -2`.
4. So the exact quotient lies strictly between the integers `-3` and `-2`. The greatest integer that is less than or equal to it is `-3`. The floor is `-3`: `-7 // 3 = -3`.
5. Find the remainder from the identity `a = b × q + r`, which gives `r = a - b × q`. Here `r = -7 - 3 × (-3)`.
6. Multiply first: `3 × (-3) = -9`. So `r = -7 - (-9)`.
7. Subtracting a negative adds its inverse: `-7 + 9`. Different signs, `9 - 7 = 2`, the larger magnitude is positive: `r = 2`.
8. Check the two conditions. Range: `0 ≤ 2 < 3`. True. Identity: `3 × (-3) + 2 = -9 + 2 = -7`. True.
9. Check by a different route, by walking. Start at the multiple of 3 that is at or to the left of `-7`, which is `-9`, and count steps to the right until you reach `-7`: `-9 → -8 → -7`. Two steps. The remainder is the distance from the dividend back to the nearest multiple on its left.

For contrast, the truncation convention on the same numbers.

1. The exact quotient is between `-3` and `-2`. Truncation moves toward zero: `-2`.
2. The matching remainder is `-7 - 3 × (-2) = -7 - (-6) = -7 + 6 = -1`.
3. The identity still holds: `3 × (-2) + (-1) = -7`. But the remainder is negative, so it is no longer in the range `0` to `2`.

Both conventions satisfy `a = b × q + r`. They differ in which side of the dividend the chosen multiple lies on. Python chose the floor so that, for a positive divisor, the remainder is never negative.

Negative divisors, for completeness.

1. `7 // -3`: the exact quotient is the same number as before, between `-3` and `-2`, so the floor is `-3`. The remainder is `7 - (-3) × (-3) = 7 - 9 = -2`.
2. `-7 // -3`: the exact quotient is positive, between `2` and `3`, so the floor is `2`. The remainder is `-7 - (-3) × 2 = -7 - (-6) = -7 + 6 = -1`.
3. In both cases the remainder has the sign of the *divisor*. That is Python's rule in one sentence: a nonzero remainder takes the sign of the divisor.

**In Python, line by line.** Plain Python with the standard `math` module.

<!-- run:003-15 -->
```python
import math

print(-7 // 3, -7 % 3, 3 * (-7 // 3) + (-7 % 3))
print(math.floor(-7 / 3), math.trunc(-7 / 3), int(-7 / 3))
print(divmod(-7, 3))
for n in range(-7, 8):
    q = n // 3
    r = n % 3
    print(n, "=", 3, "x", q, "+", r, "| identity holds:", 3 * q + r == n)
print(7 // -3, 7 % -3)
print(-7 // -3, -7 % -3)
print(math.fmod(-7, 3))
```
<!-- out:003-15 -->
```text
-3 2 -7
-3 -2 -2
(-3, 2)
-7 = 3 x -3 + 2 | identity holds: True
-6 = 3 x -2 + 0 | identity holds: True
-5 = 3 x -2 + 1 | identity holds: True
-4 = 3 x -2 + 2 | identity holds: True
-3 = 3 x -1 + 0 | identity holds: True
-2 = 3 x -1 + 1 | identity holds: True
-1 = 3 x -1 + 2 | identity holds: True
0 = 3 x 0 + 0 | identity holds: True
1 = 3 x 0 + 1 | identity holds: True
2 = 3 x 0 + 2 | identity holds: True
3 = 3 x 1 + 0 | identity holds: True
4 = 3 x 1 + 1 | identity holds: True
5 = 3 x 1 + 2 | identity holds: True
6 = 3 x 2 + 0 | identity holds: True
7 = 3 x 2 + 1 | identity holds: True
-3 -2
2 -1
-1.0
```

- Line 1 imports the `math` module of the standard library.
- Line 3 prints the quotient, the remainder and the rebuilt dividend: `-3 2 -7`. The third value repeats the lesson's own check.
- Line 4 compares three ways to get an integer from the floating-point approximation `-7 / 3`. Here its rounding does not change either the floor or the truncation of the exact quotient. `math.floor` goes left: `-3`. `math.trunc` removes the part after the decimal point, which moves toward zero: `-2`. `int(...)` applied to such a number also truncates: `-2`. So `int(a / b)` is not `a // b`.
- Line 5: `divmod(-7, 3)` returns the quotient and the remainder together, as the pair `(-3, 2)`.
- Lines 6 to 9 loop over every dividend from `-7` to `7`. For each one, `q` and `r` are computed and printed in the form of the identity. The comparison `3 * q + r == n` uses `==`, which asks "are these equal?" and gives `True` or `False` (a single `=` would be an assignment). Read down the remainder column: `2, 0, 1, 2, 0, 1, 2, 0, 1, ...`. It repeats with no break when `n` passes zero. Read down the quotient column: it changes at every multiple of 3 and holds for three rows each time.
- Lines 10 and 11 print the two negative-divisor cases from the hand work: `-3 -2` and `2 -1`.
- Line 12: `math.fmod` uses the truncation convention and returns a floating-point remainder, here `-1.0`. For integer remainder arithmetic, use `%`. "Floating-point" names a numeric type, not the presence of a decimal point in the printed result.

**Picture.**

![Top: a number line with the exact quotient negative seven over three marked between negative three and negative two, a solid arrow to the left labelled floor and a dashed arrow toward zero labelled truncation. Bottom: for every integer n from negative nine to nine, the quotient n floor-divided by three as a staircase of dots and the remainder as squares that repeat zero, one, two](../../figures/003_floor_division.png)

Look first at the top panel. The diamond is the exact quotient `-7/3`. The solid blue arrow goes left to `-3`: the floor, which is what `//` returns. The dashed orange arrow goes toward zero to `-2`: truncation, which `//` does not do. For a non-integer positive quotient the two arrows point the same way; for a non-integer negative quotient they point in opposite directions. At an integer quotient, both operations leave the point in place. Then look at the bottom panel. The horizontal axis is the dividend `n`; the vertical axis is the result. Round blue dots are `n // 3`: a staircase that steps up by one every three dividends, with the same step width on both sides of zero. Orange squares are `n % 3`: they repeat `0, 1, 2` all the way across. The circled dot and the boxed square mark `n = -7`. Conclude: with the floor convention, nothing special happens at zero. With truncation, the staircase would have one step of width five around zero and the remainders would change sign.

**Common mistake.** The wrong move is to assume that a remainder function from another library, or `int(a / b)`, agrees with `//` and `%`. Run this:

<!-- run:003-16 -->
```python
import numpy as np

print(-7 % 3, np.remainder(-7, 3), np.fmod(-7, 3))
print(-7 // 3, int(-7 / 3))
print(np.array([-7, -1, 0, 1, 7]) // 3)
print(np.array([-7, -1, 0, 1, 7]) % 3)
for n in [-7, 4]:
    print("n", n, "| divisor 2 remainders:", n % 2, np.remainder(n, 2), np.fmod(n, 2))
try:
    print(7 // 0)
except ZeroDivisionError as e:
    print(type(e).__name__, "-", e)
```
<!-- out:003-16 -->
```text
2 2 -1
-3 -2
[-3 -1  0  0  2]
[2 2 0 1 1]
n -7 | divisor 2 remainders: 1 1 -1
n 4 | divisor 2 remainders: 0 0 0
ZeroDivisionError - integer division or modulo by zero
```

The first output line shows three "remainders" of the same division: `2`, `2` and `-1`. Python's `%` and NumPy's `np.remainder` use the floor convention; `np.fmod` uses truncation. To test whether an integer `n` is odd, the divisor must be `2`: `n % 2 == 1` and `np.remainder(n, 2) == 1` work for either sign, while `np.fmod(n, 2) == 1` fails for negative odd integers. Division by `3`, as in the first four output lines, does not test oddness: `4 % 3` is `1` although `4` is even, and `-7 % 3` is `2` although `-7` is odd. The second line shows `-3` against `-2`. The next two lines show that NumPy's `//` and `%` on arrays follow Python's convention place by place. The loop then uses divisor `2`: for `-7` the three remainders are `1`, `1`, `-1`; for `4` they are all zero. Read `n % 2` aloud as "n modulo two". How to notice the mistake: test with one negative input before trusting a remainder. The last four lines show the other failure. `try:` runs the indented line; if that line raises the named error, Python jumps to the `except` part instead of stopping, and `e` holds the error. `type(e).__name__` is the error's type as text. The printed line is the real message for a zero divisor: `ZeroDivisionError - integer division or modulo by zero`. The repair is to check that the divisor is nonzero before dividing.

**Why a researcher cares.** Three uses, in order of how often they appear.

- *Splitting a width among attention heads.* [`code/transformer.py`](../../../code/transformer.py) has `assert d_model % n_heads == 0` on line 85 and `self.d_k = d_model // n_heads` on line 87. The first line demands a remainder of zero; the second takes the quotient. With the paper's numbers, `512 // 8 = 64` and `512 % 8 = 0`, matching the sentence "we employ h = 8 parallel attention layers ... d_k = d_v = d_model/h = 64" in section 3.2.2 of the paper. [Line-by-line part 3](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md) runs these two lines with a width that does not divide and shows the assertion fail. Without the check, `//` would silently discard the remainder and the head sizes would not add up to the model width.
- *Counting batches.* With an integer count `n ≥ 0` and an integer batch size `b > 0`, `n // b` is the number of full batches and `n % b` is the number left over. The number of batches needed to hold everything is one more when the remainder is not zero. A common one-line form is `-(-n // b)`. It works because of this section: negate `n`, floor-divide (which goes left, so away from zero), and negate again. For lesson 002's 134 records in boxes of 12, the enclosing multiples are `12 × (-12) = -144` and `12 × (-11) = -132`. Thus `-144 < -134 < -132`. Divide by positive 12: `-12 < -134/12 < -11`. The floor is `-12`, so `-134 // 12 = -12`, and negating gives `12` boxes. At `n = 0`, the same rule gives zero boxes. With truncating division the trick would give 11.
- *Wrapping an index round a cycle.* For a cycle of length `T`, `(position - 1) % T` at position `0` gives `T - 1`, the last slot, because the remainder is never negative for a positive divisor. With the truncation convention it would give `-1`. This is the reason Guido van Rossum gave for Python's choice (see Sources).

## Worked example

A sensor's reference reading is 10 units. It first changes by negative four, then positive seven, then negative two. Its final reading is `10 - 4 + 7 - 2 = 11`. The net change is `-4 + 7 - 2 = 1`. The total distance moved through these changes is `4 + 7 + 2 = 13` units. Net change and total movement answer different questions.

### Step by step: net change against total distance

The example asks three questions about one list of changes: where the reading ends, how much it changed overall, and how far it travelled. They use the same numbers in three different ways.

**Say it aloud.**

- `10 - 4 + 7 - 2 = 11` — "ten minus four plus seven minus two equals eleven". By meaning: "the reference reading, with the three changes applied in order".
- `-4 + 7 - 2 = 1` — "negative four plus seven minus two equals one". By meaning: "the net change: the three changes added with their signs".
- `4 + 7 + 2 = 13` — "four plus seven plus two equals thirteen". By meaning: "the total distance moved: the magnitudes of the three changes added".
- How not to say it: "the sensor changed by thirteen". "Changed by" asks for the net change, which is one. Say "moved a total distance of thirteen units and ended one unit above where it started".

**How to think about it.**

1. *What kind of objects are there?* A **reading** is a position (a point on the line). A **change** is a movement (a signed step). Positions and movements are both written as signed numbers, but a position answers "where?" and a movement answers "which way and how far?".
2. *What is the net change?* Final position minus initial position. It is also the sum of the signed changes. It can be positive, zero or negative.
3. *What is the total distance?* The sum of the absolute values of the changes. It is never negative, and it is never less than the magnitude of the net change.
4. *What is fixed and what varies?* If you reorder the changes, the final reading, the net change and the total distance all stay the same; only the intermediate readings change.
5. *What would break it?* Reporting one of the two quantities when the question asked for the other.
6. *What is the smallest example?* Changes `+1` then `-1`: net change 0, total distance 2.

**By hand, every step.** The final reading.

1. Start: `10`.
2. First change, `-4`: `10 + (-4) = 6`. (Different signs, `10 - 4 = 6`, larger magnitude positive.)
3. Second change, `+7`: `6 + 7 = 13`.
4. Third change, `-2`: `13 + (-2) = 11`.
5. Final reading: `11`.

The net change.

1. Add the signed changes left to right: `-4 + 7 = 3`. (Different signs, `7 - 4 = 3`, larger magnitude positive.)
2. `3 + (-2) = 1`.
3. Net change: `1`.
4. Check by a different route: final minus initial is `11 - 10 = 1`. The same.

The total distance.

1. Take the absolute value of each change: `|-4| = 4`, `|7| = 7`, `|-2| = 2`.
2. Add: `4 + 7 = 11`, then `11 + 2 = 13`.
3. Total distance: `13` units.
4. Check by a different route: add the lengths of the three legs of the journey read from the positions. From 10 to 6 is `|6 - 10| = 4`; from 6 to 13 is `|13 - 6| = 7`; from 13 to 11 is `|11 - 13| = 2`. Sum `13`.

Compare the two: `|1| = 1` and `13`. The magnitude of a sum is at most the sum of the magnitudes, `|a + b| ≤ |a| + |b|`. This fact is called the **triangle inequality**. Say "the absolute value of a plus b is less than or equal to the absolute value of a plus the absolute value of b". By meaning: "the distance between the endpoints cannot exceed the distance travelled".

Here is why cancellation can only reduce that endpoint distance, for any finite list of real movements.

1. Collect all rightward lengths into a nonnegative total `P`. Collect all leftward lengths into a nonnegative total `N`. Reordering a finite sum does not change it. In the sensor example, `P = 7` and `N = 4 + 2 = 6`.
2. The signed net change is `P - N`. The total distance is `P + N`. Each rightward unit paired with a leftward unit adds two to the total distance and zero to the net change.
3. If `P ≥ N`, the net change is nonnegative. Its magnitude is `P - N`. Subtract this from the total: `(P + N) - (P - N) = 2 × N ≥ 0`. So the total is at least the net magnitude, with equality exactly when `N = 0`.
4. If `P < N`, the net change is negative. Its magnitude is `N - P`. The difference is `(P + N) - (N - P) = 2 × P ≥ 0`. Equality holds exactly when `P = 0`.
5. Therefore equality holds exactly when all nonzero movements go in one direction; zero movements, including a list of only zeros, do not break equality. A positive movement together with a negative one makes the inequality strict. For two movements this proves `|a + b| ≤ |a| + |b|`; the same argument covers the sensor's three.

Check the sensor by this second route: `P - N = 7 - 6 = 1`, `P + N = 7 + 6 = 13`, and `13 - |1| = 12 = 2 × 6`. Six units in each direction cancel from the net, but all twelve remain in the total.

**In Python, line by line.** Plain Python.

<!-- run:003-17 -->
```python
start = 10
changes = [-4, 7, -2]
reading = start
distance = 0
for change in changes:
    reading = reading + change
    distance = distance + abs(change)
    print("change", change, "-> reading", reading, "| distance so far", distance)
net = sum(changes)
print("final reading:", reading)
print("net change:", net, "| final minus start:", reading - start)
print("total distance:", distance)
print("abs(net) <= distance:", abs(net) <= distance)
```
<!-- out:003-17 -->
```text
change -4 -> reading 6 | distance so far 4
change 7 -> reading 13 | distance so far 11
change -2 -> reading 11 | distance so far 13
final reading: 11
net change: 1 | final minus start: 1
total distance: 13
abs(net) <= distance: True
```

- Lines 1 and 2 hold the inputs: the reference reading and the list of signed changes.
- Line 3 starts the running reading at the reference; line 4 starts the running distance at zero.
- Line 5 loops over the changes in order.
- Line 6 applies the signed change to the reading (a position plus a movement gives a position).
- Line 7 adds the *magnitude* of the change to the distance. This is the only place where the sign is discarded.
- Line 8 prints the state after each change: readings `6`, `13`, `11`; distances `4`, `11`, `13`.
- Line 9, `net = sum(changes)`, adds the signed changes: `1`.
- Lines 10 to 12 print the three answers. The net change is printed twice, by the two routes, and both are `1`.
- Line 13 tests the inequality with `<=`, "less than or equal to": `True`.

**Picture.**

![A plot of the sensor reading after each change: it starts at ten, an arrow goes down four to six, an arrow goes up seven to thirteen, an arrow goes down two to eleven. A box states net change plus one, total distance thirteen, final reading eleven](../../figures/003_net_change_vs_total.png)

The horizontal axis is time order: the start, then after each change. The vertical axis is the sensor reading. Look first at the four black dots: the readings `10, 6, 13, 11`. Then look at the three vertical arrows: each is one change, pointing down for a negative change and up for a positive one, with its signed value written beside it. The dashed horizontal line is the reference. The net change is the height of the last dot above that line: one unit. The total distance is the sum of the three arrow lengths: thirteen units. Conclude: one journey has two honest summaries, and they answer different questions.

**Common mistake.** The wrong move is to conclude from a small net change that little happened. Run this with changes that alternate:

<!-- run:003-18 -->
```python
updates = [5, -5, 5, -5]
print("net change:", sum(updates))
print("total distance:", sum(abs(u) for u in updates))
```
<!-- out:003-18 -->
```text
net change: 0
total distance: 20
```

The net change is `0` and the total distance is `20`. A report that says "the value did not change" is true of the endpoints and false as a description of the process: the value swung by five units four times. How to notice: whenever you report a net change, compute the total distance beside it. If the total distance greatly exceeds the magnitude of the net change, opposing movements have cancelled. This shows a reversal somewhere, but does not by itself show repeated oscillation. The repair is to report both, with their names.

**Why a researcher cares.** A model's weight during training behaves like this sensor. Each update is a signed change. A large learning rate can make updates reverse direction or grow without settling. Reversals do not tell you whether the loss rises, falls or oscillates, and they do not guarantee a small net movement. Measure the loss separately. [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md) studies update paths and losses on a toy landscape, and its script [`code/12_optimization_experiments.py`](../../../code/12_optimization_experiments.py) records `np.abs(step).max()`, the largest magnitude among the entries of a step, on line 104, precisely because the signed step alone does not show its size. The same distinction applies to results: "accuracy changed by +1 point over the run" (net) hides whether it rose steadily or swung by ten points each epoch (total). Ask for the curve, not only its endpoints.

## Mental model

A signed number combines direction relative to a reference and magnitude. Addition combines signed movements; absolute value keeps distance and discards direction. Parentheses define which object an operation acts on. A power applied to a negative number and a negative sign applied after a power use different orders of operations.

## Speaking the language

Read `-5` as “negative five.” In `a - b`, read the same symbol as “a minus b,” a subtraction operation with two operands. An **operand** is an input to an operation. Say “the square of negative three” for `(-3)^2`; say “the negative of three squared” for `-3^2`. Say “predicted minus measured” before describing the sign of an error.

## Translation practice

Translate “the distance between negative two and three” to `|-2 - 3|` and then `abs(-2 - 3)` in Python. Repair “a bigger absolute error is a more positive error”: a large absolute error can come from either sign. Explain both the magnitude and direction before replacing a signed value with a magnitude.

## Exercises

1. Put `-6`, `2`, `-1`, and `0` in increasing order.
2. Calculate `-7 + 12` and `5 - (-4)`.
3. Calculate `(-3) × (-8)` and `(-24)/6`. Explain the sign of each result.
4. Evaluate `20 - 2 × (3 + 4)`.
5. Compare `-4^2` and `(-4)^2`.
6. A prediction is negative two and a measurement is positive three. Find predicted minus measured, then absolute error.
7. A value moves from negative five to positive four. What is its signed change and how far apart are the endpoints?
8. Read and translate “distance between negative four and positive six” into mathematical notation and Python. Explain why the distance is nonnegative even when the subtraction inside it is negative.

## Worked solutions

1. `-6 < -1 < 0 < 2`. Negative six has the largest negative magnitude but the smallest signed value.
2. `-7 + 12 = 5`. Twelve rightward steps offset seven leftward steps. `5 - (-4) = 5 + 4 = 9`.
3. `(-3) × (-8) = 24`, as two negative factors give a positive result. `(-24)/6 = -4`, since `6 × (-4) = -24`.
4. First `3 + 4 = 7`, then `2 × 7 = 14`, then `20 - 14 = 6`.
5. `-4^2 = -(4 × 4) = -16`. `(-4)^2 = (-4) × (-4) = 16`.
6. Signed error is `-2 - 3 = -5`; absolute error is `|-5| = 5`.
7. Signed change is final minus initial: `4 - (-5) = 9`. Endpoint distance is `|9| = 9`. A path with reversals could travel farther than this endpoint distance.
8. Read `|-4 - 6|` as “the absolute value of the quantity negative four minus six.” Python is `abs(-4 - 6)`. The subtraction gives negative ten and absolute value gives distance ten; it discards the direction while retaining the magnitude.

## Checkpoint

Explain, using the distributive law, why a negative times a negative is positive. Then evaluate `-2 × (5 - 8) + 3^2` without a calculator and check it with Python. The result is fifteen. An unexplained sign rule or a result without intermediate steps is not yet sufficient.

**A correction to the text above.** The checkpoint gives the correct result, fifteen, but leaves out the worked answer. Attempt both parts first, then open the answer below to check the proof and the intermediate arithmetic.

<details><summary>Worked checkpoint answer</summary>

First explain the sign rule. Let `a` and `b` be positive numbers.

1. `b + (-b) = 0`, by the additive inverse rule. Therefore `(-a) × (b + (-b)) = 0`, because multiplying by zero gives zero.
2. Distribute the first factor: `(-a) × b + (-a) × (-b) = 0`.
3. To identify the first term, start with `(a + (-a)) × b = 0`. Swap the factors by commutativity: `b × (a + (-a)) = 0`. Now the first factor is on the left of the sum, as in the distributive law stated earlier. Distribute: `b × a + b × (-a) = 0`. Swap the factors inside each product: `a × b + (-a) × b = 0`. Thus `(-a) × b` is the additive inverse `-(a × b)`.
4. Substitute that result into step 2: `-(a × b) + (-a) × (-b) = 0`.
5. Only `a × b` cancels `-(a × b)`. Thus `(-a) × (-b) = a × b`. Since `a` and `b` are positive, this product is positive.

Now evaluate the checkpoint expression.

1. Parentheses: `5 - 8 = 5 + (-8) = -3`. The expression becomes `-2 × (-3) + 3^2`.
2. Power: `3^2 = 3 × 3 = 9`. The expression becomes `-2 × (-3) + 9`.
3. Product: `(-2) × (-3) = 6`, by the sign rule just proved. The expression becomes `6 + 9`.
4. Sum: `6 + 9 = 15`.
5. Check another way: distribute before evaluating the parentheses. `(-2) × 5 + (-2) × (-8) + 9 = -10 + 16 + 9 = 6 + 9 = 15`.

**In Python, line by line.** Run the intermediate calculations, then the complete expression.

<!-- run:003-23 -->
```python
inner = 5 - 8
squared = 3 ** 2
product = -2 * inner
print("inside parentheses:", inner)
print("power:", squared)
print("product:", product)
print("sum:", product + squared)
print("whole expression:", -2 * (5 - 8) + 3 ** 2)
print("distributed check:", (-2) * 5 + (-2) * (-8) + 3 ** 2)
```
<!-- out:003-23 -->
```text
inside parentheses: -3
power: 9
product: 6
sum: 15
whole expression: 15
distributed check: 15
```

The first three lines name the parenthesised difference, the square and the product. The next three print those values. The final three print the sum, the original expression and the distributed expression. All three routes must agree. The computation checks this expression; the distributive argument above explains the sign rule for every positive `a` and `b`.

</details>

[Previous lesson](002_numbers_and_place_value.md) · [Next lesson](004_fractions.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a signed number or an unparenthesised expression appears in a formula, a table or a line of code.

1. *What is zero here, and what does the sign mean?* Name the reference and the positive direction in words.
2. *Is this stroke a negative sign or a subtraction?* A subtraction has an input on each side. A negative sign has one input, on its right.
3. *Is the question about value or about magnitude?* "Less than" means farther left; "closer to zero" means a smaller magnitude. Qualify "smaller" and "larger" with "in signed value" or "in magnitude" whenever the meaning could be unclear.
4. *Which operation is last?* Find the top of the expression tree before calculating. Then work upward from the innermost parentheses.
5. *What sign should the answer have?* Predict the sign before the size. For a product, check for zero first, then count negative factors. For a quotient, reject a zero divisor; a zero dividend gives zero, and otherwise the two signs decide. For a sum of two nonzero terms, use the common sign if the signs match. If they differ, use the sign of the larger magnitude; equal opposing magnitudes give zero.
6. *For a difference: which was subtracted from which?* Say "predicted minus measured" or "final minus initial" aloud.
7. *For an integer division: floor or truncation, and what is the remainder's sign?* Test one negative input.
8. *Net or total?* If several signed changes are combined, decide whether the question wants their signed sum or the sum of their magnitudes, and report both when they differ greatly.
9. *How can I check by another route?* An inverse operation, a walk on the number line, a reordered sum, or a run in Python with every intermediate value printed.

### Where this lives in real systems

Each pointer below was checked by opening the file on 2026-12-08.

| Idea in this lesson | Where it is used | What to look at |
|---|---|---|
| Order of negative numbers | [`code/transformer.py`](../../../code/transformer.py), line 63 | `masked_fill(~mask, torch.finfo(scores.dtype).min)`: the most negative finite score. It suppresses masked positions relative to ordinary unmasked scores; a fully masked row instead has tied scores. Explained in [line-by-line part 2](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md). |
| Adding negative numbers | [`code/transformer.py`](../../../code/transformer.py), line 395 | Beam search adds log-probabilities, which are zero or negative, and keeps the greatest totals. See [Chapter 10, section 10.8](../../../tutorial/10_training_and_inference.md). |
| Subtracting a signed quantity | [`code/00_neural_net_numpy.py`](../../../code/00_neural_net_numpy.py), lines 59 to 62 | `W1 -= lr * dW1`: the gradient-descent update. See [Chapter 3, section 3.7](../../../tutorial/03_neural_networks_from_zero.md). |
| Sign of a product, and a leading negative | [`code/transformer.py`](../../../code/transformer.py), line 347 | `loss = -(true_dist * logp).sum(dim=-1)`: nonnegative weights times nonpositive log-probabilities, then negated. See [Chapter 10, sections 10.2 and 10.3](../../../tutorial/10_training_and_inference.md). |
| Parentheses round a denominator | [`code/transformer.py`](../../../code/transformer.py), line 345 | `eps / (V - 1)`. |
| A negative sign on the right of a power | [`code/transformer.py`](../../../code/transformer.py), line 321 | `d_model ** -0.5` in the learning-rate schedule. See [Chapter 10, section 10.5](../../../tutorial/10_training_and_inference.md). |
| Floor division and remainder | [`code/transformer.py`](../../../code/transformer.py), lines 85 and 87 | `assert d_model % n_heads == 0` and `self.d_k = d_model // n_heads`. See [line-by-line part 3](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md). |
| Magnitude of a signed step | [`code/12_optimization_experiments.py`](../../../code/12_optimization_experiments.py), line 104 | `np.abs(step).max()`. See [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md). |
| Sign convention of an error | [Classical ML foundations, Chapter B](../../../tutorial/00_classical_ml_foundations.md) | Residuals use target minus prediction: the opposite order to this lesson's "predicted minus measured". |

The main tutorial covers the same four topics one small unit at a time in [Math 1A, units A.8 to A.11](../../../tutorial/00_math_foundations_1a_arithmetic.md#negative).

### A small investigation

**Question.** For integers `a` and `b` with `b` not zero, when does `int(a / b)` give the same result as `a // b`?

**Prediction, written before running.** `int(a / b)` truncates toward zero and `a // b` takes the floor. The two agree when the exact quotient is an integer (nothing to round), and when the exact quotient is positive (floor and truncation both go toward zero). They differ, by exactly one, when `a` and `b` have different signs and the division is not exact.

**Method.** Test every pair with `a` from `-50` to `50` and `b` from `-10` to `10`, skipping `b = 0`: `101 × 20 = 2020` pairs. For each pair, compute the difference `int(a / b) - (a // b)`. Predict zero for agreement and one otherwise, then compare the full difference with the prediction. Count the pairs where the prediction is wrong.

**Criterion, decided before running.** The prediction is supported on this range if the count of wrong predictions is zero. One wrong pair refutes it.

**A second question, also written first.** Does the rule extend to very large integers? Prediction: yes, because the rule did not mention size.

<!-- run:003-19 -->
```python
agree = 0
differ = 0
prediction_wrong = 0
for a in range(-50, 51):
    for b in range(-10, 11):
        if b != 0:
            difference = int(a / b) - (a // b)
            same = difference == 0
            exact = a % b == 0
            signs_differ = (a < 0) != (b < 0)
            predicted_same = exact or not signs_differ
            if same:
                agree = agree + 1
            else:
                differ = differ + 1
            predicted_difference = 0 if predicted_same else 1
            if difference != predicted_difference:
                prediction_wrong = prediction_wrong + 1
print("pairs:", agree + differ, "| agree:", agree, "| differ:", differ, "| prediction wrong:", prediction_wrong)

big = 10 ** 17 + 1
print(big // 1)
print(int(big / 1))
print(big // 1 == int(big / 1))
```
<!-- out:003-19 -->
```text
pairs: 2020 | agree: 1308 | differ: 712 | prediction wrong: 0
100000000000000001
100000000000000000
False
```

How to read the program. `same` holds `True` or `False`: the result of comparing the two computations with `==`. `exact` is `True` when the remainder is zero. `(a < 0) != (b < 0)` is `True` when exactly one of the two numbers is negative. `or` gives `True` when at least one of its two inputs is `True`; `not` turns `True` into `False` and `False` into `True`. So `predicted_same` predicts agreement. When `a = 0` and `b < 0`, `signs_differ` is `True`, although zero is neither positive nor negative; `exact` is also `True`, so the prediction still gives agreement. The conditional expression `0 if predicted_same else 1` chooses the predicted difference. The last comparison checks that difference, including the claim "by exactly one".

**Result.** On the 2020 small pairs the two expressions agree 1308 times and differ 712 times, and the prediction was never wrong: `int(a / b) - (a // b)` is one on the pairs with opposite nonzero signs and an inexact division, and zero everywhere else in the tested range. The second prediction is **refuted**. For `a = 100000000000000001` and `b = 1`, both numbers are positive and the division is exact, yet `int(a / b)` returns a number that is smaller by one. The cause is not the sign rule. The `/` operator produces a number in a format with a limited count of significant digits (floating point, taught in lesson 005 and after), so the exact quotient is rounded before `int` sees it. `//` on integers never leaves the integers and stays exact.

**What would have changed my mind.** For the first prediction: any small pair with a difference other than the predicted zero or one. That includes disagreement on an exact division or with matching signs, agreement on an inexact opposite-sign division, or a difference other than one in that case. None appeared. For the second: the last output line being `True`. It is `False`, so the claim "the rule holds for all integers" is wrong as stated, and the correct statement needs an extra hypothesis: the division must produce a finite float whose truncation equals the truncation of the exact quotient. Exact representability is sufficient, but not necessary: `1 / 3` is rounded, yet `int(1 / 3) = 0 = 1 // 3`. Rounding onto or across an integer boundary can change truncation. For example, `(10**17 - 1) / 10**17` rounds up to `1.0`, so `int` returns 1 although the exact quotient is less than one and its floor is 0. The working rule that follows: for integer quotients, use `//` and `%`; do not route integers through `/`.

### Say it in one minute

Speak this from memory, to a colleague or to a recorder.

"A signed number is a direction and a magnitude measured from a chosen zero. Less-than means farther left on the number line, so negative seven is less than negative two even though its magnitude is larger. Adding is moving: right for a positive number, left for a negative one. Subtracting a number means adding its additive inverse, which is why four minus negative three is seven. For products, the magnitudes multiply and the sign is decided separately: a negative times a negative is positive, because the distributive law forces negative two times negative three to cancel negative two times three. Absolute value is the distance from zero; the distance between two points is the absolute value of their difference, in either order. An expression is a tree: parentheses group its inputs. Powers group from the right and bind before a negative sign on their left; a sign on their right belongs to the exponent. Then come unary signs, multiplication and division from left to right, and addition and subtraction from left to right. So the negative of three squared is negative nine, and the square of negative three is nine. Python's floor division always rounds to the left, so negative seven floor-divided by three is negative three with remainder two, and the remainder for a positive divisor is never negative. Finally, a net change keeps the signs and a total distance drops them; they answer different questions, and I say which one I am reporting."

## More practice, fully worked

Work each problem on paper before reading its solution. The problems go from routine to hard.

**Problem 1 (by hand, routine).** Calculate `-15 + 9 - (-4) - 6`.

*Solution.*

1. Rewrite each subtraction as an added inverse. `- (-4)` becomes `+ 4`; `- 6` becomes `+ (-6)`. The expression is `-15 + 9 + 4 + (-6)`.
2. Add left to right. `-15 + 9`: different signs, `15 - 9 = 6`, the larger magnitude is negative: `-6`.
3. `-6 + 4`: different signs, `6 - 4 = 2`, the larger magnitude is negative: `-2`.
4. `-2 + (-6)`: same signs, `2 + 6 = 8`, keep the sign: `-8`.
5. The value is `-8`.
6. Check by a different route: collect the positive terms and the negative terms separately. Positive: `9 + 4 = 13`. Negative magnitudes: `15 + 6 = 21`. Then `13 + (-21)`: different signs, `21 - 13 = 8`, the larger magnitude is negative: `-8`. The same.

**Problem 2 (by hand, operation order).** Evaluate `-2^4 + (-2)^4 - 3 × (-5 + 2)`.

*Solution.*

1. Parentheses that contain an operation: `-5 + 2`. Different signs, `5 - 2 = 3`, the larger magnitude is negative: `-3`. (The parentheses in `(-2)^4` contain only a number; they mark the base.) The expression is `-2^4 + (-2)^4 - 3 × (-3)`.
2. Powers. `2^4 = 2 × 2 × 2 × 2 = 16`. In `-2^4` the negative is applied after the power: `-16`. In `(-2)^4` the base is `-2`: `(-2) × (-2) = 4`, `4 × (-2) = -8`, `(-8) × (-2) = 16`. Four negative factors, an even count, so the result is positive. The expression is `-16 + 16 - 3 × (-3)`.
3. Multiplication: `3 × (-3) = -9`. The expression is `-16 + 16 - (-9)`.
4. Addition and subtraction, left to right: `-16 + 16 = 0`. Then `0 - (-9) = 0 + 9 = 9`.
5. The value is `9`.
6. Check: in Python, `print(-2 ** 4 + (-2) ** 4 - 3 * (-5 + 2))` displays `9` (this line is part of the notebook).

**Problem 3 (find and repair the error).** A student evaluates `-3^2 - 2 × (4 - 7)` like this: "`-3^2 = 9`. `4 - 7 = 3`. `2 × 3 = 6`. `9 - 6 = 3`." Find every error and give the correct value.

*Solution.*

1. First error: `-3^2 = 9`. Without parentheses the negative sign is not part of the base. The power is done first, `3^2 = 9`, and then the negative: `-9`. The student computed `(-3)^2`.
2. Second error: `4 - 7 = 3`. The student subtracted the smaller number from the larger and dropped the sign. `4 - 7 = 4 + (-7)`: different signs, `7 - 4 = 3`, the larger magnitude is negative: `-3`.
3. The step `2 × 3 = 6` is correct arithmetic on a wrong input. With the repaired input: `2 × (-3) = -6`.
4. Repaired last step: `-9 - (-6) = -9 + 6`. Different signs, `9 - 6 = 3`, the larger magnitude is negative: `-3`.
5. The correct value is `-3`. The student's answer, `3`, has the right magnitude and the wrong sign: two sign errors do not cancel in general, and here they happened to leave the size intact. A sign prediction made before calculating would have caught it: the first term, the negative of a square, is negative; the product `2 × (4 - 7)` is negative, so subtracting it adds a positive amount smaller than 9; the result must be negative.
6. How to notice in future: say the expression aloud by meaning. "The negative of three squared, minus two times the quantity four minus seven." The words "the negative of" and "the quantity" mark the two places where the student went wrong.

**Problem 4 (explain aloud).** Explain to a colleague who knows C why `-7 // 3` is `-3` in Python and not `-2`, and what `-7 % 3` is. Speak for about thirty seconds.

*Model answer.* "Python's double slash takes the floor of the exact quotient: the greatest integer less than or equal to it. Negative seven over three lies between negative three and negative two, because negative nine is less than negative seven and negative seven is less than negative six. The greatest integer at or below it is negative three. C truncates toward zero and gives negative two. The remainder is defined so that dividend equals divisor times quotient plus remainder. With quotient negative three: negative seven minus three times negative three is negative seven plus nine, which is two. So negative seven mod three is two in Python, and negative one in C. Python's choice keeps the remainder between zero and the divisor minus one for every positive divisor, which is what you want for wrapping an index round a cycle."

What makes this answer complete: it defines floor, it shows where the quotient lies without a decimal expansion, it states the identity that defines the remainder, it gives the other convention's result, and it gives a reason for the design.

**Problem 5 (coding).** Write a function `sign(x)` that returns `-1` for a negative integer, `0` for zero and `1` for a positive integer. Use it to check that every integer `x` from `-10` to `10` equals `sign(x) × |x|`. Compare with NumPy's `np.sign`.

*Solution.* A **function definition** gives a name to a piece of code so that it can be run with different inputs.

<!-- run:003-20 -->
```python
import numpy as np


def sign(x):
    if x < 0:
        return -1
    if x == 0:
        return 0
    return 1


print(sign(-7), sign(0), sign(4))
failures = 0
for x in range(-10, 11):
    if x != sign(x) * abs(x):
        failures = failures + 1
print("failures:", failures)
print(np.sign(np.array([-7, 0, 4])))
```
<!-- out:003-20 -->
```text
-1 0 1
failures: 0
[-1  0  1]
```

1. `def sign(x):` starts the definition. `sign` is the function's name; `x` is its **parameter**, the name that the input has inside the function. The indented lines are the function's body.
2. `if x < 0: return -1`. `return` ends the function and hands back a value. If the input is negative, the function ends here with `-1`.
3. `if x == 0: return 0`. Reached only if the input was not negative. `==` tests equality.
4. `return 1`. Reached only if the input was neither negative nor zero, so it is positive.
5. `print(sign(-7), sign(0), sign(4))` **calls** the function three times. Each call runs the body with `x` set to the value in the parentheses. Output: `-1 0 1`.
6. The loop tests the identity "a number equals its sign times its magnitude" for 21 integers. Zero failures. This identity is the precise form of the sentence "a signed number is a direction and a magnitude".
7. `np.sign` does the same for every item of an array at once, and its output matches.

**Problem 6 (connects to machine learning).** A weight starts at `10`. The learning rate is `2`. Three training steps produce the gradients `-3`, then `4`, then `-1`. Each step applies *new weight = old weight − learning rate × gradient*. Find the weight after each step, the net change of the weight, and the total distance it moved. (Whole numbers keep the signs visible; a suitable learning rate depends on the loss and its scale.)

*Solution.*

1. Step 1: `10 - 2 × (-3)`. Multiply first: `2 × (-3) = -6`. Then `10 - (-6) = 10 + 6 = 16`. The gradient was negative, so the weight rose.
2. Step 2: `16 - 2 × 4`. Multiply first: `2 × 4 = 8`. Then `16 - 8 = 8`. The gradient was positive, so the weight fell.
3. Step 3: `8 - 2 × (-1)`. Multiply first: `2 × (-1) = -2`. Then `8 - (-2) = 8 + 2 = 10`.
4. The weights after the steps are `16`, `8`, `10`.
5. The signed changes are `+6`, `-8`, `+2`. Net change: `6 + (-8) + 2 = -2 + 2 = 0`. Check: final minus initial is `10 - 10 = 0`.
6. Total distance: `|6| + |-8| + |2| = 6 + 8 + 2 = 16`.
7. Reading: the weight ended where it began, after moving sixteen units. The updates reversed direction and returned to the starting weight. No loss function or minimum was supplied, so these numbers do not establish that a step passed a minimum (overshot), or that the learning rate was too large.

<!-- run:003-21 -->
```python
weight = 10
learning_rate = 2
gradients = [-3, 4, -1]
net = 0
distance = 0
for g in gradients:
    change = -learning_rate * g
    weight = weight + change
    net = net + change
    distance = distance + abs(change)
    print("gradient", g, "| change", change, "| weight", weight)
print("net change:", net, "| total distance:", distance)
```
<!-- out:003-21 -->
```text
gradient -3 | change 6 | weight 16
gradient 4 | change -8 | weight 8
gradient -1 | change 2 | weight 10
net change: 0 | total distance: 16
```

The line `change = -learning_rate * g` computes the signed change: the negative of the learning rate, times the gradient. The grouping does not affect the value here: `(-2) × g` and `-(2 × g)` are equal for every `g`, by the sign rules for products. The printed weights and totals match the hand solution.

**Problem 7 (proof, hard).** Using only the laws from this lesson, show that `(-1) × a = -a` for every number `a`. That is: multiplying by negative one gives the additive inverse. Then use it to show that `-(a - b) = b - a`.

*Solution.* *To show:* `(-1) × a` is the additive inverse of `a`, which means `a + (-1) × a = 0`. *What may be used:* `1 × a = a` (one is the multiplicative identity), the distributive law, `1 + (-1) = 0`, `0 × a = 0`, and the fact that a number has only one additive inverse.

1. Write `a` as `1 × a`. Then `a + (-1) × a = 1 × a + (-1) × a`. (Multiplicative identity.)
2. Factor out `a`: `1 × a + (-1) × a = (1 + (-1)) × a`. (Distributive law, read from right to left, together with the commutative law of multiplication.)
3. `1 + (-1) = 0`. (Additive inverse.) So the expression is `0 × a`.
4. `0 × a = 0`. (Zero times any number is zero.)
5. So `a + (-1) × a = 0`: the number `(-1) × a` cancels `a`.
6. The additive inverse of `a` is unique and is written `-a`. Therefore `(-1) × a = -a`.

Second part. *To show:* `-(a - b) = b - a`.

1. `-(a - b) = (-1) × (a - b)`. (The first part, applied to the number `a - b`.)
2. `a - b = a + (-b)`. (Subtraction adds the inverse.) So the expression is `(-1) × (a + (-b))`.
3. Distribute: `(-1) × a + (-1) × (-b)`. (Distributive law.)
4. `(-1) × a = -a`. (First part.) `(-1) × (-b) = b`. (First part again: the additive inverse of `-b` is `b`.)
5. So the expression is `-a + b`.
6. Reorder: `b + (-a)`. (Commutative law of addition.) That is `b - a`.

Check with numbers: `a = 8`, `b = 11`. `-(8 - 11) = -(-3) = 3`, and `11 - 8 = 3`. This is the fact behind "reversing a subtraction flips the sign", used in the absolute value section.

**Problem 8 (floor division, hard).** (a) Find the quotient and remainder that Python gives for `-23` divided by `5`, by hand. (b) Explain why `-(-23 // 5)` is the number of boxes of size 5 needed to hold 23 items. (c) A clock counts seconds from a reference midnight, and one day has 86400 seconds. What time of day is it at second `-1`, one second before the reference?

*Solution.*

(a)

1. Multiples of 5 around `-23`: `-25` and `-20`. So `5 × (-5) < -23 < 5 × (-4)`.
2. Dividing by the positive number 5 keeps the order: `-5 < -23/5 < -4`.
3. The floor is `-5`. So `-23 // 5 = -5`.
4. Remainder: `-23 - 5 × (-5) = -23 - (-25) = -23 + 25 = 2`. So `-23 % 5 = 2`.
5. Check: `0 ≤ 2 < 5`, and `5 × (-5) + 2 = -25 + 2 = -23`.

(b)

1. Four full boxes hold `5 × 4 = 20` items and leave 3. A fifth box is needed. The answer should be `5`.
2. `-23 // 5 = -5`, from part (a). Negating gives `-(-5) = 5`. It matches.
3. Why it works: the floor of the negative quotient moves left, away from zero, to `-5`. Negating turns "moved away from zero on the negative side" into "moved up on the positive side". So the result is the exact quotient `23/5` moved *up* to the next integer, which is the count of boxes that holds everything. (The name for "the least integer greater than or equal to" is the **ceiling**.) If 5 divides the number exactly, nothing moves and the trick returns the exact quotient.

(c)

1. The time of day is the remainder on division by 86400: `-1 % 86400`.
2. Multiples of 86400 around `-1`: `-86400` and `0`. So `86400 × (-1) < -1 < 86400 × 0`, the exact quotient is between `-1` and `0`, and the floor is `-1`.
3. Remainder: `-1 - 86400 × (-1) = -1 + 86400 = 86399`.
4. Convert seconds to clock units. One minute has 60 seconds; one hour has 60 minutes, so it has `60 × 60 = 3600` seconds. The exercise's day has 24 hours, giving `24 × 3600 = 86400` seconds. These unit conversions are listed in [NIST's Table 6](https://www.nist.gov/pml/special-publication-811/nist-guide-si-chapter-5-units-outside-si) (opened 2026-12-09).
5. Split second 86399 into complete hours and leftover seconds: `86399 = 3600 × 23 + 3599`. There are 23 complete hours and 3599 seconds left. Split the leftover seconds into minutes: `3599 = 60 × 59 + 59`. There are 59 complete minutes and 59 seconds left.
6. Write the result as `hours:minutes:seconds` on a 24-hour clock, whose hours run from `00` at midnight through `23`. Thus `23:59:59` means 23 hours, 59 minutes and 59 seconds after midnight: the last second before the next midnight.
7. With truncating division the remainder would be `-1`, which is not a time of day.

<!-- run:003-22 -->
```python
print(-23 // 5, -23 % 5)
print(-(-23 // 5))
print(-1 % 86400)
print(divmod(86399, 3600))
print(divmod(3599, 60))
```
<!-- out:003-22 -->
```text
-5 2
5
86399
(23, 3599)
(59, 59)
```

The five lines reproduce parts (a), (b) and (c): quotient `-5` and remainder `2`; five boxes; second `86399`; 23 hours with 3599 seconds left; 59 minutes and 59 seconds.

## Notebook

The companion notebook is [`pq003_signed_numbers_and_order.ipynb`](../../../notebooks/prereq_steps/pq003_signed_numbers_and_order.ipynb) (its source of truth is the paired file `pq003_signed_numbers_and_order.py` in the same folder). It follows this lesson's order. Each code cell is preceded by what the cell does, a "Say it aloud" line and a "Predict first" prompt, and followed by "What to notice". Editable inputs are marked `# <- edit me`: the three points on the number line, the list of sums drawn as arrows, the two numbers of a subtraction, the size of the sign table, the two points of a distance, the dividend and divisor of a floor division, the sensor's start and list of changes, and the final updates list. Their figures redraw from those inputs within the stated edit ranges. You can also edit the start and move of the printed walk, the first factor of the printed product pattern, the prediction and measurement arrays, and the expressions whose values and last-operation names Python prints. The two full trees printed below them and the four drawn expression trees use fixed examples. The notebook ends with five "Try it" exercises, each with an answer cell that runs. Open it from the repository root with `.venv/bin/jupyter lab notebooks/prereq_steps/pq003_signed_numbers_and_order.ipynb`.

## Sources

The original source checks are recorded in `runs/prereq_steps_20261208/003_sources_checked.md`; the first repair records its checks in `runs/prereq_steps_20261208/neon_review/003_disposition.md`. Fresh checks for the second repair, with supporting quotations, are recorded in `runs/prereq_steps_20261208/second_pass/003_disposition.md`. These records use the job date 2026-12-08.

The third repair's calculations and fresh source checks are recorded in its disposition (local/historical artifact omitted), dated 2026-12-09. The check made after that repair is resolved in the Neon check disposition (local/historical artifact omitted), also dated 2026-12-09. Earlier access dates remain historical records.

**Primary sources**

1. Python Software Foundation, *The Python Language Reference* (Python 3.13), "Expressions": sections 6.5 "The power operator", 6.6 "Unary arithmetic and bitwise operations", 6.7 "Binary arithmetic operations", 6.9 "Binary bitwise operations", 6.10.1 "Value comparisons" and 6.17 "Operator precedence". <https://docs.python.org/3.13/reference/expressions.html>. Accessed 2026-12-08. Supports: `-1**2` is `-1` and `2**-1` is `0.5`; the precedence table and left-to-right grouping with the exception of `**`; `//` is "mathematical division with the 'floor' function applied"; the identity `x == (x//y)*y + (x%y)`; the remainder has the sign of the second operand; `^` is bitwise exclusive or; strings compare character by character. Used in the steps for "Extending the number line", "Operation order" and "Floor division with negatives".
2. Python Software Foundation, *The Python Standard Library* (Python 3.13), "Built-in Types", numeric types. <https://docs.python.org/3.13/library/stdtypes.html>. Accessed 2026-12-08. Supports: the result of `//` "is always rounded towards minus infinity"; conversion from a floating-point number to `int` truncates. Used in "Floor division with negatives" and in the investigation.
3. Python Software Foundation, *The Python Standard Library* (Python 3.13), "Built-in Functions": `abs`, `divmod`. <https://docs.python.org/3.13/library/functions.html>. Accessed 2026-12-08. Used in "Absolute value and distance" and "Floor division with negatives".
4. Python Software Foundation, *The Python Standard Library* (Python 3.13), "math": `math.floor`, `math.trunc`, `math.fmod`. <https://docs.python.org/3.13/library/math.html>. Accessed 2026-12-08. Supports: `floor` is "the largest integer less than or equal to x"; `trunc` "rounds toward 0"; `fmod` gives a result with the sign of its first argument where `%` gives the sign of the second. Used in "Floor division with negatives".
5. Python Software Foundation, *The Python Language Reference* (Python 3.13), "Simple statements", augmented assignment. <https://docs.python.org/3.13/reference/simple_stmts.html>. Accessed 2026-12-08. Supports: `x += 1` can be rewritten as `x = x + 1` "to achieve a similar, but not exactly equal effect", and `-=` is one of the augmented operators. Used in the common mistake of "Addition as movement".
6. Python Software Foundation, *The Python Standard Library* (Python 3.13), "ast: Abstract Syntax Trees". <https://docs.python.org/3.13/library/ast.html>. Accessed 2026-12-08. Supports: `ast.parse`, `ast.dump`, and the node types `BinOp`, `UnaryOp` and `Constant`. Used in "Operation order".
7. NumPy Developers, *NumPy v2.5 Manual*: `numpy.absolute` (<https://numpy.org/doc/stable/reference/generated/numpy.absolute.html>), `numpy.sign` (<https://numpy.org/doc/stable/reference/generated/numpy.sign.html>), `numpy.floor_divide` (<https://numpy.org/doc/stable/reference/generated/numpy.floor_divide.html>), `numpy.remainder` (<https://numpy.org/doc/stable/reference/generated/numpy.remainder.html>) and `numpy.fmod` (<https://numpy.org/doc/stable/reference/generated/numpy.fmod.html>). Accessed 2026-12-08. Supports: `np.abs` is a shorthand for `numpy.absolute`; `numpy.remainder` is "equivalent to the Python modulus operator" and has the sign of the divisor; `numpy.fmod` has the sign of the dividend. Used in "Absolute value and distance", "Floor division with negatives" and Problem 5.
8. Guido van Rossum, "Why Python's Integer Division Floors", *The History of Python* (blog), 24 August 2010. <https://python-history.blogspot.com/2010/08/why-pythons-integer-division-floors.html>. Accessed 2026-12-08. Supports: Python's integer division "returns the floor of the result instead of truncating towards zero like C", and the time-of-day example behind Problem 8(c). Used in "Floor division with negatives".
9. Ashish Vaswani and seven co-authors, "Attention Is All You Need", arXiv:1706.03762 (submitted 12 June 2017; version 7). <https://arxiv.org/abs/1706.03762>, full text at <https://arxiv.org/html/1706.03762v7>. Accessed 2026-12-08. Supports: "we employ h = 8 parallel attention layers ... d_k = d_v = d_model/h = 64" (section 3.2.2) and the learning-rate formula with the exponent −0.5 (section 5.3). Used in the researcher notes of "Operation order" and "Floor division with negatives".
10. Lynn Marecek, MaryAnne Anthony-Smith and Andrea Honeycutt Mathis, *Prealgebra 2e*, OpenStax, 2020, section 3.1 "Introduction to Integers". <https://openstax.org/books/prealgebra-2e/pages/3-1-introduction-to-integers>. Accessed 2026-12-08. Supports the standard definitions used here: the absolute value of a number is "its distance from 0 on the number line", and the opposite of a number is at the same distance from zero on the other side. Used in "Extending the number line" and "Absolute value and distance".

11. PyTorch Contributors, *PyTorch 2.14 documentation*, "Type Info". <https://docs.pytorch.org/docs/2.14/type_info.html>. Opened 2026-12-08 for this repair. Defines `finfo.min`, `tiny`/`smallest_normal`, and the subnormal values below the normal range. Used in the researcher note for "Extending the number line"; supporting quotation and measured values are recorded in `runs/prereq_steps_20261208/neon_review/003_disposition.md`.

12. Python Software Foundation, *The Python Language Reference* (Python 3.13), "Lexical analysis", section 2.1.8 "Indentation". <https://docs.python.org/3.13/reference/lexical_analysis.html#indentation>. Accessed for this repair; job date 2026-12-08. Defines how indentation groups statements without requiring four spaces per level. Used in the explanation of `003-01`.

13. National Institute of Standards and Technology, *Guide to the SI*, chapter 5, Table 6. <https://www.nist.gov/pml/special-publication-811/nist-guide-si-chapter-5-units-outside-si>. Opened 2026-12-09. Lists "1 min = 60 s" and "1 h = 60 min = 3600 s". Used for the clock conversions in Problem 8(c).

14. NumPy Developers, *NumPy v2.5 Manual*, "Data types", numerical data types. <https://numpy.org/doc/stable/user/basics.types.html>. Opened 2026-12-09. Defines bitsize as the number of bits used to represent one value in memory. Used in the 32-bit-float gloss in "Extending the number line".

15. Python Software Foundation, *Python 3.13 Tutorial*, "Floating-Point Arithmetic: Issues and Limitations". <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Opened 2026-12-09. Explains finite binary representations and rounded display. Used in the float gloss in "Extending the number line".

**Secondary sources to expand with**

- *Prealgebra 2e* (OpenStax, same link as item 10), the rest of chapter 3: many more graded exercises on adding, subtracting, multiplying and dividing integers, with counters as a second physical model beside the number line.
- Wikipedia, "Modulo". <https://en.wikipedia.org/wiki/Modulo>. Accessed 2026-12-08. Adds a table of which programming languages use the truncated convention and which the floored one; it lists C's `%` as truncated and Python's `%` as floored. Useful before porting code between languages.
- Wikipedia, "Triangle inequality". <https://en.wikipedia.org/wiki/Triangle_inequality>. Accessed 2026-12-08. Gives the name and the statement `|u + v| ≤ |u| + |v|` for real numbers, used in the worked example's steps, and its generalisation to vectors, which later lessons need.
- This repository's [Math 1A](../../../tutorial/00_math_foundations_1a_arithmetic.md#negative), units A.8 to A.11: the same four topics in the main tutorial, each with a runnable unit and two exercises.

**Unverified**

- Nothing in this lesson's added text rests on an unopened source. Two statements about the C language (that its integer division truncates and that its `%` can return a negative remainder) rest on items 8 and on the Wikipedia table, not on the C standard itself, which was not opened.
