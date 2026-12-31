# Numbers and place value

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each content section is now followed by a "Step by step" part that slows the section down: how to say each line aloud, how to think about it, the arithmetic by hand with one operation per step, the same thing in Python line by line, a picture, the usual mistake, and where a researcher meets the idea. Every block marked `run:` is a complete program, and the block marked `out:` under it is what that program printed when it was run for this lesson. Write your prediction on paper before you run a snippet.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

The Python used here was introduced in the step-by-step layer of [lesson 001](001_learning_and_running_python.md): `print`, strings in quotation marks, names and assignment with `=`, the test `==`, `for` loops with `range`, `if`, and `try`/`except` to show an error message. Anything new is explained where it first appears.

Numbers can count separate things or measure a quantity. Before using algebra or model training formulas, you need to understand how a written number encodes a quantity and what the basic operations do to it.

## Prerequisites

[Lesson 001](001_learning_and_running_python.md). You should be able to run a Python calculation and distinguish a quantity from its written representation.

## Learning goals

Decompose a whole number by place value, interpret addition and multiplication, understand division as equal grouping, use quotient and remainder, and estimate an answer before calculating it exactly.

## Digits and numbers

A **digit** is one of the symbols `0, 1, 2, 3, 4, 5, 6, 7, 8, 9` in our base ten notation. A **number** is the quantity represented. The number fifteen can be written `15`, described as fifteen, or shown as fifteen marks. Those representations refer to the same quantity.

In `347`, the `7` counts ones, the `4` counts groups of ten, and the `3` counts groups of one hundred. Therefore:

```text
347 = 3 × 100 + 4 × 10 + 7 × 1
```

Each position to the left is worth ten times the position before it. Zero records an empty place. In `307`, there are three hundreds, zero tens, and seven ones. Removing the zero would produce `37`, a different quantity. A leading zero in ordinary written whole number notation does not add value, but the internal zero in `307` preserves the places.

We use **natural numbers** for counting: `0, 1, 2, 3, ...` in this course. Some books start the natural numbers at one; definitions should always be checked. A **positive integer** is a whole number greater than zero. We will add negative integers in the next lesson.

### Step by step: digits, places and the number they name

The section above has four ideas: a digit is a symbol and a number is a quantity; the position of a digit decides what it counts; zero keeps a place open; and the words "natural number" and "positive integer" have agreed meanings in this course.

#### Idea 1: a digit is a symbol; a number is a quantity

**Say it aloud.** `15` — digit by digit: "one, five". As a number: "fifteen". The two readings name different things: "one, five" names the two symbols; "fifteen" names the quantity. `347` — "three, four, seven" (digits) and "three hundred forty-seven" (number). How not to say it: reading `347` as "three, four, seven" when you mean the quantity hides the place values, and it is how `307` and `37` get confused.

**How to think about it.**

1. *What kind of object is it?* A digit is a written symbol, one of ten. A number is a quantity. A numeral such as `347` is a string of digits that names a number.
2. *How many numbers can one digit name?* Ten: zero to nine. Every larger number needs more than one digit, so the digits must take turns meaning different things. Position does that.
3. *What stays the same when the representation changes?* The quantity. `15`, "fifteen" and fifteen tally marks are three representations of one number.
4. *What is it not saying?* A string of digits is not always a quantity. A telephone number or a record ID is made of digits, but adding two of them means nothing.

#### Idea 2: the position of a digit decides what it counts

**Say it aloud.** `347 = 3 × 100 + 4 × 10 + 7 × 1` — symbol by symbol: "three hundred forty-seven equals three times one hundred, plus four times ten, plus seven times one". By meaning: "three hundred forty-seven is three hundreds, four tens and seven ones". The places have names: reading from the right, the ones place, the tens place, the hundreds place, the thousands place.

**How to think about it.**

1. *What does each digit count?* The right-hand digit counts ones. The next digit to the left counts tens. The next counts hundreds.
2. *What is the rule from one place to the next?* Each place is worth ten times the place on its right: ten ones make one ten; ten tens make one hundred; ten hundreds make one thousand.
3. *What is fixed and what varies?* The place values 1, 10, 100, 1000 are fixed by the notation. The digits vary from number to number.
4. *What is the smallest example?* `10`: one ten and zero ones. It is the first number that needs two digits.
5. *What would break it?* Losing a digit's position: dropping a zero, or lining up columns wrongly.

**By hand, every step.** Find the value of the numeral `347` from its digits.

1. Write the digits with their places, right to left: 7 is in the ones place, 4 in the tens place, 3 in the hundreds place. (Definition of place value.)
2. Hundreds: `3 × 100 = 100 + 100 + 100 = 300`. (Three groups of one hundred.)
3. Tens: `4 × 10 = 10 + 10 + 10 + 10 = 40`. (Four groups of ten.)
4. Ones: `7 × 1 = 7`. (Seven groups of one.)
5. Add the first two contributions: `300 + 40 = 340`.
6. Add the third: `340 + 7 = 347`.

Check by a different route (build the number left to right, multiplying by ten at each step): start with the first digit, 3. Multiply by ten and add the next digit: `3 × 10 + 4 = 34`. Multiply by ten and add the next digit: `34 × 10 + 7 = 347`. The same number appears. This second route shows the rule "each place is worth ten times the place on its right" at work: every time a new digit arrives on the right, everything already there moves one place to the left and becomes ten times larger.

**In Python, line by line.** The first snippet evaluates three place-value sums from the text. The second takes a numeral apart digit by digit.

<!-- run:002-01 -->
```python
print(3 * 100 + 4 * 10 + 7 * 1)
print(3 * 100 + 0 * 10 + 7 * 1)
print(3 * 10 + 7 * 1)
```

<!-- out:002-01 -->
```text
347
307
37
```

- Line 1: three hundreds, four tens, seven ones. Python multiplies first, then adds: `300 + 40 + 7`.
- Line 2: three hundreds, zero tens, seven ones: `300 + 0 + 7`.
- Line 3: three tens and seven ones. The digit 3 is the same symbol as in line 2, but it now stands in the tens place and contributes 30, not 300.

<!-- run:002-02 -->
```python
numeral = "9045"

place_value = 1
total = 0
for digit_character in reversed(numeral):
    digit = int(digit_character)
    contribution = digit * place_value
    print("digit", digit, "in the place worth", place_value, "contributes", contribution)
    total = total + contribution
    place_value = place_value * 10

print("sum of the contributions:", total)
print("equal to the number Python reads from the numeral:", total == int(numeral))

left_to_right = 0
for digit_character in numeral:
    left_to_right = left_to_right * 10 + int(digit_character)
    print("after reading", digit_character, "the value so far is", left_to_right)
```

<!-- out:002-02 -->
```text
digit 5 in the place worth 1 contributes 5
digit 4 in the place worth 10 contributes 40
digit 0 in the place worth 100 contributes 0
digit 9 in the place worth 1000 contributes 9000
sum of the contributions: 9045
equal to the number Python reads from the numeral: True
after reading 9 the value so far is 9
after reading 0 the value so far is 90
after reading 4 the value so far is 904
after reading 5 the value so far is 9045
```

- Line 1 stores the numeral as a string: four characters, not yet a number.
- Line 3: `place_value` starts at 1, the value of the ones place.
- Line 4: `total` starts at 0.
- Line 5: `reversed(numeral)` hands out the characters from right to left: `5`, `4`, `0`, `9`. The loop runs once per character.
- Line 6: `int(...)` converts one character, such as `"5"`, into the number 5. Say: "digit is assigned the integer value of the digit character".
- Line 7: the digit times the value of its place.
- Line 9 adds the contribution to the running total.
- Line 10 multiplies the place value by ten, ready for the next digit to the left. This line is the rule "each place is worth ten times the place on its right".
- Lines 12 and 13 display the total and test that it equals `int("9045")`, the number Python itself reads from the numeral.
- Lines 15 to 18 are the check route from the hand calculation: read the digits from left to right; at each digit, multiply what you have by ten and add the digit.

Read the output: the digit 0 contributes 0, but it still used up a turn of the loop, so the 9 was multiplied by 1000 and not by 100. That is what "zero records an empty place" means in a program.

**Picture.**

![The number 347 drawn with blocks: three large squares of one hundred small squares each, four striped rods of ten small squares each, and seven single small squares, with the contributions 300, 40 and 7 written underneath.](../../figures/002_place_value.png)

**Moving picture.** [Numbers, carries and regrouping](../../viz/pages/002_place_value_and_carry.html) See 347 as hundreds, tens and ones. Watch 28 + 17 and 276 + 548 carry, then open a ten for 52 − 28. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, two number sliders and a button to trade the sum, 2 questions to answer before you look, and a Python program that prints the same numbers. First draw 347 in blocks and calculate 28 + 17 and 52 − 28 by hand.

Look first at the three kinds of block. A large square holds one hundred small squares; a striped rod holds ten; a single small square is one. Then count the blocks: three large squares, four rods, seven singles. Those three counts are the three digits of `347`, in order. There are no axes: only the kind and the number of blocks matter. Conclude that a digit is a count of blocks, and the place of the digit says which kind of block is counted. The stripes on the rods and the grid on the squares distinguish the kinds without colour.

#### Idea 3: zero keeps a place open

**Say it aloud.** `307` — "three hundred seven": three hundreds, zero tens, seven ones. `37` — "thirty-seven": three tens, seven ones. `0307` on paper — "three hundred seven"; the leading zero says "zero thousands" and adds nothing.

**How to think about it.**

1. *What does the zero count?* Zero tens. It is a count like any other digit; the count is none.
2. *Why write a count of none?* Because without it the 3 would slide into the tens place. The zero holds the 3 in the hundreds place.
3. *Which zeros may be dropped?* A **leading zero** has no nonzero digit to its left. In `00307`, both initial zeros are leading zeros; dropping them leaves `307` with the same value. For zero itself, keep one digit `0`: an empty numeral names no number. A zero with a nonzero digit somewhere to its left cannot be dropped.

**Common mistake.** Treating digits as text and numbers as the same thing. In Python the difference is visible, and it produces real surprises.

The last part uses `compile(code_text, label, "exec")`. It checks the syntax (the rules for writing Python) and prepares the text as a program without running it. The first input is the code text; the second, `"typed_line"`, is a label for error reports, not a file that is opened. The third, `"exec"`, selects program statements rather than a single expression. Writing `print(0307)` directly inside `try` would prevent Python from reading the whole program, before that `try` could run. Keeping it in a string lets the running `try` catch the error from `compile`. In `except SyntaxError as e`, `e` names the error; `e.msg` reads its message text.

<!-- run:002-03 -->
```python
print("3" + "7")
print(3 + 7)
print(int("3" + "0" + "7"))
print(int("0307"))

try:
    compile("print(0307)", "typed_line", "exec")
except SyntaxError as e:
    print(type(e).__name__ + ":", e.msg)
```

<!-- out:002-03 -->
```text
37
10
307
307
SyntaxError: leading zeros in decimal integer literals are not permitted; use an 0o prefix for octal integers
```

- Line 1: `+` between two strings joins them end to end. The result is the two-character string `37`. No arithmetic happened.
- Line 2: `+` between two numbers adds them: 10.
- Line 3: joining the three characters gives the string `307`, and `int` reads it as the number three hundred seven.
- Line 4: `int` accepts a string with a leading zero and reads the same number, 307.
- Lines 6 to 9: a number typed directly into a program with a leading zero, `0307`, is refused. The message says that leading zeros are not permitted in decimal integer literals. (A **literal** is a value written out in the program text.)

How to notice the first mistake: the result of line 1 is 37 where the sum of 3 and 7 should be 10; whenever digits arrive as text (from a file, from a person typing), convert them with `int` before calculating. The repair for the last one: write `307`, or keep the value as the string `"0307"` if the leading zero is part of an identifier.

#### Idea 4: natural numbers and positive integers

**Say it aloud.** "The natural numbers: zero, one, two, three, and so on." "A positive integer: a whole number greater than zero." The three dots `...` are read "and so on".

**How to think about it.**

1. *What kind of object is "the natural numbers"?* A collection of numbers, not one number.
2. *Does it include zero?* In this course, yes. Some books start at one. When you read a paper or a book, find its definition before you rely on the word.
3. *What is the difference from "positive integer"?* Zero is a natural number here, and zero is not positive. So "positive integers" are 1, 2, 3, and so on. **Nonnegative** means zero or greater. Thus the whole-number counts in this lesson are nonnegative.

**Why a researcher cares.** Whether counting starts at zero or at one is a daily source of errors in research code. Python numbers the positions in a list from zero, while papers usually number from one; the notation reference of this course states the same warning ("In Python, a list usually uses indices 0 through `n-1`; translate the indexing convention explicitly", in [NOTATION.md](../../references/NOTATION.md)). The digits-as-text mistake also returns in real work: the names of saved model files contain step numbers as text, and text does not behave like numbers (the next section shows what happens when it is compared). The slower route through place value is unit A.2 of [Math Foundations 1A](../../../tutorial/00_math_foundations_1a_arithmetic.md).

## Comparing quantities

`a < b` means a is less than b; `a > b` means a is greater than b. A number line puts smaller numbers to the left and larger numbers to the right. Zero is the starting point for nonnegative counts.

To compare two whole numbers, first compare the number of digits after ignoring leading zeros. A three digit positive whole number is larger than any two digit positive whole number. If the digit counts match, compare from the leftmost place where they differ. Thus `347 < 352`: the hundreds match, but four tens is less than five tens.

### Step by step: which of two whole numbers is larger

**A correction to the text above.** The instruction to "compare from the leftmost place where they differ" needs an ending for equal numbers. If the digit counts match and every corresponding digit matches, there is no differing place: the two numbers are equal. Neither is less than or greater than the other.

**Say it aloud.** `a < b` — symbol by symbol: "a is less than b". By meaning: "a is to the left of b on the number line". `a > b` — "a is greater than b": "a is to the right of b". `347 < 352` — "three hundred forty-seven is less than three hundred fifty-two". The sign opens toward the larger number and points at the smaller one. How not to say it: do not name the sign by its shape ("the arrow points left") and stop there; say which number is less. And `<` is not "less than or equal to": `5 < 5` is false.

**How to think about it.**

1. *What kind of object is `347 < 352`?* A statement, like an equation: it is true or false. It is not a number.
2. *What are its inputs?* Two numbers of the same kind (two counts of the same thing).
3. *How do I decide?* First by length: with leading zeros removed, the numeral with more digits names the larger number. If the lengths are equal, find the leftmost place where the digits differ; the numeral with the larger digit there names the larger number. If all corresponding digits match, stop with equality.
4. *Why the leftmost place?* Because one unit of a place is worth more than everything that the places to its right can hold together. The largest that the tens and ones can show is 99, which is less than one hundred.
5. *What would break it?* Leading zeros (they make a numeral longer without making the number larger), and comparing numerals as text.
6. *What is the smallest example?* `0 < 1`.

**By hand, every step.** Compare 347 and 352.

1. Count the digits of each: 347 has three; 352 has three. The counts are equal, so length does not decide. (Rule: more digits means larger, for whole numbers without leading zeros.)
2. Compare the hundreds digits: 3 and 3. They are equal; move one place to the right.
3. Compare the tens digits: 4 and 5. They differ, and 4 is less than 5.
4. Stop here. The ones digits (7 and 2) are not looked at. (Rule: the leftmost differing place decides.)
5. Conclusion: `347 < 352`.

Check by a different route (subtraction): `352 - 347`: from 347 count on to 350 (three steps), then to 352 (two more); five steps. A positive number of steps to the right from 347 reaches 352, so 347 is the smaller.

Why step 4 is allowed, with these numbers: 347 is at most 349 (the largest number that starts with 34), and 352 is at least 350 (the smallest that starts with 35), and 349 is less than 350. The ones digits cannot reverse the decision.

A second case, with different lengths: compare 98 and 102. 98 has two digits and 102 has three, so `98 < 102`. Check: the largest two-digit number is 99, and the smallest three-digit number is 100.

A third case, with equal numbers: compare 347 and 347. Both have three digits. The hundreds match (`3 = 3`), then the tens (`4 = 4`), then the ones (`7 = 7`). No places remain. Each numeral has the same place-value contributions, so `347 = 347`. Both `347 < 347` and `347 > 347` are false.

**In Python, line by line.**

<!-- run:002-04 -->
```python
print(347 < 352)
print(347 > 352)
print(5 < 5)

first = "347"
second = "352"
print("digit counts:", len(first), len(second))
for position in range(len(first)):
    print("position", position, "digits", first[position], second[position])
    if first[position] != second[position]:
        print("first difference at position", position)
        print("smaller digit there:", min(first[position], second[position]))
        break
```

<!-- out:002-04 -->
```text
True
False
False
digit counts: 3 3
position 0 digits 3 3
position 1 digits 4 5
first difference at position 1
smaller digit there: 4
```

- Lines 1 to 3: a comparison between numbers produces `True` or `False`. `5 < 5` is `False`: a number is not less than itself.
- Lines 5 and 6 store the two numerals as strings so that the program can look at single digits.
- Line 7: `len(...)` counts the characters of a string. Both have 3.
- Line 8: `range(len(first))` produces the positions 0, 1, 2. Python numbers positions from zero, starting at the left: position 0 is the hundreds digit here.
- Line 9: `first[position]` picks the character at that position. Say: "first at position".
- Line 10: `!=` tests "is not equal to".
- Line 12: `min` of two single digit characters gives the smaller digit.
- Line 13: `break` leaves the loop at once. The ones digits are never compared, as in step 4 of the hand calculation.

**Picture.**

![A number line from 344 to 355 with a circle at 347 and a square at 352 and a double arrow between them labelled 5 steps apart.](../../figures/002_compare.png)

Look first at the two markers: the circle is 347 and the square is 352. The axis is the whole numbers, increasing to the right. The circle is to the left of the square, and that is the whole meaning of `347 < 352`. The double arrow shows how far apart they are: five steps. Conclude that "less than" is "further left", and that the comparison says nothing about how much less until you subtract.

In Step 5 of the [companion notebook](../../../notebooks/prereq_steps/pq002_numbers_and_place_value.ipynb), also compare 347 with 347. The circle and square share one position, with the circle drawn around the square so both remain visible. Both labels point there. The title states equality: neither number is smaller, and their difference is zero.

**Common mistake.** Comparing numerals as text. Python compares strings character by character from the left and never counts the digits first.

A **list** is an ordered collection. Write its entries between square brackets, separated by commas: `[1000, 200, 30]` holds three numbers in that order. `sorted` returns a new list with its entries in increasing order.

<!-- run:002-05 -->
```python
print(98 < 102)
print("98" < "102")
print(sorted([1000, 200, 30]))
print(sorted(["step_1000", "step_200", "step_30"]))
print(int("98") < int("102"))
```

<!-- out:002-05 -->
```text
True
False
[30, 200, 1000]
['step_1000', 'step_200', 'step_30']
True
```

- Line 1: as numbers, 98 is less than 102: `True`.
- Line 2: as strings, Python compares the first characters, `9` and `1`. The character `9` comes after `1`, so the string `"98"` is counted as greater, and the result is `False`.
- Line 3: `sorted` puts a list in increasing order. With numbers the order is right.
- Line 4: with strings the order is by characters: `step_1000` comes before `step_200` because `1` comes before `2`.
- Line 5: the repair. Convert to numbers with `int` first, then compare.

How to notice it: the largest item is not last. The rule you learned by hand (count the digits first) is exactly the step that text comparison leaves out.

**Why a researcher cares.** Experiments save their state in files named by step number, and results are selected by comparing numbers. If the names or the numbers are compared as text, "the latest checkpoint" or "the best score" is silently the wrong one: `step_1000` sorts before `step_200`. No error appears; the analysis continues with the wrong file. The comparison symbols themselves, with `≤` and `≥`, are listed in this course's [NOTATION.md](../../references/NOTATION.md), and unit A.3 of [Math Foundations 1A](../../../tutorial/00_math_foundations_1a_arithmetic.md) repeats the by-hand rule with more exercises.

## Addition and carrying

Addition combines quantities of the same kind. Consider `28 + 17`. The ones give `8 + 7 = 15`, which is one ten and five ones. The original tens give `2 + 1 = 3` tens; adding the extra ten gives four tens. The total is forty five.

```text
28 + 17
= (20 + 8) + (10 + 7)
= 30 + 15
= 45
```

**Carrying** is regrouping ten smaller units into one unit at the next place. It is a property of the notation, not a mysterious extra arithmetic rule.

Addition is **commutative**: `a + b = b + a`. It is **associative**: `(a + b) + c = a + (b + c)`. For exact whole number arithmetic, changing the order and grouping does not change the sum. Later, floating point calculations will require more care because rounding can affect the result.

### Step by step: adding in columns, and why the carry appears

The section above has two ideas: carrying is a trade of ten small units for one larger unit, and addition of whole numbers gives the same sum in any order and any grouping.

#### Idea 1: carrying

**Say it aloud.** `28 + 17 = 45` — "twenty-eight plus seventeen equals forty-five". The working, spoken: "eight ones plus seven ones is fifteen ones; fifteen ones is one ten and five ones; write five, carry one ten; two tens plus one ten plus the carried ten is four tens; forty-five". A **carry** is said "carry one" and means "one unit of the next place to the left". How not to say it: "carry the one" with no unit hides that the carried 1 is a ten (or a hundred, in the next column). Say which unit it is.

**How to think about it.**

1. *What kind of object is the sum?* A number, with the same unit as the two numbers added.
2. *Why work in columns?* A column holds digits that count the same kind of unit. Ones can be added to ones, tens to tens. This is the "same kind" rule from lesson 001 applied inside one number.
3. *When does a carry appear?* When a column's total is ten or more. One place can show at most 9, so ten of that unit must be traded for one unit of the next place.
4. *What is fixed?* The quantity. The trade changes how the quantity is written, never how much there is.
5. *How large can a carry be when two numbers are added?* At most 1. The largest column total is `9 + 9 + 1 = 19`, which is one unit of the next place and nine left.
6. *What is it not?* The carry is not an extra amount that enters from outside. It is part of the column total, moved to where it belongs.

**By hand, every step.** First the small example, `28 + 17`.

1. Write each number by places: 28 is 2 tens and 8 ones; 17 is 1 ten and 7 ones. (Place value.)
2. Add the ones: `8 + 7 = 15`. (Count on seven from 8: 9, 10, 11, 12, 13, 14, 15.)
3. Regroup the ones total: 15 ones is 1 ten and 5 ones. (Ten ones make one ten.)
4. Write 5 in the ones place of the answer. Carry the 1 ten to the tens column.
5. Add the tens: `2 + 1 = 3` tens from the two numbers.
6. Add the carried ten: `3 + 1 = 4` tens.
7. Write 4 in the tens place. The answer is 4 tens and 5 ones: 45.

Check by a different route (whole tens first, as in the original text): `20 + 10 = 30`; `8 + 7 = 15`; `30 + 15 = 45`. Check by the inverse operation: `45 - 17`: 45 minus 10 is 35; 35 minus 7 is 28. That is the first number.

Now a larger example with two carries, `276 + 548`.

1. Ones: `6 + 8 = 14`. Fourteen ones is 1 ten and 4 ones. Write 4; carry 1 ten.
2. Tens: `7 + 4 = 11` tens; add the carried ten: `11 + 1 = 12` tens. Twelve tens is 1 hundred and 2 tens. Write 2; carry 1 hundred.
3. Hundreds: `2 + 5 = 7` hundreds; add the carried hundred: `7 + 1 = 8` hundreds. Eight is less than ten, so nothing is carried. Write 8.
4. The answer is 8 hundreds, 2 tens, 4 ones: 824.

Check by a different route (add by places with no carrying, then combine): hundreds `200 + 500 = 700`; tens `70 + 40 = 110`; ones `6 + 8 = 14`; then `700 + 110 = 810` and `810 + 14 = 824`. Check by estimation: 276 is near 300 and 548 is near 500, so the sum is near 800; 824 has the right size.

In general, for each column from the right: add the two digits and the incoming carry; if the total is less than ten, write it and carry 0; if it is ten or more, write the total minus ten and carry 1.

**In Python, line by line.** The program below carries out the column procedure itself, one column at a time, and prints what it writes and what it carries. It uses only `+`, `-` and comparisons, so every step is one you could do by hand.

<!-- run:002-06 -->
```python
top = [2, 7, 6]       # 276 as hundreds, tens, ones
bottom = [5, 4, 8]    # 548 as hundreds, tens, ones
place_names = ["hundreds", "tens", "ones"]

carry = 0
answer_digits = []
for position in [2, 1, 0]:
    column_total = top[position] + bottom[position] + carry
    if column_total >= 10:
        written = column_total - 10
        new_carry = 1
    else:
        written = column_total
        new_carry = 0
    print(place_names[position], ":", top[position], "+", bottom[position], "+ carry", carry,
          "=", column_total, "-> write", written, "carry", new_carry)
    answer_digits.insert(0, written)
    carry = new_carry
if carry == 1:
    answer_digits.insert(0, 1)

print("answer digits:", answer_digits)
print("Python's own addition:", 276 + 548)
```

<!-- out:002-06 -->
```text
ones : 6 + 8 + carry 0 = 14 -> write 4 carry 1
tens : 7 + 4 + carry 1 = 12 -> write 2 carry 1
hundreds : 2 + 5 + carry 1 = 8 -> write 8 carry 0
answer digits: [8, 2, 4]
Python's own addition: 824
```

- Lines 1 and 2 store each number as a **list** of its digits. A list is written with square brackets and commas. The text after `#` on a line is a **comment**: a note for the reader that Python ignores.
- Line 5: the carry into the first column is 0.
- Line 6: an empty list that will collect the digits of the answer.
- Line 7: the loop visits position 2 (ones), then 1 (tens), then 0 (hundreds): right to left, as by hand.
- Line 8: the column total is the two digits plus the incoming carry.
- Lines 9 to 14: `>=` means "greater than or equal to". If the total is ten or more, write the total minus ten and carry one; `else` (otherwise) write the total and carry nothing.
- Lines 15 and 16 print the working for this column. (A line may continue onto the next when a parenthesis is still open.)
- Line 17: `insert(0, written)` puts the new digit at the front of the answer list, because each new digit belongs to the left of the ones already written.
- Line 18: the outgoing carry becomes the incoming carry for the next column.
- Lines 19 and 20: a carry out of the last column becomes a new leading digit.
- The last two lines show the digits found and Python's own sum for comparison.

Each printed line of the output is one numbered step of the hand calculation.

**Picture.**

![Two panels of base-ten blocks. Left: 28 as two rods and eight singles above 17 as one rod and seven singles, titled three tens and fifteen ones. Right: the same blocks after ten of the singles are traded for one rod, giving four rods and five singles, titled 28 plus 17 equals 45, with an arrow marking the rod that came from the ten singles.](../../figures/002_carry.png)

Look at the left panel first: 28 on top and 17 below, drawn as rods of ten and single squares. Count: three rods and fifteen singles. Then look at the right panel: ten of the fifteen singles have become one rod, the one the arrow points to. Now there are four rods and five singles. No small square was added or removed between the panels. Conclude that carrying is a trade inside the same quantity: "ten ones for one ten".

**Common mistake.** Writing the whole column total in one place. For `28 + 17`, the ones total 15 is written as two digits under the ones column and the tens total 3 in front of it. The snippet builds that wrong answer the way the mistake builds it: by writing digits side by side.

<!-- run:002-07 -->
```python
tens_total = 2 + 1
ones_total = 8 + 7
wrong = str(tens_total) + str(ones_total)
print("written side by side:", wrong)
print("correct sum:", 28 + 17)
print("value by places:", tens_total * 10 + ones_total * 1)
print("estimate with round numbers:", 30 + 20)
```

<!-- out:002-07 -->
```text
written side by side: 315
correct sum: 45
value by places: 45
estimate with round numbers: 50
```

- Lines 1 and 2 are the column totals with no regrouping: 3 and 15.
- Line 3: `str(...)` turns a number into its text. Joining the texts `3` and `15` gives `315`.
- Line 5 is the correct sum.
- Line 6 shows what the column totals mean when each is multiplied by the value of its place: 3 tens and 15 ones is `30 + 15`, the correct value. The totals were right; only the writing was wrong.
- Line 7 is an estimate: 28 is near 30 and 17 is near 20.

How to notice it: the estimate is 50 and the written answer is 315, about six times too large. A two-digit number plus a two-digit number is less than 200. The repair: a place holds one digit; trade ten of the unit for one of the next unit before you write. The second form of this mistake is to write the 5 and forget the carry, which gives 35: check with the inverse, `35 - 17 = 18`, which is not 28.

#### Idea 2: order and grouping do not change a whole-number sum

**Say it aloud.** `a + b = b + a` — "a plus b equals b plus a". By meaning: "the order of the two numbers does not change the sum". The property is called **commutative**, said "kuh-MYOO-tuh-tiv". `(a + b) + c = a + (b + c)` — "the quantity a plus b, plus c, equals a plus the quantity b plus c". By meaning: "which pair is added first does not change the sum". The property is called **associative**, said "uh-SOH-shee-uh-tiv". How not to say it: these are not the same property. Commutative is about order; associative is about grouping (where the parentheses go).

**How to think about it.**

1. *What kind of statement is `a + b = b + a`?* A statement about every pair of numbers at once. The letters stand for any whole numbers. One example cannot prove it, though one counterexample would disprove it.
2. *Why is it true for counts?* Put a pile of `a` counters and a pile of `b` counters on a table and push them together. The combined pile does not depend on which pile you named first, or on which two of three piles you pushed together first. The counters are the same counters.
3. *What does it let me do?* Rearrange a long sum to make it easy: `28 + 17 + 2` can be done as `(28 + 2) + 17 = 30 + 17 = 47`.
4. *What would break it?* Arithmetic that rounds. The original text warns that floating-point sums need more care; the snippet below shows one such sum.
5. *What is it not saying?* It says nothing about subtraction. The next section shows that subtraction is not commutative.

**By hand, every step.** Check both properties on small numbers, then use them.

1. Commutative, one case: `3 + 5`: count on five from 3: 4, 5, 6, 7, 8. `5 + 3`: count on three from 5: 6, 7, 8. Both are 8.
2. Associative, one case: `(2 + 3) + 4`: first `2 + 3 = 5`, then `5 + 4 = 9`. `2 + (3 + 4)`: first `3 + 4 = 7`, then `2 + 7 = 9`. Both are 9.
3. Start with `(28 + 17) + 2`. Group the last two (associative): `28 + (17 + 2)`. Swap the two inputs of that inner sum (commutative): `28 + (2 + 17)`. Group the first two (associative): `(28 + 2) + 17`. Add: `30 + 17 = 47`. Each move changes either grouping or order, one at a time.

Check by a different route (left to right with no rearranging): `28 + 17 = 45` from above; `45 + 2 = 47`. The same.

**In Python, line by line.**

<!-- run:002-08 -->
```python
order_failures = 0
grouping_failures = 0
for a in range(50):
    for b in range(50):
        if a + b != b + a:
            order_failures = order_failures + 1
        for c in range(50):
            if (a + b) + c != a + (b + c):
                grouping_failures = grouping_failures + 1
print("whole numbers 0 to 49: order failures:", order_failures, " grouping failures:", grouping_failures)

print((0.1 + 0.2) + 0.3)
print(0.1 + (0.2 + 0.3))
print((0.1 + 0.2) + 0.3 == 0.1 + (0.2 + 0.3))
```

<!-- out:002-08 -->
```text
whole numbers 0 to 49: order failures: 0  grouping failures: 0
0.6000000000000001
0.6
False
```

- Lines 3 and 4 visit every pair `a`, `b` of whole numbers from 0 to 49: 2,500 pairs.
- Lines 5 and 6 count the pairs where the two orders give different sums.
- Lines 7 to 9 add a third number `c` and count the triples where the two groupings differ: 125,000 triples are tested.
- Line 10 displays both counts. Zero failures in this range is evidence, not proof: the reason the law holds for every whole number is the pile-of-counters argument above. For Python's whole numbers the arithmetic is exact at any size, so the law holds for them too.
- Lines 12 to 14 repeat the grouping test with three numbers that have a decimal point. The two groupings display different values, and the comparison is `False`.

The last three lines are the original text's warning made concrete. These Python `float` values use binary floating point (lesson 001): a format with limited precision based on powers of two. Some values, such as `0.5`, fit exactly; others, such as `0.1`, are approximated. Each addition can round its result, so a different grouping can round at different moments (lesson 063 develops this).

**Why a researcher cares.** A training run adds millions of rounded numbers, and the order of those additions depends on the hardware and on how the work is split into parallel parts. Because rounded addition is not associative, two runs of the same program can give slightly different sums. [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md) shows the effect with three numbers (its output line reads `nonassociative: 1.0 0.0`: one grouping of the same three numbers gives 1 and the other gives 0), and section 40.8 of the same chapter discusses deterministic and fast arithmetic. A researcher who believes that "addition is associative" holds for stored numbers will chase a nonexistent bug when two runs differ in the last digits, or will miss a real one by assuming that all differences are harmless.

## Subtraction and regrouping

Subtraction can describe removal or the difference between quantities. To calculate `52 - 28`, rewrite fifty two as four tens and twelve ones. Then remove two tens and eight ones, leaving two tens and four ones: twenty four.

```text
52 - 28 = (40 + 12) - (20 + 8) = 20 + 4 = 24
```

Check by adding the removed quantity: `24 + 28 = 52`. Subtraction is not commutative: `8 - 3 = 5` but `3 - 8` will be negative five. Order matters because “remove three from eight” and “remove eight from three” describe different operations.

### Step by step: subtracting in columns, and why regrouping is needed

**Say it aloud.** `52 - 28 = 24` — "fifty-two minus twenty-eight equals twenty-four". The working, spoken: "two ones minus eight ones cannot be done with whole counts; open one ten: fifty-two is four tens and twelve ones; twelve ones minus eight ones is four ones; four tens minus two tens is two tens; twenty-four". **Regrouping** (also called borrowing) is said "open a ten" or "trade one ten for ten ones". How not to say it: "eight minus two is six" for the ones column. The order of a subtraction cannot be turned round to make it convenient.

**How to think about it.**

1. *What kind of object is the result?* A number: what remains after removal, or the distance between two numbers on the number line. Both readings give the same value.
2. *Which number is removed from which?* In `52 - 28`, the 28 is removed from the 52. The first number is the one you have; the second is the one you take away.
3. *Why regroup?* In the ones column there are 2 ones and 8 must be removed. There are enough in the whole number (52 is more than 28) but not in that column. Opening one ten moves ten ones into the column.
4. *What is fixed?* The quantity 52. "5 tens and 2 ones" and "4 tens and 12 ones" are two ways of writing it. The regrouping is the reverse of carrying.
5. *What would break it?* Removing more than there is: `28 - 52` has no answer among the counts. (Lesson 003 extends the numbers so that it has one.)
6. *How do I check?* Add back what was removed. The inverse of "subtract 28" is "add 28".

**By hand, every step.** First `52 - 28`.

1. Write each number by places: 52 is 5 tens and 2 ones; 28 is 2 tens and 8 ones.
2. Ones column: 2 ones, remove 8. Two is less than eight, so regroup. (A column cannot give more than it holds.)
3. Regroup: take 1 of the 5 tens, leaving 4 tens, and turn it into 10 ones. The ones are now `2 + 10 = 12`. (One ten is ten ones.)
4. Check that the quantity is unchanged: 4 tens and 12 ones is `40 + 12 = 52`.
5. Ones: `12 - 8 = 4`. (Count back eight from 12: 11, 10, 9, 8, 7, 6, 5, 4.)
6. Tens: `4 - 2 = 2`.
7. The answer is 2 tens and 4 ones: 24.

Check by the inverse operation: `24 + 28`: ones `4 + 8 = 12`, write 2, carry 1 ten; tens `2 + 2 + 1 = 5`; 52. That is the starting number. Check by a different route (count up from 28 to 52): from 28 to 30 is 2; from 30 to 50 is 20; from 50 to 52 is 2; `2 + 20 + 2 = 24`.

Now a harder case, where the neighbouring column is empty: `403 - 178`.

1. By places: 403 is 4 hundreds, 0 tens, 3 ones; 178 is 1 hundred, 7 tens, 8 ones.
2. Ones column: 3 ones, remove 8. Three is less than eight: regroup. But the tens column has 0 tens to open.
3. So first open a hundred: 4 hundreds becomes 3 hundreds, and the tens become `0 + 10 = 10` tens. (One hundred is ten tens.) The number is now 3 hundreds, 10 tens, 3 ones.
4. Now open a ten: 10 tens becomes 9 tens, and the ones become `3 + 10 = 13`. The number is now 3 hundreds, 9 tens, 13 ones.
5. Check that the quantity is unchanged: `300 + 90 + 13 = 403`.
6. Ones: `13 - 8 = 5`.
7. Tens: `9 - 7 = 2`.
8. Hundreds: `3 - 1 = 2`.
9. The answer is 2 hundreds, 2 tens, 5 ones: 225.

Check by the inverse operation: `225 + 178`: ones `5 + 8 = 13`, write 3, carry 1; tens `2 + 7 + 1 = 10`, write 0, carry 1; hundreds `2 + 1 + 1 = 4`; 403. Check by estimation: 400 minus 180 is 220; 225 has the right size.

This procedure assumes two whole numbers and a top number at least as large as the bottom one. Work from the right. If the top digit (after earlier regrouping) is at least the bottom digit, subtract. Otherwise take one unit from the nearest nonzero column to the left. Open that unit into ten of the next smaller units. Continue to the short column, leaving nine units in each intermediate zero column. Add ten to the short column and subtract. For example, borrowing through the zero in 403 leaves 3 hundreds, 9 tens and 13 ones. If the top number is smaller, the answer is negative; lesson 003 teaches that case.

**In Python, line by line.** The same procedure as a program. Instead of walking left to find a column that can be opened, it uses the equivalent rule "add ten here and owe one to the next column", which gives the same digits.

<!-- run:002-09 -->
```python
top = [4, 0, 3]       # 403 as hundreds, tens, ones
bottom = [1, 7, 8]    # 178 as hundreds, tens, ones
place_names = ["hundreds", "tens", "ones"]

owed = 0
answer_digits = []
for position in [2, 1, 0]:
    available = top[position] - owed
    if available < bottom[position]:
        available = available + 10
        new_owed = 1
    else:
        new_owed = 0
    written = available - bottom[position]
    print(place_names[position], ":", top[position], "minus owed", owed, "-> have", available,
          "; remove", bottom[position], "-> write", written, "; owe", new_owed)
    answer_digits.insert(0, written)
    owed = new_owed

print("answer digits:", answer_digits)
print("Python's own subtraction:", 403 - 178)
print("inverse check:", 225 + 178)
print(8 - 3)
print(3 - 8)
```

<!-- out:002-09 -->
```text
ones : 3 minus owed 0 -> have 13 ; remove 8 -> write 5 ; owe 1
tens : 0 minus owed 1 -> have 9 ; remove 7 -> write 2 ; owe 1
hundreds : 4 minus owed 1 -> have 3 ; remove 1 -> write 2 ; owe 0
answer digits: [2, 2, 5]
Python's own subtraction: 225
inverse check: 403
5
-5
```

- Line 5: `owed` records whether this column must give one unit to the column on its right. It starts at 0.
- Line 8: what the column has after paying what it owes.
- Lines 9 to 13: if that is less than the digit to remove, add ten (one unit of the next place, opened) and record that the next column owes one.
- Line 14: the digit to write.
- Read the output for the tens column: the top digit is 0, it owes 1, so it would have "minus one"; adding ten gives 9, exactly the "10 tens becomes 9 tens" of steps 3 and 4 by hand.
- The last two lines show that order matters: `8 - 3` is 5, and `3 - 8` displays `-5`, a negative number. Negative numbers are the subject of lesson 003; for now, read `-5` as "five short".

**Picture.**

![Three panels of base-ten blocks for 52 minus 28. First: five rods and two singles. Second: four rods and twelve singles, titled regrouped, one ten opened. Third: the same blocks with two rods and eight singles crossed out, leaving two rods and four singles, titled 24.](../../figures/002_regroup.png)

Look at the first two panels together: five rods and two singles become four rods and twelve singles. One rod has been opened into ten singles; the number of small squares is 52 in both. Then look at the third panel: two rods and eight singles are crossed out, which is the 28 being removed. What is not crossed out is two rods and four singles. Conclude that regrouping prepares the number for the removal without changing it, and that the answer is what remains uncrossed: 24.

**Common mistake.** In each column, subtracting the smaller digit from the larger, whichever is on top. For `52 - 28` this gives tens `5 - 2 = 3` and ones `8 - 2 = 6`: the answer 36.

<!-- run:002-10 -->
```python
tens_digit = max(5, 2) - min(5, 2)
ones_digit = max(2, 8) - min(2, 8)
wrong = tens_digit * 10 + ones_digit
print("smaller-from-larger in each column:", wrong)
print("inverse check of the wrong answer:", wrong + 28)
print("correct:", 52 - 28)
print("inverse check of the correct answer:", (52 - 28) + 28)
```

<!-- out:002-10 -->
```text
smaller-from-larger in each column: 36
inverse check of the wrong answer: 64
correct: 24
inverse check of the correct answer: 52
```

- Lines 1 and 2: `max` gives the larger of two numbers and `min` the smaller. Each line subtracts the smaller digit from the larger, which is what the mistake does.
- Line 3 builds the number from its two digits by place value.
- Line 5 adds back the 28. The result is 64, not 52: the inverse check fails, so the answer is wrong.
- Lines 6 and 7 show the correct answer and its inverse check, which returns 52.

How to notice it: always add back. The mistake comes from treating the two digits of a column as a pair with no order, as if subtraction were commutative. The repair: say the column aloud in order, "two ones, remove eight", and regroup when the first is smaller.

**Why a researcher cares.** Differences are everywhere in machine learning: the error of a prediction is "prediction minus target", the improvement of a method is "new score minus old score", and the order decides the sign. The course lab already prints one such difference (`Signed prediction error, 8 - 11: -3` in [labs/foundations/01_arithmetic.py](../../labs/foundations/01_arithmetic.py)). A researcher who is careless about which number is subtracted from which reports an improvement as a regression, or pushes a model in the wrong direction during training. The habit from this section, "say which is removed from which, then add back to check", is the protection.

## Multiplication and distribution

Multiplication by a positive whole number describes equal groups. Four groups of six items contain `4 × 6 = 24` items. A rectangle with four rows and six items in each row illustrates why `4 × 6 = 6 × 4`: counting by rows or columns counts the same objects.

The **distributive law** connects multiplication and addition:

```text
a × (b + c) = a × b + a × c
```

For example, `7 × 13 = 7 × (10 + 3) = 70 + 21 = 91`. You distributed seven groups across ten items and three items per group. This law will later explain expanding expressions such as `3(x + 2)`.

Multiplying a quantity by one leaves it unchanged. Multiplying by zero gives zero: zero groups contain no items. Zero is the **additive identity**, since `a + 0 = a`; one is the **multiplicative identity**, since `a × 1 = a`.

### Step by step: equal groups, the rectangle, and the distributive law

The section above has three ideas: multiplication counts equal groups and does not depend on the order of the two numbers; the distributive law lets you multiply a sum part by part; and zero and one behave in special ways.

#### Idea 1: equal groups and the rectangle

**Say it aloud.** `4 × 6 = 24` — "four times six equals twenty-four". By meaning: "four groups of six items contain twenty-four items". `4 × 6 = 6 × 4` — "four times six equals six times four": "four rows of six and six columns of four are the same rectangle". The two numbers that are multiplied are called **factors**; the result is the **product**.

**How to think about it.**

1. *What kind of object is the product?* A number. If the factors are "groups" and "items per group", the product counts items.
2. *What is the picture?* A rectangle of dots: one factor is the number of rows, the other the number of dots in each row.
3. *Why does the order not matter?* Turn the rectangle a quarter turn. Rows become columns. No dot is added or removed.
4. *What is the smallest example?* `1 × 1 = 1`: one row with one dot.
5. *What is it not saying?* The situations "4 boxes of 6" and "6 boxes of 4" are different arrangements. Only the total number of items is the same.

**By hand, every step.** `4 × 6`.

1. Write four groups of six as a sum: `6 + 6 + 6 + 6`. (Meaning of multiplication.)
2. `6 + 6 = 12`.
3. `12 + 6 = 18`.
4. `18 + 6 = 24`.

Check by a different route (count by columns): six groups of four: `4 + 4 + 4 + 4 + 4 + 4`: 4, 8, 12, 16, 20, 24. The same total, as the rectangle argument says.

#### Idea 2: the distributive law

**Say it aloud.** `a × (b + c) = a × b + a × c` — symbol by symbol: "a times the quantity b plus c equals a times b plus a times c". By meaning: "a groups, each holding b items and c items, hold a groups of b items and a groups of c items". `7 × 13 = 7 × (10 + 3) = 70 + 21 = 91` — "seven times thirteen equals seven times the quantity ten plus three, equals seventy plus twenty-one, equals ninety-one". How not to say it: "a times b plus c" with no "the quantity" means `(a × b) + c`, a different expression.

**How to think about it.**

1. *What kind of statement is it?* A law: it holds for every choice of the three numbers.
2. *What does it connect?* Multiplication and addition. It is the only one of the basic laws that involves both operations.
3. *What does "distribute" mean?* The factor outside the parentheses is given to each part inside: both parts, not only the first.
4. *What is it for?* To break a hard product into easy ones, by splitting one factor by place value: 13 is `10 + 3`.
5. *What would break a calculation that uses it?* Leaving one part out, or splitting both factors and keeping only two of the four **partial products**. A partial product multiplies one part of one factor by one part of the other. For `(20 + 4) × (30 + 6)`, these are `20 × 30`, `20 × 6`, `4 × 30` and `4 × 6`. A partial product can be zero.

**By hand, every step.** Why the law is true, for whole numbers, with the numbers 7, 10 and 3 beside each general step.

What is to be shown: `a × (b + c) = a × b + a × c`. What may be assumed: `a`, `b`, `c` are counts (zero or more), and multiplication means equal groups.

1. Draw `a` rows of dots with `b + c` dots in each row. (7 rows of 13.) By the meaning of multiplication the drawing holds `a × (b + c)` dots.
2. In every row, draw a vertical line after the first `b` dots. (After the first 10.) Each row is now split into `b` dots on the left and `c` dots on the right.
3. Count the left part: `a` rows of `b` dots, so `a × b` dots. (7 rows of 10: 70.)
4. Count the right part: `a` rows of `c` dots, so `a × c` dots. (7 rows of 3: 21.)
5. Every dot is in exactly one of the two parts, so the whole is the sum of the parts: `a × b + a × c`. (70 + 21 = 91.)
6. Steps 1 and 5 count the same dots, so the two expressions are equal.

Where each assumption was used: "multiplication means equal groups" in steps 1, 3 and 4; "every row has the same split" in step 2, which is why the same `a` appears in both partial products.

**One more grouping rule.** Multiplication is **associative**: `(a × b) × c = a × (b × c)`. Say "group the first two factors, or group the last two". For whole-number counts, imagine `a` trays with `b` boxes per tray and `c` items per box. Count boxes first: `a × b` boxes, each holding `c` items. Or count items per tray first: `b × c` items, on each of `a` trays. Both count every item once. For 2 trays, 3 boxes per tray and 4 items per box, both routes give 24. Together with commutativity, this lets us regroup and reorder factors.

Now use the distributive law twice for a two-digit times two-digit product, `24 × 36`.

1. Split the second factor by place value: `36 = 30 + 6`. So `24 × 36 = 24 × 30 + 24 × 6`. (Distributive law.)
2. Split the first factor in each product: `24 = 20 + 4`. So `24 × 30 = 20 × 30 + 4 × 30` and `24 × 6 = 20 × 6 + 4 × 6`. (Distributive law again, with the order of the factors swapped, which is allowed because multiplication is commutative.)
3. `20 × 30 = (2 × 10) × (3 × 10)`. Regroup: `((2 × 10) × 3) × 10`, then `(2 × (10 × 3)) × 10`. Swap the inner factors: `(2 × (3 × 10)) × 10`. Regroup: `((2 × 3) × 10) × 10`, then `(2 × 3) × (10 × 10)`. Thus `6 × 100 = 600`: six hundreds. Each regrouping uses associativity; the one swap uses commutativity.
4. `4 × 30`: 4 times 3 tens is 12 tens: 120.
5. `20 × 6`: 2 tens times 6 is 12 tens: 120.
6. `4 × 6 = 24`.
7. Add: `600 + 120 = 720`.
8. `720 + 120 = 840`.
9. `840 + 24 = 864`.

Check by a different route (split only one factor): `24 × 36 = 36 × 24 = 36 × 20 + 36 × 4 = 720 + 144 = 864`. Check by estimation: `24 × 36` is near `25 × 40 = 1000` and above `20 × 30 = 600`; 864 lies between.

**In Python, line by line.**

<!-- run:002-11 -->
```python
print(7 * (10 + 3), 7 * 10 + 7 * 3)

failures = 0
tested = 0
for a in range(13):
    for b in range(13):
        for c in range(13):
            tested = tested + 1
            if a * (b + c) != a * b + a * c:
                failures = failures + 1
print("triples tested:", tested, " failures of the distributive law:", failures)

parts = [20 * 30, 20 * 6, 4 * 30, 4 * 6]
print("four partial products of 24 * 36:", parts)
print("their sum:", sum(parts), " Python's product:", 24 * 36)
```

<!-- out:002-11 -->
```text
91 91
triples tested: 2197  failures of the distributive law: 0
four partial products of 24 * 36: [600, 120, 120, 24]
their sum: 864  Python's product: 864
```

- Line 1 evaluates both sides of the law for 7, 10 and 3 and displays them side by side.
- Lines 3 to 11 test the law for every triple of whole numbers from 0 to 12 and count failures. The count of tested triples is `13 × 13 × 13`. A test over a range is evidence; the dot argument above is the reason.
- Line 13 stores the four partial products in a list.
- Line 15: `sum(...)` adds the entries of a list. The sum of the four parts equals Python's own product.

The next snippet uses NumPy (a library, not plain Python) to make the rectangle itself and count its entries.

<!-- run:002-12 -->
```python
import numpy as np

rectangle = np.ones((4, 6), dtype=int)
print(rectangle)
print("rows:", rectangle.shape[0], " columns:", rectangle.shape[1], " entries:", rectangle.size)
turned = rectangle.T
print("turned: rows:", turned.shape[0], " columns:", turned.shape[1], " entries:", turned.size)
print("left 4 columns:", rectangle[:, :4].size, " right 2 columns:", rectangle[:, 4:].size)
```

<!-- out:002-12 -->
```text
[[1 1 1 1 1 1]
 [1 1 1 1 1 1]
 [1 1 1 1 1 1]
 [1 1 1 1 1 1]]
rows: 4  columns: 6  entries: 24
turned: rows: 6  columns: 4  entries: 24
left 4 columns: 16  right 2 columns: 8
```

- Line 1: `import` loads a module, a collection of Python tools. `import numpy as np` loads NumPy and gives it the short name `np`. Say: "import NumPy as n p". The dot in `np.ones` selects the tool named `ones` from that module.
- Line 3: `np.ones((4, 6), dtype=int)` builds a table with 4 rows and 6 columns in which every entry is the whole number 1. Each 1 stands for one dot. `dtype` means the type of each entry; `dtype=int` asks for integers, so the entries are `1` rather than floating-point `1.0`.
- Line 4 displays the table: four rows of six ones.
- Line 5: `.shape` is the pair (rows, columns) and `.size` is the number of entries: 24.
- Line 6: `.T` turns the table so that rows become columns.
- Line 7: the turned table has 6 rows and 4 columns and the same 24 entries. That is `4 × 6 = 6 × 4`.
- Line 8: inside the brackets, the comma separates the row selection from the column selection. A colon alone, `:`, selects every row here. Column positions start at 0. `:4` selects columns from the start up to, but excluding, position 4: positions 0, 1, 2 and 3. `4:` selects position 4 through the last column. Thus `rectangle[:, :4]` is the first four columns and `rectangle[:, 4:]` is the rest. Their sizes are `4 × 4 = 16` and `4 × 2 = 8`, and `16 + 8 = 24`: the distributive law `4 × (4 + 2) = 4 × 4 + 4 × 2` as a cut through a table.

**Picture.**

![A rectangle 7 rows high and 13 columns wide, split by a vertical line into a plain part 10 columns wide labelled 7 times 10 equals 70 and a dotted part 3 columns wide labelled 7 times 3 equals 21.](../../figures/002_area.png)

Look first at the whole rectangle: 7 rows and 13 columns of small squares. Then find the vertical cut after column 10. The plain part on the left holds `7 × 10 = 70` squares and the dotted part on the right holds `7 × 3 = 21`. The horizontal axis counts columns and the vertical axis counts rows. Conclude that the distributive law is a statement about cutting a rectangle: the whole equals the two parts, `91 = 70 + 21`.

![A rectangle 24 rows high and 36 columns wide cut into four parts labelled 20 times 30 equals 600, 20 times 6 equals 120, 4 times 30 equals 120 and 4 times 6 equals 24.](../../figures/002_four_parts.png)

In the second picture both sides are cut: 36 into 30 and 6 along the bottom, 24 into 20 and 4 up the side. Count the parts: there are four, each with its own pattern. The large plain part is `20 × 30`; the small crossed part in the corner is `4 × 6`; the other two are the mixed parts. Conclude that a product of two two-digit numbers always has four partial products.

**Common mistake.** Multiplying tens by tens and ones by ones and stopping there. For `24 × 36` this gives `20 × 30 + 4 × 6`.

<!-- run:002-13 -->
```python
wrong = 20 * 30 + 4 * 6
print("tens by tens plus ones by ones:", wrong)
print("correct:", 24 * 36)
print("missing amount:", 24 * 36 - wrong)
print("the two mixed parts:", 20 * 6 + 4 * 30)
print("another slip, distributing to the first part only:", 7 * 10 + 3, " correct:", 7 * 13)
```

<!-- out:002-13 -->
```text
tens by tens plus ones by ones: 624
correct: 864
missing amount: 240
the two mixed parts: 240
another slip, distributing to the first part only: 73  correct: 91
```

- Line 1 is the wrong sum: two of the four parts.
- Line 4 shows what is missing, and line 5 shows that the missing amount is exactly the two mixed parts of the picture.
- Line 6 is the one-factor form of the same slip: `7 × (10 + 3)` computed as `7 × 10 + 3`. The 7 was given to the 10 and not to the 3.

How to notice it: estimate. `24 × 36` is more than `20 × 36 = 720`, so 624 is too small. Or draw the rectangle and count the parts. The repair: every part of one factor meets every part of the other.

#### Idea 3: zero and one

**Say it aloud.** `a + 0 = a` — "a plus zero equals a": zero is the **additive identity**, "the number that changes nothing when added". `a × 1 = a` — "a times one equals a": one is the **multiplicative identity**, "the number that changes nothing when multiplied". `a × 0 = 0` — "a times zero equals zero".

**How to think about it.**

1. *What kind of statement?* A law for every number `a`.
2. *Why `a × 1 = a`?* One group of `a` items is `a` items. And `a` groups of one item each is `a` items.
3. *Why `a × 0 = 0`?* Zero groups hold nothing. And `a` groups of nothing hold nothing.
4. *What must not be confused?* Adding zero changes nothing; multiplying by zero destroys everything. Adding one changes the number; multiplying by one changes nothing. The identity depends on the operation.

**Why a researcher cares.** The distributive law is the reason why the multiplication step of a neural-network layer can be analysed part by part: the layer multiplies its input by stored numbers, and when the input is a sum of two parts, the result of that multiplication is the sum of what each part alone would give. The two-digit product is also how a researcher sizes a model in the head: the base Transformer's embedding table has 37,000 rows of 512 numbers ([Chapter 7, section 7.9](../../../tutorial/07_transformer_architecture.md) lists it as 18.9 million), and `37,000 × 512` is `37 × 512` thousands, which splits into `37 × 500 + 37 × 12`. Multiplying by zero and by one matter too: [Chapter 15](../../../tutorial/15_backprop_by_hand.md) computes `dy * (x > 0)` for the ReLU function. Here `x` and `dy` are arrays of numbers with corresponding entries. The comparison `x > 0` makes a table of `True` and `False` values, one per entry. For the ordinary numbers used here, `True` acts as 1 and `False` as 0 in this multiplication, so each entry of `dy` is kept or becomes zero. Such a table of keep-or-remove decisions is called a mask. Unit A.6 of [Math Foundations 1A](../../../tutorial/00_math_foundations_1a_arithmetic.md) has more practice with equal groups and distribution.

## Division and remainders

Division asks how many equal groups fit, or how large each group is. Twelve items divided into three equal groups gives four items per group: `12 / 3 = 4`. The multiplication check is `3 × 4 = 12`.

Seventeen items cannot be placed into complete groups of five without something left over. Three complete groups use fifteen items and leave two. Here three is the **quotient**, two is the **remainder**, and five is the **divisor**:

```text
17 = 5 × 3 + 2
```

For a nonnegative integer `a` and positive integer `b`, quotient `q` and remainder `r` satisfy `a = bq + r` with `0 ≤ r < b`. The remainder is smaller than the divisor because otherwise another complete group would fit.

Python uses `//` for floor division and `%` for remainder. For these nonnegative inputs, floor division gives the number of complete groups. Ordinary `/` gives the possibly fractional quotient. See the [official arithmetic introduction](https://docs.python.org/3.12/tutorial/introduction.html).

```python
print(17 // 5)
print(17 % 5)
print(17 / 5)
print(5 * (17 // 5) + 17 % 5)
```

The results are `3`, `2`, `3.4`, and `17`. Fractions and decimals soon explain `3.4`. Do not divide by zero: no number of zero sized groups can account for a nonzero total. Even `0/0` fails to determine one unique quotient.

### Step by step: complete groups, what is left over, and the rule that ties them together

**A correction to the text above.** The statement about `a = bq + r` needs one more condition: `q` and `r` are whole numbers. They count complete groups and leftover items. Without that condition, `17 = 5 × 3.2 + 1` and `17 = 5 × 3.4 + 0` also satisfy the equation and remainder range, so the pair would not be unique.

The section above has four ideas: division as equal grouping; quotient and remainder; the rule `a = bq + r` with `0 ≤ r < b`; and the three Python operators `//`, `%` and `/`, with the ban on dividing by zero.

#### Idea 1: division asks about equal groups

**Say it aloud.** `12 / 3 = 4` — "twelve divided by three equals four". By meaning, in two ways: "twelve items in groups of three make four groups" (how many groups fit), or "twelve items shared into three equal groups give four per group" (how large each group is). The check: `3 × 4 = 12`, "three times four equals twelve".

**How to think about it.**

1. *What kind of object is the result?* A number. Its unit depends on the question: a count of groups, or a count of items per group.
2. *Which question am I asking?* "How many groups of this size?" or "how many in each of this many groups?" Both lead to the same number because `3 × 4 = 4 × 3`.
3. *What is the inverse?* Multiplication: the result times the divisor gives back the number divided.
4. *What would break it?* A divisor of zero (see the **Common mistake** block after the division pictures below), or a number that does not split evenly (see Idea 2).

#### Idea 2: quotient and remainder

**Say it aloud.** `17 = 5 × 3 + 2` — symbol by symbol: "seventeen equals five times three plus two". By meaning: "seventeen items make three complete groups of five, with two left over". The names: 17 is the **dividend** (the number being divided), 5 the **divisor**, 3 the **quotient**, 2 the **remainder**. Say them as a sentence: "seventeen divided by five: quotient three, remainder two". How not to say it: "seventeen divided by five is three". Three is the integer quotient, not the result of ordinary division, which is 3.4.

**How to think about it.**

1. *What kind of object is the result?* A pair of whole numbers, the quotient and the remainder. One number is not enough to describe the division of counts.
2. *What do the two numbers count?* The quotient counts complete groups. The remainder counts items.
3. *What ties them together?* The reconstruction: divisor times quotient, plus remainder, gives back the dividend. Nothing is lost and nothing is counted twice.
4. *What is the smallest example?* `3 = 5 × 0 + 3`: three items cannot fill one group of five, so the quotient is 0 and all three are left over.
5. *What is it not saying?* It does not say how many groups are needed to hold everything. Return to 17 items and a group size of 5: these need 4 groups (three complete groups and one partly filled). The smaller example in item 4, with only 3 items, needs one partly filled group. The worked example below returns to the distinction between complete groups and groups needed.

**By hand, every step.** Divide 17 by 5 by removing one complete group at a time.

1. Start with 17 items and a count of groups equal to 0.
2. Is 17 at least 5? Yes. Remove one group: `17 - 5 = 12`. Groups so far: 1.
3. Is 12 at least 5? Yes. Remove one group: `12 - 5 = 7`. Groups so far: 2.
4. Is 7 at least 5? Yes. Remove one group: `7 - 5 = 2`. Groups so far: 3.
5. Is 2 at least 5? No. Stop. (Another complete group does not fit.)
6. The quotient is the number of groups removed: 3. The remainder is what is left: 2.

Check by reconstruction: `5 × 3 = 15` and `15 + 2 = 17`. Check the size of the remainder: `0 ≤ 2` and `2 < 5`. Check by a different route (build up, do not take away): a **multiple** of 5 is 5 times a whole number, such as 0, 5, 10, 15, 20, and so on. The largest that does not exceed 17 is 15, which is 5 times 3; `17 - 15 = 2`.

#### Idea 3: the rule `a = bq + r` with `0 ≤ r < b`

**Say it aloud.** `a = bq + r` — "a equals b times q plus r" (two letters written side by side are multiplied). `0 ≤ r < b` — symbol by symbol: "zero is less than or equal to r, and r is less than b". By meaning: "the remainder is at least zero and smaller than the divisor". The sign `≤` is said "less than or equal to". The double statement `0 ≤ r < b` is two statements at once: `0 ≤ r` and `r < b`.

**How to think about it.**

1. *What kind of statement is it?* A claim about every nonnegative whole number `a` and every positive whole number `b`: there is a pair of whole numbers, quotient `q` and remainder `r`, that satisfies both conditions, and there is only one such whole-number pair.
2. *What is fixed and what varies?* `a` and `b` are given. `q` and `r` are to be found.
3. *What does each condition do?* `a = bq + r` says the groups and the leftover account for everything. `0 ≤ r < b` says the grouping is finished: no negative leftover, and no complete group still hiding in the leftover.
4. *What would break it?* `b = 0`: the condition `r < 0` cannot hold together with `0 ≤ r`. Dropping `r < b`: then `17 = 5 × 2 + 7` would also qualify, and the answer would no longer be unique.

**By hand, every step.** This is a proof, slowed down. Beside each general step is the same step for `a = 17`, `b = 5`.

What is to be shown: (i) a pair of whole numbers `q`, `r` with `a = bq + r` and `0 ≤ r < b` exists; (ii) there is only one such whole-number pair. What may be assumed: `a` is a whole number with `a ≥ 0`; `b` is a whole number with `b ≥ 1`.

*Part (i): a pair exists.*

1. Begin with `q = 0` and `r = a`. Then `a = b × 0 + a` holds, and `r ≥ 0` because `a ≥ 0`. (With numbers: `17 = 5 × 0 + 17`.) Here the assumption `a ≥ 0` is used.
2. If `r < b`, stop: both conditions hold.
3. Otherwise `r ≥ b`. Replace `r` by `r - b` and `q` by `q + 1`. The equation still holds, because one group moved from the leftover into the groups: `b(q + 1) + (r - b) = bq + b + r - b = bq + r`. (With numbers: `5 × 1 + 12 = 17`.) The new `r` is still at least 0, because `r ≥ b` before the step.
4. Go back to step 2.
5. The procedure must stop. Each pass through step 3 lowers `r` by `b`, which is at least 1, and `r` never goes below 0. A whole number that starts at `a` and drops by at least 1 each time can drop at most `a` times. Here the assumption `b ≥ 1` is used: with `b = 0` the leftover would never shrink and the procedure would never stop.
6. When it stops, `a = bq + r` and `0 ≤ r < b`. (With numbers: after three passes, `17 = 5 × 3 + 2` and `0 ≤ 2 < 5`.)

*Part (ii): only one pair.*

1. Suppose two whole-number pairs satisfy the conditions: `a = bq + r` and `a = bq' + r'`, with both remainders at least 0 and less than `b`. The mark `'` is read "prime": "q prime" is a second quotient. Name the pair with the larger quotient using primes; if the quotients tie, either naming works. Thus `q' ≥ q`.
2. Both expressions count `a` items, so `bq + r = bq' + r'`.
3. Write `q' = q + d`, where `d` is the whole-number count of extra groups in the second description. It is at least 0. By distribution over addition, `bq' = b(q + d) = bq + bd`.
4. Substitute that count into step 2: `bq + r = bq + bd + r'`. Both sides contain the same `bq` items. Remove those items from each side. Removing equal counts from equal totals leaves equal counts, so `r = bd + r'`. No negative subtraction is needed.
5. If `d` were at least 1, `bd` would contain at least one group of size `b`. Since `r' ≥ 0`, `bd + r'` would be at least `b`. Step 4 would then give `r ≥ b`, contradicting `r < b`.
6. Therefore `d = 0`: a whole number cannot lie strictly between 0 and 1. So `q' = q + 0 = q`. Step 4 now reads `r = b × 0 + r' = r'`. The two pairs are the same pair.

With numbers, the contradiction looks like this: could 17 also be `5 × 2 + r'`? Then `r' = 7`, which is not less than 5. Could it be `5 × 4 + r'`? Then `r'` would have to be `17 - 20`, which is below zero. Only `q = 3` leaves a remainder in the allowed range.

**In Python, line by line.** First the repeated subtraction by hand, as a program, compared with Python's operators.

<!-- run:002-14 -->
```python
dividend = 17
divisor = 5

remaining = dividend
groups = 0
while remaining >= divisor:
    remaining = remaining - divisor
    groups = groups + 1
    print("removed one group of", divisor, "-> groups so far:", groups, " items left:", remaining)

print("quotient:", groups, " remainder:", remaining)
print("17 // 5 =", 17 // 5)
print("17 % 5  =", 17 % 5)
print("17 / 5  =", 17 / 5)
print("divmod(17, 5) =", divmod(17, 5))
print("reconstruction:", 5 * (17 // 5) + 17 % 5)
print("remainder in range:", 0 <= 17 % 5 < 5)
```

<!-- out:002-14 -->
```text
removed one group of 5 -> groups so far: 1  items left: 12
removed one group of 5 -> groups so far: 2  items left: 7
removed one group of 5 -> groups so far: 3  items left: 2
quotient: 3  remainder: 2
17 // 5 = 3
17 % 5  = 2
17 / 5  = 3.4
divmod(17, 5) = (3, 2)
reconstruction: 17
remainder in range: True
```

- Lines 4 and 5 are step 1 of the hand calculation: all items remain, no groups yet.
- Line 6, `while remaining >= divisor:`, repeats the indented lines as long as the test is true. It is steps 2 to 5 by hand: "is what remains at least the divisor?" Say: "while remaining is greater than or equal to divisor".
- Lines 7 and 8 remove one group and count it.
- Line 11 displays the quotient and remainder found by subtraction.
- Line 12: `17 // 5` is **floor division**, said "seventeen floor-divided by five" or "the integer quotient of seventeen by five". It gives the number of complete groups.
- Line 13: `17 % 5` is the **remainder** operator, said "seventeen mod five". In Python this sign has nothing to do with percentages.
- Line 14: `17 / 5` is ordinary division; it gives `3.4`, a number with a fractional part (lesson 004).
- Line 15: `divmod(17, 5)` gives the pair (quotient, remainder) in one call.
- Line 16 is the reconstruction `bq + r`.
- Line 17: Python lets you write the double condition as on paper, `0 <= r < 5`; it is true only if both parts are true.

With the built-in integer inputs in this snippet, `//` returns an `int`. If either input is a `float`, the result is a `float`: `17.0 // 5` gives `3.0`. The whole-number value and its Python type are different questions (see Primary source 3).

Next, the rule checked over a range, and the same operators in NumPy acting on a whole row of numbers at once.

<!-- run:002-15 -->
```python
import numpy as np

checked = 0
broken = 0
for a in range(0, 201):
    for b in range(1, 21):
        q = a // b
        r = a % b
        checked = checked + 1
        if a != b * q + r or not (0 <= r < b):
            broken = broken + 1
print("pairs checked:", checked, " pairs that break the rule:", broken)

a_values = np.arange(0, 18)
print("a:        ", a_values)
print("a // 5:   ", a_values // 5)
print("a % 5:    ", a_values % 5)
print("rebuilt:  ", 5 * (a_values // 5) + a_values % 5)
```

<!-- out:002-15 -->
```text
pairs checked: 4020  pairs that break the rule: 0
a:         [ 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17]
a // 5:    [0 0 0 0 0 1 1 1 1 1 2 2 2 2 2 3 3 3]
a % 5:     [0 1 2 3 4 0 1 2 3 4 0 1 2 3 4 0 1 2]
rebuilt:   [ 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17]
```

- Lines 5 and 6 visit every dividend from 0 to 200 and every divisor from 1 to 20.
- Line 10 counts a pair as broken if the reconstruction fails or (`or`) the remainder is outside its range (`not` reverses a test).
- Line 14: `np.arange(0, 18)` is the row of whole numbers 0, 1, …, 17 as a NumPy array.
- Lines 16 and 17: the operators `//` and `%` applied to an array act on every entry. Read the two rows: the quotient stays the same for five entries and then goes up by one; the remainder counts 0, 1, 2, 3, 4 and starts again.
- Line 18 rebuilds every `a` from its quotient and remainder.

**Picture.**

![Seventeen items in a row: three boxes of five circles labelled group 1, group 2, group 3, and two squares outside the boxes labelled left over 2.](../../figures/002_groups.png)

Look first at the boxes: each holds five circles, and there are three boxes. That is the quotient. Then look at the two squares outside any box: the remainder. Count everything: `5 + 5 + 5 + 2 = 17`. Conclude that the picture is the equation `17 = 5 × 3 + 2`, and that the leftover must be fewer than five, because five leftovers would form a fourth box.

![Two graphs over the same horizontal axis, the dividend a from 0 to 22, for the divisor 5. Top: the quotient as a staircase that rises by one at a equal to 5, 10, 15 and 20. Bottom: the remainder as a sawtooth that climbs 0, 1, 2, 3, 4 and drops back to 0, staying under a dashed line at height 5.](../../figures/002_quotient_remainder.png)

In the second picture, read the horizontal axis first: it is the dividend `a`. The top graph is the quotient `a // 5`: flat for five values, then one step up. The bottom graph is the remainder `a % 5`: it climbs one at a time and falls back to zero exactly where the top graph steps up. The dashed line marks the divisor, 5; the remainder never touches it. Conclude that the quotient changes slowly and the remainder cycles, and that every `a` is located by the pair (which step, how far along the step).

**Common mistake.** Three slips with these operators.

<!-- run:002-16 -->
```python
print("a remainder that is too large:", 5 * 2 + 7, " but is 7 < 5?", 7 < 5)

for expression in ["17 // 0", "17 % 0", "17 / 0"]:
    try:
        eval(expression)
    except ZeroDivisionError as e:
        print(expression, "->", type(e).__name__ + ":", e)

print(-17 // 5, -17 % 5)
print(5 * (-17 // 5) + (-17 % 5))
```

<!-- out:002-16 -->
```text
a remainder that is too large: 17  but is 7 < 5? False
17 // 0 -> ZeroDivisionError: integer division or modulo by zero
17 % 0 -> ZeroDivisionError: integer modulo by zero
17 / 0 -> ZeroDivisionError: division by zero
-4 3
-17
```

- Line 1: `17 = 5 × 2 + 7` is a true equation, but 7 is not less than 5, so 2 and 7 are not the quotient and remainder. Another group of five is still inside the 7. How to notice: compare the remainder with the divisor every time. The repair: move one more group, quotient 3, remainder 2.
- Lines 3 to 7: `eval(expression)` evaluates a string as a Python expression. Each of the three divisions by zero stops with `ZeroDivisionError`. Python refuses because no quotient satisfies the rule: with `b = 0`, the product `0 × q` is 0 for every `q`, so `a = 0 × q + r` forces `r = a`, and no remainder is "less than zero". For `0 / 0` the trouble is the opposite: every `q` satisfies `0 = 0 × q`, so no single quotient is determined.
- Lines 9 and 10: with a negative dividend Python's answers may surprise you: the quotient is -4 and the remainder is 3. The reconstruction still gives -17, and the remainder is still between 0 and 5. Python's documentation states that `//` always rounds the quotient toward minus infinity (downward), and this is the pair that results. A rule that rounded the quotient toward zero would give -3 and -2 instead, which also reconstructs -17 but has a negative remainder; NumPy's documentation of `remainder` notes that the `%` operator of the C language follows that other rule. Negative numbers come in lesson 003; until then, use `//` and `%` only for counts, as the original text says.

**Why a researcher cares.** Quotient and remainder decide how a Transformer splits its work. A **vector** here is an ordered collection of numbers. The model's vectors have `d_model` numbers and are split among `n_heads` attention heads, each getting `d_model // n_heads` numbers. This repository's model checks first that the remainder is zero: line 85 of [code/transformer.py](../../../code/transformer.py) is `assert d_model % n_heads == 0, "d_model must be divisible by n_heads"`, and line 87 is `self.d_k = d_model // n_heads`. In the original paper `d_model` is 512 and there are 8 heads, so each head gets 64 ([Chapter 7, section 7.2](../../../tutorial/07_transformer_architecture.md)): `512 = 8 × 64 + 0`. If a researcher picks 10 heads for 512, the quotient is 51 and the remainder 2: two numbers of every vector would belong to no head, and the program stops at the `assert`. When this is misunderstood, a model is configured with sizes that do not divide, or, worse, code without the check silently drops the remainder and the layer is smaller than reported.

## Estimation

An **estimate** is a nearby answer useful for judging scale. For `198 × 6`, replacing 198 with 200 gives about 1200. The exact result must be twelve less because you added two to each of six groups: `1200 - 12 = 1188`.

For `47 + 32`, rounding to `50 + 30 = 80` gives a quick check on the exact answer 79. An answer of 790 should trigger a place value investigation. Estimation is not a substitute for accuracy when accuracy matters; it is a cheap independent way to detect large mistakes.

### Step by step: a rough answer first, then the exact one, then the difference between them

**Say it aloud.** `198 × 6 ≈ 200 × 6 = 1200` — "one hundred ninety-eight times six is approximately two hundred times six, which equals twelve hundred". The sign `≈` is said "is approximately equal to". By meaning: "the exact product is near twelve hundred". Then the correction: "I added two to each of six groups, so the estimate is twelve too large; twelve hundred minus twelve is eleven hundred eighty-eight." How not to say it: "198 × 6 = 1200". An estimate is never joined to the exact expression with `=`.

**How to think about it.**

1. *What kind of object is an estimate?* A number near the exact answer, cheap to find, with a known direction of error if you kept track of your rounding.
2. *What is it for?* To catch large mistakes: a digit in the wrong place, a missing zero, a wrong operation. It is an independent route, because it does not repeat the steps of the exact calculation.
3. *Which way did I round, and what does that do?* Rounding one factor up makes the product larger if the other factor is positive and held fixed. If the other factor is zero, the product stays zero: `47 × 0 = 0` and `50 × 0 = 0`. Rounding one number of a sum up and the other down partly cancels.
4. *How close must it be?* Close enough to tell the right size from the wrong size. An estimate of 1200 confirms 1188 and rejects 11,880 and 118.
5. *What is it not?* It is not the answer when accuracy matters, and agreement of the estimate with the exact answer does not prove the exact answer is right in its last digits.

**By hand, every step.** `198 × 6`: estimate, then exact from the estimate.

1. Round 198 to the nearest hundred: 198 is 2 away from 200 and 98 away from 100, so the nearest hundred is 200. The rounding added 2. (Rounding: replace a number by the nearest multiple of the chosen place.)
2. Multiply the round number: `200 × 6`: 2 hundreds times 6 is 12 hundreds: 1200. This is the estimate.
3. Find what the rounding added to the product. `200 = 198 + 2`, so `200 × 6 = (198 + 2) × 6 = 198 × 6 + 2 × 6`. (Distributive law.) The estimate is the exact product plus `2 × 6`.
4. `2 × 6 = 12`.
5. Remove that from the estimate: `1200 - 12 = 1188`. So `198 × 6 = 1188`.

Check by a different route (multiply by places, no rounding): `198 × 6 = 100 × 6 + 90 × 6 + 8 × 6 = 600 + 540 + 48`; `600 + 540 = 1140`; `1140 + 48 = 1188`. The same.

`47 + 32`: estimate, exact, and the size of the error.

1. Round each to the nearest ten: 47 is 3 away from 50 and 7 away from 40, so 50 (rounded up by 3). 32 is 2 away from 30 and 8 away from 40, so 30 (rounded down by 2).
2. Add the round numbers: `50 + 30 = 80`. This is the estimate.
3. Exact: ones `7 + 2 = 9`; tens `4 + 3 = 7`; 79.
4. Predicted error of the estimate: up by 3 and down by 2 is up by 1 in total. So the estimate should be 1 above the exact sum.
5. Compare: `80 - 79 = 1`. It is.

A wrong answer such as 790 is ten times the exact answer, 79, and about ten times the estimate, 80: `79 × 10 = 790`, while `80 × 10 = 800`. A discrepancy near a factor of ten is a reason to check the calculation; it does not identify the mistake. For example, using multiplication instead of addition gives `20 × 20 = 400` instead of `20 + 20 = 40`, also a factor of ten, without moving a digit in either input.

**In Python, line by line.**

<!-- run:002-17 -->
```python
print("estimate:", 200 * 6, " exact:", 198 * 6, " estimate minus exact:", 200 * 6 - 198 * 6)
print("what the rounding added:", (200 - 198) * 6)
print("estimate:", 50 + 30, " exact:", 47 + 32, " estimate minus exact:", (50 + 30) - (47 + 32))

print(round(198, -2), round(47, -1), round(32, -1))
print(round(35, -1), round(45, -1), round(55, -1))
```

<!-- out:002-17 -->
```text
estimate: 1200  exact: 1188  estimate minus exact: 12
what the rounding added: 12
estimate: 80  exact: 79  estimate minus exact: 1
200 50 30
40 40 60
```

- Line 1 displays the estimate, the exact product and their difference, 12.
- Line 2 computes the same 12 from the rounding: 2 extra in each of 6 groups. Two routes, one number.
- Line 3 does the same for the sum: the estimate is 1 too large.
- Line 5: Python's `round(number, -2)` rounds to the nearest hundred and `round(number, -1)` to the nearest ten. For a nonnegative second input, it specifies places after the decimal point: 1 means tenths and 0 means ones. A negative input `-k` selects the place `k` steps left of the ones: `-1` means tens and `-2` means hundreds. It does not count the total digits to retain.
- Line 6 is a warning. 35, 45 and 55 are each exactly halfway between two tens. An **even** whole-number count divides into pairs with nothing left over; an **odd** count leaves one. For a tie between tens, Python chooses the result with an even *count of tens*. Thus 35 chooses 4 tens over 3, 45 chooses 4 tens over 5, and 55 chooses 6 tens over 5. The results are 40, 40 and 60. All of 30, 40, 50 and 60 are even numbers of ones, so checking the whole result for evenness would not decide this tie. If you learned the rule "halves round up", note that Python's `round` does something else. For an estimate either choice is fine; for a reported number you must know which rule was used.

**Picture.**

![A wide rectangle 6 rows high. The plain part is 198 columns wide and labelled exact 198 times 6 equals 1188. A thin dotted strip at the right end, drawn wider than it is, is labelled strip 2 times 6 equals 12. The axis is marked at 0, 198 and 200.](../../figures/002_estimate.png)

Look first at the whole rectangle from 0 to 200: its area is the estimate, `200 × 6 = 1200`. Then look at the dotted strip at the right end, between 198 and 200: its area is `2 × 6 = 12`, and it is drawn wider than it really is so that you can see it. The plain part is the exact product. The horizontal axis counts columns and the vertical axis counts rows. Conclude that the error of an estimate is itself a small product that you can compute, and that "exact = estimate minus strip".

**Common mistake.** Accepting a result without comparing its size with an estimate. Here a product is written with one zero too many.

<!-- run:002-18 -->
```python
claimed = 29760
estimate = 60 * 50
print("claimed:", claimed, " estimate:", estimate)
print("claimed divided by estimate:", claimed / estimate)
print("exact:", 62 * 48)
print("exact divided by estimate:", 62 * 48 / estimate)
```

<!-- out:002-18 -->
```text
claimed: 29760  estimate: 3000
claimed divided by estimate: 9.92
exact: 2976
exact divided by estimate: 0.992
```

- Line 1 is a claimed value for `62 × 48`.
- Line 2 is the estimate with round numbers: 62 is near 60 and 48 is near 50.
- Line 4 divides the claim by the estimate. A result near 10 means "about ten times the estimate". This example has an extra zero, but the ratio alone does not establish that cause.
- Lines 5 and 6: the exact product, and its ratio to the estimate, which is near 1.

How to notice it: compute the ratio of answer to estimate. Near 1 agrees in size; near 10, 100 or one tenth calls for checking the calculation. Check the chosen operation as well as digit placement. Here the repair is to redo the multiplication and count the zeros of each partial product.

**Why a researcher cares.** Before a model is built or a run is started, a researcher estimates its size, memory and time, and compares the estimate with what the program reports. The base Transformer's embedding table has 37,000 rows of 512 numbers: about `40,000 × 500 = 20,000,000`. The exact product is 18,944,000, the 18.9 million that [Chapter 7, section 7.9](../../../tutorial/07_transformer_architecture.md) lists. The same section adds up its count of the whole model to 63.1 million and sets it beside the 65 million that the paper reports; noticing a gap of that size and asking what explains it is the estimation habit at work. A researcher who skips this step can train for hours a model that is ten times larger or smaller than intended, because a configuration number had a digit in the wrong place.

## Worked example

A dataset has 134 records. Each storage box holds 12 records. Ten boxes hold 120 records, leaving 14. One more complete box holds 12, leaving 2. Therefore there are 11 complete boxes and 2 remaining records. To hold every record you need 12 boxes, including one partly filled box.

```python
print(134 // 12)
print(134 % 12)
print(12 * 11 + 2)
```

The distinction between complete groups and enough groups to hold everything later matters for minibatches in training.

### Step by step: 134 records in boxes of 12

**Say it aloud.** `134 = 12 × 11 + 2` — "one hundred thirty-four equals twelve times eleven plus two". By meaning: "one hundred thirty-four records fill eleven boxes of twelve, with two records left over". Then the second question: "to hold every record I need twelve boxes: eleven full and one with two records in it". Say the two results with their units and their questions: "complete boxes: eleven; boxes needed: twelve". How not to say it: "134 divided by 12 is 11" with no question attached. Eleven answers "how many complete boxes"; it does not answer "how many boxes do I need".

**How to think about it.**

1. *What does each number count?* 134 counts records. 12 counts records per box. The quotient counts boxes. The remainder counts records.
2. *Which question is being asked?* "How many complete boxes?" has the answer `q`. "How many boxes to hold everything?" has the answer `q` if nothing is left over and `q + 1` if anything is.
3. *What is fixed and what varies?* The box size is fixed. The number of records varies from problem to problem, and the answer to the second question depends on whether the remainder is zero.
4. *What is the smallest example?* 0 records: 0 complete boxes, 0 left over, 0 boxes needed. 1 record: 0 complete boxes, 1 left over, 1 box needed. 12 records: 1 complete box, 0 left over, 1 box needed. 13 records: 1 complete, 1 left over, 2 needed.
5. *What would break it?* A box size of zero. And using `q + 1` always: with exactly 132 records that gives 12 boxes where 11 hold everything.

**By hand, every step.** Divide 134 by 12 by taking away large known multiples.

1. Ten boxes hold `12 × 10 = 120` records. (Multiplying by ten moves each digit one place to the left.)
2. Is 134 at least 120? Yes. Remove them: `134 - 120 = 14` records left. Boxes so far: 10.
3. One more box holds 12. Is 14 at least 12? Yes. Remove them: `14 - 12 = 2` records left. Boxes so far: 11.
4. Is 2 at least 12? No. Stop.
5. Quotient 11, remainder 2.
6. Reconstruction: `12 × 11 = 12 × 10 + 12 × 1 = 120 + 12 = 132`; `132 + 2 = 134`. (Distributive law, then addition.)
7. Remainder in range: `0 ≤ 2 < 12`.
8. Boxes needed for all records: the remainder is not zero, so one more box: `11 + 1 = 12`.

Check by a different route (multiples of 12 near 134): `12 × 11 = 132` and `12 × 12 = 144`. Since 134 is more than 132 and less than 144, eleven boxes are not enough to hold everything and twelve are. Check by estimation: 134 is near 130 and 12 is near 13; ten thirteens are 130, so the quotient is near 10. Eleven has the right size.

A rule for "boxes needed" that uses only whole-number operations: add one less than the box size to the number of records, then take the integer quotient. For 134 and 12: `134 + 11 = 145`, and `145 = 12 × 12 + 1`, so the integer quotient is 12. For 132 and 12: `132 + 11 = 143`, and `143 = 12 × 11 + 11`, quotient 11. Adding `b - 1` pushes the total over the next multiple of `b` exactly when at least one record is left over. Problem 8 at the end of this lesson proves the rule.

**In Python, line by line.**

<!-- run:002-19 -->
```python
import math

box_size = 12
for records in [0, 1, 12, 13, 132, 134, 144]:
    complete = records // box_size
    left_over = records % box_size
    if left_over == 0:
        needed = complete
    else:
        needed = complete + 1
    by_formula = (records + box_size - 1) // box_size
    by_ceiling = math.ceil(records / box_size)
    print("records", records, "| complete boxes", complete, "| left over", left_over,
          "| boxes needed", needed, "| formula", by_formula, "| ceiling", by_ceiling)
```

<!-- out:002-19 -->
```text
records 0 | complete boxes 0 | left over 0 | boxes needed 0 | formula 0 | ceiling 0
records 1 | complete boxes 0 | left over 1 | boxes needed 1 | formula 1 | ceiling 1
records 12 | complete boxes 1 | left over 0 | boxes needed 1 | formula 1 | ceiling 1
records 13 | complete boxes 1 | left over 1 | boxes needed 2 | formula 2 | ceiling 2
records 132 | complete boxes 11 | left over 0 | boxes needed 11 | formula 11 | ceiling 11
records 134 | complete boxes 11 | left over 2 | boxes needed 12 | formula 12 | ceiling 12
records 144 | complete boxes 12 | left over 0 | boxes needed 12 | formula 12 | ceiling 12
```

- Line 1: `import math` loads Python's mathematics module under its own name, `math`. Thus `math.ceil` selects its ceiling function.
- Line 3 stores the box size.
- Line 4 runs the indented lines for seven record counts, including the small cases from the thinking list.
- Lines 5 and 6: quotient and remainder.
- Lines 7 to 10: the two-case rule in words: if nothing is left over, the complete boxes are enough; otherwise one more.
- Line 11: the whole-number formula `(records + box_size - 1) // box_size`.
- Line 12: `math.ceil(x)` gives the smallest whole number that is not less than `x` (it rounds up). `records / box_size` is ordinary division, for example `134 / 12` is 11.17 to two places, and its ceiling is 12.
- Lines 13 and 14 display one row per record count. The three ways of computing "boxes needed" agree in every row.

Look at the rows for 132 and 144: the remainder is 0 and "boxes needed" equals "complete boxes". Look at 134: they differ by one.

**Picture.**

![A bar chart with twelve bars, one per box. Bars 1 to 11 reach the dashed capacity line at 12 records. Bar 12 is dotted and only 2 high. The title reads 134 records, 12 per box: 11 complete boxes, 2 left over, 12 boxes needed.](../../figures/002_boxes.png)

Look first at the dashed line: it is the capacity of a box, 12. The horizontal axis is the box number and the height of a bar is the number of records in that box. Eleven bars reach the line: the complete boxes, the quotient. The last bar is dotted and 2 high: the remainder, sitting in a twelfth box. Conclude that "complete boxes" counts the bars that reach the line and "boxes needed" counts all the bars.

**Common mistake.** Using the rounding-up route with ordinary division for very large counts. Ordinary division `/` stores a rounded result, and for large enough numbers the rounding loses the leftover.

<!-- run:002-20 -->
```python
import math

records = 10 ** 16 + 1
box_size = 2
print("records:", records)
print("complete boxes:", records // box_size, " left over:", records % box_size)
print("boxes needed, whole-number formula:", (records + box_size - 1) // box_size)
print("boxes needed, ceiling of ordinary division:", math.ceil(records / box_size))
print("the two agree:", (records + box_size - 1) // box_size == math.ceil(records / box_size))
```

<!-- out:002-20 -->
```text
records: 10000000000000001
complete boxes: 5000000000000000  left over: 1
boxes needed, whole-number formula: 5000000000000001
boxes needed, ceiling of ordinary division: 5000000000000000
the two agree: False
```

- Line 3: `10 ** 16 + 1` is a 1 followed by sixteen zeros, plus one: an odd number.
- Line 6: the whole-number operators are exact: one record is left over.
- Line 7: the whole-number formula counts the extra box.
- Line 8: the ceiling route is one box short. The integer `records` stays exact. Ordinary division `/` returns a `float`, rounding the quotient when needed. The exact quotient here is `5000000000000000.5`. The neighboring representable floats are `5000000000000000.0` and `5000000000000001.0`, one unit apart. The exact answer is halfway between them; the floating-point tie rule picks the even endpoint, `5000000000000000.0`. Then `ceil` sees a whole-number value and has nothing to round up. The lost fraction belongs to the quotient, not to the stored integer input.
- Line 9 displays `False`.

How to notice it: compute the count two ways and compare, as line 9 does. The repair: for counts, stay with whole-number operations (`//`, `%`, and the formula of line 7). The smaller, more common form of the mistake needs no large numbers: reporting the quotient 11 when the question was "how many boxes hold all 134 records".

**Why a researcher cares.** Training data is processed in groups called batches (the original text calls them minibatches). With `n` examples and a batch size `b`, a pass over the data has `n // b` complete batches and, if `n % b` is not zero, one smaller batch at the end. Code must choose: use the last batch or drop it. The training function in this repository uses it: line 428 of [code/00_foundations.py](../../../code/00_foundations.py) computes the number of steps as `epochs * math.ceil(n / batch)`. A researcher who counts steps with `n // b` while the code runs `ceil(n / b)` steps (or the reverse) is off by one step per pass; a learning-rate schedule planned for the wrong number of steps then ends early or late, and a comparison between two runs that drop or keep the last batch is a comparison between runs that saw different data.

## Mental model

Place value is a system of grouped units. Carrying and regrouping exchange equivalent quantities, such as ten ones for one ten. Division with remainder makes a partition: complete groups and the leftover together account for the total. The quotient may be zero, as when three items cannot fill a group of five. The reconstruction `a = bq + r` is the invariant, a relationship that must stay true.

## Speaking the language

Read `17 = 5 × 3 + 2` as “seventeen equals five times three plus two.” In the grouping interpretation, say “divisor five, quotient three, remainder two.” A digit is a symbol; a number is its represented quantity. A factor is multiplied; a term is added or subtracted. These words identify the structure you are allowed to manipulate.

## Translation practice

Translate “complete groups of five in seventeen” to `17 // 5`, and “items left over” to `17 % 5`, under the nonnegative count assumptions. Repair the sentence “seventeen divided by five is three”: “The integer quotient is three with remainder two; the ordinary quotient is 3.4.” State which answer your question requires before choosing an operator.

## Exercises

1. Write `4062` as a sum of place value contributions.
2. Calculate `68 + 57` and explain the carry.
3. Calculate `81 - 46` and verify it using addition.
4. Use distribution to calculate `8 × 24`.
5. Divide 95 records into complete batches of 16. Give the quotient and remainder, then the number of batches needed if the last may be incomplete.
6. Estimate `301 × 19` using nearby round numbers. Calculate exactly and compare.
7. Explain why remainder 17 is invalid when dividing by 16.
8. Translate 23 records in complete groups of four into quotient, remainder, and reconstruction notation. State the corresponding Python operators, and repair “twenty three divided by four equals five.”

## Worked solutions

1. `4062 = 4 × 1000 + 0 × 100 + 6 × 10 + 2`. There are no hundreds; the zero preserves that place.
2. `8 + 7 = 15` ones gives five ones and one extra ten. `6 + 5 + 1 = 12` tens gives two tens and one hundred. The result is 125.
3. `81 - 46 = 35`. Regroup eight tens and one one as seven tens and eleven ones. Remove four tens and six ones. Check: `35 + 46 = 81`.
4. `8 × (20 + 4) = 160 + 32 = 192`.
5. `95 = 16 × 5 + 15`, so five complete batches and fifteen extra records. You need six batches if the last can be incomplete. Five would omit fifteen records.
6. `300 × 20 = 6000` is an estimate. Exactly, `301 × (20 - 1) = 6020 - 301 = 5719`. The estimate is high, consistent with rounding the multiplier upward by one.
7. A remainder of 17 contains another complete group of 16. Increase the quotient by one and use remainder one. The required remainder interval is `0 ≤ r < 16`.
8. The divisor is four, quotient five, and remainder three: `23 = 4 × 5 + 3`. Use `23 // 4` and `23 % 4`. Say “the integer quotient is five with remainder three”; ordinary division gives 5.75, so the unrepaired equation is false.

### Step by step: a correction to worked solution 6

**A correction to the text above.** Solution 6's exact answer is correct, but its explanation of the high estimate mentions only one rounded factor. First justify its subtraction using the addition rule already proved: `301 × 19 + 301 × 1 = 301 × (19 + 1) = 301 × 20 = 6020`. Removing the extra group of 301 gives `301 × 19 = 6020 - 301 = 5719`. Now track both changes in the estimate. Rounding 301 down to 300 while keeping 19 removes `1 × 19 = 19`. Then rounding 19 up to 20 while keeping 300 adds `300 × 1 = 300`. The estimate rises by `300 - 19 = 281` overall. Check: `6000 - 5719 = 281`.

## Checkpoint

Without Python, divide 158 by 12 into quotient and remainder, explain why the remainder is valid, and reconstruct 158 using multiplication and addition. Then explain why counting complete training batches and counting batches needed to process all records can give different answers. Checkpoint result: thirteen complete groups and remainder two; fourteen groups are needed to include the remainder.

### Step by step: complete the checkpoint explanation

**A correction to the text above.** The checkpoint result gives the counts but leaves the requested checks and explanation unstated. Complete your attempt before reading this working.

1. Ten groups hold `12 × 10 = 120` records. Remove them: `158 - 120 = 38`.
2. Three more groups hold `12 × 3 = 36`. Remove them: `38 - 36 = 2`.
3. The quotient is `10 + 3 = 13`. The remainder is 2. It is valid because `0 ≤ 2 < 12`: it is nonnegative and cannot fill another group.
4. Reconstruct: `12 × 13 = 156`, then `156 + 2 = 158`.
5. There are 13 complete batches. The two leftover records require one partly filled batch, so processing all records takes `13 + 1 = 14` batches. When the remainder is zero, the two batch counts agree; when it is nonzero, the needed count is one larger.

[Previous lesson](001_learning_and_running_python.md) · [Next lesson](003_signed_numbers_and_order.md)

## Thinking like a researcher

### Questions to ask every time

1. **Is this a digit, a numeral or a number?** Text made of digits is not a quantity until it is converted; an identifier made of digits is never a quantity.
2. **What does each digit count?** Name the place: ones, tens, hundreds. Check that no zero has been dropped.
3. **What unit does each number carry?** Records, boxes, records per box. Only like units are added or subtracted.
4. **What size should the answer be?** Estimate with round numbers before the exact calculation, and note which way you rounded.
5. **Which operation, in which order?** For subtraction and division the order matters; say "remove this from that" or "this many in groups of that".
6. **For a division: which question?** Complete groups (`//`), items left over (`%`), groups needed to hold everything (`q`, or `q + 1` when the remainder is not zero), or the fractional quotient (`/`).
7. **Does the reconstruction hold?** `a = bq + r` and `0 ≤ r < b`, with whole-number `q` and `r`. For a sum, subtract back; for a difference, add back; for a product, compare with the partial products or the estimate.
8. **Is the arithmetic exact here?** Python integer addition, subtraction and multiplication stay exact. `/` returns a float even for integer inputs. Float values and operations can be rounded, so order and grouping can change a result.

### Where this lives in real systems

- Head size in a Transformer: `assert d_model % n_heads == 0` and `self.d_k = d_model // n_heads` at lines 85 and 87 of [code/transformer.py](../../../code/transformer.py); the values 512, 8 and 64 are in [Chapter 7, section 7.2](../../../tutorial/07_transformer_architecture.md).
- Steps in a pass over the data: `epochs * math.ceil(n / batch)` at line 428 of [code/00_foundations.py](../../../code/00_foundations.py).
- Grouping of rounded sums: the output line `nonassociative: 1.0 0.0` in [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md).
- Parameter counts as products and sums: the table in [Chapter 7, section 7.9](../../../tutorial/07_transformer_architecture.md).
- The same arithmetic in smaller units with more exercises: units A.2 to A.7 of [Math Foundations 1A](../../../tutorial/00_math_foundations_1a_arithmetic.md).
- The course lab for this lesson: [labs/foundations/01_arithmetic.py](../../labs/foundations/01_arithmetic.py), whose `assert` lines check `134 == 12 * (134 // 12) + 134 % 12` and `0 <= 134 % 12 < 12`.

### A small investigation

**Question.** The original text says that for exact whole-number arithmetic the grouping of a sum does not matter, and that floating-point calculations need more care. How often does the grouping change a sum of three numbers with a decimal point?

**Prediction, written before running.** For whole numbers: never. For numbers with a decimal point, the prediction recorded for this lesson was "rarely: perhaps one triple in a hundred".

**Method.** Draw 10,000 triples of whole numbers between 0 and 1,000,000, and 10,000 triples of decimal numbers between 0 and 1, from a random number generator with a fixed starting point (so the run can be repeated exactly). For each triple compare `(a + b) + c` with `a + (b + c)`. Then do the same for every triple of tenths 0.1, 0.2, …, 0.9.

**Criterion, decided before running.** Any whole-number failure would contradict the associative law and would mean the program is wrong. For decimals, a failure rate under 2 in 100 supports the prediction "rarely"; a larger rate refutes it.

<!-- run:002-21 -->
```python
import random

random.seed(0)
trials = 10000
whole_failures = 0
decimal_failures = 0
first_example = None
for trial in range(trials):
    a = random.randint(0, 1000000)
    b = random.randint(0, 1000000)
    c = random.randint(0, 1000000)
    if (a + b) + c != a + (b + c):
        whole_failures = whole_failures + 1
    x = random.random()
    y = random.random()
    z = random.random()
    if (x + y) + z != x + (y + z):
        decimal_failures = decimal_failures + 1
        if first_example is None:
            first_example = (x, y, z)

print("whole-number triples that fail:", whole_failures, "of", trials)
print("decimal triples that fail:", decimal_failures, "of", trials)
print("as a rate per hundred:", 100 * decimal_failures / trials)
x, y, z = first_example
print("first failing triple:", x, y, z)
print("  (x + y) + z =", (x + y) + z)
print("  x + (y + z) =", x + (y + z))

tenth_failures = 0
for i in range(1, 10):
    for j in range(1, 10):
        for k in range(1, 10):
            if (i / 10 + j / 10) + k / 10 != i / 10 + (j / 10 + k / 10):
                tenth_failures = tenth_failures + 1
print("triples of tenths that fail:", tenth_failures, "of", 9 * 9 * 9)
```

<!-- out:002-21 -->
```text
whole-number triples that fail: 0 of 10000
decimal triples that fail: 1759 of 10000
as a rate per hundred: 17.59
first failing triple: 0.890243920837131 0.04048437818077755 0.9654648863619172
  (x + y) + z = 1.8961931853798257
  x + (y + z) = 1.8961931853798255
triples of tenths that fail: 242 of 729
```

How to read the program: `import random` loads Python's random-number tools under the name `random`. `random.seed(0)` fixes the starting point of the generator. `random.randint(0, 1000000)` draws a whole number in that range; `random.random()` draws a float at least 0 and less than 1. `None` is a special Python object used here for "nothing yet". `is` asks whether two expressions refer to the very same object; `first_example is None` tests whether the name still refers to that marker. Once a triple replaces it, this test is false. Use `==` to compare numeric values; `is` is not a substitute for it. `first_example` keeps the first failing triple so that it can be displayed. `x, y, z = first_example` unpacks the three stored numbers into three names.

**Result.** No whole-number triple fails. Of the decimal triples, 1,759 of 10,000 fail: about 18 in every hundred. Among the 729 triples of tenths, 242 fail: about one in three. The prediction "rarely" is refuted by the criterion set beforehand. In the displayed example the two groupings differ only in the last digit shown.

**What this means.** The associative law is a property of exact addition. Python floats use binary storage, and each addition can round. A different grouping can therefore round at different points. In the displayed example, the results first differ at the sixteenth place after the decimal point: the seventeenth **significant digit**. Here significant digits are counted from the first nonzero digit, including all following digits shown. Thus `0.6000000000000001` has 16, while `1.8961931853798257` has 17. This identifies the position in these printed values, not a fixed error size for every sum. The differences occur often in this sample. Two consequences: do not assume independently grouped float sums will compare equal with `==`; and expect that two correct programs adding the same values in different orders can differ slightly.

**What would have changed the conclusion.** A whole-number failure would have pointed to an error in the program, since Python's whole numbers are exact. A decimal failure rate below 2 in 100 would have supported the prediction. A different seed gives a different count, so the figure 1,759 belongs to this run; to claim a rate, repeat with several seeds and report the spread.

### Say it in one minute

"A numeral is a row of digits, and the place of each digit says what it counts: ones, tens, hundreds, each place worth ten times the one on its right. Zero holds a place open, so three hundred seven is not thirty-seven. To compare two whole numbers I count digits first and then compare from the left. Adding in columns, a column total of ten or more is regrouped: ten ones become one ten, and that is the carry. Subtracting, I open a ten into ten ones when a column is short, and I check by adding back. Multiplying is counting equal groups, a rectangle of dots; the distributive law says I can cut the rectangle and add the parts, which is how I multiply by place value. Dividing counts gives two whole numbers: the quotient, complete groups, and the remainder, what is left over, and they satisfy a equals b q plus r with r at least zero and less than b. In Python those are double slash and percent. The number of groups needed to hold everything is the quotient, plus one if the remainder is not zero. Before any exact calculation I estimate with round numbers to catch large discrepancies. I then check the operation and digit placement to find the cause. Python integer sums and products are exact; float arithmetic can round, and then grouping can change a sum."

## More practice, fully worked

Attempt each problem on paper before reading its solution.

### Problem 1 (by hand, routine)

Write 50,306 as a sum of place-value contributions. Say which digits could be removed without changing the number, and which could not.

**Solution.**

1. Name the places from the right: 6 is in the ones place, 0 in the tens place, 3 in the hundreds place, 0 in the thousands place, 5 in the ten-thousands place.
2. Contributions: `5 × 10,000 = 50,000`; `0 × 1,000 = 0`; `3 × 100 = 300`; `0 × 10 = 0`; `6 × 1 = 6`.
3. Sum: `50,000 + 0 = 50,000`; `50,000 + 300 = 50,300`; `50,300 + 0 = 50,300`; `50,300 + 6 = 50,306`.
4. So `50,306 = 5 × 10,000 + 0 × 1,000 + 3 × 100 + 0 × 10 + 6 × 1`.
5. No digit can be removed without changing the number. Removing the nonzero digits 5, 3 or 6 gives `306`, `5006` or `5030`, respectively. Each result is smaller than 50,306. Neither zero can be removed either. Removing the thousands zero gives `5306`, which is five thousand three hundred six. Removing the tens zero gives `5036`. Each zero holds the digits on its left in their places.
6. Check by building left to right (multiply by ten, add the next digit): 5; `5 × 10 + 0 = 50`; `50 × 10 + 3 = 503`; `503 × 10 + 0 = 5030`; `5030 × 10 + 6 = 50,306`.

### Problem 2 (by hand, two carries)

Calculate `386 + 247`. Show each carry and check the result two ways.

**Solution.**

1. Ones: `6 + 7 = 13`. Thirteen ones is 1 ten and 3 ones. Write 3; carry 1 ten.
2. Tens: `8 + 4 = 12`; add the carried ten: `12 + 1 = 13` tens. Thirteen tens is 1 hundred and 3 tens. Write 3; carry 1 hundred.
3. Hundreds: `3 + 2 = 5`; add the carried hundred: `5 + 1 = 6`. Write 6.
4. The sum is 633.
5. Check by the inverse: `633 - 247`. Ones: 3 is less than 7, so open a ten: 2 tens and 13 ones; `13 - 7 = 6`. Tens: 2 is less than 4, so open a hundred: 5 hundreds and 12 tens; `12 - 4 = 8`. Hundreds: `5 - 2 = 3`. Result 386, the first number.
6. Check by estimation: 386 is near 400 and 247 is near 250; `400 + 250 = 650`. The rounding added 14 and 3, so the estimate should be 17 too large: `650 - 17 = 633`.

### Problem 3 (by hand, regrouping through zeros)

Calculate `600 - 248` and verify by addition.

**Solution.**

1. By places: 600 is 6 hundreds, 0 tens, 0 ones. 248 is 2 hundreds, 4 tens, 8 ones.
2. Ones: 0 ones, remove 8. Regroup; the tens column is empty, so open a hundred first: 5 hundreds, 10 tens, 0 ones.
3. Open one of the tens: 5 hundreds, 9 tens, 10 ones.
4. The quantity is unchanged: `500 + 90 + 10 = 600`.
5. Ones: `10 - 8 = 2`.
6. Tens: `9 - 4 = 5`.
7. Hundreds: `5 - 2 = 3`.
8. The difference is 352.
9. Verify by addition: `352 + 248`. Ones: `2 + 8 = 10`, write 0, carry 1. Tens: `5 + 4 + 1 = 10`, write 0, carry 1. Hundreds: `3 + 2 + 1 = 6`. Result 600.
10. Second check, counting up from 248: to 250 is 2; to 300 is 50; to 600 is 300; `2 + 50 + 300 = 352`.

### Problem 4 (find and repair the error)

A worked answer reads: "`23 × 14 = 20 × 10 + 3 × 4 = 200 + 12 = 212`." Find the error, say how an estimate would have exposed it, and repair it.

**Solution.**

1. *The error.* Both factors were split by place value, `23 = 20 + 3` and `14 = 10 + 4`, but only two of the four partial products were kept: tens by tens and ones by ones. The two mixed products, `20 × 4` and `3 × 10`, are missing.
2. *The estimate.* `23 × 14` is more than `23 × 10 = 230`. The answer 212 is less than 230, so it is too small.
3. *The repair.* Distribute fully: `23 × 14 = 20 × 10 + 20 × 4 + 3 × 10 + 3 × 4`.
4. `20 × 10 = 200`.
5. `20 × 4 = 80`.
6. `3 × 10 = 30`.
7. `3 × 4 = 12`.
8. Add: `200 + 80 = 280`; `280 + 30 = 310`; `310 + 12 = 322`.
9. Check by splitting one factor only: `23 × 14 = 23 × 10 + 23 × 4 = 230 + 92 = 322`.
10. The missing amount in the wrong answer is `322 - 212 = 110`, which is `80 + 30`, the two mixed products.

### Problem 5 (explain aloud)

Explain to a colleague why a remainder must be smaller than the divisor. Then repair the sentence "twenty divided by six is three".

**Model answer.** "When I divide counts I take away complete groups until no complete group is left. If what remains were as large as the divisor, a complete group would still be there, and I would not have finished: I would take it away and raise the quotient by one. So a finished division always leaves less than one group. The remainder is also never below zero, because I only take a group away when a whole group is present. That is the condition zero less-than-or-equal r less-than b. Together with requiring a whole-number quotient, it makes the answer unique: without the remainder range, twenty could be written as six times two plus eight as well as six times three plus two. As for the sentence: twenty divided by six is not three. The integer quotient is three and the remainder is two, because twenty equals six times three plus two. The ordinary quotient is three and a third, which Python displays as 3.1234567890053335. I say which of the two I mean before I choose `//` or `/`."

A good answer contains: the procedure (remove groups until fewer than one group remains), both ends of the range, the whole-number restriction and uniqueness point, and the repaired sentence with both kinds of quotient.

### Problem 6 (coding)

A dataset has 1,000 examples and the batch size is 64. Write a program that prints the number of complete batches, the number of examples left over, the number of batches needed to process every example, and that checks the reconstruction rule. Predict the four numbers first.

**Solution.** By hand first.

1. Ten batches hold `64 × 10 = 640`. Remove: `1000 - 640 = 360`. Batches so far: 10.
2. Five batches hold `64 × 5 = 320`. Is 360 at least 320? Yes. Remove: `360 - 320 = 40`. Batches so far: 15.
3. Is 40 at least 64? No. Stop. Quotient 15, remainder 40.
4. Reconstruction: `64 × 15 = 640 + 320 = 960`; `960 + 40 = 1000`.
5. Range: `0 ≤ 40 < 64`.
6. The remainder is not zero, so batches needed: `15 + 1 = 16`.

<!-- run:002-22 -->
```python
examples = 1000
batch_size = 64

complete_batches = examples // batch_size
left_over = examples % batch_size
if left_over == 0:
    batches_needed = complete_batches
else:
    batches_needed = complete_batches + 1

print("complete batches:", complete_batches)
print("examples left over:", left_over)
print("batches needed for every example:", batches_needed)
print("reconstruction:", batch_size * complete_batches + left_over)

assert examples == batch_size * complete_batches + left_over
assert 0 <= left_over < batch_size
assert batches_needed == (examples + batch_size - 1) // batch_size
print("all checks passed")
```

<!-- out:002-22 -->
```text
complete batches: 15
examples left over: 40
batches needed for every example: 16
reconstruction: 1000
all checks passed
```

Line by line: lines 1 and 2 store the two given counts. Line 4 computes the quotient and line 5 the remainder. Lines 6 to 9 apply the two-case rule for "batches needed". Lines 11 to 14 display the results and the reconstruction. The three `assert` lines each state a claim; `assert` does nothing when the claim is true. When the claim is false it raises `AssertionError`, and this program then stops with that error, because nothing in it catches the error. (Python started with the option `-O` skips `assert` statements altogether; [lesson 001](001_learning_and_running_python.md) says more.) They check the reconstruction, the range of the remainder, and that the two-case rule agrees with the whole-number formula. The last line is reached only if all three claims are true.

### Problem 7 (connection to machine learning)

(a) A model has vectors of 768 numbers and 12 attention heads. How many numbers does each head get, and is anything left over? (b) Someone changes the number of heads to 10. What happens? (c) A dataset has 50,000 examples and the batch size is 128. How many steps does one pass take if the last, smaller batch is used, and how many if it is dropped?

**Solution.**

(a) Divide 768 by 12. Ten twelves are 120; sixty twelves are 720. `768 - 720 = 48`. Four twelves are 48. `48 - 48 = 0`. Quotient `60 + 4 = 64`, remainder 0. Check: `12 × 64 = 12 × 60 + 12 × 4 = 720 + 48 = 768`. Each head gets 64 numbers and nothing is left over.

(b) Divide 768 by 10. Seventy tens are 700; `768 - 700 = 68`. Six tens are 60; `68 - 60 = 8`. Quotient 76, remainder 8. Check: `10 × 76 + 8 = 768` and `0 ≤ 8 < 10`. Eight numbers of every vector would belong to no head. The split is not possible, and a model with the check shown earlier stops with an error.

(c) Divide 50,000 by 128. Three hundred batches hold `128 × 300 = 38,400`; `50,000 - 38,400 = 11,600`. Ninety batches hold `128 × 90 = 11,520`; `11,600 - 11,520 = 80`. Is 80 at least 128? No. Quotient `300 + 90 = 390`, remainder 80. Check: `128 × 390 = 38,400 + 11,520 = 49,920`; `49,920 + 80 = 50,000`. If the last batch is dropped: 390 steps, and 80 examples are not used in that pass. If it is used: 391 steps, and the last step has 80 examples in place of 128.

<!-- run:002-23 -->
```python
import numpy as np

print(768 // 12, 768 % 12)
print(768 // 10, 768 % 10)
print(50000 // 128, 50000 % 128, (50000 + 128 - 1) // 128)

vector = np.arange(768)
print(vector.reshape(12, 64).shape)
try:
    vector.reshape(10, -1)
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:002-23 -->
```text
64 0
76 8
390 80 391
(12, 64)
ValueError: cannot reshape array of size 768 into shape (10,newaxis)
```

Line by line: lines 3 to 5 display the quotients and remainders of parts (a), (b) and (c), and the number of batches needed. Line 7 makes a row of 768 numbers with NumPy. Line 8 rearranges the row into a table of 12 rows with 64 numbers each and displays the table's shape; this works because the remainder of 768 by 12 is zero. Lines 9 to 12 ask for 10 rows and let NumPy work out the row length (that is what `-1` means). NumPy refuses with a `ValueError`: 768 numbers cannot be laid out in 10 equal rows. In this error message, `newaxis` labels the unspecified dimension supplied as `-1`: the row length NumPy was asked to infer. It is not a computed row length. There is no whole-number row length that makes 10 equal rows contain 768 entries.

### Problem 8 (hard: prove the "groups needed" formula)

Let `a` be a count of items (zero or more) and `b` a group size (one or more). Let `q` and `r` be the quotient and remainder of `a` by `b`. Show that the number of groups needed to hold all the items, which is `q` when `r = 0` and `q + 1` when `r ≥ 1`, is always the integer quotient of `a + b - 1` by `b`.

**Solution.** What may be used: whole-number `q` and `r` with `a = bq + r` and `0 ≤ r < b`, and the fact proved in this lesson that the quotient and remainder of a division are unique. So to find the integer quotient of `a + b - 1` by `b`, it is enough to write `a + b - 1` in the form "`b` times something, plus a number from 0 up to `b - 1`"; the "something" is then the quotient.

*Case 1: `r = 0`.*

1. Then `a = bq`.
2. Add `b - 1` to both sides: `a + b - 1 = bq + (b - 1)`.
3. The leftover part is `b - 1`. It is at least 0 because `b ≥ 1`, and it is less than `b`.
4. So this is a valid quotient-and-remainder form, with quotient `q`.
5. The formula gives `q`, which is the number of groups needed in this case.

*Case 2: `r ≥ 1`.*

1. Add `b - 1` to both sides of `a = bq + r`: `a + b - 1 = bq + r + b - 1`.
2. Reorder the terms (addition is commutative): `bq + b + r - 1`.
3. Take out the common factor `b` from the first two terms (distributive law): `b(q + 1) + (r - 1)`.
4. The leftover part is `r - 1`. It is at least 0 because `r ≥ 1`. It is less than `b` because `r < b`.
5. So this is a valid quotient-and-remainder form, with quotient `q + 1`.
6. The formula gives `q + 1`, which is the number of groups needed in this case.

Every remainder is either 0 or at least 1, so the two cases cover everything. With numbers: for `a = 132`, `b = 12` (case 1), `132 + 11 = 143 = 12 × 11 + 11`, quotient 11. For `a = 134`, `b = 12` (case 2, `r = 2`), `134 + 11 = 145 = 12 × 12 + 1`, quotient 12, and the new remainder 1 is `r - 1`.

Where each assumption was used: `b ≥ 1` in case 1, step 3; `r ≥ 1` and `r < b` in case 2, step 4; uniqueness of quotient and remainder to conclude that the "something" is the quotient. If `b = 0` were allowed, the division would not be defined at all.

A check by program over a range (evidence beside the proof, not a replacement for it):

<!-- run:002-24 -->
```python
checked = 0
disagreements = 0
for a in range(0, 501):
    for b in range(1, 41):
        q = a // b
        r = a % b
        if r == 0:
            needed = q
        else:
            needed = q + 1
        checked = checked + 1
        if needed != (a + b - 1) // b:
            disagreements = disagreements + 1
print("pairs checked:", checked, " disagreements:", disagreements)
```

<!-- out:002-24 -->
```text
pairs checked: 20040  disagreements: 0
```

## Notebook

The companion notebook [pq002_numbers_and_place_value.ipynb](../../../notebooks/prereq_steps/pq002_numbers_and_place_value.ipynb) is the workbench for this lesson. It follows the same order and asks for a prediction before every cell. You can change the numeral that is taken apart by place, the two numbers that are added or subtracted in columns (the carries and regroupings are printed and the block pictures redrawn), the factors of the area model, the dividend and divisor of the grouping picture and of the staircase and sawtooth graphs, and the record count and box size of the worked example. It ends with five "Try it" exercises whose worked answers run. Its source is the paired script `pq002_numbers_and_place_value.py` in the same folder.

## Sources

The original layer's source checks are recorded in `runs/prereq_steps_20261208/002_sources_checked.md`. The first repair's sources and calculation evidence are recorded in `runs/prereq_steps_20261208/neon_review/002_disposition.md`. The second repair's sources, quotations and calculation evidence are recorded in `runs/prereq_steps_20261208/second_pass/002_disposition.md`, dated 2026-12-08. Each record identifies the pages opened in that pass.

The check after the third repair opened the Python 3.13 pages below on 2026-12-09: [built-in functions](https://docs.python.org/3.13/library/functions.html) for `compile` and `enumerate`; [exceptions](https://docs.python.org/3.13/library/exceptions.html#SyntaxError) for syntax errors; [import statements](https://docs.python.org/3.13/reference/simple_stmts.html#import) for `import` and `as`; [lists](https://docs.python.org/3.13/tutorial/introduction.html#lists) and [list methods](https://docs.python.org/3.13/tutorial/datastructures.html#more-on-lists); and [built-in types](https://docs.python.org/3.13/library/stdtypes.html) for negative indices and numeric Boolean behavior. These support the added code explanations here and in notebook Steps 6 and 19. The disposition (local/historical artifact omitted) records supporting quotations and executed checks. Earlier source dates below remain unchanged.

**Primary sources**

1. *The Python Tutorial*, section 3, "An Informal Introduction to Python" (Python 3.13 documentation, Python Software Foundation). <https://docs.python.org/3.13/tutorial/introduction.html>. Accessed 2026-12-08. For built-in integer and float inputs, `%` calculates the remainder and `/` returns a float. `//` performs floor division: its result is an `int` when both inputs are integers, or a `float` when either input is a float (the type rule is explicit in item 3). Used in "Division and remainders" and "Worked example".
2. *The Python Language Reference*, chapter 6, "Expressions", sections 6.7 and 6.10 (Python 3.13 documentation). <https://docs.python.org/3.13/reference/expressions.html>. Accessed 2026-12-08. States the identity `x == (x//y)*y + (x%y)`; that division by zero raises `ZeroDivisionError`; that the result of `%` has the same sign as its second operand; that strings compare lexicographically by the code points of their characters; that comparisons can be chained. Used in "Division and remainders" and "Comparing quantities".
3. *Built-in Types*, "Numeric Types" (Python 3.13 documentation, The Python Standard Library). <https://docs.python.org/3.13/library/stdtypes.html>. Accessed 2026-12-08. States "Integers have unlimited precision" and that the result of `//` is always rounded toward minus infinity. Used in "Addition and carrying", "Division and remainders" and the investigation.
4. *Built-in Functions* (Python 3.13 documentation). <https://docs.python.org/3.13/library/functions.html>. Accessed 2026-12-08. Documents `divmod`, `round` (including the rule that ties go to the even choice and that the second argument may be negative), `int` (a string may have leading zeros), `len`, `max` and `min`. Used in "Digits and numbers", "Division and remainders" and "Estimation".
5. *The Python Language Reference*, chapter 2, "Lexical analysis", integer literals (Python 3.13 documentation). <https://docs.python.org/3.13/reference/lexical_analysis.html>. Accessed 2026-12-08. States that leading zeros in a non-zero decimal number are not allowed. Used in "Digits and numbers" (snippet 002-03).
6. *math — Mathematical functions* (Python 3.13 documentation). <https://docs.python.org/3.13/library/math.html>. Accessed 2026-12-08. Defines `math.ceil(x)` as the smallest integer greater than or equal to `x`. Used in "Worked example".
7. *Floating-Point Arithmetic: Issues and Limitations*, section 15 of The Python Tutorial (Python 3.13 documentation). <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Accessed 2026-12-08. States that most decimal fractions cannot be represented exactly as binary fractions and that floats carry 53 bits of precision. Used in "Addition and carrying", "Worked example" (snippet 002-20) and the investigation.
8. *NumPy reference* (NumPy v2.5 manual): `numpy.floor_divide` <https://numpy.org/doc/stable/reference/generated/numpy.floor_divide.html>, `numpy.remainder` <https://numpy.org/doc/stable/reference/generated/numpy.remainder.html>, `numpy.arange` <https://numpy.org/doc/stable/reference/generated/numpy.arange.html>, `numpy.ones` <https://numpy.org/doc/stable/reference/generated/numpy.ones.html>, `numpy.reshape` <https://numpy.org/doc/stable/reference/generated/numpy.reshape.html>. Accessed 2026-12-08. State that `floor_divide` is equivalent to Python's `//` and pairs with `%`; that `remainder` is equivalent to Python's `%` and that C's `%` follows a different rule; what `arange`, `ones` and `reshape` return. Used in snippets 002-12, 002-15 and 002-23.
9. "Euclidean division", *Wikipedia*. <https://en.wikipedia.org/wiki/Euclidean_division>. Accessed 2026-12-08. States the division theorem (for integers `a` and `b` with `b ≠ 0` there exist unique integers `q` and `r` with `a = bq + r` and `0 ≤ r < |b|`) and outlines an existence proof by a smallest nonnegative remainder and a uniqueness proof by subtracting two representations. The proof in "Division and remainders" follows the same two parts, restricted to `a ≥ 0` and `b ≥ 1`. An encyclopedia is cited here because the textbook that was tried first could not be opened (see Unverified).
10. Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser and Polosukhin, "Attention Is All You Need", arXiv:1706.03762, version 7, HTML edition. <https://arxiv.org/html/1706.03762v7>. Accessed 2026-12-08. Section 3.1 gives `d_model = 512`; section 3.2.2 gives `h = 8` heads and `d_k = d_v = d_model/h = 64`. Used in "Division and remainders".

**Secondary sources to expand with**

- Marecek, Anthony-Smith and Honeycutt Mathis, *Prealgebra 2e* (OpenStax), section 1.1 "Introduction to Whole Numbers". <https://openstax.org/books/prealgebra-2e/pages/1-1-introduction-to-whole-numbers>. Place value with base-ten blocks, naming and rounding whole numbers, with many exercises. Note that this book starts the counting numbers at 1 and calls the set that includes zero "whole numbers"; this course's "natural numbers" include zero. The later sections of its chapter 1 (adding, subtracting, multiplying and dividing whole numbers) were not opened for this lesson.
- [Math Foundations 1A](../../../tutorial/00_math_foundations_1a_arithmetic.md) in this repository, units A.2 to A.7. The same topics, one small unit each, with their own exercises and Python checks.
- [Lesson 063](../07_scientific_python/063_floating_point_rounding_and_error.md) of this course. The full treatment of the rounding that the investigation exposes.

**Unverified**

- Thomas W. Judson, *Abstract Algebra: Theory and Applications*, the section on the division algorithm, was intended as the textbook source for the division theorem. Its website could not be reached on 2026-12-08 (the host name did not resolve at two addresses), so it is not cited as a source.
- The statement in "Division and remainders" that the C language's `%` follows the round-toward-zero rule rests on NumPy's documentation of `numpy.remainder`; the C standard itself was not opened.

[Previous lesson](001_learning_and_running_python.md) · [Next lesson](003_signed_numbers_and_order.md)
