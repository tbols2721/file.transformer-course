# Math Foundations 1A: Arithmetic one idea at a time

> **Level:** 101; begins with counting objects. Arithmetic knowledge is not assumed.
> **Goal:** Explain what each arithmetic operation means, carry out a calculation with units, and distinguish an exact value from its written or stored representation.
> **Code:** [arithmetic_steps.py](../code/math/arithmetic_steps.py) and [tests](../code/math/test_arithmetic_steps.py) · notebook: [notebooks/nb00m_1a_arithmetic.ipynb](../notebooks/nb00m_1a_arithmetic.ipynb).
> **Time:** One small unit per sitting, with paper practice before looking at solutions. Repeat a unit if its checkpoint still needs the worked example.

This is the opening arithmetic route for [Math Foundations 1](00_math_foundations_1_numbers_algebra_functions.md). Start here if its opening numbers sections combine ideas too quickly. You do not need to understand fields, completeness, formal sets, or proof methods to begin. Those ideas remain in the main textbook, with a later reading route below. This is an expanded opening, not a replacement for its algebra, functions and proofs.

Read a unit's prerequisites first. If a prerequisite is unclear, follow its earlier unit. Then read the situation, say the notation aloud, and reproduce the worked calculation on paper. Explain why each equality preserves value. Try each exercise on a fresh page before opening its solution. Python checks your arithmetic after your attempt; it cannot check whether you understood the situation.

For Python you need only the terminal-running steps from [preserved Lesson 001](../prereq/lessons/01_foundations/001_learning_and_running_python.md). `print(...)` displays a result. Python `*` means multiplication, `/` means ordinary division, and parentheses group an expression. Later units introduce `//`, `%`, `**`, and `Fraction` before using them. You can read all mathematical units on paper before learning to type the checks.

All Python examples stand alone. Type one, or select its unit from the repository root. The command below runs the first example and does not write learner files:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit quantity
```

Use the unit's stable name after `--unit`; `--unit all` runs the examples in order. `--check` verifies the independent numeric exercise answers as well. The terminal lesson reader runs labeled shell commands only; it does not automatically execute these Python fences. Each output below was captured independently on the CPU workstation. Author evidence (local/historical artifact omitted) retains the outputs.

The preserved [numbers and place-value lesson](../prereq/lessons/01_foundations/002_numbers_and_place_value.md) and [fraction lesson](../prereq/lessons/01_foundations/004_fractions.md) supplied reusable teaching ideas: grouped units, reconstruction checks, compatible fraction parts and explicit reference wholes. Read them for extra translation practice. Their original text is kept in place; since 2026-12-08 each also carries a step-by-step layer in which the same ideas are worked by hand, spoken aloud, drawn and run in Python.

## Reading route

- [1. A quantity and its name](#quantity)
- [2. Whole-number place value](#whole-place)
- [3. Comparing whole-number counts](#compare)
- [4. Addition and carrying](#addition)
- [5. Subtraction and regrouping](#subtraction)
- [6. Equal groups and distribution](#multiplication)
- [7. Division, quotient and remainder](#division)
- [8. Negative numbers describe position and change](#negative)
- [9. Adding and subtracting signed values](#signed-add)
- [10. Why negative times negative is positive](#signed-product)
- [11. Parentheses and operation order](#order)
- [12. Fractions count equal parts of a whole](#fraction-meaning)
- [13. Equivalent fractions and simplification](#equivalent)
- [14. Comparing fractions using the same part size](#fraction-compare)
- [15. Adding and subtracting fractions](#fraction-add)
- [16. Multiplication as taking part of a part](#fraction-multiply)
- [17. Dividing by a fraction and mixed amounts](#fraction-divide)
- [18. Decimal places are fractional places](#decimal-place)
- [19. Ratios state what is being compared](#ratio)
- [20. Percent means per hundred](#percent)
- [21. Percentage change and percentage points](#percent-change)
- [22. The ordinary mean gives each observation equal weight](#mean)
- [23. Averages must retain their weights](#weighted)
- [24. Units belong in the calculation](#units)
- [25. Powers abbreviate repeated factors](#powers)
- [26. Zero and negative exponents](#zero-negative-power)
- [27. The principal square root undoes a square](#roots)
- [28. A square equation can ask for both signs](#square-equations)
- [29. Scientific notation separates size from scale](#scientific)
- [30. Exact values, repeating digits and irrational values](#exact)
- [31. Stored floats and exact mathematical arithmetic](#represented)

<a id="quantity"></a>
## A.1 A quantity and its name

**Prerequisites.** No arithmetic knowledge. For the checks, know how to open a terminal and run the command shown in the introduction.

**Vocabulary.** **Quantity:** how much of something there is. **Count:** the number of separate items. **Numeral:** a written name for a number. **Digit:** one symbol used to build a numeral.

Put five counters on a table. Moving them farther apart does not change the count. Writing `5`, writing “five,” and drawing five marks are different representations of that count. The numeral is not the pile; it describes one property of the pile. A record ID also looks like a number, but adding IDs usually has no meaning. Ask whether a symbol names an amount or identifies an object before calculating.

The decimal digits are `0` through `9`. A numeral can use several digits. In `15`, `1` and `5` are digits; fifteen is the number represented. We say $5=5$ as “five equals five.” The equality sign says the two sides have the same value. It does not mean “now calculate the answer.” Python `print` displays a representation. Quotation marks in Python make text: `"05"` is text containing two characters, not an arithmetic expression.

**Worked calculation.** A tray contains two red counters and three blue counters. Count the red ones, then continue counting through the blue ones: one, two, three, four, five. The tray has five counters. The color grouping helps describe the pile; it does not make two different units of count. A Python **list** stores entries between square brackets, separated by commas. The list below records one word per counter. `len` counts its entries; it does not interpret their colors.

**Boundary case.** An empty tray has count zero. Zero records absence of items, not absence of a number. An empty string is different: it has no written characters at all.

**Python check.** Unit `quantity`:

```python
counters = ["red", "red", "blue", "blue", "blue"]
print(len(counters))
print(len([]))
print("05", 5)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit quantity
```

**[run here]**

```text
5
0
05 5
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Write two different names for the number twelve. Identify the digits in its decimal numeral.
2. An empty box has a printed label `12`. What is the count of objects inside it? Explain why the label is insufficient.

<details><summary>Explained solutions</summary>

1. “Twelve” and `12` name the same number. The digits are `1` and `2`; neither digit alone names twelve.

2. The count is zero, because the box is empty. `12` may identify the box or state its capacity. Counting requires information about contents.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [2. Whole-number place value](#whole-place).

<a id="whole-place"></a>
## A.2 Whole-number place value

**Prerequisites.** Unit 1: quantity, numeral, digit and equality.

**Vocabulary.** **Base ten:** each place is worth ten times the place to its right. **Ones, tens, hundreds:** names for groups of one, ten and one hundred. **Placeholder:** a digit that reserves a place.

Imagine storage drawers that hold ten loose counters each, and crates that hold ten drawers. A crate therefore contains one hundred counters. The numeral `347` describes three crates, four drawers, and seven loose counters. A position gives a digit its value: the `3` here contributes hundreds, not three loose counters. Reading from left to right gives a count of each group size.

We say $347=3\times100+4\times10+7\times1$ as “three hundred forty-seven equals three times one hundred plus four times ten plus seven times one.” The multiplication sign means equal groups; the plus sign combines their counts. We will study these operations separately soon. For now physically unpack each group and count the same counters. The total stays fixed while the representation changes.

**Worked calculation.** Read `307` by places. Three hundreds account for three hundred counters. Zero tens contributes nothing. Seven ones contributes seven. Combine those amounts to obtain three hundred seven. In `37`, the same first digit is now in the tens place, so it contributes thirty. Removing an internal zero changes the positions and therefore changes the value.

**Boundary case.** A leading zero in ordinary written whole-number notation changes no place contribution: `0307` and `307` name the same amount. Python does not accept `0307` as a decimal integer literal; use `int("0307")` to convert written text. An ID may preserve leading zeros as text.

**Python check.** Unit `whole-place`:

```python
print(3 * 100 + 4 * 10 + 7 * 1)
print(3 * 100 + 0 * 10 + 7)
print(3 * 10 + 7)
print(int("0307"))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit whole-place
```

**[run here]**

```text
347
307
37
307
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Expand `4062` into thousands, hundreds, tens and ones.
2. What changes if the internal zero in `508` is removed?

<details><summary>Explained solutions</summary>

1. $4062=4\times1000+0\times100+6\times10+2$. There are no hundreds; the zero holds their place.

2. `508` contributes five hundreds and eight ones. `58` contributes five tens and eight ones, so it is smaller by $508-58=450$.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [3. Comparing whole-number counts](#compare).

<a id="compare"></a>
## A.3 Comparing whole-number counts

**Prerequisites.** Unit 2: whole-number place value.

**Vocabulary.** **Less than:** smaller in value, written $<$. **Greater than:** larger in value, written $>$. **At least:** greater than or equal to a stated value.

A number line orders amounts: farther right means larger. We say $347<352$ as “three hundred forty-seven is less than three hundred fifty-two.” Compare their hundreds first. They match. Compare tens next. Four tens is less than five tens; the ones cannot make up that whole ten because there are fewer than ten ones in a place.

For nonnegative whole numbers without leading zeros, more digits means a larger number. With equal digit counts, compare the first differing position from the left. This rule relies on the place-value system. It is not a rule for arbitrary strings or negative numbers. Python comparisons display `True` when the stated relationship holds and `False` when it does not. These are truth values, not extra numbers in the count.

A comparison answers an ordering question without requiring subtraction or multiplication. Ask first whether you need to know which count is greater or how much greater it is. This unit answers the first question. Addition and subtraction will give tools for the second.

**Worked calculation.** Compare one hundred ninety-eight records with two hundred records. The first count has one hundred, nine tens and eight ones. The second has two hundreds. The hundreds place is the first place that differs, so one hundred ninety-eight is smaller. Now compare one hundred ninety-eight with one hundred ninety-one. Their hundreds and tens match; compare the ones, eight and one. The first count is greater. Stop at the first differing place rather than combining unmatched columns.

**Boundary case.** Equal values are neither strictly less nor strictly greater. To include equality use $\le$, read “less than or equal to.” Python writes this `<=`. A text comparison can use character ordering instead of numeric ordering. Convert written counts to numbers before applying this rule; leading zeros and spaces belong to the representation.

**Python check.** Unit `compare`:

```python
print(347 < 352, 352 < 352, 352 <= 352)
print(198 < 200)
print(198 > 191)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit compare
```

**[run here]**

```text
True False True
True
True
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Compare `409` and `490`, naming the decisive place.
2. Compare `47` and `32`, naming the decisive place. Can the ones place overturn your conclusion?

<details><summary>Explained solutions</summary>

1. Both have four hundreds. Zero tens is less than nine tens, so $409<490$ regardless of the ones.

2. Four tens is greater than three tens, so forty-seven is greater. A ones digit contributes fewer than ten ones and cannot overturn a whole extra ten.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [4. Addition and carrying](#addition).

<a id="addition"></a>
## A.4 Addition and carrying

**Prerequisites.** Units 1–3: counts, place value and comparison.

**Vocabulary.** **Addend:** an amount being added. **Sum:** the result of addition. **Carry:** regroup ten units as one unit in the next place.

Addition combines amounts of the same kind. Twenty-eight counters joined to seventeen counters make one pile. We say $28+17=45$ as “twenty-eight plus seventeen equals forty-five.” Each side names the same total; the left side shows how it was assembled.

Carrying is an exchange of equivalent groups. It changes the written description, not the pile. Keep ones together and tens together before exchanging groups. This makes the written algorithm understandable rather than a sequence of marks to memorize. For exact counts, swapping the piles gives the same count: addition is **commutative**. Combining three piles in either grouping gives the same count: it is **associative**. Parentheses show the grouping to do first. These laws concern exact arithmetic; later we examine what finite computer representations change.

**Worked calculation.** Separate twenty-eight into two tens and eight ones, and seventeen into one ten and seven ones. Add the ones: eight plus seven is fifteen, which is one ten and five ones. Add the original tens: two plus one is three tens. Add the carried ten to get four tens. Four tens and five ones represent forty-five. The equalities in the Python check record successive descriptions of the same pile.

**Boundary case.** Adding zero changes no count: $28+0=28$. Zero is the additive identity, meaning the value that leaves an amount unchanged under addition. A carry can cross several places; it is never a new counter created from nothing.

**Python check.** Unit `addition`:

```python
print((20 + 8) + (10 + 7))
print(30 + 15)
print(40 + 5)
print(28 + 0)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit addition
```

**[run here]**

```text
45
45
45
28
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Calculate `68 + 57`, describing both regroupings.
2. Explain the carry in `99 + 1`.

<details><summary>Explained solutions</summary>

1. Eight plus seven gives fifteen ones: five ones and a carried ten. Six plus five plus the carry gives twelve tens: two tens and one hundred. The sum is one hundred twenty-five.

2. Nine ones plus one gives ten ones, exchanged for a ten. Nine tens plus that ten gives ten tens, exchanged for a hundred. The answer is one hundred.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [5. Subtraction and regrouping](#subtraction).

<a id="subtraction"></a>
## A.5 Subtraction and regrouping

**Prerequisites.** Unit 4: addition and carrying.

**Vocabulary.** **Difference:** result of subtraction. **Regroup:** exchange equal-valued collections of place units. **Inverse check:** reverse an operation to check the original amount.

Subtraction can mean removal or the distance between two counts. If a drawer begins with fifty-two counters and you remove twenty-eight, ask how many remain. We say $52-28=24$ as “fifty-two minus twenty-eight equals twenty-four.” The amount after the minus sign is removed from the amount before it. Order matters.

The written subtraction algorithm sometimes calls regrouping “borrowing.” Nothing is borrowed and later paid back. One ten is unpacked into ten ones. Explain the exchange with an equality before subtracting the columns. An inverse check adds the removed amount to the remaining amount. If it fails to reconstruct the start, some step needs correction. A check using a different operation can catch errors that repeating the same algorithm misses.

**Worked calculation.** Fifty-two initially has five tens and two ones. Unpack one ten to obtain four tens and twelve ones: forty plus twelve still equals fifty-two. Remove eight ones from twelve ones; four ones remain. Remove two tens from four tens; two tens remain. The remaining count is twenty-four. Check it: twenty-four plus twenty-eight recovers fifty-two. Each exchange preserves the original total until removal begins.

**Boundary case.** Removing the entire amount leaves zero: $52-52=0$. Removing more than a count contains cannot describe remaining physical counters; it can describe a shortage. We introduce negative numbers for that different interpretation in unit 8. Subtraction is not commutative.

**Python check.** Unit `subtraction`:

```python
print(40 + 12)
print((40 - 20) + (12 - 8))
print(24 + 28)
print(52 - 52)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit subtraction
```

**[run here]**

```text
52
24
52
0
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Calculate `81 - 46` by regrouping and check by addition.
2. A stock of forty items loses fifteen, then ten. How many remain? Is this the same as removing twenty-five at once?

<details><summary>Explained solutions</summary>

1. Rewrite eighty-one as seventy plus eleven. Subtract forty and six to leave thirty plus five, or thirty-five. Adding forty-six to thirty-five recovers eighty-one.

2. Forty minus fifteen is twenty-five; removing ten leaves fifteen. Removing their total, twenty-five, from forty also leaves fifteen. The two removals account for the same items.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [6. Equal groups and distribution](#multiplication).

<a id="multiplication"></a>
## A.6 Equal groups and distribution

**Prerequisites.** Unit 4: addition. Unit 5: subtraction checks.

**Vocabulary.** **Factor:** a quantity being multiplied. **Product:** result of multiplication. **Distribute:** multiply each part of a sum and combine the products.

Four trays with six counters per tray contain four equal groups of six. Multiplication abbreviates repeated addition for whole-number groups. We say $4\times6=24$ as “four times six equals twenty-four.” Python uses `*` for the multiplication sign.

Arrange the counters in four rows and six columns. Counting by rows gives four groups of six; counting by columns gives six groups of four. The same rectangle explains commutativity for whole-number multiplication. This explanation depends on equal group sizes: four boxes with different contents cannot be counted by multiplying four by just one box's count.

Distribution lets us multiply an awkward size by splitting it into convenient sizes. This is a statement about groups, not a permission to rearrange any symbols. Later we extend multiplication to fractional scaling; do not infer that multiplying always increases an amount.

**Worked calculation.** Seven trays hold thirteen counters each. Split every tray into a group of ten and a group of three. There are seven groups of ten, containing seventy counters, and seven groups of three, containing twenty-one. Combine these disjoint parts to obtain ninety-one. Thus $7\times(10+3)=7\times10+7\times3$. We say “seven times the quantity ten plus three.” “The quantity” tells the listener the parentheses belong together.

**Boundary case.** Zero groups contain zero items. One group contains the original amount. Therefore multiplying by zero gives zero, while multiplying by one leaves the value unchanged. One is the multiplicative identity.

**Python check.** Unit `multiplication`:

```python
print(6 + 6 + 6 + 6)
print(4 * 6, 6 * 4)
print(7 * (10 + 3), 7 * 10 + 7 * 3)
print(7 * 0, 7 * 1)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit multiplication
```

**[run here]**

```text
24
24 24
91 91
0 7
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Use distribution to calculate `8 * 24`.
2. Three boxes contain two, four and six items. Why is `3 * 2` the wrong total? Calculate the total.

<details><summary>Explained solutions</summary>

1. Split twenty-four into twenty and four. Eight times twenty is one hundred sixty; eight times four is thirty-two. Their sum is one hundred ninety-two.

2. The boxes do not have equal contents. Multiplying by two treats every box as if it contained two. Add the actual counts: two plus four plus six is twelve.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [7. Division, quotient and remainder](#division).

<a id="division"></a>
## A.7 Division, quotient and remainder

**Prerequisites.** Unit 6: multiplication; unit 5: subtraction.

**Vocabulary.** **Dividend:** amount divided. **Divisor:** group size or number of groups. **Quotient:** division result. **Remainder:** amount left after complete groups.

Twelve counters shared among three people give four per person. Twelve counters packed into groups of three make four groups. Both calculations use $12/3=4$. We say “twelve divided by three equals four,” but the quotient has a different meaning in each situation. State which question you are answering.

Whole-number packing can leave a remainder. Python `//` counts complete groups for nonnegative counts and positive group sizes; `%` finds the remainder. Ordinary `/` permits a fractional quotient. We will give that fraction meaning in unit 12. For now never label an integer quotient as the whole ordinary division answer.

**Worked calculation.** Pack seventeen counters into bags holding five. Three bags use fifteen counters because five times three is fifteen. Subtract fifteen from seventeen to leave two. The reconstruction is $17=5\times3+2$, read “seventeen equals five times three plus two.” The remainder must be at least zero and less than five. If five or more remained, another full bag could be packed. To store all seventeen counters you need four bags, with the last partly full. Complete bags and sufficient bags answer different questions.

**Boundary case.** Three counters make zero complete groups of five, leaving three. A zero dividend and positive divisor give zero. Division by zero is undefined: zero times any candidate gives zero, so it cannot reconstruct a nonzero dividend; for zero divided by zero there is no unique candidate.

**Python check.** Unit `division`:

```python
print(12 // 3)
print(17 // 5, 17 % 5)
print(5 * (17 // 5) + 17 % 5)
print(3 // 5, 3 % 5)
print(0 // 5)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit division
```

**[run here]**

```text
4
3 2
17
0 3
0
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Pack ninety-five records in complete batches of sixteen. Give the quotient, remainder and number of batches to process all records.
2. Explain why a remainder of seventeen for divisor sixteen cannot be final.

<details><summary>Explained solutions</summary>

1. Five full batches use eighty records. Fifteen remain, so $95=16\times5+15$. Six batches process everything, including one incomplete batch.

2. Seventeen includes another full group of sixteen. Increase the quotient by one and reduce the remainder to one. A final remainder must be smaller than the positive divisor.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [8. Negative numbers describe position and change](#negative).

<a id="negative"></a>
## A.8 Negative numbers describe position and change

**Prerequisites.** Units 3–5: comparison, addition and subtraction.

**Vocabulary.** **Integer:** zero, a positive whole number or its negative. **Origin:** the chosen zero on a number line. **Opposite:** same distance from zero on the other side.

A thermometer can show a temperature below the chosen zero. A balance can describe a debt rather than an available count. Negative numbers extend arithmetic to such positions and shortages. The sign gives direction relative to an origin; the size gives distance. A negative count of physical counters is not a new kind of counter.

We say $-3$ as “negative three.” We say $5-3$ as “five minus three.” The same written stroke can mark a negative value or a subtraction operation; locate its role before calculating. On the number line, negative three lies left of zero and positive three right of zero. Their distances from zero agree, but their positions differ. Farther right still means greater: negative two is greater than negative five.

**Worked calculation.** A balance begins at two credits. A charge of five credits moves the position five steps left. Two leftward steps reach zero; three more reach negative three. Thus $2-5=-3$. Adding three credits then moves three steps right to zero. To undo the entire charge, add five credits and return to the original two. This keeps amount owed distinct from position on the balance line.

**Boundary case.** Zero is neither positive nor negative. The opposite of zero is zero. A more negative balance is a smaller position even though it describes a larger debt. Do not compare negative numerals using the whole-number digit rule.

**Python check.** Unit `negative`:

```python
print(2 - 5)
print(-3 + 3)
print(-3 + 5)
print(-2 > -5)
print(-0)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit negative
```

**[run here]**

```text
-3
0
2
True
0
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Starting at negative four, move six steps right. Where do you finish?
2. Which is greater, negative seven or negative two? Explain with positions.

<details><summary>Explained solutions</summary>

1. Four rightward steps reach zero, then two more reach positive two. So $-4+6=2$.

2. Negative two is greater because it lies farther right. It is closer to zero on the negative side; “seven has larger digits” does not determine the order of signed values.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [9. Adding and subtracting signed values](#signed-add).

<a id="signed-add"></a>
## A.9 Adding and subtracting signed values

**Prerequisites.** Unit 8: negative positions and opposite values.

**Vocabulary.** **Signed change:** movement with a direction. **Additive inverse:** the opposite that sums with a value to zero. **Subtract a change:** undo that change.

Adding a positive change moves right; adding a negative change moves left. A starting position and a change are different roles even when both use integers. We say $-4+(-3)$ as “negative four plus negative three.” Parentheses surround the entire signed addend so the expression is easy to read.

Subtraction undoes addition. If a change moves left, undoing it moves right. This explains $a-(-b)=a+b$ for positive $b$: removing a leftward change applies the opposite rightward change. The letters stand for numbers, and the same letter has the same value throughout the statement. The rule is not “two minus signs anywhere make a plus”; they must occupy these roles.

**Worked calculation.** Begin at negative four and add negative three. Move three places farther left to reach negative seven. Now begin at five and subtract negative four. Ask which position, after adding negative four, gives five. Nine does, because nine plus negative four is five. Therefore $5-(-4)=9$. This inverse check supplies the reason for the sign change rather than just a memorized instruction.

**Boundary case.** Subtracting zero leaves a position unchanged. Adding a value and its opposite gives zero regardless of the starting sign. Chained subtraction groups from the left: $8-3-2$ means $(8-3)-2$, not $8-(3-2)$.

**Python check.** Unit `signed-add`:

```python
print(-4 + (-3))
print(5 - (-4))
print(9 + (-4))
print((8 - 3) - 2, 8 - (3 - 2))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit signed-add
```

**[run here]**

```text
-7
9
5
3 7
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Calculate negative six minus negative two and check by adding the removed change.
2. Calculate three plus negative eight. Explain it as movement.

<details><summary>Explained solutions</summary>

1. Undo a leftward change of two by moving right two from negative six to negative four. Check: negative four plus negative two equals negative six.

2. Three steps left reach zero; five more reach negative five. Thus $3+(-8)=-5$.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [10. Why negative times negative is positive](#signed-product).

<a id="signed-product"></a>
## A.10 Why negative times negative is positive

**Prerequisites.** Unit 6: distribution; units 8–9: opposites and signed sums.

**Vocabulary.** **Sign of a product:** whether it lies above, below or at zero. **Distributive law:** multiplying a sum equals adding the separately multiplied parts.

A negative change repeated a positive number of times gives a negative total: three charges of four credits give negative twelve. Swapping factors must preserve the product if we keep multiplication commutative. Thus negative times positive and positive times negative have the same sign.

For two negative factors the equal-groups picture alone is not enough: there cannot be negative three physical piles. Instead require the arithmetic laws to remain consistent. The distributive law and additive inverses determine the answer. We say $(-3)\times(-4)$ as “negative three times negative four.” Parentheses make each signed factor visible. A rule derived from earlier laws is easier to audit than a slogan about signs.

**Worked calculation.** Negative three times zero must be zero. Write zero as four plus negative four. Distribution gives $(-3)\times4+(-3)\times(-4)=0$. The first product is negative twelve, because it is four additions of negative three. The second product must therefore be positive twelve to bring the sum to zero. This justifies $(-3)\times(-4)=12$. Division reverses multiplication, so a negative dividend divided by a negative nonzero divisor has a positive quotient.

**Boundary case.** A zero factor makes the product zero regardless of the other sign. Division still requires a nonzero divisor. The signs of sums are not obtained from this product rule: negative three plus negative four remains negative seven.

**Python check.** Unit `signed-product`:

```python
print(3 * (-4), (-3) * 4)
print((-3) * (-4))
print((-3) * 4 + (-3) * (-4))
print((-12) // (-4))
print((-3) + (-4))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit signed-product
```

**[run here]**

```text
-12 -12
12
0
3
-7
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Find negative five times negative two. Explain the inverse pair that forces its sign.
2. Find negative eighteen divided by three and by negative three. Check both by multiplication.

<details><summary>Explained solutions</summary>

1. Negative five times two is negative ten. Distribution over two plus negative two gives zero, so the other product must be positive ten.

2. The quotients are negative six and positive six. Three times negative six is negative eighteen; negative three times positive six is also negative eighteen.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [11. Parentheses and operation order](#order).

<a id="order"></a>
## A.11 Parentheses and operation order

**Prerequisites.** Units 4–10: the four operations and signed arithmetic.

**Vocabulary.** **Expression:** a written calculation. **Term:** a part combined by addition or subtraction at the current grouping level. **Precedence:** the convention deciding which operations bind first.

A written expression needs one agreed reading. Multiplication and division bind more tightly than addition and subtraction. Parentheses override that convention. Among multiplication and division, work left to right; among addition and subtraction, also work left to right. The letters in a memory aid do not put all multiplication before all division.

We say $18/(3\times2)$ as “eighteen divided by the quantity three times two.” Compare $18/3\times2$, read “eighteen divided by three, then times two.” The grouping describes different questions. Write extra parentheses when speech or notation could be ambiguous. A fraction bar groups its entire numerator and entire denominator; when using a slash in text or Python, you must supply those parentheses yourself.

**Worked calculation.** Three packets each contain four counters, and two loose counters remain. Translate the story to $3\times4+2$. Multiply to count the packets first: twelve counters. Then add the loose two to get fourteen. The expression $3\times(4+2)$ would describe three packets each with six counters, which is a different situation. For the second comparison, $18/3\times2$ first gives six, then twelve; $18/(3\times2)$ first makes denominator six, then gives three.

**Boundary case.** A minus sign on a value is distinct from subtracting a term. Powers will introduce another precedence convention in unit 25. Until then write signed factors in parentheses. Python `/` prints a decimal representation even when the quotient is a whole number.

**Python check.** Unit `order`:

```python
print(3 * 4 + 2, 3 * (4 + 2))
print(18 / 3 * 2)
print(18 / (3 * 2))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit order
```

**[run here]**

```text
14 18
12.0
3.0
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Calculate `20 - 4 * 3`. Then calculate `(20 - 4) * 3`. Describe why they differ.
2. Translate “divide the sum of eight and four by three.”

<details><summary>Explained solutions</summary>

1. Without parentheses the product is twelve, leaving eight. With parentheses subtraction gives sixteen, then multiplication gives forty-eight. The operations act on different quantities.

2. Write $(8+4)/3$. The numerator is the whole sum, twelve; dividing by three gives four. `8 + 4 / 3` does not group the sum.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [12. Fractions count equal parts of a whole](#fraction-meaning).

<a id="fraction-meaning"></a>
## A.12 Fractions count equal parts of a whole

**Prerequisites.** Unit 7: sharing and division. Unit 11: grouping.

**Vocabulary.** **Fraction:** a quotient written with a numerator and denominator. **Numerator:** the number above the bar. **Denominator:** the number below it. **Whole:** the reference amount being divided.

Cut one loaf into four equal portions. Three portions are three quarters of that loaf. Equal size matters: three arbitrary pieces are not necessarily three quarters. The denominator states the part size relative to the whole; the numerator counts such parts. We say $3/4$ as “three quarters,” or “three divided by four” when interpreting a quotient.

Fractions also describe sharing several wholes. Share three loaves equally among four people. Cut each loaf into quarters and give everyone one quarter from each loaf. Each person receives three quarters of one loaf. This explains why a fraction and a division result name the same value. The reference whole must be stated: half a large loaf and half a small loaf are different amounts of bread. A negative fraction places the corresponding amount left of zero on the number line; write its negative sign in the numerator, for example $-3/4$.

For the Python checks, `from fractions import Fraction` imports an exact fraction calculator. `Fraction(3, 4)` constructs three quarters directly from the two integers. No decimal approximation is needed.

**Worked calculation.** A dataset has twelve records. One quarter contains three records, since twelve divided by four is three. Three quarters therefore contains three groups of three records: nine. Multiplying the fraction by the original count gives the same nine. The fraction is an amount relative to the dataset, while nine is an absolute record count.

**Boundary case.** A zero numerator gives zero of the whole. A denominator of one makes whole-sized parts. A zero denominator is undefined for the same reasons as division by zero. Fractional record counts can be mathematically meaningful shares but cannot be selected as individual records without a rounding policy.

**Python check.** Unit `fraction-meaning`:

```python
from fractions import Fraction
print(Fraction(3, 4))
print(12 // 4)
print(Fraction(3, 4) * 12)
print(Fraction(0, 4), Fraction(3, 1))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit fraction-meaning
```

**[run here]**

```text
3/4
3
9
0 3
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. What does five sixths of eighteen records mean, and how many records is it?
2. Compare half of eight records with half of twenty records. What is equal, and what differs?

<details><summary>Explained solutions</summary>

1. Split eighteen into six equal groups of three, then take five groups. Five times three gives fifteen records. The numerator counts groups and the denominator defines their size.

2. The fractions are both one half. The counts are four and ten because the wholes differ. Equality of relative shares does not imply equality of absolute quantities.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [13. Equivalent fractions and simplification](#equivalent).

<a id="equivalent"></a>
## A.13 Equivalent fractions and simplification

**Prerequisites.** Unit 12: equal parts. Unit 6: factors and multiplication.

**Vocabulary.** **Equivalent:** different expressions with the same value. **Common factor:** a positive integer dividing both numbers exactly. **Simplify:** rename a fraction with fewer, larger parts.

Divide each quarter of a loaf into two equal pieces. Three quarters becomes six eighths. The portion of loaf has not changed; each part is smaller and you count twice as many. Multiplying both numerator and denominator by the same nonzero factor renames the value. We say $3/4=6/8$ as “three quarters equals six eighths.”

Simplification runs that renaming backward. A common factor must divide both numerator and denominator without remainder. Do not change only one side of the fraction: that changes the amount. The greatest common divisor is the largest positive common factor. Dividing both numbers by it gives a fraction with no common factor greater than one. You need not find the greatest factor immediately; repeated valid simplification reaches the same value.

**Worked calculation.** For eighteen twenty-fourths, group the tiny parts six at a time. Eighteen contains three groups of six and twenty-four contains four. Thus $18/24=3/4$. Alternatively divide both by two to get nine twelfths, then both by three to get three quarters. The reason each step preserves value is that both the count of selected parts and the count of parts per whole change by the same factor.

**Boundary case.** Multiplying both by zero produces zero divided by zero, not an equivalent fraction. A zero numerator over a nonzero denominator is valid and simplifies to zero. Signs can be moved together: dividing both negative numerator and negative denominator by negative one gives a positive fraction.

**Python check.** Unit `equivalent`:

```python
from fractions import Fraction
print(Fraction(3, 4), Fraction(6, 8))
print(Fraction(18, 24), Fraction(9, 12))
print(Fraction(-3, -4))
print(Fraction(0, 24))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit equivalent
```

**[run here]**

```text
3/4 3/4
3/4 3/4
3/4
0
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Simplify `42/56`, giving the common factor used.
2. A learner rewrites `3/5` as `6/5`. Why is this not equivalent? Give an equivalent fraction with numerator six.

<details><summary>Explained solutions</summary>

1. Both are divisible by fourteen. Forty-two divided by fourteen is three and fifty-six divided by fourteen is four, so the simplified fraction is three quarters.

2. Only the numerator doubled, so the amount doubled. To preserve it, double the denominator too: six tenths equals three fifths.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [14. Comparing fractions using the same part size](#fraction-compare).

<a id="fraction-compare"></a>
## A.14 Comparing fractions using the same part size

**Prerequisites.** Unit 13: equivalent fractions; unit 3: comparison.

**Vocabulary.** **Common denominator:** one denominator used to express both quantities in equal-sized parts. **Common multiple:** a whole number divisible by each of the given denominators.

Two thirds of one loaf and three quarters of the same-sized loaf are hard to compare by counting pieces, because the pieces differ in size. Rename both portions in twelfths. Twelve is divisible by three and four, so both kinds of piece can be split into twelfths without leftovers.

We say $2/3=8/12<9/12=3/4$ as “two thirds equals eight twelfths, which is less than nine twelfths, which equals three quarters.” Once the part size agrees and is positive, comparing counts compares amounts. For arbitrary integer numerators with positive denominators, a common denominator always works by multiplying the denominators. It may not be the smallest convenient choice.

**Worked calculation.** Each third contains four twelfths. Two thirds therefore contains eight twelfths. Each quarter contains three twelfths. Three quarters contains nine twelfths. Nine equal parts exceed eight equal parts by one part, so three quarters exceeds two thirds by one twelfth. This tells you both the ordering and the size of the gap. Cross multiplication abbreviates this process, but the shared-part interpretation supplies the reason.

**Boundary case.** The comparison assumes the same whole. Eight twelfths of a much larger loaf may exceed nine twelfths of a smaller loaf. If a denominator is negative, first move its sign to the numerator so the denominator is positive; do not silently reverse inequalities by multiplying through a negative value.

**Python check.** Unit `fraction-compare`:

```python
from fractions import Fraction
print(Fraction(2, 3), Fraction(8, 12))
print(Fraction(3, 4), Fraction(9, 12))
print(Fraction(2, 3) < Fraction(3, 4))
print(Fraction(3, 4) - Fraction(2, 3))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit fraction-compare
```

**[run here]**

```text
2/3 2/3
3/4 3/4
True
1/12
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Compare `5/6` and `7/9` by using eighteenth parts.
2. Which is greater, negative one half or negative three quarters? Rename them with positive denominator four.

<details><summary>Explained solutions</summary>

1. Five sixths is fifteen eighteenths. Seven ninths is fourteen eighteenths. Thus five sixths is greater by one eighteenth.

2. Negative one half is negative two quarters. Negative two lies right of negative three on the number line, so negative one half is greater.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [15. Adding and subtracting fractions](#fraction-add).

<a id="fraction-add"></a>
## A.15 Adding and subtracting fractions

**Prerequisites.** Unit 14: renaming to a common denominator.

**Vocabulary.** **Compatible parts:** parts of the same size relative to the same whole. **Fraction sum:** combined count of compatible parts.

One half of a loaf plus one third of that same loaf is not two fifths. Halves and thirds are different-sized pieces. To add, first rename them in one part size; then add their counts. We say $1/2+1/3=3/6+2/6=5/6$ as “one half plus one third equals three sixths plus two sixths, which equals five sixths.”

The denominator stays fixed when you count compatible pieces. Adding it would change the piece size midway through the calculation. Estimate first: adding a positive third to one half must produce more than one half. Two fifths is less than one half, so that proposed answer is impossible even before you calculate the correct answer. This is a useful independent check.

**Worked calculation.** Subtract one sixth from three quarters. Twelve works as a common denominator. Each quarter contains three twelfths, so three quarters becomes nine twelfths. Each sixth contains two twelfths, so one sixth becomes two twelfths. Remove two from nine to leave seven, still measured in twelfths. Thus $3/4-1/6=7/12$. Add the removed one sixth back and you recover three quarters.

**Boundary case.** Equal fractions subtract to zero, even when written with different denominators: one half minus two quarters is zero. A sum can exceed one whole; that is allowed. If quantities refer to disjoint dataset portions, a total above one instead reveals an impossible partition.

**Python check.** Unit `fraction-add`:

```python
from fractions import Fraction
print(Fraction(1, 2) + Fraction(1, 3))
print(Fraction(9, 12) - Fraction(2, 12))
print(Fraction(7, 12) + Fraction(1, 6))
print(Fraction(1, 2) - Fraction(2, 4))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit fraction-add
```

**[run here]**

```text
5/6
7/12
3/4
0
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Calculate `2/5 + 1/6`, showing a common denominator.
2. One third of a dataset is training and one quarter is validation, with no overlap. What fraction remains?

<details><summary>Explained solutions</summary>

1. Use thirtieths: two fifths is twelve thirtieths and one sixth is five thirtieths. Adding compatible counts gives seventeen thirtieths.

2. Use twelfths: four twelfths plus three twelfths uses seven twelfths. Subtract from twelve twelfths to leave five twelfths.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [16. Multiplication as taking part of a part](#fraction-multiply).

<a id="fraction-multiply"></a>
## A.16 Multiplication as taking part of a part

**Prerequisites.** Unit 12: fractions; unit 13: equivalence.

**Vocabulary.** **Scale factor:** a multiplier expressing how much of an amount to take. **Of:** in this setting, multiply by the stated fraction.

Keep half of three quarters of a loaf. Divide the loaf into four columns and two rows. The grid has eight equal cells. Three quarters fills three columns; half of those columns fills one row of three cells. The kept portion is three eighths. This picture explains why multiplying fractions multiplies their numerators and their denominators.

We say $(1/2)\times(3/4)=3/8$ as “one half times three quarters equals three eighths.” The first fraction scales the amount named by the second. For a positive amount, a factor between zero and one makes the result smaller. This extends multiplication beyond counting a whole number of equal groups. Do not preserve the childhood shortcut that a product always gets bigger.

**Worked calculation.** A process keeps two thirds of a dataset, then keeps three fifths of that remainder. Relative to the original dataset, it keeps $(2/3)\times(3/5)=6/15=2/5$. Multiply to count the chosen pieces of pieces, then simplify by dividing both numerator and denominator by three. For a dataset of thirty records, the first step keeps twenty and the second keeps twelve. Twelve out of thirty is two fifths, agreeing with the relative calculation.

**Boundary case.** Taking all of a portion multiplies it by one and leaves it unchanged. Taking none multiplies it by zero. The reference whole changes at the second step: three fifths means three fifths of the remainder, not of the original dataset.

**Python check.** Unit `fraction-multiply`:

```python
from fractions import Fraction
print(Fraction(1, 2) * Fraction(3, 4))
print(Fraction(2, 3) * Fraction(3, 5))
print(Fraction(2, 3) * 30)
print(Fraction(3, 5) * 20)
print(Fraction(12, 30))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit fraction-multiply
```

**[run here]**

```text
3/8
2/5
20
12
2/5
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Calculate nine tenths times five twelfths, then simplify.
2. After using two fifths of an amount, a process uses one quarter of what remains. What fraction of the original remains after both uses?

<details><summary>Explained solutions</summary>

1. Multiply to get forty-five one-hundred-twentieths. Divide both numbers by fifteen to get three eighths. It is smaller than nine tenths because the second factor is less than one.

2. Three fifths remains after the first use. Keep three quarters of that remainder, so $(3/5)\times(3/4)=9/20$ remains. Subtracting one quarter of the original would answer a different question.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [17. Dividing by a fraction and mixed amounts](#fraction-divide).

<a id="fraction-divide"></a>
## A.17 Dividing by a fraction and mixed amounts

**Prerequisites.** Unit 16: fractional products. Unit 7: division reverses multiplication.

**Vocabulary.** **Reciprocal:** a nonzero value that multiplies with the original value to give one. **Mixed amount:** a whole amount plus a fractional remainder.

How many half-loaf portions fit into three quarters of a loaf? One half fits, leaving one quarter. That remainder is half of a half-loaf portion. The answer is one and a half portions, or three halves. The quotient counts portions; its whole is now one portion, not one loaf.

We say $(3/4)/(1/2)=3/2$ as “three quarters divided by one half equals three halves.” Dividing by a nonzero fraction multiplies by its reciprocal. Half times two gives one, so two is the reciprocal of half. Multiplying a division equation by that reciprocal undoes the divisor. This is why the inversion works. Invert the divisor alone; do not invert both fractions.

**Worked calculation.** Share five quarters among two people. Dividing by two means multiplying by one half, giving five eighths each. Check by multiplying five eighths by two: you recover five quarters. To read five quarters as a mixed amount, four quarters make one whole and one quarter remains, so write $1+1/4$. Explicit addition avoids confusing “one one-quarter” with a product.

**Boundary case.** A reciprocal does not exist for zero because zero times every finite value is zero. A nonzero fraction can divide a zero amount, giving zero. Dividing a positive amount by a positive fraction strictly between zero and one increases its numeric value because the quotient counts smaller positive units. The positivity condition matters: one divided by negative one half equals negative two, which is smaller than one. We say $1/(-1/2)=-2$ as “one divided by negative one half equals negative two.” Check by multiplying negative two by negative one half to recover one.

**Python check.** Unit `fraction-divide`:

```python
from fractions import Fraction
print(Fraction(3, 4) / Fraction(1, 2))
print(1 + Fraction(1, 2))
print(Fraction(5, 4) / 2)
print(Fraction(5, 8) * 2)
print(1 + Fraction(1, 4))
print(1 / Fraction(-1, 2))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit fraction-divide
```

**[run here]**

```text
3/2
3/2
5/8
5/4
5/4
-2
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Calculate two thirds divided by four fifths and check by multiplication.
2. Rename nineteen sixths as a whole number plus a proper fraction.

<details><summary>Explained solutions</summary>

1. Multiply two thirds by five quarters to get ten twelfths, or five sixths. Multiplying five sixths by four fifths recovers two thirds.

2. Eighteen sixths make three wholes, leaving one sixth. Therefore nineteen sixths equals three plus one sixth. A proper nonnegative fraction is smaller than one whole.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [18. Decimal places are fractional places](#decimal-place).

<a id="decimal-place"></a>
## A.18 Decimal places are fractional places

**Prerequisites.** Unit 13: equivalent fractions. Unit 2: place value.

**Vocabulary.** **Decimal point:** separator between the ones place and fractional places. **Tenth, hundredth:** one of ten or one hundred equal parts of a unit. **Terminating decimal:** a decimal with finitely many nonzero places.

A ruler divides a unit into tenths and then divides each tenth into hundredths. The place immediately right of the point contributes tenths; the next contributes hundredths. Each rightward step makes the place one tenth as large. Decimal notation uses the same grouping idea as whole-number notation, continuing into fractional parts.

We say $0.25=2/10+5/100$ as “zero point two five equals two tenths plus five hundredths.” Read digits after the point individually to avoid ambiguity. Convert two tenths into twenty hundredths before adding: twenty-five hundredths is one quarter. A decimal is a representation of a number, not a separate kind of quantity. Construct `Fraction("0.25")` from decimal text to preserve the exact decimal value in Python.

**Worked calculation.** Read `307.25` by places. Three hundreds, zero tens and seven ones account for three hundred seven. Two tenths and five hundredths account for one quarter. The exact number is $307+1/4$. Read `0.205` differently: two tenths, zero hundredths and five thousandths. Those five parts are smaller than the five hundredths in `0.25`, so the values differ.

**Boundary case.** Trailing zeros after a decimal point do not change its value: `0.250` and `0.25` agree. They may communicate measurement resolution, but they do not add amount. An internal zero such as the zero in `0.205` preserves a place and cannot be discarded.

**Python check.** Unit `decimal-place`:

```python
from fractions import Fraction
print(Fraction(2, 10) + Fraction(5, 100))
print(Fraction("307.25"))
print(Fraction("0.205"))
print(Fraction("0.250") == Fraction("0.25"))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit decimal-place
```

**[run here]**

```text
1/4
1229/4
41/200
True
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Expand `4.062` into place contributions and give one exact fraction.
2. Which is larger, `0.09` or `0.1`? Rename both in hundredths.

<details><summary>Explained solutions</summary>

1. Four wholes plus zero tenths plus six hundredths plus two thousandths is four thousand sixty-two thousandths, or $2031/500$ after simplification: numerator two thousand thirty-one, denominator five hundred.

2. One tenth is ten hundredths; nine hundredths is smaller. More written decimal digits does not by itself mean a larger value.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [19. Ratios state what is being compared](#ratio).

<a id="ratio"></a>
## A.19 Ratios state what is being compared

**Prerequisites.** Units 12–17: fractions and division. Unit 18: decimal reading.

**Vocabulary.** **Ratio:** comparison by division. **Part-to-part:** one group relative to another. **Part-to-whole:** one group relative to the total. **Rate:** ratio whose units differ.

A mixture has two red counters for every three blue counters. Write the red-to-blue ratio as $2:3$. We say “two to three.” The colon lists corresponding amounts; the quotient two thirds compares red count with blue count. It is not the red fraction of the total. There are five counters altogether, so the red fraction is two fifths.

Choose a denominator by asking “relative to what?” A ratio can preserve a recipe as the total changes. Doubling both counts preserves the red-to-blue ratio, because it multiplies numerator and denominator together. A rate such as records per second compares different units; unit 24 develops that idea. Ratios with the same numeric values can still mean different things if their denominators refer to different quantities.

**Worked calculation.** Make a mixture of twenty counters in the ratio two red to three blue. One recipe group contains five counters. Twenty contains four such groups because twenty divided by five is four. Multiply each recipe count by four: eight red and twelve blue. Check both the total, eight plus twelve, and the ratio, eight divided by twelve equals two thirds. The red share of the total is eight twentieths, which simplifies to two fifths.

**Boundary case.** A red-to-blue ratio with no blue counters has zero denominator as a quotient, so it is undefined. The red share of a nonempty all-red collection is still one, because its denominator is the total. An empty total cannot define either group's share.

**Python check.** Unit `ratio`:

```python
from fractions import Fraction
print(20 // (2 + 3))
print(2 * 4, 3 * 4)
print(Fraction(8, 12))
print(Fraction(8, 20))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit ratio
```

**[run here]**

```text
4
8 12
2/3
2/5
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. A ratio of training to testing records is four to one. What fraction is testing?
2. A mixture has six red and nine blue counters. Reduce the red-to-blue ratio and state the red share.

<details><summary>Explained solutions</summary>

1. One recipe group contains five records. One of the five is testing, so the share is one fifth, not one quarter.

2. Six to nine reduces by three to two to three. The total is fifteen, so red occupies six fifteenths, or two fifths.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [20. Percent means per hundred](#percent).

<a id="percent"></a>
## A.20 Percent means per hundred

**Prerequisites.** Unit 19: part-to-whole ratios. Unit 18: decimal places.

**Vocabulary.** **Percent:** a ratio expressed per hundred, written $\%$. **Proportion:** a part-to-whole fraction. **Base:** the whole to which a percentage refers.

Three successes out of eight trials gives proportion three eighths. Percent notation asks how many successes there would be per hundred at the same proportion. Multiply the proportion by one hundred to obtain the numerical percentage. We say $3/8=37.5\%$ as “three eighths equals thirty-seven point five percent.” The percent sign includes division by one hundred; it is part of the meaning.

To find an amount from a percentage, reverse that conversion: divide the percentage number by one hundred, then multiply by the base amount. Do not multiply a count directly by the percentage number. Always name the base. The same percentage applied to two different bases produces different counts. A percentage need not be a whole number even when the original counts are whole numbers.

**Worked calculation.** Select twelve point five percent of two hundred forty records. Convert the percentage to proportion $12.5/100=1/8$. One eighth of two hundred forty is thirty. Check by dividing thirty by two hundred forty; you recover one eighth. The displayed percentage is a different representation of that exact fraction, not an additional thirty-seven point five or twelve point five records.

**Boundary case.** Zero percent is none; one hundred percent is the entire base. Percentages above one hundred can describe a relative size, such as a new size compared with an old one. They cannot describe a subset of the same whole without overlap or a changed interpretation.

**Python check.** Unit `percent`:

```python
from fractions import Fraction
print(Fraction(3, 8) * 100)
print(Fraction("12.5") / 100)
print(Fraction("12.5") / 100 * 240)
print(Fraction(30, 240))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit percent
```

**[run here]**

```text
75/2
1/8
30
1/8
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. What is fifteen percent of eighty? Check the share.
2. Seven of twenty predictions are correct. Express the proportion as a decimal and a percentage.

<details><summary>Explained solutions</summary>

1. Fifteen per hundred is three twentieths. Multiplying by eighty gives twelve. Twelve divided by eighty is three twentieths, which is fifteen percent.

2. Seven twentieths is thirty-five hundredths, or `0.35`. Multiplying the proportion by one hundred gives thirty-five percent.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [21. Percentage change and percentage points](#percent-change).

<a id="percent-change"></a>
## A.21 Percentage change and percentage points

**Prerequisites.** Unit 20: proportions, percentages and bases.

**Vocabulary.** **Relative change:** change divided by the original amount. **Percentage point:** one unit on the numerical percent scale. **Multiplier:** one plus the relative increase, or one minus the relative decrease.

An accuracy rises from forty percent to fifty percent. The numerical percent scale rose by ten percentage points. Relative to its original value, the increase is ten divided by forty, or twenty-five percent. The two descriptions use different denominators. We say $50\%-40\%=10$ percentage points as “fifty percent minus forty percent is ten percentage points.” For a relative increase, explicitly say “relative to the original forty percent.”

For an amount, a twenty percent increase keeps all of the original and adds one fifth of it. Thus multiply by $1+1/5=6/5$. A twenty percent decrease keeps four fifths. Sequential changes use sequential bases; they do not generally cancel.

**Worked calculation.** A stock of one hundred records grows by twenty percent. Twenty additional records give one hundred twenty. It then shrinks by twenty percent of the new stock. One fifth of one hundred twenty is twenty-four, so ninety-six remain. Equivalently multiply by six fifths and then four fifths. Their product is twenty-four twenty-fifths, less than one, which explains the net loss.

**Boundary case.** Relative change from a zero original value is undefined because it divides by zero. A percentage-point difference between two rates can still be defined when one rate is zero. A hundred percent decrease leaves zero; do not attempt to undo it by a finite percentage increase of zero.

**Python check.** Unit `percent-change`:

```python
from fractions import Fraction
print(50 - 40)
print(Fraction(50 - 40, 40) * 100)
print(100 * Fraction(6, 5))
print(100 * Fraction(6, 5) * Fraction(4, 5))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit percent-change
```

**[run here]**

```text
10
25
120
96
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. A count grows from eighty to one hundred. Find its relative increase.
2. A success rate falls from sixty percent to forty-five percent. Give the percentage-point fall and the relative decrease.

<details><summary>Explained solutions</summary>

1. The change is twenty; divide by the original eighty to get one quarter, or twenty-five percent.

2. The fall is fifteen percentage points. Divide fifteen by the original sixty to get one quarter, a twenty-five percent relative decrease.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [22. The ordinary mean gives each observation equal weight](#mean).

<a id="mean"></a>
## A.22 The ordinary mean gives each observation equal weight

**Prerequisites.** Unit 4: adding amounts. Unit 7: sharing a total equally. Unit 12: exact fractional shares.

**Vocabulary.** **Observation:** one recorded value. **Total:** sum of the recorded values. **Mean:** total divided by the number of equally weighted observations. **Equal weight:** each recorded value contributes once.

Three trials earn two, four and six points. You want one score describing their equal-share level. First retain every trial's contribution by adding the points. Then share that total among as many equal portions as there were trials. The amount per portion is the mean. It describes a redistribution of the total; it need not be an actual recorded score.

We say $(2+4+6)/3=4$ as “two plus four plus six, all divided by three, equals four.” The denominator is three because there are three observations, not because three is a convenient number to divide by. Parentheses group the entire total. Writing $2+4+6/3$ would divide only the last score and would fail to share the total.

Here “equally weighted” means you count each trial once. Do not count the highest score twice just because it is larger. Larger recorded values already contribute more points to the total. The number of observations and the amount of points answer different questions. In the next unit, groups of unequal size will require reconstructing how many observations each group represents.

**Worked calculation.** Two plus four gives six points, and adding six gives twelve. There are three trials, so divide twelve by three to get four points per trial. Check by reconstructing the total: three equal scores of four contribute twelve. The mean four lies between the smallest score two and the largest score six. This is a scale check: an equal-share value outside the observed range would not preserve that total. The mean can still be fractional if the total cannot be shared into a whole number of points per trial.

**Boundary case.** Two observed zero scores have mean zero because their total is zero and their count is two. No observations is different: its denominator would be zero, so its mean is undefined. One observation has itself as its mean. Always count observations, including recorded zeros, rather than counting only nonzero values.

**Python check.** Unit `mean`:

```python
from fractions import Fraction
print(2 + 4 + 6)
print(Fraction(2 + 4 + 6, 3))
print(4 + 4 + 4)
print(Fraction(0 + 0, 2))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit mean
```

**[run here]**

```text
12
4
12
0
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Find the mean of the three recorded scores one, three and eight. Explain why you divide by three.
2. Two trials score five and nine. Find their mean. If two additional recorded trials both score zero, should their observations be omitted?

<details><summary>Explained solutions</summary>

1. The total is one plus three plus eight, or twelve. Three observations share that total, so the mean is four. Four times three reconstructs twelve, even though no trial recorded four.

2. The first two trials total fourteen, so their mean is seven. Recorded zeros are observations: four trials still total fourteen, giving fourteen fourths, or seven halves. Omitting them changes the question.

</details>

**Ready for the next step?** Explain the worked calculation without reading it. Then solve a fresh example and explain which conditions its answer needs. If either the operation's meaning or its boundary is unclear, revisit this unit before continuing.

Next: [23. Averages must retain their weights](#weighted).

<a id="weighted"></a>
## A.23 Averages must retain their weights

**Prerequisites.** Unit 22: the ordinary equal-weight mean. Units 15–20: fraction operations and percentages.

**Vocabulary.** **Weight:** contribution assigned to an observation or group. **Weighted mean:** weighted total divided by total weight.

A group of ten predictions has seven successes. Another group of ninety predictions has forty-five successes. Their success rates are seven tenths and one half. Averaging those two rates equally would give each group the same influence, although one group contains more predictions. Decide what you want to average: groups or individual predictions.

We say $(7+45)/(10+90)=52/100$ as “seven plus forty-five, all divided by ten plus ninety, equals fifty-two hundredths.” The denominator accounts for every prediction. Alternatively multiply each group's rate by its count, add the resulting success counts, then divide by the combined count. Those counts are the weights. The weighted mean is therefore not a special magic formula: it reconstructs the total that the individual observations imply.

**Worked calculation.** The small group's seven tenths times ten recovers seven successes. The large group's one half times ninety recovers forty-five. Their sum is fifty-two successes in one hundred predictions, giving fifty-two percent. Equal averaging of the group rates instead gives sixty percent; that answers the question of the mean of two group rates. It does not report pooled accuracy.

**Boundary case.** A zero-sized group has no defined empirical rate. It contributes neither successes nor observations to pooled counts. Do not invent a rate for it and then average that rate. A weighted mean requires nonzero total weight; for this counting interpretation weights are nonnegative.

**Python check.** Unit `weighted`:

```python
from fractions import Fraction
small, large = Fraction(7, 10), Fraction(45, 90)
print((small + large) / 2)
print(small * 10 + large * 90)
print((7 + 45) / (10 + 90))
print(Fraction(7 + 45, 10 + 90) * 100)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit weighted
```

**[run here]**

```text
3/5
52
0.52
52
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. A group of two scores has mean three; a group of six scores has mean seven. Find the mean of all eight scores.
2. Three groups have means two, eight and five, and sizes two, one and three observations. Find the mean of all six observations.

<details><summary>Explained solutions</summary>

1. The groups contribute totals six and forty-two. Divide their sum forty-eight by eight scores to obtain six. The mean of the two group means would incorrectly give the groups equal weight.

2. Reconstruct the totals: two times two is four; eight times one is eight; five times three is fifteen. Add them to get twenty-seven. Divide by the total count six to get twenty-seven sixths, or nine halves. Each group mean is weighted by its observation count.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [24. Units belong in the calculation](#units).

<a id="units"></a>
## A.24 Units belong in the calculation

**Prerequisites.** Unit 19: ratios and rates. Unit 16: multiplying scales.

**Vocabulary.** **Unit:** an agreed size for a measurement. **Conversion factor:** a ratio of equal quantities expressed in different units. **Dimension:** kind of quantity, such as time or length.

A delay of two seconds and a delay of five hundred milliseconds are both times, but their numerical values use different units. Convert before adding. One second equals one thousand milliseconds. The factor one thousand milliseconds per second is a ratio of equal amounts: it changes the representation, not the duration.

We say $2\,\mathrm{s}\times1000\,\mathrm{ms}/\mathrm{s}=2000\,\mathrm{ms}$ as “two seconds times one thousand milliseconds per second equals two thousand milliseconds.” The seconds unit in the numerator cancels the seconds unit in the denominator. Cancellation means the same conversion is applied to numerator and denominator; it does not mean units are decorative labels that can be erased arbitrarily.

**Worked calculation.** Two seconds converts to two thousand milliseconds. Add five hundred milliseconds to get two thousand five hundred milliseconds. Divide by one thousand milliseconds per second to rename it as two and a half seconds. For a run processing one hundred twenty records in three seconds, divide records by seconds to get forty records per second. Multiplying that rate by three seconds reconstructs the record count.

**Boundary case.** Adding a duration to a record count has no common unit and no ordinary meaning. A zero duration cannot serve as the denominator of a finite observed rate. A zero record count over a positive duration gives a zero rate. Python's plain numbers do not enforce units; names and comments must retain them.

**Python check.** Unit `units`:

```python
from fractions import Fraction
print(2 * 1000 + 500)
print(Fraction(2500, 1000))
print(Fraction(120, 3))
print(40 * 3)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit units
```

**[run here]**

```text
2500
5/2
40
120
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Convert one and a half minutes to seconds using sixty seconds per minute.
2. A rate is eight records per second. How many records take five seconds at that constant rate? State the unit cancellation.

3. A system processes ten records in two seconds, then ninety in nine seconds. Find the overall records per second; explain why equally averaging the two rates fails. State the units of the combined numerator and denominator.

<details><summary>Explained solutions</summary>

1. Multiply three halves of a minute by sixty seconds per minute. Minutes cancel, giving ninety seconds.

2. Eight records per second times five seconds gives forty records. Seconds cancels, leaving records. This assumes the rate remains constant throughout.

3. Add records to get one hundred and elapsed times to get eleven seconds. Overall rate is one hundred elevenths of a record per second. Rates here need time weights: five times two plus ten times nine recovers one hundred records. Records divided by seconds gives records per second. The time weighting preserves both totals; an equal mean of five and ten records per second would describe equally weighted periods rather than the overall run.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [25. Powers abbreviate repeated factors](#powers).

<a id="powers"></a>
## A.25 Powers abbreviate repeated factors

**Prerequisites.** Unit 6: multiplication. Unit 11: operation order.

**Vocabulary.** **Base:** the repeated factor. **Exponent:** number of repetitions for a positive whole-number power. **Power:** the resulting expression or value.

A copying process doubles the number of files at each round. Starting with one file, three rounds give two times two times two files. Write $2^3$. We say “two to the third power.” The base is two and the exponent is three. It is not two times three. Evaluate powers before multiplication or division, then addition or subtraction, unless parentheses override the grouping. Python uses `**` for a power; `^` is a different operator and must not be used here.

For positive integer exponents, the rule $a^m a^n=a^{m+n}$ joins two chains of repeated factors. Adjacent power expressions mean multiplication. We say “a to the m times a to the n equals a to the m plus n.” Here letters stand for a base and two repetition counts; the addition is inside the exponent. Compare that with raising a power to a power, which repeats a whole chain and therefore multiplies the repetition counts.

**Worked calculation.** Two rounds of tripling give $3^2=3\times3=9$. Four more rounds give $3^4=81$. Combining them multiplies nine by eighty-one, giving seven hundred twenty-nine, which is $3^6$. There are six factors of three in the combined chain. Squaring the first result, $(3^2)^2$, instead repeats the two-factor chain twice and gives $3^4=81$.

**Boundary case.** Parentheses distinguish a negative base from a negated power. $(-4)^2$ multiplies negative four by negative four and gives sixteen. $-4^2$ means negate the square of four and gives negative sixteen. For a positive exponent, a zero base gives zero. We address exponent zero next.

**Python check.** Unit `powers`:

```python
print(2 ** 3, 2 * 3)
print(3 ** 2 * 3 ** 4, 3 ** 6)
print((3 ** 2) ** 2)
print((-4) ** 2, -4 ** 2)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit powers
```

**[run here]**

```text
8 6
729 729
81
16 -16
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Expand `5**3` as a product and evaluate it.
2. Compare `2**3 * 2**2` and `(2**3)**2` by counting factors.

<details><summary>Explained solutions</summary>

1. Three factors of five give five times five times five, or one hundred twenty-five.

2. The first expression has five factors of two, giving thirty-two. The second repeats the three-factor chain twice, giving six factors and sixty-four.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [26. Zero and negative exponents](#zero-negative-power).

<a id="zero-negative-power"></a>
## A.26 Zero and negative exponents

**Prerequisites.** Unit 25: power laws. Unit 17: reciprocals.

**Vocabulary.** **Zero exponent:** for nonzero base, the value one. **Negative exponent:** a reciprocal of a positive power. **Reciprocal scale:** a factor that undoes a scale.

Decrease the exponent of a power of two one step at a time. Eight becomes four, then two, then one; each decrease divides by two. Continuing gives one half, then one quarter. This consistent pattern motivates zero and negative exponents. They are not literal negative counts of physical repeated factors.

For nonzero $a$, preserving $a^m/a^n=a^{m-n}$ forces $a^0=1$, since equal nonzero powers divide to one. Continuing below zero forces $a^{-n}=1/a^n$. We say $2^{-3}$ as “two to the negative third power,” meaning one over two cubed. A negative exponent does not make a positive base negative. It changes the size by taking a reciprocal.

**Worked calculation.** Ten cubed is one thousand. To undo multiplication by one thousand, multiply by one thousandth. Therefore $10^{-3}=1/1000$. Two to the negative third is one over eight. In exact Python arithmetic build the reciprocal with `Fraction(1, 2**3)`; using an integer base with a negative exponent instead produces a float. Both can display the same value in this example, but their representations differ.

**Boundary case.** Zero cannot have a negative power in this arithmetic because its reciprocal would divide by zero. Python assigns `0**0` the value one for its computational convention. That convention does not establish a unique value for every limiting expression involving zero powers; do not use it to bypass a mathematical domain assumption.

**Python check.** Unit `zero-negative-power`:

```python
from fractions import Fraction
print(2 ** 3, 2 ** 2, 2 ** 1, 2 ** 0)
print(Fraction(1, 2), Fraction(1, 2 ** 2), Fraction(1, 2 ** 3))
print(Fraction(1, 10 ** 3))
print(2 ** -3)
print(0 ** 0)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit zero-negative-power
```

**[run here]**

```text
8 4 2 1
1/2 1/4 1/8
1/1000
0.125
1
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Write five to the negative second as an exact fraction.
2. Explain why `3**0` equals one, then evaluate `(1/3)**2` exactly.

<details><summary>Explained solutions</summary>

1. Five squared is twenty-five, so its reciprocal is one twenty-fifth. The sign of the exponent does not negate that value.

2. Three squared divided by itself is one, and the quotient law gives three to exponent zero. Squaring one third multiplies its numerator and denominator separately to give one ninth.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [27. The principal square root undoes a square](#roots).

<a id="roots"></a>
## A.27 The principal square root undoes a square

**Prerequisites.** Unit 25: squaring means multiplying two copies. Unit 10: every real square is nonnegative. Unit 12: fractions.

**Vocabulary.** **Square root:** the nonnegative value whose square gives a specified nonnegative number. **Principal:** the agreed nonnegative choice denoted by the root symbol. **Radicand:** the value under the root sign.

A square covers nine square units. How long is one side? A side length of three units gives that area because three times three is nine. The area is the radicand; the side length is its square root. The root reverses the squaring operation in this nonnegative setting. It does not mean divide the area by two.

We say $\sqrt9=3$ as “the principal square root of nine equals three.” The symbol asks for one nonnegative value. That sign choice is part of the definition: the symbol does not instruct you to list every signed number that squares to nine. The next unit will ask that different question. Here concentrate on finding the nonnegative candidate and checking its square.

`import math` loads Python's mathematical functions. `math.sqrt(...)` returns a floating-point square-root check. The selected examples have exact displayed roots; a matching finite display is not a general proof about root arithmetic. For an unfamiliar radicand, an approximate root can still help you estimate a candidate while an exact symbolic root keeps the value unchanged.

**Worked calculation.** Find the principal root of one quarter. Try one half: multiplying one half by one half gives one quarter, because the two numerator ones multiply to one and the two denominator twos multiply to four. One half is nonnegative, so it meets both parts of the definition. A quarter itself fails the check: a quarter times a quarter is one sixteenth. Therefore the root is one half. For forty-nine, seven times seven is forty-nine and seven is nonnegative, so its principal root is seven. Always check both the square and the chosen sign.

**Boundary case.** Zero has principal square root zero. A negative radicand has no square root on the ordinary real number line: multiplying a positive value by itself gives a positive result, multiplying a negative value by itself also gives a positive result, and zero squares to zero. None produces a negative radicand. Complex values belong to the later linked chapter; do not quietly change the allowed number system here.

**Python check.** Unit `roots`:

```python
import math
print(math.sqrt(9))
print(math.sqrt(49))
print(math.sqrt(0.25))
print(math.sqrt(0))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit roots
```

**[run here]**

```text
3.0
7.0
0.5
0.0
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Find the principal square root of thirty-six. Verify both its square and its sign.
2. Find the principal square root of one ninth. Why is one ninth itself not the answer?

<details><summary>Explained solutions</summary>

1. Six times six is thirty-six, and six is nonnegative, so the principal root is six. A negative candidate would fail the sign condition of this symbol.

2. One third times one third is one ninth and one third is nonnegative. Squaring one ninth instead gives one eighty-first, so it fails the reconstruction check.

</details>

**Later depth.** Cube roots, fractional exponents and root distribution are developed in [Math 1: powers and roots](00_math_foundations_1_numbers_algebra_functions.md#powers). The connection to absolute value is developed in [Math 1: distance](00_math_foundations_1_numbers_algebra_functions.md#absolute). [Complex numbers](00_math_foundations_1_numbers_algebra_functions.md#complex) extend the number system for negative radicands. These are later lessons, not extra rules to memorize in this unit.

**Ready for the next step?** Explain the worked calculation without reading it. Then solve a fresh example and explain which conditions its answer needs. If either the operation's meaning or its boundary is unclear, revisit this unit before continuing.

Next: [28. A square equation can ask for both signs](#square-equations).

<a id="square-equations"></a>
## A.28 A square equation can ask for both signs

**Prerequisites.** Unit 27: the principal square-root definition. Units 8 and 10: opposites and signed products.

**Vocabulary.** **Unknown:** a value the question asks us to find. **Solution:** a value making an equation true. **Candidate:** a proposed solution to check. **Principal root:** the single nonnegative choice of the root symbol.

A calibration rule says a signed value, multiplied by itself, must give forty-nine. The sign is allowed to be positive or negative; this is not a question about a physical side length. Use the letter $x$ to name the unknown value. The question is $x^2=49$. It asks for every allowed candidate satisfying the equality. A root symbol asks for a selected nonnegative value instead.

We say $x^2=49$ as “x squared equals forty-nine.” We say $\sqrt{49}=7$ as “the principal square root of forty-nine equals seven.” Do not insert a plus-or-minus choice into the value of that root symbol. The equation asks a broader question; its two signed solutions can be written as $x=7$ or $x=-7$.

To justify the two choices, a nonnegative candidate must be the unique principal root, seven. For a negative candidate, take its positive opposite. The signed-product rule says the candidate and its opposite have equal squares. Its opposite must therefore be seven, making the negative candidate negative seven. This is a reason for the two signs, rather than a rule guessed from one successful substitution.

**Worked calculation.** Test positive seven: seven times seven gives forty-nine, so it is a solution. Test negative seven: negative times negative is positive, and the size is still seven times seven, so the result is also forty-nine. Both satisfy the equation. However, only positive seven satisfies the root symbol's nonnegative choice. The same calculation thus supports two different answers depending on which question was asked. State the question first, then list its allowed solutions.

**Boundary case.** For $x^2=0$, both sign names refer to the same number because negative zero equals zero. The equation has one distinct solution, not two copies of zero. For a negative right-hand side there is no solution among real number-line values, because every such square is nonnegative. Later complex-number work changes that domain explicitly.

**Python check.** Unit `square-equations`:

```python
import math
print(math.sqrt(49))
print(7 ** 2, (-7) ** 2)
print(0 ** 2, (-0) ** 2)
print(5 ** 2, (-5) ** 2)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit square-equations
```

**[run here]**

```text
7.0
49 49
0 0
25 25
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Find all real solutions of a value squared equal to twenty-five. Then give the principal square root of twenty-five.
2. An equation asks for a value squared equal to zero. A learner lists positive zero and negative zero as two solutions. Repair the answer, then compare with a value squared equal to sixteen.

<details><summary>Explained solutions</summary>

1. Positive five and negative five both square to twenty-five. The equation therefore has those two solutions; the principal root is only positive five.

2. Zero is its own opposite, so there is one distinct solution. For sixteen the two distinct solutions are positive four and negative four. The principal root remains positive four.

</details>

**Ready for the next step?** Explain the worked calculation without reading it. Then solve a fresh example and explain which conditions its answer needs. If either the operation's meaning or its boundary is unclear, revisit this unit before continuing.

Next: [29. Scientific notation separates size from scale](#scientific).

<a id="scientific"></a>
## A.29 Scientific notation separates size from scale

**Prerequisites.** Units 18 and 26: decimal places and signed exponents.

**Vocabulary.** **Scientific notation:** a nonzero value written as a coefficient times an integer power of ten. **Normalized coefficient:** its size after removing any negative sign is at least one and less than ten. **Order of magnitude:** a power-of-ten scale.

A very small duration can have many zeros before its first nonzero digit. A very large count can have many trailing places. Scientific notation makes the scale explicit. We say $3.0725\times10^2$ as “three point zero seven two five times ten to the second power.” Multiplying the coefficient by one hundred gives three hundred seven point two five.

Normalization places the decimal point after the first nonzero digit of the coefficient. Every move left in the written original must be compensated by a factor of ten in the exponent. A move right requires an inverse factor. This preserves value; it is not a rule about moving a dot without accounting for the multiplier. Python `1e-3` reads as one times ten to the negative third, not as the mathematical constant e. The check's `f"{307.25:.4e}"` requests a scientific display with four digits after the decimal point; it controls the printed representation.

**Worked calculation.** The value `0.000081` equals eighty-one millionths. Move its point five places right to write coefficient `8.1`. To compensate, multiply by $10^{-5}$, giving $8.1\times10^{-5}$. Exactly, $81/10^6=(81/10)/10^5$. For `307.25`, move the point two places left; multiply the coefficient `3.0725` by $10^2$ to preserve the value.

**Boundary case.** Zero has no normalized coefficient under the nonzero definition. Write it as zero. Negative values use a negative coefficient, with the normalization condition applied to its size after removing the negative sign. Scientific notation changes representation, not precision: it does not recover digits already lost by rounding.

**Python check.** Unit `scientific`:

```python
from fractions import Fraction
print(Fraction(81, 10 ** 6))
print(Fraction("8.1") / 10 ** 5)
print(Fraction("3.0725") * 10 ** 2)
print(f"{307.25:.4e}")
print(1e-3)
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit scientific
```

**[run here]**

```text
81/1000000
81/1000000
1229/4
3.0725e+02
0.001
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Write `62000` in normalized scientific notation and reconstruct it.
2. Write `0.0045` in normalized scientific notation. Explain the sign of the exponent.

<details><summary>Explained solutions</summary>

1. The coefficient is `6.2` and exponent four: six point two times ten thousand gives sixty-two thousand.

2. Four point five times ten to the negative third equals four point five thousandths. The original is smaller than one, so the power-of-ten multiplier must be a fraction.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [30. Exact values, repeating digits and irrational values](#exact).

<a id="exact"></a>
## A.30 Exact values, repeating digits and irrational values

**Prerequisites.** Units 12–18 and 27: fractions, decimals and roots.

**Vocabulary.** **Rational number:** a quotient of integers with nonzero denominator. **Repeating decimal:** digits that recur indefinitely from some position. **Irrational number:** a real value that is not any such integer quotient. **Approximation:** a nearby value used in place of the exact value.

One third is an exact rational value. Writing only six threes after its decimal point gives an approximation, because the finite numeral omits the continuing digits. “Infinite decimal” is not a synonym for irrational: one third is rational and repeats forever in decimal notation. A finite decimal is always rational, because its digits can be placed over a suitable power of ten.

We say $1/3\approx0.333333$ as “one third is approximately zero point three three three three three three.” The approximate sign $\approx$ records that we changed the value. The equality sign would make a false exact claim. A symbolic expression such as $\sqrt2$ can name an exact value even when its decimal digits cannot be finished. Its irrationality requires a proof, which Math 1 develops after teaching proof methods.

**Worked calculation.** Six threes represent $333333/1000000$. Subtract this from the exact third using a common denominator of three million. One third is one million three-millionths. The finite decimal is nine hundred ninety-nine thousand nine hundred ninety-nine three-millionths. The gap is one three-millionth, strictly positive. Extra displayed digits make the gap smaller here, but do not turn the finite decimal into the exact third.

**Boundary case.** One half has a terminating decimal, so `0.5` is exact as a decimal numeral. A screen showing an apparently nonrepeating prefix cannot prove irrationality: it reveals only a finite prefix. Also distinguish mathematical representation error from measurement uncertainty; even an exact fraction may describe an uncertain measured quantity.

**Python check.** Unit `exact`:

```python
from fractions import Fraction
print(Fraction(1, 3) - Fraction("0.333333"))
print(Fraction("0.5") == Fraction(1, 2))
print(Fraction("0.125"))
print(Fraction(1, 3))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit exact
```

**[run here]**

```text
1/3000000
True
1/8
1/3
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Find the exact gap between one third and `0.33`.
2. Is `0.125` rational? Give its integer ratio in simplest form. Does a long display of a root prove irrationality?

<details><summary>Explained solutions</summary>

1. `0.33` is thirty-three hundredths, or ninety-nine three-hundredths. One third is one hundred three-hundredths. The gap is one three-hundredth.

2. It equals one eighth, so it is rational. A long finite display cannot exclude every integer ratio; that exclusion needs a proof.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [31. Stored floats and exact mathematical arithmetic](#represented).

<a id="represented"></a>
## A.31 Stored floats and exact mathematical arithmetic

**Prerequisites.** Unit 30: exact versus approximate values. Unit 4: associative addition.

**Vocabulary.** **Float:** a finite floating-point representation, typically binary. **Rounding:** choosing a nearby representable value. **Associative:** grouping does not change a result. **Representation error:** difference between a stored value and the intended exact value.

A computer must use a finite representation. Some exact fractions fit that representation and others do not. One half has a finite binary representation; one tenth repeats in binary. This is about the chosen base, not about whether the intended value is rational. Python floats store a nearby binary value, and further arithmetic can round again.

We say $1/10+2/10=3/10$ as an exact statement about fractions. The corresponding float calculation need not compare equal to the stored float written `0.3`. `Fraction(1, 10)` names the intended rational directly. `Fraction("0.1")` names the exact written decimal. `Fraction(0.1)` instead names the already stored binary value. Choosing the constructor is choosing the question.

**Worked calculation.** Exact fractions add one tenth and two tenths to get three tenths. The float check displays a slightly different decimal and equality returns false. Next add a very large value, its negative and one. Cancelling the large pair first leaves one. Adding one to the large negative first loses the small contribution to rounding; cancelling afterward gives zero. This is one counterexample to associativity of stored float addition, not a claim that every regrouping fails.

**Boundary case.** A comparison that passes for one half does not establish exactness for every fraction. A tiny numerical discrepancy also does not automatically invalidate a model: choose an error tolerance appropriate to the quantity and the question. Here the goal is to detect the distinction, not to prescribe a universal tolerance.

**Python check.** Unit `represented`:

```python
from fractions import Fraction
print(Fraction(1, 10) + Fraction(2, 10))
print(0.1 + 0.2, 0.1 + 0.2 == 0.3)
print(Fraction(0.1) == Fraction(1, 10))
a, b, c = 1e16, -1e16, 1.0
print((a + b) + c, a + (b + c))
print(Fraction(0.5) == Fraction(1, 2))
```

**Run this unit in the terminal reader.** Press `r` in this unit, or run its command from the repository root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --unit represented
```

**[run here]**

```text
3/10
0.30000000000000004 False
False
1.0 0.0
True
```

**Independent practice.** Before opening the solutions, write the calculation and one sentence justifying each step.

1. Compare `Fraction("0.2")` with `Fraction(1, 5)`. What question would `Fraction(0.2)` answer instead?
2. A run reports a rounded duration `0.33` seconds for an intended duration of one third of a second. Is the displayed decimal exact? Can making it a Fraction recover omitted digits?

<details><summary>Explained solutions</summary>

1. Both exact constructions name one fifth. Constructing from float `0.2` describes the stored binary value, which differs from one fifth.

2. The display is smaller by one three-hundredth of a second. Converting that finite display into an exact fraction preserves thirty-three hundredths; it cannot recover the discarded digits of the original intended value.

</details>

**Ready for the next step?** Explain this unit's worked calculation without reading it, then solve the first exercise with different input values. If you cannot name the operation's meaning or its boundary case, reread this unit before continuing.

Next: [Return to the main textbook with the reading route below](#return-route).

<a id="return-route"></a>
## Return to Math 1 without losing the formal material

You now have arithmetic meanings for the names used in the main book. Its first six sections remain compact reference summaries. Revisit them after this sequence, rather than treating their formal definitions as your first introduction. All existing main-book anchors remain available.

| Main-book anchor | Expanded preparation here | What to do with the remaining depth |
|---|---|---|
| [numbers](00_math_foundations_1_numbers_algebra_functions.md#numbers) | Units 1, 8, 12 and 30–31 | Read the number-system names now. Return to the complete ordered field and least-upper-bound paragraph after sets, logic and proofs; it is advanced structure, not an arithmetic entry requirement. |
| [place](00_math_foundations_1_numbers_algebra_functions.md#place) | Units 2, 18 and 29 | Reconstruct the decimal and scientific representations independently. |
| [signed](00_math_foundations_1_numbers_algebra_functions.md#signed) | Units 8–11 and 25 | Revisit precedence after learning powers. |
| [fractions](00_math_foundations_1_numbers_algebra_functions.md#fractions) | Units 12–17 and 19 | Separate part-to-part ratios from part-to-whole fractions. |
| [percent](00_math_foundations_1_numbers_algebra_functions.md#percent) | Units 20–24 | Check the base, the weighting population and the units before choosing a formula. |
| [powers](00_math_foundations_1_numbers_algebra_functions.md#powers) | Units 25–29 | Fractional powers need domain care. Keep the root choice explicit. |

Continue with [variables, expressions and equations](00_math_foundations_1_numbers_algebra_functions.md#equations). Then learn [sets](00_math_foundations_1_numbers_algebra_functions.md#sets), [logic](00_math_foundations_1_numbers_algebra_functions.md#logic), [direct proofs](00_math_foundations_1_numbers_algebra_functions.md#direct) and [contradiction and induction](00_math_foundations_1_numbers_algebra_functions.md#contradiction). Those sections teach the language needed to discuss general claims, including why the square root of two is irrational. After that, revisit the real-number completeness paragraph and read [sequences and convergence](00_math_foundations_1_numbers_algebra_functions.md#series). In that context “bounded above” and “least upper bound” have mathematical objects to refer to. The existing main-book rigor remains available; this route changes when you encounter it.

The [whole-course teaching-depth contract](../TEACHING_DEPTH.md) describes the same decomposition for CS, NN and Transformer material. It records targets for future editing, not a claim that those chapters have been rewritten. Choose your next topic from your current questions; arithmetic has no permanent priority over the rest of the course.

## 🔬 Do: does changing representation change the answer?

Before running, predict whether adding one tenth repeatedly gives exactly the intended whole in stored float arithmetic. Choose your own positive repetition count, write its exact fractional target first, and predict the sign of any discrepancy. The command below uses a fresh repeated-addition experiment rather than the worked calculations above. Write a filled-in `Prediction: ...` field and your reason in `work/day0/math_foundations_1a_arithmetic/log.md` before continuing. The terminal reader checks this exact log file; notes in another folder do not unlock its prediction gate. Keep this prediction separate from the solutions.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/arithmetic_steps.py --experiment
```

The metric is the difference between the stored sum converted to an exact fraction and the intended exact sum. The output also reports exact equality. The inputs are deterministic: there are no seeds or sampling error bars. The relevant variance source is the choice of representation and arithmetic grouping. Change the repetition count using `--terms 3`, then `--terms 20`, keeping the addend fixed. On paper, explain why the exact sum equals the repetition count divided by ten. Keep your command, output and grouping in `work/day0/math_foundations_1a_arithmetic/notes.md`, and summarize the result in the same lesson's `log.md`. A successful exact equality at one input does not prove a universal law.

What would change your mind? If you claimed every decimal fraction stores exactly, one unequal exact comparison refutes it. If you claimed every regrouping of floats fails, one agreeing regrouping refutes that stronger claim. These experiments do not show that all numerical training is unreliable, nor do they select an error tolerance for a model. They show why a claim must state which arithmetic it concerns.

## 📓 Act: explain a repaired calculation

In your own `work/day0/math_foundations_1a_arithmetic/log.md`, record Date, Question, Prediction, Result, Surprise and Next step. Score your prediction as hit, near or miss and explain the score. Choose a mistake from your paper exercises. Preserve the original attempt, identify the first incorrect equality, and repair it by naming the unit's rule and its assumptions. Solve a fresh example before declaring the gap closed.

Open questions: How does rounding affect [Math 1's geometric sums](00_math_foundations_1_numbers_algebra_functions.md#do)? Why do shapes matter when a scalar calculation becomes [Math 2's vector calculation](00_math_foundations_2_linear_algebra.md)? Those are next topics, not prerequisites for this book.

Submit for critique: use [critique_prompt.md](../code/research/critique_prompt.md) and [rubric.md](../code/research/rubric.md) with your log entry, repaired calculation and raw output. Ask the reviewer to judge meaning, justified steps, boundary cases and the next gap. Record the critique and your response in your own notes. Do not copy author evidence into learner work.

## Sources

All URLs were opened on 2026-12-08. The evidence table, with the supporting phrase from each page, is `runs/review_20261208/cite-g/sources_checked_1a_arithmetic.md`. The pages under `docs.python.org/3/` describe a newer Python than the 3.13 installed here; each cited behaviour was also run on Python 3.13.5 on the laptop. The arithmetic itself is derived in the units and checked by `code/math/test_arithmetic_steps.py`; the sources below cover the Python behaviour and the floating-point facts.

**Primary sources**

1. *The Python Language Reference*, Python Software Foundation. [Expressions](https://docs.python.org/3/reference/expressions.html): `/` on integers gives a float and `//` applies the floor (A.7, A.11); `**` binds more tightly than a minus sign on its left (A.25); an integer raised to a negative integer gives a float (A.26); `^` is bitwise XOR, not a power (A.25); text compares by character code, not by numeric value (A.3). [Lexical analysis](https://docs.python.org/3/reference/lexical_analysis.html): “Leading zeros in a non-zero decimal number are not allowed” (A.2); the letter `e` in a number means “times ten raised to the power of” (A.29). Accessed 2026-12-08.
2. *The Python Standard Library*, Python Software Foundation. [Built-in Types](https://docs.python.org/3/library/stdtypes.html): “Python defines `pow(0, 0)` and `0 ** 0` to be `1`” (A.26); floats are usually a C double (A.31). [Built-in Functions](https://docs.python.org/3/library/functions.html): `len` counts items (A.1); `int("0307")` accepts leading zeros in text (A.2). [`fractions`](https://docs.python.org/3/library/fractions.html): a `Fraction` from two integers or from decimal text is exact, and a `Fraction` from a float is the stored binary value (A.12, A.18, A.31). [`math`, Python 3.13](https://docs.python.org/3.13/library/math.html): `math.sqrt` (A.27). [Format Specification Mini-Language](https://docs.python.org/3/library/string.html#format-specification-mini-language): the `e` presentation type and its precision (A.29). Accessed 2026-12-08.
3. *The Python Tutorial*, Python Software Foundation. [An Informal Introduction to Python](https://docs.python.org/3/tutorial/introduction.html): “Division (`/`) always returns a float”, `//`, `%`, `**`, and `=` as assignment (A.1, A.6, A.7, A.11, A.25). [Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3/tutorial/floatingpoint.html): “In base 2, 1/10 is the infinitely repeating fraction”; IEEE 754 binary64 has 53 bits of precision (A.30, A.31). Accessed 2026-12-08.

**Secondary sources to expand with**

- David Goldberg, “What Every Computer Scientist Should Know About Floating-Point Arithmetic”, *Computing Surveys*, March 1991, [reprint hosted by Oracle](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): rounding error, the IEEE 754 formats and why regrouping changes a float sum (A.31).
- OpenStax, *Prealgebra 2e*, [book page](https://openstax.org/details/books/prealgebra-2e): a free textbook for more practice on whole numbers, fractions, decimals and percent. Only the landing page was opened; no chapter was checked against the units.
- OpenStax, *Calculus Volume 1*, [§1.5 Exponential and Logarithmic Functions](https://openstax.org/books/calculus-volume-1/pages/1-5-exponential-and-logarithmic-functions): the laws of exponents for every real exponent, which extend A.25 and A.26.

**Unverified claims**

- The operation-order convention as a mathematical convention (A.11): the Python pages confirm how Python groups the operators; no mathematics text was opened for the written convention.
- The rule that school arithmetic leaves 0 to a negative power and 0/0 undefined (A.26, A.7): standard, and Python raises `ZeroDivisionError` for both; no textbook page was opened.
- The square root of two is irrational (A.30): proved in [Math 1, item 12](00_math_foundations_1_numbers_algebra_functions.md#contradiction), not checked against an outside source.

Next: [Math 1: variables, expressions and equations →](00_math_foundations_1_numbers_algebra_functions.md#equations)
