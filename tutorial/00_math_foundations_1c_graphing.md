# Math 1C: Graphing, one idea at a time

> **Level:** 101. Assumes only whole-number and decimal arithmetic, negative numbers and powers from [Arithmetic 1A](00_math_foundations_1a_arithmetic.md). No algebra course, no Python experience and no plotting experience are assumed; each Python and matplotlib step is taught where it first appears.
> **Goal:** Read and draw graphs out loud and on paper, then in Python: plot and read points, compute a table of values with a `for` loop, picture the graph in your head and then plot it, and explain lines, curves, scales and the training graphs used later in the program.
> **Code:** [graphing.py](../code/math/graphing.py) and [tests](../code/math/test_math_graphing.py). · notebook: [notebooks/nb00m_1c_graphing.ipynb](../notebooks/nb00m_1c_graphing.ipynb)
> **Time:** One unit per sitting. Each unit takes about 30 to 60 minutes (unverified estimate) if you type every snippet yourself, which is the intended way.

A **graph** is a picture of numbers. Each number pair becomes a dot at a place on the page, and the shape of all the dots shows how one quantity depends on another. This lesson teaches graphing from the beginning: first one number line, then a flat plane made of two number lines, then dots, lines and curves, then the honest and dishonest ways to draw the same numbers, and finally the four graphs you will meet most often in machine learning (a training-loss curve, activation curves, a loss landscape and a heatmap).

This lesson sits beside three others. [Day 0 primer: graphing](00_primer_graphing.md) is a 90-minute practical session: it reads existing figures and plots archived GPU measurements, and its "eight rules for a figure that tells one truth" apply to everything here. This lesson is the slow mathematical foundation underneath it: what a coordinate means, what a function's graph is, and how to compute every point yourself. [Math 1, Chapter C](00_math_foundations_1_numbers_algebra_functions.md#functions) states the same ideas compactly with formal definitions; read it after this lesson as a summary. [Math 3A](00_math_foundations_3a_change_to_gradient.md) turns the slope of C.7 into a derivative and a gradient; this lesson prepares you for it.

## How each unit is built

Every unit from C.1 to C.23 has the same parts, in the same order, so you always know where you are.

1. **Mental model.** One or two sentences to keep in your head.
2. **In plain words.** The idea, stated in ordinary words, with no symbols yet.
3. **Say it aloud.** Exactly how to speak the notation. Read these lines out loud. Speaking a symbol forces you to know what it means, and later you will need to explain graphs to other people.
4. **How to think.** The questions to ask yourself, in order, every time you draw or read this kind of graph.
5. **By hand.** A small table of values computed row by row on paper, then plotted point by point.
6. **In Python, line by line.** The same table computed with a plain `for` loop and printed. You predict the picture from the printed table. Only then does the program draw it. Every new line is explained. The figure is embedded, and a paragraph tells you what to look at and in what order, so the unit still teaches if the image does not load.
7. **Common mistake.** The mistake beginners make most often here, and a check that catches it.
8. **Check yourself.** One question with a worked solution hidden in a fold. Try it on paper first.

Labels used in this lesson:

- **[run here]** marks a command that was run on the author's laptop. The text block after it is the real, unedited output. You will see the same output when you run it.
- A Python block (it starts with `import` or with ordinary Python lines) is a snippet for you to type into a file. The `[run here]` command after it runs the program's own copy of the same calculation; the tests in [test_math_graphing.py](../code/math/test_math_graphing.py) check that your snippet, the program and this page print exactly the same lines.
- Numbers in the prose come from those outputs. Nothing was typed from memory.

## Reading route

- [Setting up your folder](#setup)
- [🔬 Do: how many samples does a wave need?](#do)
- [C.1 The number line](#c1)
- [C.2 Two number lines make the coordinate plane](#c2)
- [C.3 Plotting a point, reading a point, and your first figure](#c3)
- [C.4 A table of values is a list of points](#c4)
- [C.5 What a function is, and what its graph is](#c5)
- [C.6 Lists, arrays and sample grids](#c6)
- [C.7 Slope: rise over run from two points](#c7)
- [C.8 The equation of a straight line](#c8)
- [C.9 Reading a graph: crossings, rises, falls and turns](#c9)
- [C.10 Parabolas: vertex, symmetry and roots](#c10)
- [C.11 Absolute value and square root](#c11)
- [C.12 The graph of 1/x: a gap and two asymptotes](#c12)
- [C.13 Exponentials and logarithms mirror each other](#c13)
- [C.14 Transformations: shift, stretch and flip](#c14)
- [C.15 Where two graphs meet](#c15)
- [C.16 Scale and honesty: axis limits and aspect ratio](#c16)
- [C.17 Linear and logarithmic axes](#c17)
- [C.18 Too few sample points draw the wrong picture](#c18)
- [C.19 Scatter, line, bar and histogram: four questions](#c19)
- [C.20 Reading a training-loss curve](#c20)
- [C.21 Activation curves: sigmoid, tanh and ReLU](#c21)
- [C.22 A loss-landscape slice with gradient-descent steps](#c22)
- [C.23 A heatmap of a small matrix](#c23)
- [C.24 Before you share a graph: a checklist and the four pitfalls](#c24)
- [📓 Act: the researcher's log](#act)
- [✅ Check yourself](#check)

<a id="setup"></a>
## Setting up your folder

**What a terminal command is.** A **terminal** is a window where you type commands and the computer prints answers. Each line in a `bash` block below is one command. You type it, press Enter, and wait for the prompt to come back. If the Linux terminal is new to you, do the first half of [Day 0 primer: Linux and bash](00_primer_linux_bash.md) first.

**What Python is, in one paragraph.** **Python** is a programming language: a precise way to write instructions that the computer follows from top to bottom. A Python **program** (also called a **script**) is a text file whose name ends in `.py`. The program `.venv/bin/python` inside this repository reads such a file and carries out its lines. This repository's Python already has the two libraries this lesson uses: **NumPy**, for lists of numbers, and **matplotlib**, for drawing.

Run these four commands once, from the top folder of the repository (the folder that contains `tutorial/` and `code/`):

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/start.py day0/math_foundations_1c_graphing
PY="$PWD/.venv/bin/python"
cd work/day0/math_foundations_1c_graphing/code
"$PY" --version
```

Read them aloud and know what each does:

1. `start.py day0/math_foundations_1c_graphing` creates your lesson folder `work/day0/math_foundations_1c_graphing/` with a `log.md` (your research log), a `notes.md`, and the subfolders `code/` and `figures/`. It never overwrites notes you already have: if the folder exists, it stops with a `refusing to overwrite` message and changes nothing. Say: "start the lesson folder for Math 1C graphing."
2. `PY="$PWD/.venv/bin/python"` stores the full path of this repository's Python in a shell **variable** named `PY`. `$PWD` means "the folder I am in now". Say: "PY equals the present working directory, slash dot-venv, slash bin, slash python." You need the full path because the next command moves you away from the top folder.
3. `cd work/day0/math_foundations_1c_graphing/code` moves you ("change directory") into your own code folder. Every snippet you type in this lesson lives here, and every figure your snippets save lands here.
4. `"$PY" --version` runs that Python and prints its version. If it prints `Python 3.13.5` (or another 3.x version), you are ready. The quotation marks protect the path in case it contains spaces.

**How to run a snippet.** Open a text editor, type the snippet exactly, and save it in that folder with the name given in the unit, for example `c01_number_line.py`. Then run it:

```bash
"$PY" c01_number_line.py
```

The output appears in the terminal. If a snippet saves a figure, the PNG file appears in the same folder; open it with your image viewer. When you come back on another day, open a terminal in the repository's top folder and repeat commands 2 and 3 (`start.py` is needed only once).

**How to run the program's copy.** The `[run here]` commands in this lesson run from the repository's top folder, not from your code folder. Open a second terminal for them, or type `cd -` to jump back to the previous folder. The `table` commands only print; they write no files. The two experiment commands in the 🔬 Do block are the exception: they write into your lesson folder, at the path given after `--out`.

> **Mental model:** Your snippet and the program's `table` command are two independent calculations of the same table. When both print the same lines, you have evidence that you typed the snippet correctly.

<a id="do"></a>
## 🔬 Do: record a prediction before you start

**Question.** A computer never draws a curve. It computes the curve at a list of input values (the **samples**), places a dot at each one, and joins neighbouring dots with short straight segments. How many equally spaced samples does a smooth wave need before the straight-segment drawing is everywhere within 0.01 of the true wave?

**Predict:** for the wave $y=\sin(x)$ drawn between $x=0$ and $x=4\pi$ (two full waves; C.18 explains what $\sin$ is, and for now you need only its shape: it rises to 1, falls to −1 and comes back to 0, twice), which is the smallest number of samples from the list 5, 9, 17, 33, 65, 129 for which the largest gap is below 0.01? Also predict: when the number of gaps between samples doubles (5 → 9 → 17 → …), does the largest gap halve, fall to about a quarter, or do something else? Write both answers in the `Prediction:` field of `work/day0/math_foundations_1c_graphing/log.md` before continuing. The terminal lesson reader checks that this field is filled before it lets you run later sections.

Prediction: ____ (write it in your log before continuing)

**Research move: measure the error of a picture against a known truth.** Usually you do not know the true curve, so you cannot check a plot. Here you do, so you can measure exactly how wrong a drawing is. Researchers use the same move when they test a method on synthetic data where the right answer is known before trusting it on real data.

**Hypothesis.** More samples make a better drawing, and the error shrinks in a regular way as the spacing shrinks.

**Design.** The variable you change is the number of samples. The control is the curve itself (always $\sin$, always two waves). The **metric** is the largest vertical gap between the drawing and the true wave, measured at 4001 evenly spaced check points. The **variance source** is the starting position of the wave: each **seed** (a number that fixes a random generator; see [the graphing primer's entry 11](00_primer_graphing.md)) picks a random sideways shift of the wave, so the samples land on different parts of it. Five seeds per sample count give a range (min, median, max) for each row. A replicate with five different seeds tests whether the range is stable.

**Run the experiment [run here].** It takes about a second:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py experiment --out work/day0/math_foundations_1c_graphing/experiment
```

The run prints a table and writes `results.csv` (one row per sample count and seed) and `gaps.png` (the gaps on log axes, which C.17 teaches you to read) into the `--out` folder. Fill in this table in your notes:

| samples | your predicted gap | measured median gap | measured range (min to max) | below 0.01 for every seed? |
|---|---|---|---|---|
| 5 | | | | |
| 9 | | | | |
| 17 | | | | |
| 33 | | | | |
| 65 | | | | |
| 129 | | | | |

**Analysis questions.** Where is the spread across seeds large, and where does it vanish? Why would the starting shift matter more when there are few samples? Compare each row with the row above it: by what factor did the median gap fall?

**What would change your mind.** If adding samples ever made the largest gap clearly larger, the hypothesis "more samples, better drawing" would be wrong for this curve. If the gap did not fall by roughly a factor of four per doubling once the samples are dense, the "regular shrinkage" part would be wrong. The program also prints a column called `bound h^2/8`. That number comes from a theorem about straight-segment drawings, explained in the reference notes below. A measured gap above it would mean a bug in the measurement, not a surprise about the world.

**What this does not show.** It says nothing about curves with sharp corners or jumps (C.11 and C.12 show those), about data with noise (C.20), or about curves that wiggle faster than $\sin$. It measures one wave on one interval.

<details><summary>Author's reference output (open only after you have written your prediction and run your own)</summary>

```text
seeds: 0 1 2 3 4
points  spacing h  bound h^2/8   gap min  gap median   gap max  all below 0.01?
     5     3.1416      1.23370   0.25833     0.87813   0.99761  False
     9     1.5708      0.30843   0.22439     0.26745   0.29209  False
    17     0.7854      0.07711   0.07230     0.07235   0.07607  False
    33     0.3927      0.01928   0.01897     0.01907   0.01919  False
    65     0.1963      0.00482   0.00481     0.00481   0.00481  True
   129     0.0982      0.00120   0.00120     0.00120   0.00120  True
wrote results.csv and gaps.png
```

Reading it: with 5 samples the gap ranges from 0.25833 to 0.99761 depending on the seed, because the samples can land near the peaks (small gap) or near the zero crossings (the drawing is almost flat; C.18 shows this). From 17 samples on, the spread across seeds almost vanishes, and each doubling of the gaps divides the median gap by close to four (0.07235 → 0.01907 → 0.00481 → 0.00120). Sixty-five is the first listed count with every seed below 0.01.

The bound: if the spacing between samples is $h$ and the curve's bending is at most $M$ (for $\sin$, $M=1$; "bending" here means the size of the second derivative, which Math 3 defines), a theorem about straight-line interpolation says no gap exceeds $Mh^2/8$ ([piecewise linear interpolation error estimate](https://cpraveen.github.io/numa/ppinterp), Sources 23). Halving $h$ divides $h^2/8$ by four, which is the factor you measured. The measured gaps sit just under the bound for dense samples, as they should.

</details>

**Then run a replicate [run here].** The command below uses the seeds 11 to 15. Replace them with five whole numbers of your own (not 0 to 4) so that your replicate is your own measurement:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py experiment --seeds 11 12 13 14 15 --out work/day0/math_foundations_1c_graphing/replicate
```

<details><summary>Author's replicate with seeds 11 to 15 (open after your own replicate)</summary>

```text
seeds: 11 12 13 14 15
points  spacing h  bound h^2/8   gap min  gap median   gap max  all below 0.01?
     5     3.1416      1.23370   0.21382     0.56854   0.73615  False
     9     1.5708      0.30843   0.21153     0.28215   0.29282  False
    17     0.7854      0.07711   0.07053     0.07208   0.07608  False
    33     0.3927      0.01928   0.01887     0.01896   0.01915  False
    65     0.1963      0.00482   0.00479     0.00480   0.00481  True
   129     0.0982      0.00120   0.00120     0.00120   0.00120  True
wrote results.csv and gaps.png
```

The rows with 5 samples moved a lot (median 0.87813 before, 0.56854 now): with so few samples the answer depends on luck. The dense rows barely moved, and 65 is again the first count below 0.01 for every seed. A conclusion that survives the replicate is more trustworthy than one that does not.

</details>

Return to this experiment after [C.18](#c18), where you will see a badly sampled wave with your own eyes. Then complete the [📓 Act](#act) block.

<a id="c1"></a>
## C.1 The number line

> **Mental model:** A number line is a ruler that never ends. Every number has exactly one place on it, larger numbers sit to the right, and the distance between two places is the size of their difference.

**Prerequisites.** Negative numbers and the idea that $-3$ is less than $-1$ ([Arithmetic 1A, units 8 and 9](00_math_foundations_1a_arithmetic.md#negative)).

**In plain words.** Draw a straight horizontal line. Pick one spot and call it zero. Pick a fixed length, say one centimetre, and call it one **unit**. Mark a tick every unit to the right of zero and label the ticks 1, 2, 3, and so on. Mark a tick every unit to the left of zero and label them −1, −2, −3, and so on. Now every number has a position: 2 is two units right of zero, −1.5 is one and a half units left of zero, and 0 is at zero itself. The spot labelled zero is called the **origin** of the line. Numbers to the right of zero are **positive**; numbers to the left are **negative**; zero itself is neither.

Three facts make the number line useful:

1. **Order is position.** If $a$ sits to the left of $b$, then $a$ is less than $b$. So $-3 < -1$ because −3 sits further left, even though 3 is bigger than 1.
2. **Equal spacing.** Every unit has the same length. The gap from 0 to 1 is as long as the gap from 7 to 8 or from −5 to −4. A line with unequal gaps is not a number line; C.17 shows a deliberate exception, the logarithmic axis, and how to tell it apart.
3. **Distance is the size of a difference.** The distance from a number to zero is its **absolute value**, written $|a|$. The distance between $a$ and $b$ is $|b-a|$. Distances are never negative.

**Say it aloud.**

- $-1.5$: "negative one point five". Use "negative" for a number that is below zero, and "minus" for the operation of subtraction. $5-2$ is "five minus two"; $-2$ alone is "negative two".
- $-3 < -1$: "negative three is less than negative one".
- $|{-3}|=3$: "the absolute value of negative three is three", or "negative three is three units from zero".
- $|2-(-3)|=5$: "the distance from negative three to two is the absolute value of two minus negative three, which is five".

**How to think.** When you meet a number line, ask in this order:

1. Where is zero? (Everything is measured from it.)
2. How long is one unit, and are the ticks equally spaced? (Check two different gaps.)
3. Which direction is positive? (Almost always right.)
4. For each dot: how far from zero, and on which side?

**By hand.** Place the five numbers −3, −1.5, 0, 2 and 3.5 on a line with ticks from −4 to 4.

| number | side of zero | distance from zero | how to place it |
|---|---|---|---|
| −3 | left | 3 | three ticks left of zero |
| −1.5 | left | 1.5 | one tick left, then half a unit further left |
| 0 | neither | 0 | on zero itself |
| 2 | right | 2 | two ticks right of zero |
| 3.5 | right | 3.5 | three ticks right, then half a unit further right |

The distance from −3 to 2: count the units you walk from −3 to 2. Three units take you from −3 to 0, and two more take you from 0 to 2, so five in total. The formula agrees: $|2-(-3)|=|2+3|=5$. Subtracting a negative number is the same as adding its distance, as Arithmetic 1A unit 9 explains.

**In Python, line by line.** Save this as `c01_number_line.py` in your code folder and run it with `"$PY" c01_number_line.py`.

```python
values = [-3, -1.5, 0, 2, 3.5]
for v in values:
    print(f"position {v:>4}   distance from zero {abs(v):>3}   left of zero? {v < 0}")
print("distance from -3 to 2:", abs(2 - (-3)))
```

Line by line:

- `values = [-3, -1.5, 0, 2, 3.5]` makes a **list**: an ordered collection of values written between square brackets and separated by commas. `values` is a **variable**, a name that now refers to that list. The single `=` means "make this name refer to this value"; it is not a question about equality. Say: "values equals the list negative three, negative one point five, zero, two, three point five."
- `for v in values:` starts a **loop**. It takes each item of the list in order, calls it `v`, and runs the indented lines below once for that item. The colon at the end is required. The next line is **indented** by four spaces; the indentation tells Python which lines belong inside the loop. Say: "for each v in values, do the following."
- `print(...)` displays text. Inside it, `f"..."` is an **f-string**: text in which anything between curly braces `{ }` is computed and inserted. `{v:>4}` inserts `v`, right-aligned in a space four characters wide, so the columns line up. `{abs(v):>3}` inserts the absolute value of `v`; `abs` is Python's built-in absolute-value function. `{v < 0}` inserts the result of the comparison "is v less than zero?", which is one of the two **truth values** `True` or `False`.
- The last line prints a label and then the value of `abs(2 - (-3))`. When `print` gets several items separated by commas, it prints them with one space between them.

Before you run it, predict the five lines on paper. Then run the program's copy:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table number_line
```

```text
position   -3   distance from zero   3   left of zero? True
position -1.5   distance from zero 1.5   left of zero? True
position    0   distance from zero   0   left of zero? False
position    2   distance from zero   2   left of zero? False
position  3.5   distance from zero 3.5   left of zero? False
distance from -3 to 2: 5
```

Every line matches the table by hand. Zero prints `left of zero? False`: zero is not less than zero.

![Five dots on a horizontal number line at -3, -1.5, 0, 2 and 3.5, with integer ticks from -4 to 4](figures/math1c_number_line.png)

**How to look at this figure.** First find the tick labelled 0 near the middle. Then check the spacing: the ticks −4, −3, …, 4 are equally far apart. Then read each dot by its label: −3 and −1.5 sit left of zero, 0 sits on it, 2 and 3.5 sit right of it. The dot at −1.5 is exactly halfway between the ticks −2 and −1; the dot at 3.5 is halfway between 3 and 4. The vertical position means nothing on a number line: all dots sit on the one horizontal line.

**Common mistake.** Ordering negative numbers by their digits: thinking −3 is bigger than −1 "because 3 is bigger than 1". **How to catch it:** picture the line. The number further right is larger. −1 is to the right of −3, so $-1 > -3$. In Python, `print(-3 < -1)` prints `True`.

**Check yourself.** What is the distance between −2.5 and 1.5, and which number is larger? Do it on the number line first, then with the formula.

<details><summary>Worked solution — open after you try</summary>

Walk from −2.5 to 0: that is 2.5 units. Walk from 0 to 1.5: 1.5 more units. Total: 2.5 + 1.5 = 4 units. Formula: $|1.5-(-2.5)|=|1.5+2.5|=|4|=4$. The order of subtraction does not matter for a distance: $|-2.5-1.5|=|-4|=4$ as well. The larger number is 1.5, because it sits to the right.

</details>

Next: [C.2 Two number lines make the coordinate plane](#c2).

<a id="c2"></a>
## C.2 Two number lines make the coordinate plane

> **Mental model:** Cross a horizontal number line with a vertical one at their zeros. Now every spot on the flat page has an address of two numbers: how far across, then how far up.

**Prerequisites.** C.1.

**In plain words.** Take one number line and lay it horizontally. Take a second number line and stand it up vertically, so the two cross at right angles exactly at their zeros. The flat surface around them is the **coordinate plane** (also called the **Cartesian plane**, after René Descartes, whose *La Géométrie* of 1637 joined curves to equations; see Sources 21 and 22). Its parts have names:

- The horizontal number line is the **x-axis**. Positive x is to the right.
- The vertical number line is the **y-axis**. Positive y is up; negative y is down.
- The crossing point of the two axes is the **origin**. It is zero on both lines.
- Any spot on the plane has an address written as an **ordered pair** $(x, y)$: two numbers in parentheses separated by a comma. The first number, the **x-coordinate**, says how far to go across from the origin (right if positive, left if negative). The second number, the **y-coordinate**, says how far to go up (if positive) or down (if negative).

**Why order matters.** "Ordered" means the position in the pair carries meaning. $(3, 2)$ means "3 across, 2 up". $(2, 3)$ means "2 across, 3 up". They are different spots. The convention is fixed everywhere in mathematics and in matplotlib: horizontal first, vertical second. A memory aid: you walk along the hall before you climb the stairs.

**The four quadrants.** The two axes cut the plane into four regions called **quadrants**, numbered with Roman numerals counter-clockwise from the top right:

| quadrant | where | sign of x | sign of y | example |
|---|---|---|---|---|
| I | top right | + | + | (3, 2) |
| II | top left | − | + | (−3, 2) |
| III | bottom left | − | − | (−3, −2) |
| IV | bottom right | + | − | (3, −2) |

A point with $x=0$ lies on the y-axis, and a point with $y=0$ lies on the x-axis. Points on an axis belong to no quadrant. The origin $(0, 0)$ lies on both axes.

**Say it aloud.**

- $(3, -2)$: "the point three, negative two", or more fully "x equals three, y equals negative two". Never "thirty-two" and never "three minus two": the comma separates two numbers.
- "The origin" is the point $(0, 0)$, "zero, zero".
- "Quadrant two" is the top-left region, where x is negative and y is positive.

**How to think.** To decide where a point lives:

1. Look at the sign of the first number. Positive means right of the y-axis, negative means left, zero means on the y-axis.
2. Look at the sign of the second number. Positive means above the x-axis, negative means below, zero means on the x-axis.
3. Combine the two answers to name the quadrant, or say "on an axis".

**By hand.** Classify seven points.

| point | first number | second number | where |
|---|---|---|---|
| (3, 2) | + | + | quadrant I |
| (2, 3) | + | + | quadrant I, but a different spot from (3, 2) |
| (−3, 2) | − | + | quadrant II |
| (−3, −2) | − | − | quadrant III |
| (3, −2) | + | − | quadrant IV |
| (0, 4) | 0 | + | on the y-axis, no quadrant |
| (−2, 0) | − | 0 | on the x-axis, no quadrant |

**In Python, line by line.** Save as `c02_quadrants.py`.

```python
def quadrant(x, y):
    if x == 0 or y == 0:
        return "on an axis (no quadrant)"
    if x > 0 and y > 0:
        return "quadrant I"
    if x < 0 and y > 0:
        return "quadrant II"
    if x < 0 and y < 0:
        return "quadrant III"
    return "quadrant IV"


points = [(3, 2), (2, 3), (-3, 2), (-3, -2), (3, -2), (0, 4), (-2, 0)]
for x, y in points:
    print(f"({x:>2}, {y:>2})  ->  {quadrant(x, y)}")
```

Line by line:

- `def quadrant(x, y):` **defines a function**: a named, reusable block of steps. `quadrant` is its name; `x` and `y` are its **parameters**, the names its inputs will have inside it. The indented lines are the function's body. Defining a function runs nothing yet; it only teaches Python the steps.
- `if x == 0 or y == 0:` asks a question. `==` (two equals signs) means "is equal to" and produces `True` or `False`; a single `=` would instead assign a name. `or` makes the whole question true if either part is true. If the question is true, Python runs the indented line under it.
- `return "on an axis (no quadrant)"` ends the function immediately and hands back that text as the function's result. Text in quotation marks is a **string**.
- The next three `if` blocks test the sign combinations with `>` (greater than), `<` (less than) and `and` (both parts must be true). Because each `return` ends the function, Python reaches the last line only if none of the earlier questions was true; the only case left is x positive and y negative, quadrant IV.
- `points = [(3, 2), ...]` is a list whose items are **tuples**: fixed groups of values in parentheses. Each tuple holds one point.
- `for x, y in points:` takes each tuple and **unpacks** it: the first number goes into `x`, the second into `y`.
- `{quadrant(x, y)}` inside the f-string **calls** the function with this point's numbers and inserts the text it returns.

Predict all seven output lines, then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table quadrants
```

```text
( 3,  2)  ->  quadrant I
( 2,  3)  ->  quadrant I
(-3,  2)  ->  quadrant II
(-3, -2)  ->  quadrant III
( 3, -2)  ->  quadrant IV
( 0,  4)  ->  on an axis (no quadrant)
(-2,  0)  ->  on an axis (no quadrant)
```

![The coordinate plane with axes crossing at the origin, quadrant labels I to IV, and seven labelled points; (3, 2) and (2, 3) are red](figures/math1c_quadrants.png)

**How to look at this figure.** First find the origin, where the two black axes cross. Then read the quadrant labels in the corners: I top right, II top left, III bottom left, IV bottom right, each with its sign pattern. Then compare the two red points: (3, 2) is three across and two up, (2, 3) is two across and three up. They are mirror images across the diagonal, not the same point. Finally find (0, 4) sitting on the vertical axis and (−2, 0) sitting on the horizontal axis.

**Common mistake.** Swapping the coordinates: plotting $(3, 2)$ at 3 up and 2 across. **How to catch it:** say the pair aloud as "x equals three, y equals two" before you move your pencil, and always move across first. After plotting, read the point back: walk down from it to the x-axis and read the first number there.

**Check yourself.** In which quadrant is $(-0.5, -7)$? Where is $(0, -3)$? Is $(4, 1)$ the same point as $(1, 4)$?

<details><summary>Worked solution — open after you try</summary>

$(-0.5, -7)$: the first number is negative, so the point is left of the y-axis; the second is negative, so it is below the x-axis. Left and below is quadrant III. $(0, -3)$: the first number is zero, so the point is on the y-axis, three units below the origin; it is in no quadrant. $(4, 1)$ is four across and one up; $(1, 4)$ is one across and four up. Different spots, so different points.

</details>

Next: [C.3 Plotting a point, reading a point, and your first figure](#c3).

<a id="c3"></a>
## C.3 Plotting a point, reading a point, and your first figure

> **Mental model:** Plotting is walking from the origin: across by x, then up or down by y. Reading is the walk in reverse: drop straight down (or up) to the x-axis, then straight across to the y-axis.

**Prerequisites.** C.2.

**In plain words.** To **plot** a point means to mark its spot on the plane. To **read** a point means to look at a marked spot and work out its coordinates. Both use straight moves parallel to the axes, never diagonal moves.

**Say it aloud.**

- "Plot the point three, negative two": "start at the origin, go right three, then down two, and make a dot."
- "Read this point": "from the dot, drop a vertical line to the x-axis: it lands at three. Draw a horizontal line to the y-axis: it lands at negative two. The point is three, negative two."
- `fig, ax = plt.subplots()`: "fig comma ax equals p-l-t dot subplots". It means "make a new figure with one plotting area; call the figure `fig` and the plotting area `ax`."
- `ax.plot(x, y, "o")`: "ax dot plot x, y, circle marker". It means "in this plotting area, draw a circle at the point (x, y)."

**How to think.** To plot $(x, y)$:

1. Start at the origin.
2. Read x. Move right if it is positive, left if negative, not at all if zero.
3. Read y. From where you stopped, move up if positive, down if negative.
4. Make the dot, and label it with its pair if the graph has few points.
5. Read it back as a check.

**By hand.** Plot $(3, -2)$ and $(-1, 4)$ on squared paper with both axes running from −5 to 5.

| point | first move (across) | second move (up or down) | quadrant |
|---|---|---|---|
| (3, −2) | right 3 | down 2 | IV |
| (−1, 4) | left 1 | up 4 | II |

To read them back, draw a dashed line from each dot straight to each axis. From $(3, -2)$ the vertical dashed line meets the x-axis at 3, and the horizontal dashed line meets the y-axis at −2.

**In Python, line by line.** This is your first figure. Save as `c03_first_points.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

points = [(3, -2), (-1, 4)]
for x, y in points:
    across = "right" if x > 0 else "left"
    up = "up" if y > 0 else "down"
    print(f"({x}, {y}): start at the origin, move {across} {abs(x)}, then {up} {abs(y)}")

fig, ax = plt.subplots(figsize=(5, 5))
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
for x, y in points:
    ax.plot(x, y, "o", color="tab:blue", markersize=8)
    ax.plot([x, x], [0, y], "--", color="gray", linewidth=1)
    ax.plot([0, x], [y, y], "--", color="gray", linewidth=1)
    ax.annotate(f"({x}, {y})", (x, y), textcoords="offset points", xytext=(8, 8))
ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)
ax.set_xlabel("x (horizontal position)")
ax.set_ylabel("y (vertical position)")
ax.set_title("Two plotted points")
ax.grid(True, alpha=0.3)
fig.savefig("math1c_first_points.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line. The first three lines appear in every plotting snippet in this lesson, so learn them once:

- `import matplotlib` loads the matplotlib library so that your program can use it. `import` makes a library's functions available under its name.
- `matplotlib.use("Agg")` chooses the **backend**, the part of matplotlib that turns a figure into pixels. `"Agg"` draws into an image file without opening a window, so the snippet works the same on a laptop, over SSH, or on a server. Call it before any figure is created; this lesson calls it before the next line, the pyplot import. ([Backends](https://matplotlib.org/stable/users/explain/figure/backends.html) [from docs])
- `import matplotlib.pyplot as plt` loads the plotting part of matplotlib and gives it the short name `plt`. Everyone uses this name; say "p-l-t".

The table part:

- `points = [(3, -2), (-1, 4)]`: a list of two tuples, as in C.2.
- `across = "right" if x > 0 else "left"` is a **conditional expression**: it chooses `"right"` when `x > 0` is true and `"left"` otherwise. Neither point has $x=0$; a point on the axis would wrongly print "left 0", which is harmless here but worth knowing.
- `abs(x)` gives the distance to move, without the sign, because the direction word already carries the sign.

The figure part:

- `fig, ax = plt.subplots(figsize=(5, 5))` makes a **figure** (the whole image) containing one **axes** (one plotting area with its own coordinate system). Note the word: in matplotlib, "axes" means the plotting area, not the two axis lines. `figsize=(5, 5)` makes the figure 5 inches wide and 5 inches tall; at 100 dots per inch that is 500 by 500 pixels. ([`pyplot.subplots`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html) [from docs])
- `ax.axhline(0, color="black", linewidth=1)` draws a horizontal line across the whole axes at height $y=0$: this is the x-axis drawn in black. `ax.axvline(0, ...)` draws a vertical line at $x=0$: the y-axis. Matplotlib does not draw these zero lines by default; it draws a box around the plot instead, so we add them.
- `for x, y in points:` loops over the points again, this time to draw.
- `ax.plot(x, y, "o", color="tab:blue", markersize=8)` draws one point. The third argument is a **format string**: `"o"` means "circle markers, no connecting line" ([`Axes.plot`, format strings](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html) [from docs]). `color` sets the colour; `"tab:blue"` is matplotlib's standard blue. `markersize` sets the circle's size.
- `ax.plot([x, x], [0, y], "--", ...)` draws the dashed reading line from the x-axis up or down to the point. `ax.plot` takes a list of x values and a list of y values of the same length and joins consecutive points; here the two points are $(x, 0)$ and $(x, y)$. `"--"` means "dashed line, no markers".
- `ax.plot([0, x], [y, y], "--", ...)` draws the dashed reading line from the y-axis across to the point: from $(0, y)$ to $(x, y)$.
- `ax.annotate(f"({x}, {y})", (x, y), textcoords="offset points", xytext=(8, 8))` writes the label text near the point. `(x, y)` is the point being labelled; `xytext=(8, 8)` with `textcoords="offset points"` places the text 8 points right and 8 points up from it, so it does not cover the dot. (A **point** in typography is 1/72 of an inch; [Transformations tutorial](https://matplotlib.org/stable/users/explain/artists/transforms_tutorial.html) [from docs].)
- `ax.set_xlim(-5, 5)` and `ax.set_ylim(-5, 5)` fix the visible range of each axis. Without them, matplotlib chooses limits from the data, which can hide the origin.
- `ax.set_xlabel(...)`, `ax.set_ylabel(...)` and `ax.set_title(...)` write the **axis labels** and the **title**. Every graph you make needs all three, as C.24 insists.
- `ax.grid(True, alpha=0.3)` draws faint grid lines at the tick positions; `alpha` is transparency, from 0 (invisible) to 1 (solid).
- `fig.savefig("math1c_first_points.png", dpi=100, bbox_inches="tight")` writes the figure to a PNG file in the current folder. `dpi=100` sets 100 dots (pixels) per inch. `bbox_inches="tight"` trims empty margins so labels are not cut off and no space is wasted. ([`Figure.savefig`](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html) [from docs])
- `plt.close(fig)` removes pyplot's reference to the figure. Its memory can be freed once no other references remain. A program that makes many figures without closing them slowly fills memory, and matplotlib warns after 20 open figures (the default `figure.max_open_warning`; [Customizing Matplotlib](https://matplotlib.org/stable/users/explain/customizing.html) [from docs]).

Predict the two printed lines, then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table first_points
```

```text
(3, -2): start at the origin, move right 3, then down 2
(-1, 4): start at the origin, move left 1, then up 4
```

![Two points on a coordinate plane: (3, -2) in quadrant IV and (-1, 4) in quadrant II, each with dashed lines to both axes](figures/math1c_first_points.png)

**How to look at this figure.** Read the title first ("Two plotted points"), then the axis labels: x is horizontal position and y is vertical position, both from −5 to 5. Find the origin where the black lines cross. Now read each point by following its dashed lines: from $(3, -2)$ the vertical dashed line goes up to the x-axis at 3 and the horizontal one goes left to the y-axis at −2. From $(-1, 4)$ the dashed lines reach −1 on the x-axis and 4 on the y-axis.

**The anatomy of a figure.** Every matplotlib figure has the same named parts. Learn their names now, because the rest of this lesson and every error message use them.

![A labelled diagram of a matplotlib figure: title, legend, line, markers, grid line, tick mark and tick label, spine, axis labels, the axes area and the whole figure](figures/math1c_anatomy.png)

Read the diagram from the outside in:

| part | what it is | how you set it |
|---|---|---|
| **figure** | the whole image, including margins (green border) | `fig, ax = plt.subplots(figsize=(w, h))` |
| **axes** | one plotting area with its own coordinate system; a figure can hold several | the `ax` returned by `plt.subplots` |
| **spines** | the four edges of the axes box | drawn automatically; `ax.spines["top"].set_visible(False)` hides one |
| **x-axis label**, **y-axis label** | the words naming each quantity and its unit | `ax.set_xlabel(...)`, `ax.set_ylabel(...)` |
| **title** | one line saying what the graph shows | `ax.set_title(...)` |
| **tick marks** and **tick labels** | short marks on the spines and the numbers beside them | chosen automatically; `ax.set_xticks(...)` overrides |
| **grid lines** | faint lines across the axes at the ticks | `ax.grid(True)` |
| **line** | segments joining data points in order | `ax.plot(xs, ys, "-")` |
| **markers** | a symbol at each data point | `ax.plot(xs, ys, "o")`; `"o-"` gives both |
| **legend** | a key that names each line | pass `label="..."` to `ax.plot`, then call `ax.legend()` |

The anatomy figure is drawn by the program only (`graphing.py figures`); you do not need to type it.

**Common mistake.** Forgetting `fig.savefig(...)`. With the Agg backend, no window opens, so a forgotten `savefig` produces no visible result and no error. Save before closing as the usual sequence. `plt.close(fig)` removes the figure from pyplot, but `fig.savefig(...)` still works while you retain `fig`. In contrast, `plt.savefig(...)` after closing can select a new, empty figure ([`close`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.close.html) [from docs]). **How to catch it:** after running, list the folder with `ls` and check that the PNG file is there and was just modified (`ls -l` shows the time).

**Check yourself.** Write the two lines of Python (no imports needed) that would add the point $(-4, -1)$ to the same axes as a red circle with the label text `(-4, -1)` next to it. Which quadrant will it appear in?

<details><summary>Worked solution — open after you try</summary>

```text
ax.plot(-4, -1, "o", color="tab:red")
ax.annotate("(-4, -1)", (-4, -1), textcoords="offset points", xytext=(8, 8))
```

A third line is optional: `ax.plot([-4, -4], [0, -1], "--", color="gray")` adds a dashed reading line to the x-axis. They must come before `fig.savefig(...)`. Both coordinates are negative, so the point appears in quadrant III, bottom left, four units left and one unit down from the origin.

</details>

Next: [C.4 A table of values is a list of points](#c4).

<a id="c4"></a>
## C.4 A table of values is a list of points

> **Mental model:** A rule turns each input into an output. A table of values lists some inputs with their outputs. Each row of the table is one point $(x, y)$, so the table is a list of points waiting to be plotted.

**Prerequisites.** C.3; multiplying and adding negative numbers.

**In plain words.** A **rule** such as "double the number, then add one" tells you how to get an output from any input. Written with letters, it is $y = 2x + 1$: the input is called $x$, the output is called $y$. A **table of values** is a two-column list: in the first column some inputs you chose, in the second the outputs the rule gives. Each row is one ordered pair. Plotting every row gives a set of dots. If the dots seem to follow a pattern, you can predict the picture before you draw it.

**Say it aloud.**

- $y = 2x + 1$: "y equals two x plus one". "Two x" means two times x; when a number is written right before a letter, multiplication is meant. In Python you must write the multiplication sign: `2 * x + 1`.
- "Substitute x equals negative two": "put negative two wherever x appears": $y = 2 \times (-2) + 1$.
- `range(-2, 4)`: "range from negative two up to, but not including, four". It produces −2, −1, 0, 1, 2, 3.
- `xs.append(x)`: "xs dot append x": add x to the end of the list xs.

**How to think.** To make and use a table of values:

1. Choose the inputs. Include negative numbers, zero and positive numbers, so you see the whole pattern.
2. For each input, substitute it into the rule and compute the output, following the order of operations: multiplication before addition.
3. Write each row as a pair $(x, y)$.
4. For equally spaced inputs, compare the changes in output. Equal changes put the sampled points on a straight line; unequal changes rule that out. For unequal input gaps, compare change in output divided by change in input (the slope in C.7). A table does not tell you what happens between its rows.
5. Plot the dots. Only then decide whether to join them.

**By hand.** The rule $y = 2x + 1$ for $x = -2, -1, 0, 1, 2, 3$:

| x | substitute | multiply first | then add 1 | point |
|---|---|---|---|---|
| −2 | 2 × (−2) + 1 | −4 | −3 | (−2, −3) |
| −1 | 2 × (−1) + 1 | −2 | −1 | (−1, −1) |
| 0 | 2 × 0 + 1 | 0 | 1 | (0, 1) |
| 1 | 2 × 1 + 1 | 2 | 3 | (1, 3) |
| 2 | 2 × 2 + 1 | 4 | 5 | (2, 5) |
| 3 | 2 × 3 + 1 | 6 | 7 | (3, 7) |

Look down the last column: −3, −1, 1, 3, 5, 7. Each output is 2 more than the one before, while each input is 1 more. A constant change in y for each equal step in x means the dots lie on a straight line. **Predict now:** a straight line rising to the right, crossing the y-axis at 1.

**In Python, line by line.** Save as `c04_table_points.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

xs = []
ys = []
for x in range(-2, 4):
    y = 2 * x + 1
    xs.append(x)
    ys.append(y)
    print(f"x = {x:>2}   y = 2 * {x:>2} + 1 = {y:>2}")
print("xs =", xs)
print("ys =", ys)
print("points =", list(zip(xs, ys)))

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
left.plot(xs, ys, "o")
left.set_title("Points only: what we computed")
right.plot(xs, ys, "o-")
right.set_title("Points joined: a claim about the gaps")
for ax in (left, right):
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("x")
    ax.set_ylabel("y = 2x + 1")
    ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("math1c_table_points.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line (the imports are as in C.3):

- `xs = []` and `ys = []` make two empty lists. We will fill `xs` with inputs and `ys` with outputs, in matching order. Plural names (`xs`, `ys`) are a common way to say "a list of x values".
- `for x in range(-2, 4):` loops over the inputs. `range(start, stop)` counts from `start` up to `stop` but **not including** `stop`. So `range(-2, 4)` gives six numbers, −2 to 3 ([`range`](https://docs.python.org/3/library/stdtypes.html#range) [from docs]). This "stop is excluded" rule catches everyone at least once; C.6 returns to it.
- `y = 2 * x + 1` applies the rule. Python follows the usual order of operations: `2 * x` first, then `+ 1`.
- `xs.append(x)` and `ys.append(y)` add the new input and output to the ends of their lists. `append` is a **method**: a function that belongs to a value and is called with a dot after it.
- The `print` inside the loop shows the substitution for each row.
- After the loop, `print("xs =", xs)` shows the whole list. `zip(xs, ys)` pairs the first item of `xs` with the first of `ys`, the second with the second, and so on; `list(...)` collects those pairs into a list so it can be printed. This is the table as a list of points.
- `fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))` makes one figure with **two** axes side by side: 1 row, 2 columns. The two axes come back as a pair, which we unpack into the names `left` and `right`.
- `left.plot(xs, ys, "o")` draws all six points at once: matplotlib takes the first x with the first y, the second x with the second y, and so on. `"o"` means markers only.
- `right.plot(xs, ys, "o-")` draws the same points with markers **and** a solid line joining them in list order.
- `for ax in (left, right):` loops over both axes to give them the same zero lines, labels and grid, so we do not write those lines twice.
- `fig.tight_layout()` adjusts the spacing between the two axes so that labels of one do not overlap the other.

Predict the printed table and the two pictures, then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table table_points
```

```text
x = -2   y = 2 * -2 + 1 = -3
x = -1   y = 2 * -1 + 1 = -1
x =  0   y = 2 *  0 + 1 =  1
x =  1   y = 2 *  1 + 1 =  3
x =  2   y = 2 *  2 + 1 =  5
x =  3   y = 2 *  3 + 1 =  7
xs = [-2, -1, 0, 1, 2, 3]
ys = [-3, -1, 1, 3, 5, 7]
points = [(-2, -3), (-1, -1), (0, 1), (1, 3), (2, 5), (3, 7)]
```

![Left: six separate dots for y = 2x + 1 at x from -2 to 3. Right: the same dots joined by a straight line](figures/math1c_table_points.png)

**How to look at this figure.** Read the axis labels: x across, $y = 2x + 1$ up. In the left panel count the dots: six, one per table row. Check one: the dot above $x = 0$ is at height 1, matching the row $(0, 1)$. Check that the dots rise by 2 for each step of 1 to the right. Now compare the right panel. The line passes through every dot, but it also draws values between them, for example at $x = 0.5$, which we never computed. Joining dots is a claim that the rule also holds between them. For $y = 2x + 1$ the claim is true (you can check $x = 0.5$: $2 \times 0.5 + 1 = 2$, and the line passes through height 2 there). For measured data, such as a loss logged every 100 steps, the line between two measurements is a guess, as [the graphing primer](00_primer_graphing.md) warns.

**Common mistake: lists of different lengths.** If `xs` and `ys` do not have the same number of items, matplotlib cannot pair them and stops with an error. This happens when you forget an `append`, or when you type a list by hand and drop an item. Here is the real error, caught so the snippet can print it. Save as `c04_mismatch.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

xs = [-2, -1, 0, 1, 2, 3]
ys = [-3, -1, 1, 3, 5]
print("len(xs) =", len(xs), "  len(ys) =", len(ys))
fig, ax = plt.subplots()
try:
    ax.plot(xs, ys, "o")
except ValueError as error:
    print("ValueError:", error)
plt.close(fig)
```

`try:` runs the indented line. If that line raises a `ValueError` (Python's name for "a value of the right type but an unacceptable size or content"), Python does not stop the program; it jumps to the `except ValueError as error:` block, where `error` holds the error message. `len(xs)` gives the number of items in a list.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table mismatch
```

```text
len(xs) = 6   len(ys) = 5
ValueError: x and y must have same first dimension, but have shapes (6,) and (5,)
```

**How to catch it:** read the message literally. "shapes (6,) and (5,)" means one list has six items and the other five. Print `len(xs)` and `len(ys)` before plotting whenever you build lists by hand.

**Check yourself.** Make a table of values for $y = 3 - x$ at $x = -1, 0, 1, 2, 3, 4$. Before plotting, predict: straight line or curve? Rising or falling? Where does it cross the y-axis?

<details><summary>Worked solution — open after you try</summary>

| x | 3 − x | point |
|---|---|---|
| −1 | 3 − (−1) = 4 | (−1, 4) |
| 0 | 3 − 0 = 3 | (0, 3) |
| 1 | 3 − 1 = 2 | (1, 2) |
| 2 | 3 − 2 = 1 | (2, 1) |
| 3 | 3 − 3 = 0 | (3, 0) |
| 4 | 3 − 4 = −1 | (4, −1) |

Each output is 1 less than the one before, a constant change, so the dots lie on a straight line. It falls as x grows. It crosses the y-axis at the row where $x = 0$, the point $(0, 3)$. In Python, change the rule line to `y = 3 - x` and the loop to `range(-1, 5)`.

</details>

Next: [C.5 What a function is, and what its graph is](#c5).

<a id="c5"></a>
## C.5 What a function is, and what its graph is

> **Mental model:** A function is a machine with one rule: each allowed input gives exactly one output. Its graph is the set of all points (input, output). A vertical line can therefore meet a function's graph at most once.

**Prerequisites.** C.4; squaring a number ($3^2 = 9$, $(-3)^2 = 9$).

**In plain words.** A **function** is a rule that assigns to each allowed input **exactly one** output. The set of allowed inputs is the function's **domain**. We usually give a function a one-letter name such as $f$. Then $f(x)$ means "the output that $f$ gives for the input $x$". The **graph** of $f$ is the collection of every point $(x, f(x))$ for every $x$ in the domain: not only the few rows you computed, but all of them. A drawing on paper or screen shows a sample of those points, joined by short lines, as the 🔬 Do experiment measures.

Why "exactly one" matters: if the same input could give two different outputs, $f(x)$ would not name a single number, and you could not compute with it. Two different inputs may share an output, though: $(-2)^2$ and $2^2$ are both 4. That is allowed.

**The vertical line idea.** On a graph, all points with the same input lie on one vertical line. So: a set of points in the plane is the graph of a function of $x$ exactly when every vertical line meets it at most once. Meeting it once means that input has one output; missing it means that input is not in the domain; meeting it twice would mean one input with two outputs, which a function forbids. A circle fails this test: the vertical line $x = 1$ crosses the circle of radius 2 around the origin at two heights.

**Say it aloud.**

- $f(x) = x^2$: "f of x equals x squared". The parentheses here mean "applied to", not multiplication: $f(x)$ is not $f$ times $x$.
- $f(3) = 9$: "f of three equals nine": the function f sends the input 3 to the output 9.
- "The graph of f": "the set of all points x comma f of x".
- `np.linspace(-2, 2, 81)`: "n-p dot lin-space from negative two to two, eighty-one points": 81 evenly spaced numbers from −2 to 2, both ends included.

**How to think.** When someone hands you a rule or a curve:

1. What are the inputs allowed to be (the domain)?
2. For one input, is there exactly one output? Try a vertical line through the picture.
3. Compute a few rows by hand to know the shape.
4. To draw it, choose many evenly spaced inputs across the domain, compute the outputs, and join neighbouring points.

**By hand.** For $f(x) = x^2$:

| x | f(x) = x × x | point |
|---|---|---|
| −2 | (−2) × (−2) = 4 | (−2, 4) |
| −1 | (−1) × (−1) = 1 | (−1, 1) |
| 0 | 0 × 0 = 0 | (0, 0) |
| 1 | 1 × 1 = 1 | (1, 1) |
| 2 | 2 × 2 = 4 | (2, 4) |

The outputs fall from 4 to 0 and rise back to 4: not a constant change, so **predict a curve**, lowest at the origin and symmetric left to right (−2 and 2 give the same height). Now the circle: join the origin to a point $(x, y)$, then drop a vertical line from that point to the x-axis. This makes a right triangle with horizontal side $|x|$, vertical side $|y|$, and long side equal to the radius. The **Pythagorean theorem** says that the squares of the two short sides add to the square of the long side. For radius 2, this gives $x^2 + y^2 = 2^2 = 4$. The equation also holds at the points on the axes, where one short side has length zero. At $x = 1$ that gives $y^2 = 3$, so $y = \sqrt{3}$ or $y = -\sqrt{3}$, about 1.7321 and −1.7321. One input, two outputs: the circle is not the graph of a function of $x$.

**In Python, line by line.** Save as `c05_function_graph.py`.

```python
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def f(x):
    return x ** 2


for x in [-2, -1, 0, 1, 2]:
    print(f"f({x:>2}) = {f(x)}")

xs = np.linspace(-2, 2, 81)
ys = f(xs)
print("number of sample points:", len(xs))
print("first, second and last input:", xs[0], xs[1], xs[-1])
print("first, second and last output:", ys[0], ys[1], ys[-1])

y_top = math.sqrt(4 - 1 ** 2)
print(f"on the circle, x = 1 pairs with y = {y_top:.4f} and with y = {-y_top:.4f}")
xc = np.linspace(-2, 2, 201)

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
left.plot(xs, ys)
left.axvline(1.5, color="tab:red", linestyle="--")
left.plot(1.5, f(1.5), "o", color="tab:red")
left.set_title("y = x**2: every vertical line meets it once")
right.plot(xc, np.sqrt(4 - xc ** 2), color="tab:blue")
right.plot(xc, -np.sqrt(4 - xc ** 2), color="tab:blue")
right.axvline(1, color="tab:red", linestyle="--")
right.plot([1, 1], [y_top, -y_top], "o", color="tab:red")
right.set_title("circle: the line x = 1 meets it twice")
right.set_aspect("equal")
for ax in (left, right):
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("math1c_function_graph.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line (imports as before, plus two new ones):

- `import math` loads Python's built-in mathematics module; `math.sqrt(9)` is 3.0, the square root (C.11 covers square roots fully).
- `import numpy as np` loads **NumPy**, the numerical library, under its usual short name `np`.
- `def f(x): return x ** 2` defines our function. In Python, `**` means "to the power of": `x ** 2` is $x^2$. (Do not use `^`; in Python that means something unrelated.) The function name and the mathematical name match: `f`.
- `print(f"f({x:>2}) = {f(x)}")` prints each row. The first `f` before the quote starts an f-string; the `f(` inside the text is just the letter f printed literally; `{f(x)}` calls the function.
- `xs = np.linspace(-2, 2, 81)` makes a NumPy **array** of 81 evenly spaced numbers from −2 to 2, including both ends ([`numpy.linspace`](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html) [from docs]). An array is like a list of numbers, but arithmetic applies to every entry at once. The spacing is $(2 - (-2)) / (81 - 1) = 4 / 80 = 0.05$.
- `ys = f(xs)` applies the function to the whole array at once: `xs ** 2` squares all 81 numbers in one step and returns a new array of 81 outputs. With a plain list this would fail; C.6 shows why.
- `len(xs)` counts the entries. `xs[0]` is the first entry: Python counts positions from **zero**, so position 0 is the first, position 1 the second. `xs[-1]` is the last entry: negative positions count from the end.
- `y_top = math.sqrt(4 - 1 ** 2)` computes the circle's upper height at $x = 1$. `{y_top:.4f}` prints it with exactly 4 digits after the decimal point.
- `xc = np.linspace(-2, 2, 201)` gives inputs for drawing the circle. A circle is not one function of $x$, so we draw it as **two** functions: the top half $y = \sqrt{4 - x^2}$ and the bottom half $y = -\sqrt{4 - x^2}$. `np.sqrt` is NumPy's square root, which works on whole arrays.
- `left.plot(xs, ys)` with no format string draws a solid line through all 81 points.
- `left.axvline(1.5, color="tab:red", linestyle="--")` draws a vertical dashed red line at $x = 1.5$: our vertical line test. `left.plot(1.5, f(1.5), "o", ...)` marks where it meets the graph.
- `right.plot(xc, np.sqrt(4 - xc ** 2), ...)` draws the top half of the circle and the next line the bottom half. Both use the same colour so they read as one circle.
- `right.plot([1, 1], [y_top, -y_top], "o", ...)` marks the two crossings at $x = 1$.
- `right.set_aspect("equal")` makes one unit on the x-axis the same length on screen as one unit on the y-axis. Without it a circle can look like an oval. C.16 explains aspect ratio.

Predict the printed lines, then run:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table function_graph
```

```text
f(-2) = 4
f(-1) = 1
f( 0) = 0
f( 1) = 1
f( 2) = 4
number of sample points: 81
first, second and last input: -2.0 -1.95 2.0
first, second and last output: 4.0 3.8024999999999998 4.0
on the circle, x = 1 pairs with y = 1.7321 and with y = -1.7321
```

Two lines need explanation. `first, second and last input: -2.0 -1.95 2.0` shows the spacing 0.05. `first, second and last output: 4.0 3.8024999999999998 4.0`: $1.95^2$ is exactly 3.8025, but the computer stores 1.95 in binary, which cannot represent it exactly, so the square comes out a tiny amount below. This is the stored-value effect of [Arithmetic 1A unit 31](00_math_foundations_1a_arithmetic.md#represented); the difference is about $2 \times 10^{-16}$ and is invisible on any graph.

![Left: the parabola y = x squared with a vertical red dashed line at x = 1.5 meeting it once. Right: a circle of radius 2 with a vertical red dashed line at x = 1 meeting it twice](figures/math1c_function_graph.png)

**How to look at this figure.** Left panel: read the title, then follow the curve from the upper left down to its lowest point at the origin and back up to the upper right; it is symmetric about the y-axis. The red dashed line at $x = 1.5$ meets the curve at exactly one red dot, at height $1.5^2 = 2.25$. Any vertical line you imagine meets this curve once. Right panel: the circle has radius 2 (it reaches 2 and −2 on both axes, and the equal aspect keeps it round). The red dashed line at $x = 1$ meets it at two red dots, near 1.73 and −1.73. That double meeting is why a circle is not the graph of a function of $x$. (Look closely at the far left and right edges of the circle: they are made of slightly visible straight segments, because the curve is steep there and 201 samples are not quite enough. C.18 and the 🔬 Do experiment study this.)

**Common mistake.** Reading $f(x)$ as "f times x". **How to catch it:** say it aloud as "f of x". If $f(x) = x^2$, then $f(3) = 9$, whereas "f times 3" has no meaning because f is a rule, not a number.

**Check yourself.** (a) For $g(x) = x^2 - 1$, compute $g(-3)$, $g(0)$ and $g(3)$. (b) Is the set of points $\{(1, 2), (2, 3), (1, 5)\}$ the graph of a function of $x$? (c) What does `np.linspace(0, 10, 6)` produce, and what is its spacing?

<details><summary>Worked solution — open after you try</summary>

(a) $g(-3) = (-3)^2 - 1 = 9 - 1 = 8$; $g(0) = 0 - 1 = -1$; $g(3) = 9 - 1 = 8$. (b) No. The input 1 appears with two outputs, 2 and 5; the vertical line $x = 1$ meets the set twice. (c) Six evenly spaced numbers from 0 to 10, ends included. The spacing is $(10 - 0)/(6 - 1) = 2$, so the numbers are 0, 2, 4, 6, 8, 10.

</details>

Next: [C.6 Lists, arrays and sample grids](#c6).

<a id="c6"></a>
## C.6 Lists, arrays and sample grids

> **Mental model:** A Python list is a row of boxes holding anything; arithmetic on it means "join or repeat the boxes". The NumPy arrays here hold numbers; arithmetic on them means "do the operation to every number". A sample grid is the list of inputs at which you compute a graph, and you must know whether it includes its last value.

**Prerequisites.** C.4 and C.5.

**In plain words.** You now have three ways to make the inputs for a table or a graph, and two kinds of container to hold them.

The containers:

- A **list**, such as `[1, 2, 3]`, is built into Python. It can hold numbers, text or anything else. `[1, 2, 3] * 2` does **not** double the numbers; it repeats the list: `[1, 2, 3, 1, 2, 3]`. `+` between two lists joins them.
- A NumPy **array**, such as `np.array([1, 2, 3])`, has one **dtype**, a description of how its entries are stored. Arrays can hold numbers, text, Boolean values or objects; the arrays here hold numbers. `np.array([1, 2, 3]) * 2` doubles every entry: `[2 4 6]`. Arithmetic, powers and functions such as `np.sqrt` apply to each entry ([universal functions](https://numpy.org/doc/stable/user/basics.ufuncs.html) [from docs]). This is why C.5's `xs ** 2` worked on an array.

The grids:

| tool | what you give it | what it produces | includes the stop value? |
|---|---|---|---|
| `range(start, stop)` | whole-number start and stop (and optionally a whole-number step) | whole numbers start, start+1, …, stop−1 | **no** |
| `np.arange(start, stop, step)` | start, stop, step (decimals allowed) | start, start+step, … while below stop | **no** (and decimal steps can surprise you) |
| `np.linspace(start, stop, num)` | start, stop, how many points | `num` evenly spaced numbers | **yes**, both ends |

The spacing of `np.linspace(start, stop, num)` is $(\text{stop} - \text{start}) / (\text{num} - 1)$. Dividing by $\text{num} - 1$, not $\text{num}$, is easy to forget: five points have four gaps between them, like five fence posts holding four panels of fence.

**The endpoint pitfall.** `np.arange(1, 1.3, 0.1)` should give 1.0, 1.1, 1.2 and stop before 1.3. It actually gives four numbers ending at 1.3. The reason is stored decimals again: `1.3 - 1` is stored as 0.30000000000000004, a tiny bit more than 0.3. NumPy computes the count as $(1.3 - 1)/0.1$, which is a tiny bit more than 3, rounds that up to 4, and produces four entries ([`numpy.arange`](https://numpy.org/doc/stable/reference/generated/numpy.arange.html) [from docs]). With a whole-number step, `np.arange` is reliable. With a decimal step, use `np.linspace` and state the number of points.

**Say it aloud.**

- `np.arange(0, 5, 1)`: "n-p dot a-range from zero to five, step one": 0, 1, 2, 3, 4.
- `np.linspace(0, 4, 5)`: "five evenly spaced points from zero to four, both ends included": 0, 1, 2, 3, 4.
- `xs[0]`: "xs at index zero", the first entry.

**How to think.** When you need inputs for a graph:

1. Do I need whole numbers only (use `range`) or decimals (use `np.linspace`)?
2. Must the last value be included? (`range` and `np.arange` exclude it; `np.linspace` includes it.)
3. How many points do I need for the curve to look right? (More for steep or wiggly curves; C.18.)
4. Will I do arithmetic on the whole collection at once? Then make it a NumPy array.

**By hand.** Work out `np.linspace(0, 5, 5)` before Python does. Five points have four gaps. Spacing $= (5 - 0)/4 = 1.25$. The points are 0, 1.25, 2.5, 3.75 and 5. Compare `np.linspace(0, 4, 5)`: spacing $= (4 - 0)/4 = 1$, points 0, 1, 2, 3, 4. Same count of points, different spacing, because the stop value changed.

**In Python, line by line.** Save as `c06_grids.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

numbers = [1, 2, 3]
print("list * 2           :", numbers * 2)
print("array * 2          :", np.array(numbers) * 2)
print("range(0, 5)        :", list(range(0, 5)))
print("np.arange(0, 5, 1) :", np.arange(0, 5, 1))
print("np.linspace(0, 4, 5):", np.linspace(0, 4, 5))
print("np.linspace(0, 5, 5):", np.linspace(0, 5, 5))
print("np.arange(1, 1.3, 0.1):", np.arange(1, 1.3, 0.1))
print("1.3 - 1 is stored as:", 1.3 - 1)

rows = [
    ("list(range(0, 5))", list(range(0, 5))),
    ("np.arange(0, 5, 1)", np.arange(0, 5, 1)),
    ("np.linspace(0, 4, 5)", np.linspace(0, 4, 5)),
    ("np.linspace(0, 5, 5)", np.linspace(0, 5, 5)),
]
fig, ax = plt.subplots(figsize=(7, 3))
for height, (name, values) in enumerate(rows):
    ax.plot(values, [height] * len(values), "o", markersize=8)
ax.axvline(5, color="tab:red", linestyle="--", linewidth=1)
ax.set_yticks(range(len(rows)), labels=[name for name, _ in rows])
ax.set_xlabel("value produced (the red dashed line marks 5)")
ax.set_title("Which grids include their stop value?")
ax.grid(True, axis="x", alpha=0.3)
fig.savefig("math1c_grids.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- The `print` lines put each experiment next to a label so you can compare. Each one is a separate fact; predict each before running.
- `rows = [("list(range(0, 5))", list(range(0, 5))), ...]` is a list of pairs: a name (a string, for the label) and the values it produces.
- `for height, (name, values) in enumerate(rows):` introduces **enumerate**, which hands out each item together with its position: 0 for the first, 1 for the second, and so on. We use the position as the height of that row of dots, so each grid gets its own horizontal row.
- `ax.plot(values, [height] * len(values), "o", markersize=8)` puts the dots at the produced values, all at the same height. `[height] * len(values)` uses list repetition on purpose: it makes a list like `[2, 2, 2, 2, 2]` of the right length.
- `ax.axvline(5, ...)` marks the value 5 so you can see which grids reach it.
- `ax.set_yticks(range(len(rows)), labels=[name for name, _ in rows])` replaces the numbers 0 to 3 on the y-axis with the grid names. `[name for name, _ in rows]` is a **list comprehension**, a one-line loop that builds a list: "the name, for each name-and-values pair in rows". The underscore `_` is a conventional name for a value we do not use.
- `ax.grid(True, axis="x", alpha=0.3)` draws vertical grid lines only.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table grids
```

```text
list * 2           : [1, 2, 3, 1, 2, 3]
array * 2          : [2 4 6]
range(0, 5)        : [0, 1, 2, 3, 4]
np.arange(0, 5, 1) : [0 1 2 3 4]
np.linspace(0, 4, 5): [0. 1. 2. 3. 4.]
np.linspace(0, 5, 5): [0.   1.25 2.5  3.75 5.  ]
np.arange(1, 1.3, 0.1): [1.  1.1 1.2 1.3]
1.3 - 1 is stored as: 0.30000000000000004
```

NumPy prints arrays without commas, and prints whole-number floats with a trailing dot (`0.` means 0.0). `[2 4 6]` without dots means the array holds whole numbers.

![Four rows of dots: range(0, 5), arange(0, 5, 1) and linspace(0, 4, 5) all give 0 to 4; linspace(0, 5, 5) gives 0, 1.25, 2.5, 3.75 and 5, reaching the red dashed line at 5](figures/math1c_grids.png)

**How to look at this figure.** Read the row labels on the left from bottom to top. The bottom three rows have dots at 0, 1, 2, 3, 4 and none at 5: `range` and `arange` stop before their stop value, and `linspace(0, 4, 5)` was asked to end at 4. Only the top row reaches the red dashed line at 5, with wider gaps of 1.25. Same number of dots in every row (five), different spacing on top.

**Common mistake.** Using a list where you need an array: `xs = [0, 1, 2]` and then `xs * 2` or `xs ** 2`. The first silently gives `[0, 1, 2, 0, 1, 2]`, and the second raises `TypeError`. **How to catch it:** print the result once before plotting. If you see your values repeated, you multiplied a list. Convert with `np.array(xs)`.

**Check yourself.** (a) What does `list(range(3, 8))` give? (b) What does `np.linspace(-1, 1, 5)` give? (c) You want the inputs 0, 0.1, 0.2, …, 1.0 (eleven numbers, 1.0 included). Write one safe NumPy call.

<details><summary>Worked solution — open after you try</summary>

(a) `[3, 4, 5, 6, 7]`: start at 3, stop before 8. (b) Five points have four gaps; spacing $(1 - (-1))/4 = 0.5$; the points are −1, −0.5, 0, 0.5, 1. (c) `np.linspace(0, 1, 11)`: eleven points from 0 to 1 inclusive, spacing $1/10 = 0.1$. Avoid `np.arange(0, 1.1, 0.1)`: it happens to work here, but decimal steps can add or drop an end point, as the 1.3 example showed.

</details>

Next: [C.7 Slope: rise over run from two points](#c7).

<a id="c7"></a>
## C.7 Slope: rise over run from two points

> **Mental model:** Slope answers "how much does y change for each one-unit step in x?" Walk from one point to another: the vertical change is the rise, the horizontal change is the run, and slope is rise divided by run.

**Prerequisites.** C.4; dividing signed numbers ($-4 / 2 = -2$).

**In plain words.** Take two points on a straight line, $(x_1, y_1)$ and $(x_2, y_2)$. The small numbers below the letters are **subscripts**; they are labels meaning "first point" and "second point", not multiplication. The **run** is the horizontal change, $x_2 - x_1$. The **rise** is the vertical change, $y_2 - y_1$. The **slope** is

$$m = \frac{\text{rise}}{\text{run}} = \frac{y_2 - y_1}{x_2 - x_1} = \frac{\Delta y}{\Delta x}.$$

The letter $m$ is the traditional name for slope. The Greek capital letter $\Delta$ (delta) means "change in": $\Delta y$ is "the change in y". Slope is a rate: output units per input unit. If y is in metres and x in seconds, the slope is in metres per second.

Four cases:

| line | rise | run | slope | meaning |
|---|---|---|---|---|
| rising to the right | positive | positive | positive | y grows as x grows |
| falling to the right | negative | positive | negative | y shrinks as x grows |
| horizontal (flat) | 0 | not 0 | 0 | y does not change |
| vertical | not 0 | 0 | **undefined** | division by zero; no number works |

A vertical line has no slope, not an infinite slope and not zero slope. Division by zero is not defined, as [Arithmetic 1A](00_math_foundations_1a_arithmetic.md#division) explains. Also, by C.5's vertical line idea, a vertical line is not the graph of any function of $x$.

The order of the two points does not change the slope, provided you use the same order on top and bottom: swapping both changes the sign of the rise and of the run, and the two sign changes cancel. Swapping only one gives the wrong sign.

**Say it aloud.**

- $m = \dfrac{y_2 - y_1}{x_2 - x_1}$: "m equals y-two minus y-one, over x-two minus x-one".
- $\Delta y / \Delta x$: "delta y over delta x", meaning "change in y divided by change in x".
- "The slope is two": "y goes up two units for every one unit to the right".
- "The slope is negative two": "y goes down two units for every one unit to the right".
- `5 // 2`: "five floor-divided by two", which is 2, not 2.5.

**How to think.** To find a slope from two points:

1. Label the points: first $(x_1, y_1)$, second $(x_2, y_2)$.
2. Compute the run $x_2 - x_1$. If it is zero, stop: the line is vertical and its slope is undefined.
3. Compute the rise $y_2 - y_1$, in the **same** order.
4. Divide rise by run.
5. Check the sign against a sketch: rising lines must give a positive slope.

**By hand.**

| case | first point | second point | rise | run | slope |
|---|---|---|---|---|---|
| rising | (1, 3) | (4, 9) | 9 − 3 = 6 | 4 − 1 = 3 | 6 / 3 = 2 |
| falling | (0, 4) | (2, 0) | 0 − 4 = −4 | 2 − 0 = 2 | −4 / 2 = −2 |
| flat | (−1, 3) | (4, 3) | 3 − 3 = 0 | 4 − (−1) = 5 | 0 / 5 = 0 |
| vertical | (2, −1) | (2, 3) | 3 − (−1) = 4 | 2 − 2 = 0 | undefined |

**In Python, line by line.** Save as `c07_slopes.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

cases = [
    ("rising", (1, 3), (4, 9)),
    ("falling", (0, 4), (2, 0)),
    ("flat", (-1, 3), (4, 3)),
    ("vertical", (2, -1), (2, 3)),
]
for name, p, q in cases:
    (x1, y1), (x2, y2) = p, q
    rise = y2 - y1
    run = x2 - x1
    if run == 0:
        result = "undefined (run is 0)"
    else:
        result = rise / run
    print(f"{name:<8} {p} -> {q}: rise = {rise:>2}, run = {run}, slope = {result}")
print("points (1, 2) and (3, 7):")
print("  rise / run  =", (7 - 2) / (3 - 1))
print("  rise // run =", (7 - 2) // (3 - 1))

fig, axes = plt.subplots(2, 2, figsize=(8, 7))
xs = np.linspace(-2, 5, 2)
for ax, (name, p, q) in zip(axes.flat, cases):
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    run = q[0] - p[0]
    if run == 0:
        ax.axvline(p[0], color="tab:blue")
        ax.set_title(f"{name}: slope undefined")
    else:
        m = (q[1] - p[1]) / run
        ax.plot(xs, p[1] + m * (xs - p[0]), color="tab:blue")
        ax.set_title(f"{name}: slope = {m}")
    ax.plot([p[0], q[0]], [p[1], q[1]], "o", color="tab:red")
    ax.set_xlim(-2, 5)
    ax.set_ylim(-2, 10)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("math1c_slopes.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `cases = [("rising", (1, 3), (4, 9)), ...]`: each item is a tuple of three things: a name, the first point and the second point.
- `for name, p, q in cases:` unpacks each case into a name and two points.
- `(x1, y1), (x2, y2) = p, q` unpacks both points at once: `x1` gets 1, `y1` gets 3, and so on.
- `if run == 0:` guards against dividing by zero. Without this check, Python would stop with `ZeroDivisionError` on the vertical case.
- `else:` runs when the `if` question was false. `result = rise / run` is ordinary division, which in Python 3 always gives a decimal (a **float**): `6 / 3` is `2.0`, not `2` ([binary arithmetic operations](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations) [from docs]).
- `(7 - 2) / (3 - 1)` and `(7 - 2) // (3 - 1)` compare ordinary division `/` with **floor division** `//`. Floor division rounds the quotient **down**, toward negative infinity. For a negative quotient, this differs from discarding the fractional part, which moves toward zero. It is useful for counting whole groups ([Arithmetic 1A unit 7](00_math_foundations_1a_arithmetic.md#division)) and wrong for slopes.
- The figure: `fig, axes = plt.subplots(2, 2, figsize=(8, 7))` makes a grid of four axes, 2 rows by 2 columns. `axes.flat` lists them in reading order (top left, top right, bottom left, bottom right). `zip(axes.flat, cases)` pairs each axes with one case.
- `xs = np.linspace(-2, 5, 2)` gives just two inputs, −2 and 5: two points are enough to draw a straight line across the panel.
- `p[1] + m * (xs - p[0])` computes the line's heights: start at the first point's height `p[1]` and add slope times the horizontal distance from the first point's x, `p[0]`. (`p[0]` is the first item of the tuple, `p[1]` the second.) C.8 explains this form.
- For the vertical case there is no slope to use, so `ax.axvline(p[0], ...)` draws the vertical line at $x = 2$ directly.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table slopes
```

```text
rising   (1, 3) -> (4, 9): rise =  6, run = 3, slope = 2.0
falling  (0, 4) -> (2, 0): rise = -4, run = 2, slope = -2.0
flat     (-1, 3) -> (4, 3): rise =  0, run = 5, slope = 0.0
vertical (2, -1) -> (2, 3): rise =  4, run = 0, slope = undefined (run is 0)
points (1, 2) and (3, 7):
  rise / run  = 2.5
  rise // run = 2
```

The last two lines show the danger of the wrong division: the slope between $(1, 2)$ and $(3, 7)$ is $5/2 = 2.5$, but `//` reports 2, quietly losing half a unit of rise per step. No error appears. In older Python 2 code, `/` between two whole numbers also floor-divided; if you copy old code, check.

![Four panels: a rising line through (1, 3) and (4, 9) with slope 2.0; a falling line through (0, 4) and (2, 0) with slope -2.0; a flat line through (-1, 3) and (4, 3) with slope 0.0; a vertical line through (2, -1) and (2, 3), slope undefined](figures/math1c_slopes.png)

**How to look at this figure.** Go panel by panel in reading order. In each, find the two red dots first, then the blue line through them, then the title. Top left: from $(1, 3)$ to $(4, 9)$ the line goes up 6 while going right 3, slope 2. Top right: the line goes down as you move right; it crosses the y-axis at 4 and the x-axis at 2; slope −2. Bottom left: the line stays at height 3; moving right changes nothing; slope 0. Bottom right: both dots have $x = 2$; the line is vertical; there is no run, so no slope. Compare the steepness of the top two: both have slope size 2, one up and one down.

**Common mistake.** Mixing the order: computing $(y_2 - y_1)/(x_1 - x_2)$. For the rising case that gives $6 / (-3) = -2$, a negative slope for a line that clearly rises. **How to catch it:** sketch the two points first, decide "rising" or "falling" by eye, and check that the sign of your answer agrees.

**Check yourself.** Find the slope through $(-2, 5)$ and $(3, -5)$. Then find it again with the points swapped. Then say what the slope means in words.

<details><summary>Worked solution — open after you try</summary>

First order: rise $= -5 - 5 = -10$; run $= 3 - (-2) = 5$; slope $= -10/5 = -2$. Swapped: rise $= 5 - (-5) = 10$; run $= -2 - 3 = -5$; slope $= 10/(-5) = -2$. Same answer, as expected. In words: "y falls two units for every one unit x moves to the right."

</details>

Next: [C.8 The equation of a straight line](#c8).

<a id="c8"></a>
## C.8 The equation of a straight line

> **Mental model:** Every non-vertical straight line is $y = mx + b$: start at height $b$ when $x = 0$, then climb $m$ for every step right. Two points fix the line: the slope comes from rise over run, then $b$ comes from making one point fit.

**Prerequisites.** C.7.

**In plain words.** In $y = mx + b$:

- $m$ is the slope (C.7).
- $b$ is the **y-intercept**: the height where the line crosses the y-axis. Put $x = 0$ into the equation: $y = m \times 0 + b = b$. So the line passes through $(0, b)$.
- The **x-intercept** is where the line crosses the x-axis, where $y = 0$. Solve $0 = mx + b$: subtract $b$ from both sides to get $-b = mx$, then divide by $m$ to get $x = -b/m$. This needs $m \neq 0$; a flat line $y = b$ with $b \neq 0$ never crosses the x-axis.

In school this is called a "linear function". Mathematicians in linear algebra reserve "linear" for the case $b = 0$ and call $y = mx + b$ **affine** ([Math 1 §16](00_math_foundations_1_numbers_algebra_functions.md#slopes)). Both words describe the same straight-line graph.

**Finding the equation from two points.** Given $(x_1, y_1)$ and $(x_2, y_2)$ with $x_1 \neq x_2$:

1. Slope: $m = (y_2 - y_1)/(x_2 - x_1)$.
2. Intercept: the first point lies on the line, so $y_1 = m x_1 + b$. Subtract $m x_1$ from both sides: $b = y_1 - m x_1$.
3. Check: substitute the **second** point. It must fit too.

**Say it aloud.**

- $y = mx + b$: "y equals m x plus b".
- $y = 2x + 1$: "y equals two x plus one: slope two, y-intercept one".
- $x = -b/m$: "x equals negative b over m".
- "The intercept is one": "the line crosses the y-axis at height one, at the point zero, one".

**How to think.**

1. Is the line vertical (same x for both points)? Then its equation is $x = \text{constant}$, and $y = mx + b$ does not apply.
2. Compute $m$.
3. Compute $b = y_1 - m x_1$.
4. Write $y = mx + b$ with the numbers in.
5. Check with the second point.
6. Read off both intercepts and sketch.

**By hand.** The line through $(1, 3)$ and $(4, 9)$:

| step | calculation | result |
|---|---|---|
| slope | (9 − 3) / (4 − 1) = 6 / 3 | m = 2 |
| intercept | b = 3 − 2 × 1 | b = 1 |
| equation | | y = 2x + 1 |
| check (4, 9) | 2 × 4 + 1 | 9 ✓ |
| y-intercept | x = 0: y = 1 | (0, 1) |
| x-intercept | 0 = 2x + 1, so x = −1/2 | (−0.5, 0) |

This is the same line as C.4's table. Now you can recover its rule from any two of its rows.

**In Python, line by line.** Save as `c08_line_equation.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

(x1, y1), (x2, y2) = (1, 3), (4, 9)
m = (y2 - y1) / (x2 - x1)
b = y1 - m * x1
print(f"slope m = ({y2} - {y1}) / ({x2} - {x1}) = {m}")
print(f"intercept b = {y1} - {m} * {x1} = {b}")
print(f"equation: y = {m}x + {b}")
print(f"check the second point: {m} * {x2} + {b} = {m * x2 + b}")
print(f"y-intercept: (0, {b})")
print(f"x-intercept: ({-b / m}, 0)")

xs = np.linspace(-2, 5, 2)
fig, ax = plt.subplots(figsize=(6, 5))
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.plot(xs, m * xs + b, label=f"y = {m}x + {b}")
ax.plot([x1, x2], [y1, y2], "o", color="tab:red", label="the two given points")
ax.plot(0, b, "s", color="tab:green", label=f"y-intercept (0, {b})")
ax.plot(-b / m, 0, "D", color="tab:purple", label=f"x-intercept ({-b / m}, 0)")
ax.plot([1, 4], [3, 3], ":", color="gray")
ax.plot([4, 4], [3, 9], ":", color="gray")
ax.text(2.2, 2.2, "run = 3", color="gray")
ax.text(4.15, 5.8, "rise = 6", color="gray")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("The line through (1, 3) and (4, 9)")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
fig.savefig("math1c_line_equation.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `(x1, y1), (x2, y2) = (1, 3), (4, 9)` names the four coordinates in one line.
- `m = ...` and `b = ...` follow the two steps above exactly.
- The f-strings print each substitution so you can compare with your paper.
- `-b / m` computes the x-intercept. Python reads `-b / m` as $(-b)/m$.
- `ax.plot(xs, m * xs + b, label=...)` draws the line. The keyword `label` gives this line a name for the legend.
- `ax.plot(0, b, "s", ...)` draws a square marker (`"s"`) at the y-intercept; `"D"` draws a diamond at the x-intercept.
- The two `ax.plot([...], [...], ":")` lines draw dotted (`":"`) helper segments: run from $(1, 3)$ to $(4, 3)$, then rise from $(4, 3)$ to $(4, 9)$. `ax.text(x, y, "...")` writes text at a data position.
- `ax.legend(loc="upper left")` draws the legend, the key that matches each label to its marker or line style. `loc` says where to put it.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table line_equation
```

```text
slope m = (9 - 3) / (4 - 1) = 2.0
intercept b = 3 - 2.0 * 1 = 1.0
equation: y = 2.0x + 1.0
check the second point: 2.0 * 4 + 1.0 = 9.0
y-intercept: (0, 1.0)
x-intercept: (-0.5, 0)
```

The numbers print as `2.0` and `1.0` because `/` always produces a float (C.7). The value is the same as 2 and 1.

![The line y = 2x + 1 through the red points (1, 3) and (4, 9), with dotted run 3 and rise 6, a green square at the y-intercept (0, 1) and a purple diamond at the x-intercept (-0.5, 0)](figures/math1c_line_equation.png)

**How to look at this figure.** Read the legend first: it names the line and the three kinds of marker. Find the two red points and the dotted right-angle between them: the horizontal dotted segment is the run (3), the vertical one the rise (6); their ratio is the slope 2. Then follow the line down to the left: it crosses the y-axis at the green square, height 1, and the x-axis at the purple diamond, $x = -0.5$. The line keeps going beyond the drawn range in both directions; a graph shows only a window.

**Common mistake.** Computing $b$ as $y_1 + m x_1$ instead of $y_1 - m x_1$. For our points that gives $3 + 2 = 5$, and the "check" fails: $2 \times 4 + 5 = 13 \neq 9$. **How to catch it:** always do step 3, the check with the second point. A wrong equation almost never passes it.

**Check yourself.** Find the equation of the line through $(2, 1)$ and $(6, 3)$, both intercepts, and the output at $x = 10$.

<details><summary>Worked solution — open after you try</summary>

Slope $m = (3 - 1)/(6 - 2) = 2/4 = 0.5$. Intercept $b = 1 - 0.5 \times 2 = 1 - 1 = 0$. Equation $y = 0.5x$. Check $(6, 3)$: $0.5 \times 6 = 3$ ✓. The y-intercept is $(0, 0)$, and the x-intercept is $x = -0/0.5 = 0$, the same point: this line passes through the origin (this is a linear function in the strict sense, with $b = 0$). At $x = 10$: $y = 0.5 \times 10 = 5$. Note that $x = 10$ lies outside the two given points; for a true straight line that is fine, but for measured data it would be extrapolation, a guess beyond the evidence.

</details>

Next: [C.9 Reading a graph: crossings, rises, falls and turns](#c9).

<a id="c9"></a>
## C.9 Reading a graph: crossings, rises, falls and turns

> **Mental model:** Read a graph like a walk from left to right. Where do I meet the x-axis? Am I going uphill or downhill? How steep is it? Where are the hilltops and valleys?

**Prerequisites.** C.5 and C.7; cubes ($2^3 = 8$, $(-2)^3 = -8$).

**In plain words.** Five questions cover most of what a graph can tell you:

1. **Crossings.** Where does the graph meet the x-axis, by crossing it or just touching it? Those inputs make the output zero; they are called the **zeros** or **roots** of the function. Where does it cross the y-axis? That is the output at $x = 0$.
2. **Increasing or decreasing.** A function is **increasing** on a stretch of inputs if moving right always moves the graph up there, and **decreasing** if moving right always moves it down.
3. **Steepness.** The steeper the graph, the larger the size of the change in y per step in x (the slope from C.7, now measured over small stretches).
4. **Turns.** A **local maximum** (a hilltop) is a point higher than all points near it; a **local minimum** (a valley) is lower than all points near it. "Local" matters: a hilltop need not be the highest point of the whole graph.
5. **Largest and smallest values on the window.** Over the inputs shown, which output is largest and which is smallest? The answer can sit at the edge of the window rather than on a hilltop.

A table gives clues about these questions. If two neighbouring rows have outputs of opposite sign, at least one zero lies between them **if the function is defined and continuous throughout the interval**. Continuous means that the graph has no break there: no gap or jump. Rising outputs show that the sampled values increase; the function may still fall between samples. A row higher than both neighbours marks a region to inspect for a hilltop, not its exact location. A lower row gives the same kind of clue for a valley.

**Say it aloud.**

- $f(x) = x^3 - 3x$: "f of x equals x cubed minus three x".
- "The function is increasing on the interval from negative two point five to negative one": "as x goes from minus two point five to minus one, y keeps going up".
- "A local maximum at negative one, two": "a hilltop at the point x equals negative one, y equals two".
- `ys[i] * ys[i + 1] < 0`: "y at i times y at i plus one is less than zero", which means the two outputs have opposite signs.

**How to think.** When you read any graph:

1. Read the axis labels and units, and the title.
2. Find where it meets each axis, by crossing or touching it.
3. Walk left to right and mark where it changes from uphill to downhill or back.
4. Note where it is steep and where it is nearly flat.
5. Name hilltops and valleys, and separately the largest and smallest values in the window.
6. Ask what happens beyond the window. (The graph cannot tell you.)

**By hand.** For $f(x) = x^3 - 3x$ at steps of 0.5 from −2.5 to 2.5. One row in detail: at $x = -1.5$, $x^3 = (-1.5)^3 = -3.375$ and $3x = -4.5$, so $f(-1.5) = -3.375 - (-4.5) = 1.125$.

| x | x³ | 3x | f(x) | change from the row above |
|---|---|---|---|---|
| −2.5 | −15.625 | −7.5 | −8.125 | |
| −2 | −8 | −6 | −2 | +6.125 (up) |
| −1.5 | −3.375 | −4.5 | 1.125 | +3.125 (up) |
| −1 | −1 | −3 | 2 | +0.875 (up) |
| −0.5 | −0.125 | −1.5 | 1.375 | −0.625 (down) |
| 0 | 0 | 0 | 0 | −1.375 (down) |
| 0.5 | 0.125 | 1.5 | −1.375 | −1.375 (down) |
| 1 | 1 | 3 | −2 | −0.625 (down) |
| 1.5 | 3.375 | 4.5 | −1.125 | +0.875 (up) |
| 2 | 8 | 6 | 2 | +3.125 (up) |
| 2.5 | 15.625 | 7.5 | 8.125 | +6.125 (up) |

Reading the table: the sign changes between −2 and −1.5 (from − to +), is exactly 0 at $x = 0$, and changes between 1.5 and 2. The sampled outputs rise until $x = -1$, fall until $x = 1$, then rise again. The row at $x = -1$ (output 2) is higher than both neighbours: inspect that region for a hilltop. The row at $x = 1$ (output −2) is lower than both: inspect it for a valley. The biggest changes (6.125) are at the two ends: those sampled intervals have the largest slopes in magnitude. **Predict the shape:** up, over a hill at $(-1, 2)$, down through the origin, into a valley at $(1, -2)$, and up again.

**In Python, line by line.** Save as `c09_reading.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def f(x):
    return x ** 3 - 3 * x


xs = []
ys = []
for i in range(11):
    x = -2.5 + 0.5 * i
    xs.append(x)
    ys.append(f(x))

print("   x        y    change  direction")
for i in range(len(xs)):
    if i == 0:
        print(f"{xs[i]:>4}  {ys[i]:>7.3f}")
    else:
        change = ys[i] - ys[i - 1]
        direction = "up" if change > 0 else "down"
        print(f"{xs[i]:>4}  {ys[i]:>7.3f}  {change:>+7.3f}  {direction}")

for i in range(len(xs)):
    if ys[i] == 0:
        print(f"meets the x-axis at x = {xs[i]}")
    if i < len(xs) - 1 and ys[i] * ys[i + 1] < 0:
        print(f"crosses the x-axis between x = {xs[i]} and x = {xs[i + 1]}")

print(f"largest y in the table: {max(ys)} at x = {xs[ys.index(max(ys))]}")
for i in range(1, len(xs) - 1):
    if ys[i] > ys[i - 1] and ys[i] > ys[i + 1]:
        print(f"higher than both neighbouring rows: y = {ys[i]} at x = {xs[i]}")
    if ys[i] < ys[i - 1] and ys[i] < ys[i + 1]:
        print(f"lower than both neighbouring rows: y = {ys[i]} at x = {xs[i]}")

fine = np.linspace(-2.5, 2.5, 201)
fig, ax = plt.subplots(figsize=(7, 5))
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.plot(fine, f(fine), label="y = x**3 - 3x")
ax.plot(xs, ys, "o", color="tab:orange", label="table rows")
ax.plot(-1, 2, "^", color="tab:red", markersize=10, label="hilltop (-1, 2)")
ax.plot(1, -2, "v", color="tab:green", markersize=10, label="valley (1, -2)")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Reading a graph: crossings, rises, falls, turns")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
fig.savefig("math1c_reading.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `for i in range(11): x = -2.5 + 0.5 * i` builds the eleven inputs by hand: $i = 0$ gives −2.5, $i = 1$ gives −2.0, and so on to $i = 10$, which gives 2.5. This is what `np.linspace(-2.5, 2.5, 11)` would do.
- `for i in range(len(xs)):` loops over row **positions** 0 to 10 instead of over values, because each row needs its neighbour: `ys[i - 1]` is the row above, `ys[i + 1]` the row below.
- `if i == 0:` the first row has no row above it, so it prints no change.
- `change = ys[i] - ys[i - 1]` is the rise from the previous row (the run is always 0.5). `{change:>+7.3f}` prints it with a sign always shown (`+`), 3 decimals, right-aligned in 7 characters.
- The crossing loop checks two things for each row: an output of exactly zero, and a sign change to the next row. `ys[i] * ys[i + 1] < 0` is true exactly when one output is positive and the other negative (positive times negative is negative). `i < len(xs) - 1` stops the check at the last row, which has no next row; `ys[11]` would not exist.
- `max(ys)` gives the largest output; `ys.index(max(ys))` gives its position; `xs[...]` at that position gives its input.
- The hilltop and valley test compares each inner row with both neighbours. It reports a property of the sampled rows; it does not prove where the continuous curve turns.
- `fine = np.linspace(-2.5, 2.5, 201)` gives many inputs for a smooth curve, and `f(fine)` computes them all, because `**` and `*` work on arrays.
- `"^"` and `"v"` are triangle markers pointing up and down.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table reading
```

```text
   x        y    change  direction
-2.5   -8.125
-2.0   -2.000   +6.125  up
-1.5    1.125   +3.125  up
-1.0    2.000   +0.875  up
-0.5    1.375   -0.625  down
 0.0    0.000   -1.375  down
 0.5   -1.375   -1.375  down
 1.0   -2.000   -0.625  down
 1.5   -1.125   +0.875  up
 2.0    2.000   +3.125  up
 2.5    8.125   +6.125  up
crosses the x-axis between x = -2.0 and x = -1.5
meets the x-axis at x = 0.0
crosses the x-axis between x = 1.5 and x = 2.0
largest y in the table: 8.125 at x = 2.5
higher than both neighbouring rows: y = 2.0 at x = -1.0
lower than both neighbouring rows: y = -2.0 at x = 1.0
```

The program found the same zeros, sign changes and candidate turns as the table. For this cubic, algebra confirms the turns: $f(x)-2=(x+1)^2(x-2)$ is negative near $x=-1$ except at $-1$ itself, so $(-1,2)$ is a local maximum. Likewise, $f(x)+2=(x-1)^2(x+2)$ is positive near $x=1$ except at $1$ itself, so $(1,-2)$ is a local minimum. In each case the squared factor is positive away from the candidate, and the other factor fixes the sign nearby. Note the difference between "largest y in the table" (8.125, at the right edge) and the hilltop (2, at $x = -1$): the hilltop is a **local** maximum, not the largest value on this window.

![The curve y = x cubed minus 3x from x = -2.5 to 2.5, with orange table points, a red hilltop at (-1, 2) and a green valley at (1, -2)](figures/math1c_reading.png)

**How to look at this figure.** Read the axes and title, then walk left to right. The curve starts low at the bottom left, $(-2.5, -8.125)$, climbs steeply, crosses the x-axis a little left of −1.5, and flattens as it reaches the red hilltop $(-1, 2)$. It then goes downhill, crossing the x-axis at the origin, and flattens again at the green valley $(1, -2)$. Finally it climbs, crosses the x-axis a little right of 1.5, and rises steeply to the top right. The orange dots are the eleven table rows; the blue curve fills in between them using 201 samples. The true crossings are at $x = \pm\sqrt{3} \approx \pm 1.732$ and $x = 0$, because $x^3 - 3x = x(x^2 - 3)$ is zero when $x = 0$ or $x^2 = 3$; the table only brackets the outer two between rows.

**Common mistake.** Calling the highest table value "the maximum" without saying "on this window". **How to catch it:** check whether the largest value is at the edge of the window. If it is, the graph may keep rising beyond the edge, and the true behaviour there is unknown from the picture. Say "the largest value shown is 8.125 at the right edge", not "the maximum is 8.125".

**Check yourself.** For $g(x) = 4 - x^2$ at $x = -3, -2, -1, 0, 1, 2, 3$: make the table, say where it crosses the x-axis, where it increases and decreases, and name its hilltop.

<details><summary>Worked solution — open after you try</summary>

Outputs: $4 - 9 = -5$, $4 - 4 = 0$, $4 - 1 = 3$, $4 - 0 = 4$, $3$, $0$, $-5$. It crosses the x-axis exactly at $x = -2$ and $x = 2$ (outputs 0 there). The table suggests a rise to $x = 0$ and a fall after it. The formula confirms this: moving toward zero reduces $x^2$ and raises $4-x^2$; moving away does the reverse. Since $x^2$ is non-negative and is zero only at zero, $(0,4)$ is the highest point of this whole parabola.

</details>

Next: [C.10 Parabolas: vertex, symmetry and roots](#c10).

<a id="c10"></a>
## C.10 Parabolas: vertex, symmetry and roots

> **Mental model:** The graph of $y = ax^2 + bx + c$ is a U shape (a parabola). It opens up if $a$ is positive and down if $a$ is negative. It is a mirror image of itself across a vertical line through its turning point, the vertex. Its roots are where it meets the x-axis, by crossing or touching it, and factoring finds them.

**Prerequisites.** C.9; multiplying out two brackets.

**In plain words.** A **quadratic function** has the form $f(x) = ax^2 + bx + c$ with $a \neq 0$. Here $a$, $b$ and $c$ are fixed numbers called **coefficients**. (This $b$ is a new name; it is not the y-intercept of C.8.) Its graph is a **parabola**. To see why it turns, rewrite the example $x^2-2x-3$ as $(x-1)^2-4$: expanding the square gives $x^2-2x+1-4$, the same expression. A square cannot be negative, so the lowest output is −4, reached when $x-1=0$, at $x=1$. In general,

$$ax^2+bx+c = a\left(x+\frac{b}{2a}\right)^2+c-\frac{b^2}{4a}.$$

The squared part is smallest when its inside is zero, at $x=-b/(2a)$. A positive $a$ makes that point a minimum; a negative $a$ makes it a maximum. Its parts:

- **Direction.** If $a > 0$ the parabola opens upward (a valley shape); if $a < 0$ it opens downward (a hill shape).
- **Vertex.** The turning point: the lowest point of an upward parabola, the highest of a downward one. Its x-coordinate is $x_v = -b/(2a)$.
- **Axis of symmetry.** The vertical line $x = x_v$. Points equally far left and right of it have the same height.
- **y-intercept.** $f(0) = c$.
- **Roots.** The inputs where $f(x) = 0$, where the graph crosses or touches the x-axis. A parabola has two, one or no real roots. For $y=x^2$, zero is a root: the graph touches the axis at the origin and stays positive on both sides.

**Roots and factoring.** Take $f(x) = x^2 - 2x - 3$. It can be written as a product: $(x - 3)(x + 1)$. Check by multiplying out, each term of the first bracket times each term of the second: $x \cdot x + x \cdot 1 - 3 \cdot x - 3 \cdot 1 = x^2 + x - 3x - 3 = x^2 - 2x - 3$. A product of two numbers is zero exactly when at least one of them is zero. So $(x - 3)(x + 1) = 0$ exactly when $x - 3 = 0$ (that is, $x = 3$) or $x + 1 = 0$ (that is, $x = -1$). The roots are $-1$ and $3$. The vertex sits halfway between two roots, because of the symmetry: $(-1 + 3)/2 = 1$, which agrees with $-b/(2a) = -(-2)/(2 \times 1) = 1$.

When factoring by eye is hard, the **quadratic formula** gives the roots directly: $x = \dfrac{-b \pm \sqrt{b^2 - 4ac}}{2a}$. The symbol $\pm$ ("plus or minus") means "one root with plus, one with minus". The number under the root, $b^2 - 4ac$, is the **discriminant**: positive gives two roots, zero gives one, negative gives none (the parabola does not reach the x-axis). [Math 1 §19](00_math_foundations_1_numbers_algebra_functions.md#quadratics) derives the formula by completing the square.

**Say it aloud.**

- $y = x^2 - 2x - 3$: "y equals x squared minus two x minus three".
- $(x - 3)(x + 1)$: "x minus three, times x plus one".
- $x_v = -b/(2a)$: "the vertex x equals negative b over two a".
- $\pm$: "plus or minus".

**How to think.**

1. Is $a$ positive (opens up) or negative (opens down)?
2. Find $c$: the y-intercept.
3. Find the vertex: $x_v = -b/(2a)$, then $y_v = f(x_v)$.
4. Find the roots: factor if you can, otherwise use the formula; check the discriminant first.
5. Make a table symmetric around $x_v$ and check that matching rows have equal heights.

**By hand.**

| x | x² − 2x − 3 | (x − 3)(x + 1) | note |
|---|---|---|---|
| −2 | 4 + 4 − 3 = 5 | (−5)(−1) = 5 | |
| −1 | 1 + 2 − 3 = 0 | (−4)(0) = 0 | root |
| 0 | 0 − 0 − 3 = −3 | (−3)(1) = −3 | y-intercept |
| 1 | 1 − 2 − 3 = −4 | (−2)(2) = −4 | vertex |
| 2 | 4 − 4 − 3 = −3 | (−1)(3) = −3 | mirror of x = 0 |
| 3 | 9 − 6 − 3 = 0 | (0)(4) = 0 | root |
| 4 | 16 − 8 − 3 = 5 | (1)(5) = 5 | mirror of x = −2 |

Both columns agree on every row, which checks the factoring. The outputs are symmetric around $x = 1$: −3 at 0 and 2, 0 at −1 and 3, 5 at −2 and 4. **Predict:** a valley-shaped curve, lowest at $(1, -4)$, crossing the x-axis at −1 and 3 and the y-axis at −3.

**In Python, line by line.** Save as `c10_parabola.py`.

```python
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def f(x):
    return x ** 2 - 2 * x - 3


for x in range(-2, 5):
    print(f"x = {x:>2}   f(x) = {f(x):>2}   (x - 3)(x + 1) = {(x - 3) * (x + 1):>2}")

a, b, c = 1, -2, -3
x_vertex = -b / (2 * a)
print("vertex:", (x_vertex, f(x_vertex)))
disc = b ** 2 - 4 * a * c
print("roots:", (-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a))
print("y-intercept:", f(0))

xs = np.linspace(-2.5, 4.5, 141)
fig, ax = plt.subplots(figsize=(6, 5))
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.plot(xs, f(xs), label="y = x**2 - 2x - 3")
ax.axvline(1, color="gray", linestyle="--", label="axis of symmetry x = 1")
ax.plot(1, -4, "o", color="tab:red", label="vertex (1, -4)")
ax.plot([-1, 3], [0, 0], "s", color="tab:green", label="roots x = -1 and x = 3")
ax.plot(0, -3, "D", color="tab:purple", label="y-intercept (0, -3)")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("A parabola: vertex, symmetry, roots")
ax.legend(loc="upper center")
ax.grid(True, alpha=0.3)
fig.savefig("math1c_parabola.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- The loop prints both forms of the function at each input so you can see them agree.
- `a, b, c = 1, -2, -3` assigns three names in one line, in order.
- `x_vertex = -b / (2 * a)`: the parentheses are needed. Without them, `-b / 2 * a` would mean $(-b/2) \times a$.
- `print("vertex:", (x_vertex, f(x_vertex)))` prints the vertex as a tuple.
- `disc = b ** 2 - 4 * a * c` computes the discriminant, 16 here. `math.sqrt(disc)` is 4.0.
- The two root expressions are the quadratic formula with minus and with plus.
- `ax.axvline(1, ..., label="axis of symmetry x = 1")` draws the axis of symmetry and names it in the legend.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table parabola
```

```text
x = -2   f(x) =  5   (x - 3)(x + 1) =  5
x = -1   f(x) =  0   (x - 3)(x + 1) =  0
x =  0   f(x) = -3   (x - 3)(x + 1) = -3
x =  1   f(x) = -4   (x - 3)(x + 1) = -4
x =  2   f(x) = -3   (x - 3)(x + 1) = -3
x =  3   f(x) =  0   (x - 3)(x + 1) =  0
x =  4   f(x) =  5   (x - 3)(x + 1) =  5
vertex: (1.0, -4.0)
roots: -1.0 3.0
y-intercept: -3
```

![The parabola y = x squared minus 2x minus 3 with its dashed axis of symmetry x = 1, a red vertex at (1, -4), green roots at x = -1 and x = 3, and a purple y-intercept at (0, -3)](figures/math1c_parabola.png)

**How to look at this figure.** Read the legend: it names the curve and its four features. Find the red vertex at the bottom of the U, at $(1, -4)$, and the grey dashed vertical line through it. Fold the picture along that line in your mind: the left half lands on the right half. The two green squares on the x-axis are the roots, at −1 and 3, each two units from the axis of symmetry. The purple diamond is where the curve crosses the y-axis, at −3. The two arms rise without limit; the window cuts them off at about 8.

**Common mistake.** Sign errors when reading roots from factors: thinking $(x - 3)$ gives the root $-3$. **How to catch it:** a root is the input that makes the bracket zero. Ask "what x makes $x - 3$ equal zero?" The answer is 3. Then substitute it into the original function to confirm: $9 - 6 - 3 = 0$ ✓.

**Check yourself.** For $f(x) = x^2 - 6x + 8$: factor it, find the roots, the vertex and the y-intercept. Which way does it open?

<details><summary>Worked solution — open after you try</summary>

Look for two numbers that multiply to 8 and add to −6: −2 and −4. So $f(x) = (x - 2)(x - 4)$. Check: $x^2 - 4x - 2x + 8 = x^2 - 6x + 8$ ✓. Roots: $x = 2$ and $x = 4$. Vertex: $x_v = -(-6)/(2 \times 1) = 3$, halfway between the roots; $f(3) = 9 - 18 + 8 = -1$, so the vertex is $(3, -1)$. y-intercept: $f(0) = 8$. Since $a = 1 > 0$, it opens upward.

</details>

Next: [C.11 Absolute value and square root](#c11).

<a id="c11"></a>
## C.11 Absolute value and square root

> **Mental model:** The absolute value graph is a V with a sharp corner at the origin. The square root graph exists only for inputs of zero or more: it starts at the origin and bends to the right, rising ever more slowly.

**Prerequisites.** C.1 (absolute value as distance), C.5 (domain); square roots ([Arithmetic 1A unit 27](00_math_foundations_1a_arithmetic.md#roots)).

**In plain words.**

- **Absolute value.** $|x|$ is the distance from $x$ to zero. For $x \ge 0$ it equals $x$; for $x < 0$ it equals $-x$ (which is positive). Its graph is two straight half-lines meeting at $(0, 0)$: slope −1 on the left and slope +1 on the right. The meeting point is a **corner**: the direction of the graph changes suddenly there. ([Math 3A B.9](00_math_foundations_3a_change_to_gradient.md) shows why a corner has no single slope.)
- **Square root.** $\sqrt{x}$ is the non-negative number whose square is $x$. Because no real number squared is negative, $\sqrt{x}$ is defined only for $x \ge 0$: its domain is "zero and above". Its graph starts at $(0, 0)$ and passes through $(1, 1)$, $(4, 2)$ and $(9, 3)$. Each extra unit of height costs more and more input: going from height 2 to 3 takes 5 more units of x.

**Plotting where a function is undefined.** If you ask the computer for $\sqrt{-1}$, two things can happen. Python's `math.sqrt(-1)` stops with `ValueError: math domain error`. NumPy's `np.sqrt` on an array instead puts `nan` ("not a number") in that position and prints a warning; matplotlib leaves a gap wherever a value is `nan` ([`numpy.sqrt`](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html) and [Plotting masked and NaN values](https://matplotlib.org/stable/gallery/lines_bars_and_markers/masked_demo.html) [from docs]). The clean approach is to choose inputs inside the domain in the first place.

**Say it aloud.**

- $|x|$: "the absolute value of x".
- $\sqrt{x}$: "the square root of x" (always the non-negative one).
- "The domain of the square root is x greater than or equal to zero."
- `nan`: "not a number", NumPy's marker for an undefined result.

**How to think.**

1. Where is the function defined? Mark the domain on the x-axis first.
2. Is there a corner or a starting point? Compute the output there.
3. Compute a few rows inside the domain, using inputs that make the arithmetic easy (perfect squares for the square root).
4. Sample only inside the domain when you plot.

**By hand.**

| x | abs(x) | sqrt(x) |
|---|---|---|
| −4 | 4 | undefined (no real number squared gives −4) |
| −1 | 1 | undefined |
| 0 | 0 | 0 |
| 1 | 1 | 1 |
| 4 | 4 | 2 |
| 9 | 9 | 3 |

**Predict:** a V with its point at the origin for $|x|$; for $\sqrt{x}$ a curve that starts at the origin, rises quickly at first and then more and more slowly, with nothing to the left of the y-axis.

**In Python, line by line.** Save as `c11_abs_sqrt.py`.

```python
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

for x in [-4, -1, 0, 1, 4, 9]:
    if x >= 0:
        root = math.sqrt(x)
    else:
        root = "undefined (no real square root)"
    print(f"x = {x:>2}   |x| = {abs(x)}   sqrt(x) = {root}")
try:
    math.sqrt(-1)
except ValueError as error:
    print("math.sqrt(-1) -> ValueError:", error)

xa = np.linspace(-4, 4, 161)
xr = np.linspace(0, 9, 181)
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
left.plot(xa, np.abs(xa))
left.plot(0, 0, "o", color="tab:red")
left.set_title("y = |x|: a corner at (0, 0)")
right.plot(xr, np.sqrt(xr))
right.plot(0, 0, "o", color="tab:red")
right.set_xlim(-4, 9)
right.set_title("y = sqrt(x): nothing left of x = 0")
for ax in (left, right):
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("math1c_abs_sqrt.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `if x >= 0:` checks the domain before computing the square root; `>=` means "greater than or equal to". Otherwise the program stores an explanation instead of a number.
- The `try`/`except ValueError` block shows the real error message from `math.sqrt(-1)` without stopping the program.
- `xa = np.linspace(-4, 4, 161)` covers both sides of zero for the V. `np.abs(xa)` takes the absolute value of every entry.
- `xr = np.linspace(0, 9, 181)` starts at 0, the edge of the square root's domain, so no input is invalid.
- `right.set_xlim(-4, 9)` deliberately shows some negative x so you can see that nothing is drawn there.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table abs_sqrt
```

```text
x = -4   |x| = 4   sqrt(x) = undefined (no real square root)
x = -1   |x| = 1   sqrt(x) = undefined (no real square root)
x =  0   |x| = 0   sqrt(x) = 0.0
x =  1   |x| = 1   sqrt(x) = 1.0
x =  4   |x| = 4   sqrt(x) = 2.0
x =  9   |x| = 9   sqrt(x) = 3.0
math.sqrt(-1) -> ValueError: math domain error
```

Here is what NumPy does with an invalid input, run from the repository's top folder. `2>&1` sends the warning (which goes to a separate "error" stream) to the screen along with the normal output, so you see both:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -c 'import numpy as np; print(np.sqrt(np.array([-1.0, 4.0])))' 2>&1
```

```text
<string>:1: RuntimeWarning: invalid value encountered in sqrt
[nan  2.]
```

NumPy did not stop. It warned, put `nan` for −1, and computed 2 for 4. A `nan` is easy to miss in a long array; if a plotted line has an unexpected gap, look for one.

![Left: the V-shaped graph of y = |x| from -4 to 4 with a red dot at the corner (0, 0). Right: y = sqrt(x) from 0 to 9, starting at a red dot at the origin, with nothing drawn left of x = 0](figures/math1c_abs_sqrt.png)

**How to look at this figure.** Left panel: two straight arms meet at the red corner at the origin. The left arm falls with slope −1 (from height 4 at $x = -4$ down to 0); the right arm rises with slope 1. The graph is symmetric: $|-3| = |3|$. Right panel: the x-axis runs from −4 to 9, but the curve exists only from the red dot at the origin rightward. Check three points by eye: height 1 at $x = 1$, height 2 at $x = 4$, height 3 at $x = 9$. The curve is steep near 0 and flattens as x grows.

**Common mistake.** Writing $\sqrt{9} = \pm 3$. **How to catch it:** the symbol $\sqrt{\ }$ means the non-negative root only, so $\sqrt{9} = 3$. The equation $x^2 = 9$ has two solutions, $x = 3$ and $x = -3$; that is a different question ([Arithmetic 1A unit 28](00_math_foundations_1a_arithmetic.md#square-equations)). If $\sqrt{9}$ could be −3, the square root would not be a function.

**Check yourself.** (a) What is the domain of $y = \sqrt{x - 2}$, and where does its graph start? (b) What are $|{-7}|$ and $|7 - 10|$?

<details><summary>Worked solution — open after you try</summary>

(a) The expression under the root must be zero or more: $x - 2 \ge 0$, so $x \ge 2$. The graph starts at $x = 2$, where $y = \sqrt{0} = 0$: the point $(2, 0)$. It has the same shape as $\sqrt{x}$, moved two units right (C.14 explains such shifts). (b) $|{-7}| = 7$; $|7 - 10| = |{-3}| = 3$.

</details>

Next: [C.12 The graph of 1/x: a gap and two asymptotes](#c12).

<a id="c12"></a>
## C.12 The graph of 1/x: a gap and two asymptotes

> **Mental model:** $y = 1/x$ has no value at $x = 0$. Near zero it shoots up on the right and down on the left; far from zero it creeps toward the x-axis without touching it. A plotting program that joins every pair of neighbouring samples draws a false, nearly vertical line across the gap.

**Prerequisites.** C.5; dividing by fractions ($1 / 0.5 = 2$).

**In plain words.** The **reciprocal** of $x$ is $1/x$. Its domain is every number except 0, because division by zero is undefined. Its graph has two separate pieces:

- For positive x: small x gives huge y ($1/0.1 = 10$, $1/0.01 = 100$), and large x gives y close to 0 ($1/100 = 0.01$).
- For negative x: the mirror image through the origin, with negative outputs.

An **asymptote** describes how a graph approaches a line. A horizontal asymptote $y=c$ means that the output approaches $c$ as the input tends to positive or negative infinity. The graph may touch or cross that line at a finite input. A vertical asymptote $x=a$ means that the output grows without bound in magnitude as the input approaches $a$ from at least one side. For $1/x$, neither axis is touched. $y = 1/x$ has two: the **vertical asymptote** $x = 0$ (the y-axis), which the graph runs along as it shoots up or down, and the **horizontal asymptote** $y = 0$ (the x-axis), which it approaches far to the left and right.

**Why the plot lies, and how to fix it.** matplotlib joins consecutive points with straight segments. It does not know that the function is undefined between the last negative sample and the first positive one. If your grid has samples at −0.105 and +0.105, matplotlib joins $(-0.105, -9.5)$ to $(0.105, 9.5)$ with a steep line that is not part of the graph. Two fixes:

1. Plot the two pieces separately, each with its own grid that stays away from 0.
2. Put `np.nan` into the output array where the graph should break; matplotlib does not draw segments that touch a `nan`.

**Say it aloud.**

- $y = 1/x$: "y equals one over x".
- "For one over x, x equals zero is a vertical asymptote": "this graph gets closer and closer to the y-axis while shooting off to plus or minus infinity, and never touches it".
- "y approaches zero as x grows": "for large x, the output gets as close to zero as you like".

**How to think.**

1. Where is the function undefined? Mark those inputs before plotting.
2. What happens just left and just right of each undefined input: up or down?
3. What happens far left and far right?
4. Does your sample grid step across an undefined input? If yes, split the plot there.

**By hand.**

| x | 1/x |
|---|---|
| −2 | −0.5 |
| −1 | −1 |
| −0.5 | −2 |
| 0 | undefined |
| 0.5 | 2 |
| 1 | 1 |
| 2 | 0.5 |

Halving x doubles $1/x$. **Predict:** two curved pieces, one in quadrant I and one in quadrant III, hugging the axes, with a gap at $x = 0$.

**In Python, line by line.** Save as `c12_reciprocal.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

for x in [-2, -1, -0.5, 0.5, 1, 2]:
    print(f"x = {x:>4}   1/x = {1 / x:>4}")
try:
    1 / 0
except ZeroDivisionError as error:
    print("1 / 0 -> ZeroDivisionError:", error)

xs = np.linspace(-2, 2, 20)
print("the two samples nearest 0:", xs[9], xs[10])
print("their reciprocals:", 1 / xs[9], 1 / xs[10])

left_x = np.linspace(-2, -0.1, 50)
right_x = np.linspace(0.1, 2, 50)
fig, (wrong, fixed) = plt.subplots(1, 2, figsize=(9, 4))
wrong.plot(xs, 1 / xs)
wrong.set_title("Wrong: one line joins across x = 0")
fixed.plot(left_x, 1 / left_x, color="tab:blue")
fixed.plot(right_x, 1 / right_x, color="tab:blue")
fixed.set_title("Fixed: two separate pieces")
for ax in (wrong, fixed):
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_ylim(-10, 10)
    ax.set_xlabel("x")
    ax.set_ylabel("y = 1/x")
    ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("math1c_reciprocal.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- The first loop prints the table. The inputs skip 0 on purpose.
- The `try`/`except ZeroDivisionError` block shows Python's real reaction to `1 / 0`.
- `xs = np.linspace(-2, 2, 20)` makes 20 points. With an even count, 0 is not one of them; the two middle points `xs[9]` and `xs[10]` sit just either side of 0.
- `wrong.plot(xs, 1 / xs)` draws one line through all 20 points, including the segment that jumps across the gap.
- `left_x` and `right_x` are separate grids for the two pieces, each stopping 0.1 away from 0. `fixed.plot` is called twice, once per piece, so no segment crosses 0.
- `ax.set_ylim(-10, 10)` keeps the huge values near 0 from squashing the rest of the picture.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table reciprocal
```

```text
x =   -2   1/x = -0.5
x =   -1   1/x = -1.0
x = -0.5   1/x = -2.0
x =  0.5   1/x =  2.0
x =    1   1/x =  1.0
x =    2   1/x =  0.5
1 / 0 -> ZeroDivisionError: division by zero
the two samples nearest 0: -0.10526315789473695 0.10526315789473673
their reciprocals: -9.499999999999991 9.50000000000001
```

The samples nearest 0 are about ±0.105, with reciprocals about ±9.5 (the long decimals are the stored-value effect again). NumPy, unlike plain Python, does not stop at a division by zero:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -c 'import numpy as np; print(np.array([1.0, -1.0]) / 0)' 2>&1
```

```text
<string>:1: RuntimeWarning: divide by zero encountered in divide
[ inf -inf]
```

`inf` means "infinity", NumPy's marker for a result too large to represent. matplotlib cannot place a point at infinity, so it skips it.

![Left, labelled wrong: one line through 20 samples of 1/x, with a false steep segment crossing x = 0. Right, labelled fixed: two separate curves, one in quadrant III and one in quadrant I, with no line across x = 0](figures/math1c_reciprocal.png)

**How to look at this figure.** Start with the right panel, the correct graph. The upper piece comes down from the top near the y-axis, bends, and flattens toward the x-axis as x grows to 2. The lower piece is its mirror image through the origin. Neither touches either axis. Now the left panel: the same two pieces, drawn more coarsely, plus one steep segment from about $(-0.1, -9.5)$ to $(0.1, 9.5)$ crossing the y-axis. That segment is not part of the graph; $1/x$ has no value at $x = 0$. It appears only because `plot` joins every pair of neighbouring samples. The coarse corners near the axis (visible kinks) come from using only 20 samples.

**Common mistake.** Trusting a near-vertical line in a plot as part of the function. **How to catch it:** whenever a plot shows a near-vertical jump, ask whether the function is defined there. Compute it at the input in the middle of the jump. If the answer is an error or infinity, split the plot.

**Check yourself.** For $y = 1/(x - 2)$: where is it undefined? Where is its vertical asymptote? What is its output at $x = 3$ and at $x = 1$? How would you choose two grids to plot it from $x = -1$ to $x = 5$?

<details><summary>Worked solution — open after you try</summary>

It is undefined where $x - 2 = 0$, at $x = 2$, so the vertical asymptote is the line $x = 2$. At $x = 3$: $1/(3 - 2) = 1$. At $x = 1$: $1/(1 - 2) = -1$. Plot two pieces: `np.linspace(-1, 1.9, 50)` and `np.linspace(2.1, 5, 50)`, each passed to its own `ax.plot` call. The graph is $1/x$ moved two units right (C.14).

</details>

Next: [C.13 Exponentials and logarithms mirror each other](#c13).

<a id="c13"></a>
## C.13 Exponentials and logarithms mirror each other

> **Mental model:** $2^x$ doubles for every step right. $\log_2 x$ asks the reverse question: "two to what power gives x?" Each one undoes the other, so their graphs are mirror images across the diagonal line $y = x$.

**Prerequisites.** Powers, including zero and negative exponents ([Arithmetic 1A units 25 and 26](00_math_foundations_1a_arithmetic.md#powers)): $2^0 = 1$, $2^{-1} = 1/2$, $2^{-2} = 1/4$.

**In plain words.**

- The **exponential** function $y = 2^x$ multiplies by 2 for each step of 1 to the right. Its outputs are always positive: $2^x$ gets close to 0 far to the left but never reaches it, so the x-axis is a horizontal asymptote. It passes through $(0, 1)$, because $2^0 = 1$.
- The **logarithm** base 2, $y = \log_2 x$, answers "to what power must I raise 2 to get x?" So $\log_2 8 = 3$ because $2^3 = 8$, and $\log_2 0.25 = -2$ because $2^{-2} = 0.25$. It is defined only for $x > 0$, because $2^y$ is never zero or negative. It passes through $(1, 0)$.
- They **undo** each other: $\log_2(2^x) = x$ for every x, and $2^{\log_2 x} = x$ for every $x > 0$. Functions that undo each other are called **inverse functions** ([Math 1 §14](00_math_foundations_1_numbers_algebra_functions.md#composition)).

**Why the graphs mirror each other.** If $(a, b)$ is on the graph of $2^x$, then $2^a = b$, so $\log_2 b = a$, so $(b, a)$ is on the graph of $\log_2 x$. Swapping the two coordinates of every point is a reflection across the line $y = x$, the diagonal through the origin at 45 degrees. This picture is only faithful if one unit has the same length on both axes, which is why the plot uses `set_aspect("equal")`.

The same inverse relationship holds for every real base $b>0$ with $b\ne1$. Both functions increase when $b>1$ and decrease when $0<b<1$. Base 1 always gives output 1, so its output cannot determine the input. Familiar pairs include $e^x$ and the natural logarithm $\ln x$ (base $e \approx 2.718$), and $10^x$ and $\log_{10} x$. Machine learning uses $e^x$ and $\ln$ most ([Math 1 §21 and §22](00_math_foundations_1_numbers_algebra_functions.md#exponentials)).

**Say it aloud.**

- $2^x$: "two to the x", or "two to the power x". In Python: `2 ** x`.
- $\log_2 x$: "log base two of x". In Python: `math.log2(x)`.
- $\log_2 8 = 3$: "log base two of eight is three, because two cubed is eight".
- `ax.set_aspect("equal")`: "set the aspect ratio to equal": one unit across has the same length as one unit up.

**How to think.**

1. For an exponential: where is it at $x = 0$? (Always 1 for $b^x$.) Does it grow or shrink to the right? What does it approach on the left?
2. For a logarithm: what is its domain? (x > 0.) Where does it cross the x-axis? (At 1.) Does it increase or decrease for this base?
3. To get one graph from the other, swap the coordinates of each point in your table.

**By hand.**

| x | 2^x | swapped point on log₂ | check |
|---|---|---|---|
| −2 | 0.25 | (0.25, −2) | 2⁻² = 0.25 |
| −1 | 0.5 | (0.5, −1) | 2⁻¹ = 0.5 |
| 0 | 1 | (1, 0) | 2⁰ = 1 |
| 1 | 2 | (2, 1) | 2¹ = 2 |
| 2 | 4 | (4, 2) | 2² = 4 |
| 3 | 8 | (8, 3) | 2³ = 8 |

**Predict:** $2^x$ hugs the x-axis on the left and shoots up on the right; $\log_2 x$ plunges near the y-axis and rises slowly to the right; the two are reflections across the diagonal.

**In Python, line by line.** Save as `c13_exp_log.py`.

```python
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

for x in [-2, -1, 0, 1, 2, 3]:
    y = 2 ** x
    print(f"x = {x:>2}   2**x = {y:>4}   log2({y}) = {math.log2(y)}")

xe = np.linspace(-3, 3, 121)
xl = np.linspace(0.125, 8, 200)
fig, ax = plt.subplots(figsize=(6, 6))
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.plot(xe, 2 ** xe, label="y = 2**x")
ax.plot(xl, np.log2(xl), label="y = log2(x)")
ax.plot([-3, 8], [-3, 8], "--", color="gray", label="mirror line y = x")
ax.plot([1, 2], [2, 1], "o", color="tab:red")
ax.annotate("(1, 2)", (1, 2), textcoords="offset points", xytext=(-38, 4))
ax.annotate("(2, 1)", (2, 1), textcoords="offset points", xytext=(6, -14))
ax.set_xlim(-3, 8)
ax.set_ylim(-3, 8)
ax.set_aspect("equal")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("2**x and log2(x) are mirror images")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
fig.savefig("math1c_exp_log.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `y = 2 ** x` computes the power. With a negative whole-number exponent Python returns a float (`0.25`); with a non-negative one it returns a whole number (`8`) ([the power operator](https://docs.python.org/3/reference/expressions.html#the-power-operator) [from docs]).
- `math.log2(y)` computes the base-2 logarithm and always returns a float, which is why the last column shows `-2.0`, `3.0`.
- `xl = np.linspace(0.125, 8, 200)` starts the logarithm's grid at 0.125, not 0, because $\log_2 0$ is undefined. `np.log2` works on whole arrays.
- `ax.plot([-3, 8], [-3, 8], "--", ...)` draws the mirror line $y = x$ from $(-3, -3)$ to $(8, 8)$.
- `ax.plot([1, 2], [2, 1], "o", ...)` marks the mirror pair $(1, 2)$ on $2^x$ and $(2, 1)$ on $\log_2 x$.
- `ax.set_aspect("equal")` makes the reflection look like a reflection.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table exp_log
```

```text
x = -2   2**x = 0.25   log2(0.25) = -2.0
x = -1   2**x =  0.5   log2(0.5) = -1.0
x =  0   2**x =    1   log2(1) = 0.0
x =  1   2**x =    2   log2(2) = 1.0
x =  2   2**x =    4   log2(4) = 2.0
x =  3   2**x =    8   log2(8) = 3.0
```

![The curves y = 2 to the x (blue) and y = log base 2 of x (orange) with the grey dashed mirror line y = x; red dots mark the mirror pair (1, 2) and (2, 1)](figures/math1c_exp_log.png)

**How to look at this figure.** Find the grey dashed diagonal first. Then the blue curve, $2^x$: it is almost flat just above the x-axis on the left, passes through $(0, 1)$, then climbs steeply and leaves the top of the window near $x = 3$. The orange curve, $\log_2 x$: it comes up from far below near the y-axis (it never touches it), crosses the x-axis at $(1, 0)$, and climbs slowly to height 3 at $x = 8$. Fold the picture along the diagonal: blue lands on orange. The red dots show one folded pair: $(1, 2)$ and $(2, 1)$.

**Common mistake.** Thinking $\log_2 x$ is defined at 0 or for negative x, and asking a computer to plot it there. **How to catch it:** $2^y$ is positive for every y, so no y gives $2^y = 0$ or $2^y = -1$. Start the grid above 0. (`math.log2(0)` raises `ValueError`; `np.log2(0)` returns `-inf` with a warning.)

**Check yourself.** Without a calculator: $\log_2 16$, $\log_2 1$, $\log_2 0.5$, and $\log_{10} 1000$. Which point on $y = 3^x$ mirrors to the point $(9, 2)$ on $y = \log_3 x$?

<details><summary>Worked solution — open after you try</summary>

$\log_2 16 = 4$ (since $2^4 = 16$); $\log_2 1 = 0$ (since $2^0 = 1$); $\log_2 0.5 = -1$ (since $2^{-1} = 0.5$); $\log_{10} 1000 = 3$ (since $10^3 = 1000$). The point $(9, 2)$ on $\log_3 x$ says $\log_3 9 = 2$, that is, $3^2 = 9$. Swapping coordinates gives $(2, 9)$ on $y = 3^x$.

</details>

Next: [C.14 Transformations: shift, stretch and flip](#c14).

<a id="c14"></a>
## C.14 Transformations: shift, stretch and flip

> **Mental model:** Changing the formula in four simple ways moves the whole graph in four simple ways. Adding outside the function moves it up; subtracting inside moves it right; multiplying outside stretches it vertically; a minus sign outside flips it upside down.

**Prerequisites.** C.5 and C.10.

**In plain words.** Start from a known graph, $y = f(x)$. Here $f(x) = x^2$. Four changes:

| new formula | effect on the graph | example with $f(x) = x^2$ |
|---|---|---|
| $y = f(x) + k$ | shifts **up** by $k$ (down if $k$ is negative) | $x^2 + 2$: up 2 |
| $y = f(x - h)$ | shifts **right** by $h$ (left if $h$ is negative) | $(x - 3)^2$: right 3 |
| $y = a \cdot f(x)$ with $a > 1$ | stretches **vertically** by the factor $a$ (squashes if $0 < a < 1$) | $2x^2$: twice as tall |
| $y = -f(x)$ | **flips** across the x-axis | $-(x^2)$: upside down |

**Why "minus h" moves right.** The new graph $y = f(x - 3)$ at the input $x$ takes the value that the old graph had at $x - 3$. So whatever the old graph did at input 0, the new graph does at input 3: the old lowest point $(0, 0)$ appears at $(3, 0)$. Every feature arrives three units later, which means three units to the right. The table below shows it row by row.

**Say it aloud.**

- $f(x) + 2$: "f of x, plus two": shift up two.
- $f(x - 3)$: "f of, x minus three": shift right three. Say the comma pause, so you hear that the subtraction is inside.
- $2f(x)$: "two times f of x": stretch vertically by two.
- $-f(x)$: "negative f of x": flip across the x-axis.

**How to think.**

1. Identify the base function and sketch it.
2. Is the change **outside** $f$ (acts on outputs: up/down, stretch, flip) or **inside** $f$ (acts on inputs: left/right)?
3. For an inside change, ask "which new input reproduces the old input 0?" That tells you where the old features land.
4. Track one landmark point (the vertex of $x^2$, for example) through the change.
5. Draw the old graph dashed and the new graph solid on the same axes.

**By hand.**

| x | f(x) = x² | f(x) + 2 | f(x − 3) | 2·f(x) | −f(x) |
|---|---|---|---|---|---|
| 0 | 0 | 2 | (0 − 3)² = 9 | 0 | 0 |
| 1 | 1 | 3 | (1 − 3)² = 4 | 2 | −1 |
| 2 | 4 | 6 | (2 − 3)² = 1 | 8 | −4 |
| 3 | 9 | 11 | (3 − 3)² = 0 | 18 | −9 |
| 4 | 16 | 18 | (4 − 3)² = 1 | 32 | −16 |

Read the $f(x - 3)$ column: its 0 appears at $x = 3$, where the original had its 0 at $x = 0$. The value 1 appears at $x = 2$ and $x = 4$, three units right of the original's $x = -1$ and $x = 1$. Every column except the shift-up column keeps the vertex height 0; the shift-up column raises every output by exactly 2.

**In Python, line by line.** Save as `c14_transformations.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def f(x):
    return x ** 2


print(" x  f(x)  f(x)+2  f(x-3)  2*f(x)  -f(x)")
for x in range(0, 5):
    print(f"{x:>2}  {f(x):>4}  {f(x) + 2:>6}  {f(x - 3):>6}  {2 * f(x):>6}  {-f(x):>5}")

xs = np.linspace(-3, 6, 181)
cases = [
    ("shift up 2: y = x**2 + 2", f(xs) + 2),
    ("shift right 3: y = (x - 3)**2", f(xs - 3)),
    ("stretch by 2: y = 2 * x**2", 2 * f(xs)),
    ("flip: y = -(x**2)", -f(xs)),
]
fig, axes = plt.subplots(2, 2, figsize=(9, 7))
for ax, (title, ys) in zip(axes.flat, cases):
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    ax.plot(xs, f(xs), "--", color="gray", label="before: y = x**2")
    ax.plot(xs, ys, color="tab:blue", label="after")
    ax.set_ylim(-10, 12)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("math1c_transformations.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- The table loop calls `f` with shifted inputs (`f(x - 3)`) and changes its outputs (`f(x) + 2`, `2 * f(x)`, `-f(x)`), exactly as the formulas say.
- `cases = [("shift up 2: ...", f(xs) + 2), ...]` computes all four transformed arrays at once and pairs each with its title. `f(xs - 3)` subtracts 3 from every input first, then squares.
- In each panel, `ax.plot(xs, f(xs), "--", color="gray", label="before: y = x**2")` draws the original as a grey dashed curve, and `ax.plot(xs, ys, color="tab:blue", label="after")` draws the transformed one solid blue. Overlaying before and after on the same axes, with the same limits, is the only fair way to compare them.
- `ax.set_ylim(-10, 12)` uses the same vertical range in every panel, so heights can be compared across panels.
- `ax.legend(loc="lower right", fontsize=8)` keeps the legends small and out of the way.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table transformations
```

```text
 x  f(x)  f(x)+2  f(x-3)  2*f(x)  -f(x)
 0     0       2       9       0      0
 1     1       3       4       2     -1
 2     4       6       1       8     -4
 3     9      11       0      18     -9
 4    16      18       1      32    -16
```

![Four panels, each with the grey dashed parabola y = x squared and a blue transformed curve: shifted up by 2, shifted right by 3, stretched vertically by 2, and flipped upside down](figures/math1c_transformations.png)

**How to look at this figure.** In every panel, find the grey dashed "before" curve first: its lowest point is the origin. Then follow the blue "after" curve's lowest (or highest) point. Top left: the blue vertex sits at $(0, 2)$, two units straight above the grey one; the blue curve is the grey curve lifted. Top right: the blue vertex sits at $(3, 0)$, three units to the right; the shape is identical. Bottom left: the blue curve shares the vertex but is narrower: at $x = 2$ it reaches 8 where grey reaches 4. Bottom right: the blue curve is the grey curve reflected in the x-axis, a hill instead of a valley.

**Common mistake.** Moving $f(x - 3)$ to the **left** because of the minus sign. **How to catch it:** find the input that makes the inside zero: $x - 3 = 0$ gives $x = 3$. The old vertex input 0 now happens at $x = 3$, to the right. Then check one value: $(3 - 3)^2 = 0$ ✓.

**Check yourself.** Describe in words how to get the graph of $y = (x + 1)^2 - 4$ from $y = x^2$, and give its vertex. Then expand it and compare with C.10.

<details><summary>Worked solution — open after you try</summary>

$(x + 1)^2 = (x - (-1))^2$: shift **left** 1 (the inside is zero at $x = -1$). Then $-4$ outside: shift **down** 4. The vertex moves from $(0, 0)$ to $(-1, -4)$. Expanding: $(x + 1)^2 - 4 = x^2 + 2x + 1 - 4 = x^2 + 2x - 3$. This is not C.10's parabola ($x^2 - 2x - 3$, vertex $(1, -4)$) but its mirror image across the y-axis: same vertex height, opposite side. The form $a(x - h)^2 + k$ with vertex $(h, k)$ is called the **vertex form**; converting to it is "completing the square" ([Math 1 §19](00_math_foundations_1_numbers_algebra_functions.md#quadratics)).

</details>

Next: [C.15 Where two graphs meet](#c15).

<a id="c15"></a>
## C.15 Where two graphs meet

> **Mental model:** A point where two graphs meet has the same input and the same output on both. So "where do the graphs meet?" and "for which x are the two formulas equal?" are the same question. You can answer it with a table, with a picture, or with algebra, and each method checks the others.

**Prerequisites.** C.8 and C.10.

**In plain words.** Two functions $f$ and $g$ **intersect** at the input $x$ when $f(x) = g(x)$. The meeting point is $(x, f(x))$, which equals $(x, g(x))$. Three methods:

1. **By table.** Compute both functions at the same inputs and look for rows where they are equal. Better: compute the **difference** $d(x) = f(x) - g(x)$. The graphs meet where $d = 0$; if $d$ is defined and continuous throughout the interval, opposite signs at the two rows guarantee at least one meeting between them. Without this condition the inference fails: C.12's $1/x$ changes sign across its gap but never equals zero. A meeting that only touches can occur without a sign change.
2. **By picture.** Draw both graphs on the same axes and read off the meeting points. This is fast and approximate.
3. **By algebra.** Set the formulas equal, rearrange to the form "something $= 0$", and solve. This is exact.

Then **check** each answer by substituting it into both formulas.

**Say it aloud.**

- "Solve x squared minus one equals x plus one": "find every x where the parabola and the line have the same height".
- $x^2 - x - 2 = 0$: "x squared minus x minus two equals zero".
- "The graphs meet at negative one, zero and at two, three."

**How to think.**

1. Write $d(x) = f(x) - g(x)$.
2. Table: compute $d$ over a range; mark zeros and sign changes.
3. Picture: plot both; estimate the meeting points. A finite sample can miss meetings.
4. Algebra: solve $d(x) = 0$ exactly.
5. Check: substitute each solution into $f$ and $g$ separately.
6. If a sign change falls between rows, narrow the gap with a finer table.

**By hand.** Where does the parabola $y = x^2 - 1$ meet the line $y = x + 1$?

| x | parabola x² − 1 | line x + 1 | difference |
|---|---|---|---|
| −3 | 8 | −2 | 10 |
| −2 | 3 | −1 | 4 |
| −1 | 0 | 0 | **0** |
| 0 | −1 | 1 | −2 |
| 1 | 0 | 2 | −2 |
| 2 | 3 | 3 | **0** |
| 3 | 8 | 4 | 4 |

Algebra: $x^2 - 1 = x + 1$. Subtract $x + 1$ from both sides: $x^2 - x - 2 = 0$. Factor: two numbers multiplying to −2 and adding to −1 are −2 and 1, so $(x - 2)(x + 1) = 0$. Hence $x = 2$ or $x = -1$. Outputs: at $x = -1$ the line gives 0; at $x = 2$ it gives 3. Meeting points: $(-1, 0)$ and $(2, 3)$. The table agrees.

**A meeting point between table rows.** Where does $y = x^2$ meet the horizontal line $y = 2$? The difference is $x^2 - 2$. At $x = 1$ it is $-1$; at $x = 2$ it is $2$; the difference is continuous and changes sign, so they cross between 1 and 2. A finer table narrows it: at 1.3 the difference is −0.31, at 1.4 it is −0.04, at 1.5 it is +0.25. So the crossing is between 1.4 and 1.5. Algebra gives the exact answer: $x^2 = 2$ means $x = \sqrt{2} \approx 1.41421$ (or $-\sqrt{2}$ on the left).

**In Python, line by line.** Save as `c15_intersection.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parabola(x):
    return x ** 2 - 1


def line(x):
    return x + 1


print(" x  parabola  line  difference")
for x in range(-3, 4):
    d = parabola(x) - line(x)
    if d == 0:
        note = "   <- the graphs meet"
    else:
        note = ""
    print(f"{x:>2}  {parabola(x):>8}  {line(x):>4}  {d:>10}{note}")

for x in [-1, 2]:
    print(f"check x = {x:>2}: parabola {parabola(x)}, line {line(x)}, equal? {parabola(x) == line(x)}")

for x in [1.3, 1.4, 1.5]:
    print(f"x = {x}: x**2 - 2 = {x ** 2 - 2:+.2f}")
print("algebra: sqrt(2) =", 2 ** 0.5)

xs = np.linspace(-3, 3, 121)
fig, ax = plt.subplots(figsize=(6, 5))
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.plot(xs, parabola(xs), label="y = x**2 - 1")
ax.plot(xs, line(xs), label="y = x + 1")
ax.plot([-1, 2], [0, 3], "o", color="tab:red", markersize=8, label="meeting points (-1, 0) and (2, 3)")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Where two graphs meet")
ax.legend(loc="upper center")
ax.grid(True, alpha=0.3)
fig.savefig("math1c_intersection.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- Two functions, `parabola` and `line`, so the code reads like the mathematics.
- `d = parabola(x) - line(x)` is the difference column. `if d == 0:` marks exact meetings. Comparing with `==` is safe here because every value is a whole number; with decimals, compare the size of the difference with a small tolerance instead (C.6 showed why stored decimals are not exact).
- The `check` loop substitutes each algebraic answer into both functions and prints whether they agree.
- `{x ** 2 - 2:+.2f}` prints the difference with a sign and two decimals.
- `2 ** 0.5` is the square root of 2: raising to the power one half is the same as taking the square root.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table intersection
```

```text
 x  parabola  line  difference
-3         8    -2          10
-2         3    -1           4
-1         0     0           0   <- the graphs meet
 0        -1     1          -2
 1         0     2          -2
 2         3     3           0   <- the graphs meet
 3         8     4           4
check x = -1: parabola 0, line 0, equal? True
check x =  2: parabola 3, line 3, equal? True
x = 1.3: x**2 - 2 = -0.31
x = 1.4: x**2 - 2 = -0.04
x = 1.5: x**2 - 2 = +0.25
algebra: sqrt(2) = 1.4142135623730951
```

![The parabola y = x squared minus 1 and the line y = x + 1, crossing at the red points (-1, 0) and (2, 3)](figures/math1c_intersection.png)

**How to look at this figure.** Read the legend: blue parabola, orange line, red meeting points. Follow the orange line from the bottom left: it is below the parabola at first (at $x = -3$ the line is at −2, the parabola at 8), meets it at $(-1, 0)$, runs above the parabola between −1 and 2 (that is where the difference column was negative), meets it again at $(2, 3)$, and is below it after that. Two crossings in the picture match the two solutions.

**Common mistake.** Solving the equation and forgetting the output: answering "the graphs meet at $x = 2$" when the question asks for the point. **How to catch it:** a meeting point is a pair. Substitute x into either formula to get y, then into the other to check. A second mistake is trusting the picture alone: two curves that come very close may not actually touch. The difference column or the algebra decides.

**Check yourself.** Where do $y = 2x$ and $y = x^2$ meet? Use all three methods (a table from $x = -1$ to $3$, a sketch, and algebra), and check.

<details><summary>Worked solution — open after you try</summary>

Table of $d = x^2 - 2x$: at −1: 3; at 0: **0**; at 1: −1; at 2: **0**; at 3: 3. Algebra: $x^2 = 2x$, so $x^2 - 2x = 0$, so $x(x - 2) = 0$, so $x = 0$ or $x = 2$. (Do not divide both sides by x: that would lose the solution $x = 0$.) Points: $(0, 0)$ and $(2, 4)$. Check: $2 \times 2 = 4$ and $2^2 = 4$ ✓; $2 \times 0 = 0 = 0^2$ ✓. A sketch shows the line below the parabola left of 0, above it between 0 and 2, and below it after 2.

</details>

Next: [C.16 Scale and honesty: axis limits and aspect ratio](#c16).

<a id="c16"></a>
## C.16 Scale and honesty: axis limits and aspect ratio

> **Mental model:** The same numbers can be drawn to look flat or dramatic. Axis limits and the shape of the plotting box choose how steep a change looks. An honest graph states its limits and lets the reader see the size of the change, not only its direction.

**Prerequisites.** C.3 and C.7; percentages ([Arithmetic 1A units 20 and 21](00_math_foundations_1a_arithmetic.md#percent)).

**In plain words.** Three choices change how steep a graph looks without changing the data:

1. **The y-axis limits.** Showing y from 0 to 100 makes a change of 2 look tiny. Showing y from 89.5 to 92.5 makes the same change fill the picture.
2. **The aspect ratio**, the ratio of the box's height to its width. A wide, short box flattens every slope; a tall, narrow box steepens it. `ax.set_box_aspect(0.3)` makes the box 0.3 times as tall as it is wide ([`Axes.set_box_aspect`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_box_aspect.html) [from docs]).
3. **Equal units** with `ax.set_aspect("equal")`, which makes one unit across the same length as one unit up ([`Axes.set_aspect`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_aspect.html) [from docs]). Use it whenever shape itself matters, such as a circle (C.5) or a reflection (C.13). For quantities with different units (accuracy against weeks), "equal" has no meaning, and you choose limits instead.

Neither a zoomed nor an unzoomed view is automatically honest. The honest graph matches the question. For "did accuracy change in a way users would notice?", the full 0 to 100 range is fair. For "is the trend steady from week to week?", the zoomed view is fair, provided the axis labels show that y does not start at zero. Always state the actual change in numbers next to the picture. [The graphing primer's rule 3](00_primer_graphing.md) gives the same advice for throughput plots.

**Say it aloud.**

- "The y-axis runs from eighty-nine point five to ninety-two point five": always read the limits aloud before describing a slope.
- "Accuracy rose by two percentage points, from ninety to ninety-two, which is a relative increase of about two point two percent."
- `ax.set_ylim(89.5, 92.5)`: "set the y limits from eighty-nine point five to ninety-two point five".

**How to think.**

1. Before reading any slope, read the axis limits. Where does each axis start and end?
2. Compute the actual change: end minus start, and as a percentage of the start.
3. Ask whether the picture's steepness matches the size of that change for your question.
4. If you zoom, say so in the caption.

**By hand.** Synthetic weekly accuracy: 90.0, 90.5, 91.0, 91.5, 92.0 (%), weeks 1 to 5. Change: $92.0 - 90.0 = 2.0$ percentage points. Relative change: $2.0 / 90.0 = 0.0222\ldots$, about 2.22 %. On a y-axis from 0 to 100, a rise of 2 units covers 2 % of the axis height: nearly flat. On a y-axis from 89.5 to 92.5 (3 units tall), a rise of 2 covers two thirds of the height: steep.

**In Python, line by line.** Save as `c16_scale.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

weeks = [1, 2, 3, 4, 5]
accuracy = [90.0, 90.5, 91.0, 91.5, 92.0]
change = accuracy[-1] - accuracy[0]
print("change:", change, "percentage points")
print("relative change:", round(100 * change / accuracy[0], 2), "%")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax in axes:
    ax.plot(weeks, accuracy, "o-")
    ax.set_xlabel("week")
    ax.set_ylabel("accuracy (%), synthetic")
    ax.grid(True, alpha=0.3)
axes[0].set_ylim(0, 100)
axes[0].set_title("y from 0 to 100: looks flat")
axes[1].set_ylim(89.5, 92.5)
axes[1].set_title("y from 89.5 to 92.5: looks steep")
axes[2].set_ylim(89.5, 92.5)
axes[2].set_box_aspect(0.3)
axes[2].set_title("same limits, wide short box")
fig.tight_layout()
fig.savefig("math1c_scale.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `accuracy[-1] - accuracy[0]` is last minus first: the total change.
- `round(100 * change / accuracy[0], 2)` is the relative change in percent, rounded to 2 decimals. `round(value, 2)` keeps two digits after the decimal point.
- `fig, axes = plt.subplots(1, 3, ...)` makes three panels in a row. `axes` is an array of three axes; `axes[0]` is the first.
- The loop draws the same data in all three panels.
- `axes[0].set_ylim(0, 100)` and `axes[1].set_ylim(89.5, 92.5)` set different limits. `axes[2]` uses the zoomed limits but `set_box_aspect(0.3)` makes its box wide and short.
- The y label says "synthetic" so no reader mistakes these numbers for a measurement.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table scale
```

```text
change: 2.0 percentage points
relative change: 2.22 %
```

![Three panels of the same five synthetic accuracy values: with y from 0 to 100 the line looks flat; with y from 89.5 to 92.5 it looks steep; with the same zoomed limits in a wide short box it looks moderate](figures/math1c_scale.png)

**How to look at this figure.** Read the three titles, then the y-axis limits of each panel, before looking at the lines. Left: y from 0 to 100; the line is nearly horizontal near 90. Middle: y from 89.5 to 92.5; the same five points climb from the bottom to near the top. Right: the same limits as the middle, in a box only 0.3 times as tall as it is wide; the climb looks gentler. The data are identical in all three panels. Only the limits and the box shape changed.

**Common mistake.** Describing the middle panel as "accuracy shot up" without reading the axis. **How to catch it:** read the limits aloud first, then compute the change in numbers. "Two percentage points over four weeks" is a claim a reader can check; "shot up" is not.

**Check yourself.** A loss falls from 2.10 to 2.05. Someone plots it with the y-axis from 2.04 to 2.11. (a) How much of the axis height does the drop cover? (b) What is the relative change? (c) Write one honest sentence to put under the figure.

<details><summary>Worked solution — open after you try</summary>

(a) The axis is $2.11 - 2.04 = 0.07$ tall; the drop is $2.10 - 2.05 = 0.05$, which is $0.05/0.07 \approx 71\%$ of the height: it will look dramatic. (b) $0.05/2.10 \approx 0.0238$, about 2.4 %. (c) "Loss fell from 2.10 to 2.05 (2.4 % relative); the y-axis is zoomed to 2.04–2.11 to show the trend."

</details>

Next: [C.17 Linear and logarithmic axes](#c17).

<a id="c17"></a>
## C.17 Linear and logarithmic axes

> **Mental model:** On an ordinary (linear) axis, equal distances mean equal differences: each step adds the same amount. On a logarithmic axis, equal distances mean equal ratios: each step multiplies by the same factor. An exponential curve, which multiplies by the same factor per step, becomes a straight line on a log axis.

**Prerequisites.** C.13; powers of ten ($10^0 = 1$, $10^{-1} = 0.1$).

**In plain words.** A **linear axis** places 0, 1, 2, 3, … equally spaced. A **logarithmic axis** (log axis) places 1, 10, 100, 1000, … equally spaced: each equal distance multiplies by 10. The value 1 sits where 0 would sit on the log scale, because the axis really positions each value $y$ at the height $\log_{10} y$. That has two consequences:

1. Zero and negative values cannot appear at all: $\log_{10} 0$ and $\log_{10}(-1)$ are undefined. matplotlib cannot place such points. It masks them or clips them to a tiny positive value, so they do not appear at their true position ([`LogScale`, `nonpositive`](https://matplotlib.org/stable/api/scale_api.html#matplotlib.scale.LogScale) [from docs]; the [graphing primer, entry 7](00_primer_graphing.md) warns about this).
2. The **logarithm power rule** is $\log_{10}(b^x)=x\log_{10}b$ for $b>0$. To see why, let $u=\log_{10}b$, so $b=10^u$. Then $b^x=(10^u)^x=10^{ux}$; taking log base ten asks for that exponent, $ux$. Say: "the logarithm of a power is the exponent times the logarithm of the base." If $y = 2^x$, then $\log_{10} y = x \cdot \log_{10} 2 \approx 0.301x$ (the coefficient is rounded to three decimals), which is a straight line in x. So **an exponential curve on a log-y axis is a straight line**, and its steepness tells you the growth factor. A curve that bends on a log-y axis is not a pure exponential.

**Reading log tick labels aloud.** matplotlib writes the main ticks of a log axis as powers of ten: $10^0$, $10^1$, $10^2$, $10^3$. Read them as values: "one, ten, one hundred, one thousand". The unlabelled small ticks between $10^0$ and $10^1$ are 2, 3, 4, …, 9, and they get closer together toward the top of each decade (a **decade** is one factor of ten). Sometimes matplotlib labels those minor ticks too, as $2 \times 10^0$ ("two times ten to the zero", which is 2) or $6 \times 10^{-1}$ ("six times ten to the minus one", which is 0.6); the rule is the `minor_thresholds` setting of [`LogFormatter`](https://matplotlib.org/stable/api/ticker_api.html#matplotlib.ticker.LogFormatter) [from docs]. You will see these on the loss curve in C.20.

**Say it aloud.**

- `ax.set_yscale("log")`: "set the y scale to logarithmic".
- $10^3$ on an axis: "ten to the three, one thousand".
- $3 \times 10^{-1}$: "three times ten to the minus one, which is zero point three".
- "On a log axis, the distance from one to ten equals the distance from ten to one hundred."

**How to think.**

1. Check the tick labels: do they go up by equal steps (linear) or by factors of 10 (log)?
2. On a log axis, read each tick as a value, not as an exponent.
3. Are the data all positive? If not, a log axis will silently drop points.
4. Ask the question: "how much bigger?" (ratio, use log) or "how much more?" (difference, use linear).
5. A straight line on log-y means a constant growth factor per step.

**By hand.** $y = 2^x$ at even x from 0 to 10, with $\log_{10} y$:

| x | y = 2^x | log₁₀ y | change in log₁₀ y |
|---|---|---|---|
| 0 | 1 | 0.000 | |
| 2 | 4 | 0.602 | +0.602 |
| 4 | 16 | 1.204 | +0.602 |
| 6 | 64 | 1.806 | +0.602 |
| 8 | 256 | 2.408 | +0.602 |
| 10 | 1024 | 3.010 | +0.602 |

The y column multiplies by 4 each row; the $\log_{10} y$ column adds 0.602 each row. Equal additions in log mean equal multiplications in y. **Predict:** on a linear axis the points hug zero and then shoot up; on a log axis they lie on a straight line from $10^0$ to just above $10^3$.

**In Python, line by line.** Save as `c17_log_axis.py`.

```python
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for x in range(0, 11, 2):
    y = 2 ** x
    print(f"x = {x:>2}   y = 2**x = {y:>4}   log10(y) = {math.log10(y):.3f}")

xs = list(range(0, 11))
ys = [2 ** x for x in xs]
fig, (lin, log) = plt.subplots(1, 2, figsize=(9, 4))
lin.plot(xs, ys, "o-")
lin.set_title("linear y-axis: equal distances, equal differences")
log.plot(xs, ys, "o-")
log.set_yscale("log")
log.set_title("log y-axis: equal distances, equal ratios")
for ax in (lin, log):
    ax.set_xlabel("x")
    ax.set_ylabel("y = 2**x")
    ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig("math1c_log_axis.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `range(0, 11, 2)` uses a third number, the **step**: 0, 2, 4, 6, 8, 10 (11 is excluded).
- `math.log10(y)` is the base-10 logarithm; `{...:.3f}` prints 3 decimals.
- `ys = [2 ** x for x in xs]` is a list comprehension (C.6): "two to the x, for each x in xs".
- `log.set_yscale("log")` switches the right panel's y-axis to logarithmic. The data are unchanged; only the axis changes.
- `ax.grid(True, which="both", alpha=0.3)` draws grid lines at the minor ticks too, which helps when reading a log axis.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table log_axis
```

```text
x =  0   y = 2**x =    1   log10(y) = 0.000
x =  2   y = 2**x =    4   log10(y) = 0.602
x =  4   y = 2**x =   16   log10(y) = 1.204
x =  6   y = 2**x =   64   log10(y) = 1.806
x =  8   y = 2**x =  256   log10(y) = 2.408
x = 10   y = 2**x = 1024   log10(y) = 3.010
```

![Left: y = 2 to the x on a linear y-axis, flat near zero then rising sharply to 1024. Right: the same points on a log y-axis, lying on a straight line from 10 to the 0 to just above 10 to the 3](figures/math1c_log_axis.png)

**How to look at this figure.** Left panel: read the y ticks: 0, 200, 400, …, 1000, equal steps of 200. The first six points (1 to 32) are squashed against the bottom; you cannot tell 1 from 4 from 16. Right panel: read the y ticks aloud: one, ten, one hundred, one thousand, equally spaced. Now every point is visible and they lie on a straight line: each step right multiplies y by 2, and each doubling is the same distance up. The minor grid lines between decades crowd together toward the top of each decade; that crowding is the sign of a log axis.

**Common mistake.** Reading the tick $10^2$ as "two". **How to catch it:** a tick label on a log axis is a value. $10^2$ is one hundred. Say the value aloud, and check that consecutive major ticks differ by a factor of ten, not by an equal step.

**Check yourself.** (a) On a log-y axis, how far is it from 1 to 1000 compared with 1 to 10? (b) A curve on a log-y plot is a straight line that rises by one decade every 5 steps. By what factor does y grow per decade, and per 5 steps? (c) Can you put the value 0 on a log axis?

<details><summary>Worked solution — open after you try</summary>

(a) Three times as far: 1 to 1000 spans three decades ($10^0$ to $10^3$), and 1 to 10 spans one. (b) One decade is a factor of 10 by definition, and it takes 5 steps, so y grows by a factor of 10 every 5 steps. (Per single step the factor is $10^{1/5} \approx 1.585$.) (c) No. Its position would be at height $\log_{10} 0$, which does not exist; matplotlib does not show the point there.

</details>

Next: [C.18 Too few sample points draw the wrong picture](#c18).

<a id="c18"></a>
## C.18 Too few sample points draw the wrong picture

> **Mental model:** A plot only knows the samples you computed. Between samples it draws straight segments. If the samples are too sparse for the curve's wiggles, the picture can show peaks in the wrong place, or no wave at all.

**Prerequisites.** C.5 and C.6.

**In plain words.** The function $\sin(x)$ ("sine of x") is a wave: it starts at 0, rises to 1 at $x = \pi/2 \approx 1.571$, falls through 0 at $x = \pi \approx 3.142$ to −1 at $x = 3\pi/2$, and returns to 0 at $x = 2\pi \approx 6.283$. Then it repeats. ($\pi$, "pi", is the number 3.14159…; [Math 1 §29](00_math_foundations_1_numbers_algebra_functions.md#trigonometry) explains where sine comes from. Here you need only the shape.) From 0 to $4\pi$ it makes two full waves.

Sample it at only a few points and three things can go wrong:

1. **Wrong peaks.** With 6 samples over two waves, no sample lands on a peak, so the drawing's peaks are too low and in the wrong places.
2. **Missing features.** Anything narrower than the spacing between samples can fall between samples and disappear.
3. **A vanished wave.** With 5 samples from 0 to $4\pi$, the samples land at 0, $\pi$, $2\pi$, $3\pi$, $4\pi$: every one is a zero of $\sin$. The drawing is a flat line. A wave sampled at the wrong rate can look like a different, slower wave or like no wave at all; this effect is called **aliasing**.

The cure is more samples: enough that the curve barely bends between neighbouring samples. The 🔬 Do experiment at the start of this lesson measures how many.

**Say it aloud.**

- $\sin(x)$: "sine of x", or "sine x".
- $4\pi$: "four pi".
- `1.22e-16`: "one point two two times ten to the minus sixteen", which is 0.000000000000000122 ([Arithmetic 1A unit 29](00_math_foundations_1a_arithmetic.md#scientific)).

**How to think.**

1. How wiggly is the function on this window? How many ups and downs?
2. How far apart are my samples compared with one wiggle?
3. Do my samples fall on special places (all zeros, all peaks) because of the spacing?
4. Does the picture change if I double the number of samples? If yes, I had too few.

**By hand.** Five samples from 0 to $4\pi$: spacing $4\pi / 4 = \pi$. The inputs are 0, $\pi$, $2\pi$, $3\pi$, $4\pi$, and $\sin$ is exactly 0 at each. Six samples: spacing $4\pi/5 = 0.8\pi \approx 2.513$. The inputs are 0, $0.8\pi$, $1.6\pi$, $2.4\pi$, $3.2\pi$, $4\pi$. Using the wave's shape: $\sin(0.8\pi) \approx 0.588$ (on the way down from the first peak), $\sin(1.6\pi) \approx -0.951$ (near the first trough), and so on.

**In Python, line by line.** Save as `c18_sampling.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

for n in [5, 6]:
    print(f"{n} samples of sin(x) between 0 and 4*pi:")
    for x in np.linspace(0, 4 * np.pi, n):
        print(f"   x = {x:6.3f}   sin(x) = {np.sin(x):.3g}")

fine = np.linspace(0, 4 * np.pi, 400)
six = np.linspace(0, 4 * np.pi, 6)
five = np.linspace(0, 4 * np.pi, 5)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
axes[0].plot(fine, np.sin(fine))
axes[0].set_title("400 samples: the true wave")
axes[1].plot(fine, np.sin(fine), color="lightgray")
axes[1].plot(six, np.sin(six), "o-")
axes[1].set_title("6 samples: wrong peaks")
axes[2].plot(fine, np.sin(fine), color="lightgray")
axes[2].plot(five, np.sin(five), "o-")
axes[2].set_title("5 samples: the wave vanishes")
for ax in axes:
    ax.set_xlabel("x")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("sin(x)")
fig.tight_layout()
fig.savefig("math1c_sampling.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `for n in [5, 6]:` repeats the experiment for 5 and 6 samples.
- `np.linspace(0, 4 * np.pi, n)`: `np.pi` is NumPy's stored value of $\pi$.
- `{np.sin(x):.3g}` prints with 3 **significant** digits (`g` format), switching to scientific notation for very small numbers.
- `fine = np.linspace(0, 4 * np.pi, 400)` is the dense grid for the true wave.
- `sharey=True` makes all three panels share one y-axis range, so heights can be compared directly.
- In the second and third panels, the true wave is drawn in light grey behind the sparse drawing, so you can see the error.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table sampling
```

```text
5 samples of sin(x) between 0 and 4*pi:
   x =  0.000   sin(x) = 0
   x =  3.142   sin(x) = 1.22e-16
   x =  6.283   sin(x) = -2.45e-16
   x =  9.425   sin(x) = 3.67e-16
   x = 12.566   sin(x) = -4.9e-16
6 samples of sin(x) between 0 and 4*pi:
   x =  0.000   sin(x) = 0
   x =  2.513   sin(x) = 0.588
   x =  5.027   sin(x) = -0.951
   x =  7.540   sin(x) = 0.951
   x = 10.053   sin(x) = -0.588
   x = 12.566   sin(x) = -4.9e-16
```

The 5-sample values are not printed as exactly 0. For example, `1.22e-16` is 0.000000000000000122. The computer stores $\pi$ with about 16 correct digits, so $\sin$ of the stored value is a tiny distance from zero. On a graph these values are indistinguishable from 0.

![Three panels: 400 samples draw two smooth sine waves; 6 samples draw a jagged zigzag with peaks too low and in the wrong places, over the grey true wave; 5 samples draw a flat line at zero over the grey true wave](figures/math1c_sampling.png)

**How to look at this figure.** Left panel: the true wave, two smooth humps up and two down between 0 and about 12.57 ($4\pi$). Middle panel: the blue zigzag joins 6 samples. Compare it with the grey wave behind it: the first blue peak is at height 0.588 instead of 1, at $x \approx 2.5$ instead of 1.57. The blue picture has the right number of ups and downs but wrong heights and positions. Right panel: all 5 samples sit on the x-axis, and the blue drawing is a flat line, although the true wave swings between −1 and 1.

**Common mistake.** Trusting a plot made with the default handful of points you typed in a list. **How to catch it:** double the number of samples and plot again. If the picture changes visibly, the first one was wrong. No visible change does not prove accuracy: different sample counts can miss the same wiggles, an effect called **aliasing**. Also vary the spacing or shift the sample positions. For a curve with a known bound on its bending, use the interpolation error bound from the Do block.

Now return to the [🔬 Do experiment](#do) if you have not run it yet: it turns this picture into a measured number.

**Check yourself.** You sample $\sin(x)$ from 0 to $4\pi$ with 9 points. Where do the samples land (in multiples of $\pi$), and which of the wave's features do they catch?

<details><summary>Worked solution — open after you try</summary>

Nine points have eight gaps, so the spacing is $4\pi/8 = \pi/2$. The samples land at 0, $\pi/2$, $\pi$, $3\pi/2$, $2\pi$, $5\pi/2$, $3\pi$, $7\pi/2$, $4\pi$. Their sine values are 0, 1, 0, −1, 0, 1, 0, −1, 0. They catch every peak, trough and zero, so the drawing has the right heights at the right places, but it is a zigzag of straight segments, not a smooth curve. Between samples it still misses: for this exact grid, `max_gap(9, 0.0)` in [graphing.py](../code/math/graphing.py) measures a largest gap of 0.2105, and the 🔬 Do experiment, which shifts the wave by a random amount, found gaps up to 0.29209 with 9 samples.

</details>

Next: [C.19 Scatter, line, bar and histogram: four questions](#c19).

<a id="c19"></a>
## C.19 Scatter, line, bar and histogram: four questions

> **Mental model:** Choose the chart by the question. Scatter: do two measured quantities move together? Line: how does one quantity change in order? Bar: how do named categories compare? Histogram: how are the values of one quantity spread out?

**Prerequisites.** C.3 and C.4.

**In plain words.**

| chart | data it needs | question it answers | matplotlib |
|---|---|---|---|
| **scatter** | pairs of two measured quantities, in no particular order | do they move together? | `ax.scatter(xs, ys)` |
| **line** | one quantity measured in order (time, step, size) | how does it change along the order? | `ax.plot(xs, ys)` |
| **bar** | one number per named category | which category is bigger? | `ax.bar(names, values)` |
| **histogram** | many values of one quantity | which values are common, which rare? | `ax.hist(values, bins=edges)` |

A histogram groups values into **bins**: intervals such as $[-1, 0)$. The square bracket means the left end is included, the round bracket that the right end is excluded. Matplotlib includes the right endpoint of the final bin, so that bin uses square brackets at both ends ([`Axes.hist`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.hist.html) [from docs]). The height of each bar is the **count** of values in that bin. Bars touch, because the bins cover the number line without gaps. In a bar chart the bars are separated, because the categories are separate names with no order between them.

Choosing wrongly misleads: a line through categories (cat → mat → sat) suggests an order that does not exist; a scatter plot of loss against step hides the time order a line makes visible.

**Say it aloud.**

- `ax.scatter(hours, score)`: "scatter score against hours". Say "y against x": score is vertical and hours horizontal.
- "The bin from minus one to zero, closed on the left, open on the right": it includes −1 and excludes 0.
- `counts[word] = counts.get(word, 0) + 1`: "the count for this word becomes its old count (zero if new) plus one".

**How to think.**

1. What question am I asking? Write it as one sentence.
2. Is there one quantity or two? Is there a natural order?
3. Are the categories names (bar) or ranges of a number (histogram)?
4. Pick the chart from the table; put the question in the title.

**By hand.** Two of the four charts start from counting.

Bar data: count each word in "the cat sat on the mat the end". Read left to right, adding one to a word's tally each time it appears: the 3, cat 1, sat 1, on 1, mat 1, end 1.

Histogram data: for 200 values, count how many fall in each bin $[-3, -2)$, $[-2, -1)$, …, $[2, 3]$. Only the final bin includes its right endpoint. By hand you would tick each value into its bin; the program does exactly that.

**In Python, line by line.** Save as `c19_chart_types.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sentence = "the cat sat on the mat the end"
counts = {}
for word in sentence.split():
    counts[word] = counts.get(word, 0) + 1
print("bar data (word counts):", counts)

values = np.random.default_rng(1).normal(0, 1, 200)
edges = [-3, -2, -1, 0, 1, 2, 3]
for left, right in zip(edges[:-1], edges[1:]):
    n = 0
    for v in values:
        if left <= v < right or (right == edges[-1] and v == right):
            n = n + 1
    closing = "]" if right == edges[-1] else ")"
    print(f"bin [{left:>2}, {right:>2}{closing}: {n}")
outside = 0
for v in values:
    if v < -3 or v > 3:
        outside = outside + 1
print("values outside [-3, 3]:", outside)

rng = np.random.default_rng(2)
hours = rng.uniform(0, 10, 30)
score = 50 + 4 * hours + rng.normal(0, 5, 30)
steps = np.arange(50)
fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
axes[0, 0].scatter(hours, score)
axes[0, 0].set(xlabel="hours studied", ylabel="test score",
               title="scatter: do two quantities move together?")
axes[0, 1].plot(steps, 0.5 + 2 * np.exp(-steps / 15))
axes[0, 1].set(xlabel="training step", ylabel="loss",
               title="line: how does one quantity change in order?")
axes[1, 0].bar(list(counts.keys()), list(counts.values()))
axes[1, 0].set(xlabel="word", ylabel="count", title="bar: how do named categories compare?")
axes[1, 1].hist(values, bins=edges, edgecolor="black")
axes[1, 1].set(xlabel="value", ylabel="how many values fall in the bin",
               title="histogram: how are the values spread?")
fig.suptitle("Four chart types, four questions (synthetic data)")
fig.tight_layout()
fig.savefig("math1c_chart_types.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `counts = {}` makes an empty **dictionary**: a collection that maps **keys** (here, words) to **values** (here, counts).
- `sentence.split()` splits the string at spaces into a list of words.
- `counts.get(word, 0)` looks up the word's current count, or 0 if the word is new. `counts[word] = ... + 1` stores the new count.
- `np.random.default_rng(1).normal(0, 1, 200)` makes 200 pseudo-random numbers from a **normal distribution** (the bell curve) with centre 0 and spread 1. The seed 1 makes them the same on every run. ([Math 4](00_math_foundations_4_probability_statistics_information.md) explains distributions; here they are just 200 numbers to count.)
- `for left, right in zip(edges[:-1], edges[1:]):` pairs neighbouring bin edges. `edges[:-1]` is a **slice**: all entries except the last; `edges[1:]` is all entries except the first. Zipping them gives (−3, −2), (−2, −1), …, (2, 3).
- `left <= v < right` tests membership in a half-open bin. The `or` also accepts the final right endpoint: `edges[-1]` means the last edge. `n = n + 1` adds one to the tally. `closing` selects `]` for the final bin and `)` for the others, so the printed intervals match the count.
- The `outside` loop counts values that fall in no bin, so none is silently lost.
- `rng.uniform(0, 10, 30)` makes 30 numbers spread evenly between 0 and 10 (hours), and `score = 50 + 4 * hours + rng.normal(0, 5, 30)` makes synthetic scores that rise with hours plus random scatter.
- `axes[0, 0]` picks the top-left panel of a 2-by-2 grid: row 0, column 0.
- `.set(xlabel=..., ylabel=..., title=...)` sets several properties in one call.
- `ax.bar(list(counts.keys()), list(counts.values()))` draws one bar per word. `ax.hist(values, bins=edges, edgecolor="black")` counts and draws the histogram itself.
- `fig.suptitle(...)` puts one title over the whole figure.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table chart_types
```

```text
bar data (word counts): {'the': 3, 'cat': 1, 'sat': 1, 'on': 1, 'mat': 1, 'end': 1}
bin [-3, -2): 5
bin [-2, -1): 29
bin [-1,  0): 66
bin [ 0,  1): 83
bin [ 1,  2): 13
bin [ 2,  3]: 4
values outside [-3, 3]: 0
```

The bin counts are 5, 29, 66, 83, 13, 4. A bell curve is symmetric, yet $[0, 1)$ holds 83 values and $[-1, 0)$ only 66. With only 200 random values a histogram is lumpy; 2000 values would look much more symmetric. The lumps are a property of this sample, not of the bell curve.

![Four panels with synthetic data: a scatter of test score against hours studied rising from lower left to upper right; a line of loss falling with training step; bars of word counts with 'the' at 3 and five other words at 1; a histogram of 200 values in six bins from -3 to 3](figures/math1c_chart_types.png)

**How to look at this figure.** Read each panel's title as its question. Top left (scatter): 30 separate dots, no line; the cloud rises to the right, so more hours go with higher scores, with scatter of several points around the trend. Top right (line): one connected curve in step order, falling fast and then levelling off. Bottom left (bar): six separated bars, one per word; "the" is three times as tall as the others; the left-to-right order is just first appearance and means nothing. Bottom right (histogram): touching bars over the number line from −3 to 3; most values lie between −1 and 1, few beyond ±2, and the two tallest bars are not equal (the lumpiness discussed above).

**Common mistake.** Drawing a histogram with `ax.bar` over category names, or a bar chart with touching bars, so a reader cannot tell numbers from names. **How to catch it:** ask "is the x-axis a number line?" If yes and you are counting values in ranges, it is a histogram. If the x-axis holds names, it is a bar chart.

**Check yourself.** Which chart would you choose for each? (a) The validation loss after every 100 training steps. (b) The number of parameters in five named models. (c) The lengths of 10,000 sentences in a dataset. (d) Learning rate against final loss for 20 separate runs.

<details><summary>Worked solution — open after you try</summary>

(a) Line: one quantity in step order. (b) Bar: one number per named category. (c) Histogram: how one quantity's values are spread. (d) Scatter: two quantities per run, and the runs have no order; a log x-axis would help, since learning rates usually span several factors of ten.

</details>

Next: [C.20 Reading a training-loss curve](#c20).

<a id="c20"></a>
## C.20 Reading a training-loss curve

> **Mental model:** A training-loss curve plots one number, the loss, after every training step. Read it in three layers: the overall trend (falling fast, then slowly), the noise (the jitter from step to step), and the late detail (which a log y-axis reveals). A running mean separates trend from noise, at the price of lagging behind.

**Prerequisites.** C.17 and C.19; the mean of a list of numbers ([Arithmetic 1A unit 22](00_math_foundations_1a_arithmetic.md#mean)).

**In plain words.** When a neural network trains, it repeatedly adjusts its numbers to reduce a **loss**: one number that measures how wrong its predictions are, where lower is better. Each adjustment is a **training step**. Logging the loss after every step and plotting loss against step gives a **training-loss curve**, the graph you will look at more than any other in this program ([Chapter 18 §18.10](18_optimization_deep_dive.md) reads real ones).

Three things to know before you look at one:

1. **Noise.** Each step sees a different small batch of examples, so the loss jitters up and down even when the model is improving. Do not read one step's value as the trend.
2. **Smoothing.** A **running mean** (also called a moving average) replaces each value by the mean of the last $k$ values, where $k$ is the **window**. With $k = 10$, the smoothed value at step 9 is the mean of steps 0 to 9, at step 10 the mean of steps 1 to 10, and so on. The first $k - 1$ steps have no full window and get no smoothed value. Smoothing removes much of the jitter, but because it averages the past, the smoothed curve **lags**: when the loss is falling, the running mean sits above the current raw value.
3. **Log y-axis.** Early losses are large and late ones small, so on a linear axis the late part looks flat. A log y-axis gives equal space to equal ratios (C.17) and makes the late, slow improvement visible.

The data in this unit are **synthetic**: computed from the formula $0.4 + 2e^{-s/25}$ (a fast fall from 2.4 toward a floor of 0.4) plus random noise with a fixed seed. Synthetic data let you check what you read against the known truth. Real curves are messier.

**Say it aloud.**

- "Loss against step": loss is on the vertical axis, step on the horizontal.
- "The running mean with window ten at step fifty is the average of the raw losses from step forty-one to step fifty."
- "The loss falls quickly for about fifty steps, then flattens near zero point four, with noise of a few hundredths."
- `loss[i - window + 1 : i + 1]`: "the slice of loss from i minus window plus one up to, but not including, i plus one": the last `window` values ending at position i.

**How to think.** For any loss curve:

1. Read the axes: what is the loss (training or validation, which units), and is y linear or log?
2. Describe the overall trend first: falling, flat, rising?
3. Estimate the noise: how far does the raw curve jitter around the smoothed one?
4. Find where the fall slows down (the "knee") and roughly where it levels off.
5. Look at the end: still falling, or flat? A log y-axis helps here.
6. Remember the lag: the smoothed curve is late, and its first point appears only after a full window.

**By hand.** A running mean with window 3 on five made-up values 9, 7, 8, 4, 5 (window 3 to keep the arithmetic short):

| position | raw | window | running mean |
|---|---|---|---|
| 0 | 9 | not full | — |
| 1 | 7 | not full | — |
| 2 | 8 | 9, 7, 8 | 24 / 3 = 8 |
| 3 | 4 | 7, 8, 4 | 19 / 3 ≈ 6.33 |
| 4 | 5 | 8, 4, 5 | 17 / 3 ≈ 5.67 |

At position 3 the raw value dropped to 4, but the running mean is 6.33: it is still remembering the higher values 7 and 8. That is the lag.

**In Python, line by line.** Save as `c20_loss_curve.py`.

```python
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)
steps = list(range(200))
loss = []
for s in steps:
    clean = 0.4 + 2.0 * math.exp(-s / 25)
    loss.append(clean + rng.normal(0, 0.06))

window = 10
smooth_steps = []
smooth = []
for i in range(window - 1, len(loss)):
    recent = loss[i - window + 1 : i + 1]
    smooth_steps.append(steps[i])
    smooth.append(sum(recent) / window)

print("step   raw loss   running mean (window 10)")
for i in [0, 1, 2, 9, 10, 50, 100, 199]:
    if i < window - 1:
        print(f"{i:>4}   {loss[i]:.4f}     (window not full yet)")
    else:
        print(f"{i:>4}   {loss[i]:.4f}     {smooth[i - window + 1]:.4f}")
print("lowest raw loss:", round(min(loss), 4), "at step", loss.index(min(loss)))
print("lowest running mean:", round(min(smooth), 4))

fig, (lin, log) = plt.subplots(1, 2, figsize=(10, 4))
for ax in (lin, log):
    ax.plot(steps, loss, color="tab:blue", alpha=0.4, linewidth=1, label="raw loss (noisy)")
    ax.plot(smooth_steps, smooth, color="tab:orange", linewidth=2, label="running mean, window 10")
    ax.set_xlabel("training step")
    ax.set_ylabel("loss (synthetic)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
lin.set_title("linear y-axis")
log.set_yscale("log")
log.set_title("log y-axis: the late, small changes become visible")
fig.tight_layout()
fig.savefig("math1c_loss_curve.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `rng = np.random.default_rng(0)` creates a random number generator with seed 0, so the noise is the same on every run.
- `clean = 0.4 + 2.0 * math.exp(-s / 25)`: `math.exp(t)` is $e^t$ (C.13). At $s = 0$ this is $0.4 + 2 = 2.4$; as s grows it approaches 0.4.
- `loss.append(clean + rng.normal(0, 0.06))` adds one random number from a bell curve with centre 0 and spread 0.06.
- `for i in range(window - 1, len(loss)):` starts at position 9, the first with a full window of 10.
- `recent = loss[i - window + 1 : i + 1]` takes the slice of the last 10 values ending at i. In a slice `a : b`, position a is included and b is excluded, just like `range`.
- `sum(recent) / window` is the mean of those 10 values.
- `smooth[i - window + 1]` finds the smoothed value for step i: the smoothed list starts at step 9, so step i is at position $i - 9$.
- `alpha=0.4, linewidth=1` makes the raw curve faint and thin, so the smoothed curve (thick, `linewidth=2`) stands out. Drawing the raw data faintly behind the smoothed line is honest: the reader still sees the noise.
- `log.set_yscale("log")` switches the right panel to a log y-axis.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table loss_curve
```

```text
step   raw loss   running mean (window 10)
   0   2.4075     (window not full yet)
   1   2.3137     (window not full yet)
   2   2.2847     (window not full yet)
   9   1.7194     2.0867
  10   1.7032     2.0162
  50   0.6921     0.7891
 100   0.4668     0.4383
 199   0.4359     0.3852
lowest raw loss: 0.2596 at step 159
lowest running mean: 0.3655
```

Read the table with the lag in mind. At step 9 the raw loss is 1.7194, but the running mean is 2.0867: the mean is dragged up by the earlier, higher values. Late in training (step 199) the two are close (0.4359 and 0.3852), because the loss barely changes within a window. The lowest raw loss, 0.2596 at step 159, is far below the true floor of 0.4: a single lucky step. Reporting it as "the model reached 0.26" would mistake noise for progress.

![Two panels of the same synthetic training loss over 200 steps: a faint noisy blue raw curve and a thick orange running mean; the left panel uses a linear y-axis, the right a log y-axis](figures/math1c_loss_curve.png)

**How to look at this figure.** Read the axis labels (training step across, synthetic loss up) and the legend. Left panel, linear y: the orange running mean starts at step 9 near 2.1, falls steeply until about step 50, and flattens near 0.4 after step 100. The faint blue raw curve jitters around it by a few hundredths. Right panel, log y: read the tick labels aloud: "two times ten to the zero" is 2, "ten to the zero" is 1, "six times ten to the minus one" is 0.6, "four times ten to the minus one" is 0.4, "three times ten to the minus one" is 0.3. The late part now takes up more room, and you can see that after step 100 the smoothed curve wanders between about 0.37 and 0.45 without a clear downward trend: the loss has reached its floor.

**Common mistake.** Smoothing so heavily that real events disappear, or not showing the raw data at all. A window of 100 on this curve would hide the whole fast fall. **How to catch it:** always draw the raw curve faintly behind the smoothed one, state the window size in the legend, and try two window sizes.

**Check yourself.** With window 4, compute the running mean of 10, 8, 9, 5, 4, 6 at every position where the window is full. Then say why the smoothed value at the last position is higher or lower than the raw value there.

<details><summary>Worked solution — open after you try</summary>

Full windows start at position 3. Position 3: $(10 + 8 + 9 + 5)/4 = 32/4 = 8$. Position 4: $(8 + 9 + 5 + 4)/4 = 26/4 = 6.5$. Position 5: $(9 + 5 + 4 + 6)/4 = 24/4 = 6$. At the last position the raw value is 6 and the smoothed value is also 6, by coincidence: the window contains a high value (9) and a low one (4) that balance. At position 4 the smoothed value 6.5 is above the raw 4, because the window still holds the older, higher values.

</details>

Next: [C.21 Activation curves: sigmoid, tanh and ReLU](#c21).

<a id="c21"></a>
## C.21 Activation curves: sigmoid, tanh and ReLU

> **Mental model:** An activation function is a fixed bend applied to a number inside a neural network. Sigmoid squashes any input into the range between 0 and 1. Tanh squashes into the range between −1 and 1. ReLU keeps positive inputs and replaces negative ones by 0.

**Prerequisites.** C.11, C.12 (asymptotes) and C.13 ($e^x$).

**In plain words.** Inside a neural network, each unit computes a weighted sum of numbers and then passes it through an **activation function**. Without that bend, stacking layers would only ever produce straight-line (affine) functions ([NN1A](00_nn_foundations_1a_prediction_and_update.md) and [Chapter 3](03_neural_networks_from_zero.md) explain why). Three common ones:

- **Sigmoid**: $\sigma(x) = \dfrac{1}{1 + e^{-x}}$. At $x = 0$: $1/(1 + 1) = 0.5$. For large positive x, $e^{-x}$ is nearly 0, so $\sigma(x)$ is nearly 1. For large negative x, $e^{-x}$ is huge, so $\sigma(x)$ is nearly 0. It never reaches 0 or 1: the lines $y = 0$ and $y = 1$ are horizontal asymptotes. Its output can be read as a probability. (The three formulas match PyTorch's [`Sigmoid`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Sigmoid.html), [`Tanh`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Tanh.html) and [`ReLU`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.ReLU.html) [from docs].)
- **Tanh** (hyperbolic tangent): an S-shape like sigmoid, but centred on 0 and squashing into the range between −1 and 1: $\tanh(0) = 0$, and $\tanh(-x) = -\tanh(x)$. (In fact $\tanh(x) = 2\sigma(2x) - 1$: a stretched and shifted sigmoid, as in C.14.)
- **ReLU** (rectified linear unit): $\mathrm{ReLU}(x) = \max(0, x)$. It is 0 for negative inputs and equal to the input for positive ones. Its graph has a corner at the origin, like $|x|$ in C.11. Its output has no upper limit.

**Say it aloud.**

- $\sigma(x) = 1/(1 + e^{-x})$: "sigma of x equals one over one plus e to the minus x".
- $\tanh(x)$: "tanch of x" or "tan-h of x".
- $\max(0, x)$: "the maximum of zero and x", "ReLU of x", "rel-you of x".
- "Sigmoid saturates for large inputs": "its output is almost flat near 1 (or 0), so changing the input barely changes the output".

**How to think.** For any activation curve:

1. What is its output at 0?
2. What is its range: which outputs are possible?
3. Where is it nearly flat (saturated), and where is it steep?
4. Is it symmetric about the origin?
5. Does it have a corner?

**By hand.** Use $e \approx 2.718$. At $x = 1$: $e^{-1} \approx 0.3679$, so $\sigma(1) \approx 1/1.3679 \approx 0.7311$. At $x = -1$: $e^{1} \approx 2.718$, so $\sigma(-1) \approx 1/3.718 \approx 0.2689$. Note $0.7311 + 0.2689 = 1$: in general $\sigma(-x) = 1 - \sigma(x)$. ReLU at −3, 0 and 3: 0, 0 and 3. **Predict:** sigmoid and tanh are S-shapes, sigmoid between 0 and 1 crossing the y-axis at $(0,0.5)$, tanh between −1 and 1 crossing at the origin $(0,0)$ and steeper there; ReLU is flat on the left and has slope 1 on the right. That branch appears at 45 degrees only when both axes use equal physical lengths per unit (C.16).

**In Python, line by line.** Save as `c21_activations.py`.

```python
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def relu(x):
    return max(0, x)


print("   x  sigmoid     tanh  relu")
for x in range(-3, 4):
    print(f"{x:>4}   {sigmoid(x):.4f}  {math.tanh(x):+.4f}  {relu(x):>4}")

xs = np.linspace(-4, 4, 161)
fig, ax = plt.subplots(figsize=(7, 5))
ax.axhline(0, color="black", linewidth=1)
ax.axvline(0, color="black", linewidth=1)
ax.plot(xs, 1 / (1 + np.exp(-xs)), label="sigmoid: between 0 and 1")
ax.plot(xs, np.tanh(xs), label="tanh: between -1 and 1")
ax.plot(xs, np.maximum(0, xs), label="ReLU: 0, then the input itself")
ax.axhline(1, color="gray", linestyle=":")
ax.axhline(-1, color="gray", linestyle=":")
ax.set_ylim(-1.5, 4)
ax.set_xlabel("input x")
ax.set_ylabel("output")
ax.set_title("Three activation functions")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
fig.savefig("math1c_activations.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `def sigmoid(x): return 1 / (1 + math.exp(-x))` writes the formula directly; `math.exp(-x)` is $e^{-x}$.
- `def relu(x): return max(0, x)`: Python's built-in `max` returns the larger of its arguments.
- `math.tanh(x)` is built in. `{math.tanh(x):+.4f}` always shows a sign.
- For the curves, the NumPy versions work on whole arrays: `1 / (1 + np.exp(-xs))`, `np.tanh(xs)` and `np.maximum(0, xs)`. Note `np.maximum` (entry by entry) versus Python's `max` (one largest value).
- The dotted lines at $y = 1$ and $y = -1$ mark the asymptotes of sigmoid (at 1) and tanh (at 1 and −1).

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table activations
```

```text
   x  sigmoid     tanh  relu
  -3   0.0474  -0.9951     0
  -2   0.1192  -0.9640     0
  -1   0.2689  -0.7616     0
   0   0.5000  +0.0000     0
   1   0.7311  +0.7616     1
   2   0.8808  +0.9640     2
   3   0.9526  +0.9951     3
```

The table shows the shapes numerically: sigmoid climbs from 0.0474 to 0.9526 and passes 0.5 at 0; tanh goes from −0.9951 to +0.9951 and is already ±0.7616 at ±1, so it is steeper at the origin; ReLU is 0 for every negative input. (`+0.0000` for tanh at 0 is printed with a forced plus sign.)

![Sigmoid (blue, from near 0 to near 1), tanh (orange, from near -1 to near 1) and ReLU (green, zero then a straight line rising) plotted for inputs from -4 to 4, with dotted lines at outputs 1 and -1](figures/math1c_activations.png)

**How to look at this figure.** Read the legend, then the axes (input across, output up). Follow the blue sigmoid from the left: just above 0, rising through $(0,0.5)$ on the y-axis, and flattening just below the dotted line at 1. Follow the orange tanh: just above the dotted line at −1, through the origin, flattening just below 1; it is steeper than sigmoid in the middle. Follow the green ReLU: flat along 0 for all negative inputs, then a straight line of slope 1 from the origin, leaving the top of the window at $x = 4$. Sigmoid and tanh are nearly flat beyond about ±3: they saturate.

**Common mistake.** Saying "sigmoid outputs 0 or 1". **How to catch it:** compute one value. $\sigma(3) \approx 0.9526$ (rounded to four decimals), not 1. Sigmoid approaches 0 and 1 but never reaches them; its outputs lie strictly between.

**Check yourself.** (a) Compute $\mathrm{ReLU}(-0.5)$, $\mathrm{ReLU}(2.5)$. (b) Given $\sigma(2) \approx 0.8808$ from the table (four decimals), what is $\sigma(-2)$ without computing $e^2$? (c) Which of the three functions can output −0.5?

<details><summary>Worked solution — open after you try</summary>

(a) $\max(0, -0.5) = 0$; $\max(0, 2.5) = 2.5$. (b) $\sigma(-2) = 1 - \sigma(2) \approx 1 - 0.8808 = 0.1192$, matching the table to four decimals. (c) Only tanh: its range is between −1 and 1. Sigmoid's outputs lie between 0 and 1, and ReLU's are 0 or more.

</details>

Next: [C.22 A loss-landscape slice with gradient-descent steps](#c22).

<a id="c22"></a>
## C.22 A loss-landscape slice with gradient-descent steps

> **Mental model:** Draw the loss as a curve over one adjustable number, w. Training is walking downhill on that curve: at each step, look at the slope where you stand, and move a little in the downhill direction. The steps get shorter as the slope flattens near the bottom.

**Prerequisites.** C.7 (slope), C.10 (parabolas), C.14 (shifts).

**In plain words.** A real network has millions of adjustable numbers, called **parameters** or **weights**. Take a toy with one weight, $w$, and the loss $L(w) = (w - 3)^2$. This is the parabola $w^2$ shifted right by 3 (C.14): its lowest point, the best weight, is $w = 3$ with loss 0. A graph of loss against one weight is a **loss-landscape slice**.

The slope of this curve at any $w$ is $2(w - 3)$. [Math 3A](00_math_foundations_3a_change_to_gradient.md) derives slopes of curves like this from rise over run on smaller and smaller intervals; here you can check it numerically with C.7's rise over run on a tiny interval, as the snippet does. The sign of the slope says which way is uphill: negative slope (left of 3) means the curve goes down to the right, so we should move right.

**Gradient descent** repeats one update:

$$w_{\text{new}} = w - \eta \cdot \text{slope}(w).$$

The Greek letter $\eta$ (eta) is the **learning rate**, a small positive number chosen by you. Subtracting slope times learning rate moves w against the slope: right when the slope is negative, left when it is positive. With $\eta = 0.25$ and our slope, the update becomes $w_{\text{new}} = w - 0.25 \times 2(w - 3) = w - 0.5(w - 3)$, so $w_{\text{new}} - 3 = 0.5 (w - 3)$: each step halves the distance to 3. (Math 3A B.12 shows what happens when the learning rate is too large: the steps overshoot and the loss can grow.)

**Say it aloud.**

- $L(w) = (w - 3)^2$: "L of w equals w minus three, all squared".
- $w_{\text{new}} = w - \eta \cdot \text{slope}(w)$: "new w equals w minus eta times the slope at w".
- "The learning rate is zero point two five."
- "Each step halves the distance to the minimum."

**How to think.**

1. Read the axes: parameter across, loss up.
2. Find the minimum: where the curve is lowest.
3. At the current point, is the slope negative (move right) or positive (move left)?
4. How big is the step? Learning rate times slope: steep means big steps, flat means small.
5. Do the steps approach the minimum, overshoot it, or jump around?

**By hand.** Start at $w = 0$ with $\eta = 0.25$.

| step | w | loss (w − 3)² | slope 2(w − 3) | update: w − 0.25 × slope |
|---|---|---|---|---|
| 0 | 0 | 9 | −6 | 0 − 0.25 × (−6) = 1.5 |
| 1 | 1.5 | 2.25 | −3 | 1.5 + 0.75 = 2.25 |
| 2 | 2.25 | 0.5625 | −1.5 | 2.25 + 0.375 = 2.625 |
| 3 | 2.625 | 0.140625 | −0.75 | 2.625 + 0.1875 = 2.8125 |
| 4 | 2.8125 | 0.03515625 | −0.375 | 2.8125 + 0.09375 = 2.90625 |
| 5 | 2.90625 | 0.0087890625 | −0.1875 | |

The distance to 3 halves each row: 3, 1.5, 0.75, 0.375, 0.1875, 0.09375. The loss is divided by 4 each row, because it is the distance squared. **Predict:** dots sliding down the left side of the parabola toward the bottom at $w = 3$, bunching up as they approach it, never passing it.

**In Python, line by line.** Save as `c22_descent.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def loss(w):
    return (w - 3) ** 2


def slope(w):
    return 2 * (w - 3)


h = 0.001
print("slope check at w = 0:", round((loss(0 + h) - loss(0)) / h, 6), "  formula 2*(w - 3) gives", slope(0))

w = 0.0
lr = 0.25
ws = []
print("step        w        loss     slope")
for step in range(6):
    ws.append(w)
    print(f"{step:>4}  {w:>7.5f}  {loss(w):>10.6f}  {slope(w):>8.4f}")
    w = w - lr * slope(w)

fine = np.linspace(-1, 6, 141)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fine, loss(fine), label="loss = (w - 3)**2")
ax.plot(ws, [loss(w) for w in ws], "o", color="tab:red", label="gradient-descent steps")
for i in range(len(ws) - 1):
    ax.annotate("", xy=(ws[i + 1], loss(ws[i + 1])), xytext=(ws[i], loss(ws[i])),
                arrowprops=dict(arrowstyle="->", color="tab:red"))
ax.axvline(3, color="gray", linestyle="--", label="minimum at w = 3")
ax.set_xlabel("w (the parameter)")
ax.set_ylabel("loss")
ax.set_title("Gradient descent on a loss slice, learning rate 0.25")
ax.legend(loc="upper center")
ax.grid(True, alpha=0.3)
fig.savefig("math1c_descent.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `loss(w)` and `slope(w)` are the two formulas.
- The slope check computes rise over run between $w = 0$ and $w = 0.001$: $(L(0.001) - L(0)) / 0.001$. It should be close to the formula's −6. `round(..., 6)` removes stored-decimal noise from the printout.
- `w = 0.0` and `lr = 0.25` set the start and the learning rate. (`lr` is the usual short name in code for $\eta$.)
- Inside the loop, `ws.append(w)` records the current weight **before** updating it, and `w = w - lr * slope(w)` is the gradient-descent update. The right-hand side is computed with the old w, then the name w is moved to the new value.
- `ax.plot(ws, [loss(w) for w in ws], "o", ...)` places a red dot on the curve at each recorded weight.
- `ax.annotate("", xy=..., xytext=..., arrowprops=dict(arrowstyle="->", ...))` draws an arrow from one step to the next with no text: `xytext` is the tail, `xy` the head.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table descent
```

```text
slope check at w = 0: -5.999   formula 2*(w - 3) gives -6
step        w        loss     slope
   0  0.00000    9.000000   -6.0000
   1  1.50000    2.250000   -3.0000
   2  2.25000    0.562500   -1.5000
   3  2.62500    0.140625   -0.7500
   4  2.81250    0.035156   -0.3750
   5  2.90625    0.008789   -0.1875
```

The rise-over-run check gives −5.999, close to the formula's −6. It is not exactly −6 because rise over run on an interval of width 0.001 measures the average slope across that interval, and the slope changes slightly across it. The table matches the hand calculation (the loss column is rounded to 6 decimals; 0.03515625 prints as 0.035156).

![The parabola loss = (w - 3) squared for w from -1 to 6, with red dots for six gradient-descent steps starting at (0, 9), red arrows between them, and a grey dashed line at the minimum w = 3](figures/math1c_descent.png)

**How to look at this figure.** Read the axes: the parameter w across, the loss up. Find the grey dashed line at $w = 3$: the bottom of the valley. Start at the first red dot, $(0, 9)$, high on the left wall. Follow the arrows: the first step is long (to $w = 1.5$, loss 2.25) because the slope there is steep; each later step is half as long, and the dots bunch up just left of the bottom. None crosses to the right side. Say it aloud: "Starting at w equals zero, gradient descent with learning rate zero point two five moves right, halving the distance to the minimum at three each step; after five steps w is two point nine and the loss is below zero point zero one."

**Common mistake.** Adding the slope instead of subtracting it: $w_{\text{new}} = w + \eta \cdot \text{slope}$. That walks uphill: from $w = 0$ it would go to $-1.5$, with loss 20.25. **How to catch it:** print the loss for the first few steps. If it rises, check the sign of the update.

**Check yourself.** Start at $w = 5$ with $\eta = 0.25$. Compute two steps. Which way do they move, and why?

<details><summary>Worked solution — open after you try</summary>

At $w = 5$: slope $= 2(5 - 3) = 4$, loss 4. Update: $5 - 0.25 \times 4 = 4$. At $w = 4$: slope $= 2$, loss 1. Update: $4 - 0.25 \times 2 = 3.5$ (loss 0.25). The steps move **left**, because the slope is positive (the curve rises to the right), and subtracting a positive amount decreases w. The distance to 3 halves again: 2, 1, 0.5.

</details>

Next: [C.23 A heatmap of a small matrix](#c23).

<a id="c23"></a>
## C.23 A heatmap of a small matrix

> **Mental model:** A heatmap draws a grid of numbers as a grid of coloured squares. The row tells you one thing, the column another, and the colour (decoded by the colour bar) tells you the number in that cell. Unlike the coordinate plane, row 0 is at the top.

**Prerequisites.** C.3 (axes and tick labels), C.19 (reading counts).

**In plain words.** A **matrix** is a rectangular grid of numbers arranged in **rows** (across) and **columns** (down). Its **shape** is (number of rows, number of columns). A cell is named by its row and column positions, **row first**: cell $[2, 1]$ is in row 2, column 1, counting from 0 as Python does. A **heatmap** shows each cell as a square whose colour encodes its value. A **colour bar** beside it is the key from colour to number, exactly as an axis is the key from position to number.

The matrix in this unit is **made up**, but it has the shape of the attention weights you will meet in [Chapter 6](06_attention_intuition.md): each row is a word "doing the looking", each column a word "being looked at", and each row's numbers add up to 1, like percentages of attention. The zeros above the diagonal mean that no word looks at words after it, the pattern of a language model reading left to right (the Transformer paper, §3.1 and §3.2.3, masks the decoder so that "the predictions for position i can depend only on the known outputs at positions less than i"; [paper text](../paper/README.md)). [Chapter 20](20_inside_a_trained_transformer.md) reads real attention heatmaps from GPT-2.

**Say it aloud.**

- "Weights has shape four by four": four rows, four columns.
- `weights[2, 1]`: "weights at row two, column one". Its value 0.6 reads: "when the model processes 'sat', it puts zero point six of its attention on 'cat'".
- "Row 'down' is spread out: zero point five on 'sat', zero point three on itself, the rest on 'cat' and 'the'."
- "Bright yellow means close to one; dark purple means close to zero", read from the colour bar.

**How to think.** When you read a heatmap:

1. Read the row labels and the column labels. What does a row mean? What does a column mean?
2. Read the colour bar: which colour is low, which is high, and what are the end values?
3. Pick one cell and say its meaning in a full sentence: "row X, column Y, value V means …".
4. Look for patterns: a bright diagonal, a dark triangle, one bright column.
5. Check any constraint the numbers should satisfy (here, each row sums to 1).

**By hand.** The matrix, rows top to bottom:

| row (looking) | the | cat | sat | down | row sum |
|---|---|---|---|---|---|
| the | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| cat | 0.30 | 0.70 | 0.00 | 0.00 | 1.00 |
| sat | 0.10 | 0.60 | 0.30 | 0.00 | 1.00 |
| down | 0.05 | 0.15 | 0.50 | 0.30 | 1.00 |

Check one row sum by hand: for "down", $0.05 + 0.15 + 0.50 + 0.30 = 1.00$. **Predict the picture:** a dark triangle in the upper right (all zeros), the brightest square at the top left (1.00), a fairly bright square at row "cat", column "cat" (0.70) and at row "sat", column "cat" (0.60).

**In Python, line by line.** Save as `c23_heatmap.py`.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

tokens = ["the", "cat", "sat", "down"]
weights = np.array([
    [1.00, 0.00, 0.00, 0.00],
    [0.30, 0.70, 0.00, 0.00],
    [0.10, 0.60, 0.30, 0.00],
    [0.05, 0.15, 0.50, 0.30],
])
print("shape (rows, columns):", weights.shape)
for i, token in enumerate(tokens):
    print(f"row {i} {token:>4}: {weights[i]}   row sum = {weights[i].sum():.2f}")
print("cell [2, 1] =", weights[2, 1], "-> row 'sat' puts", weights[2, 1], "of its weight on column 'cat'")

fig, ax = plt.subplots(figsize=(6, 5))
image = ax.imshow(weights, cmap="viridis", vmin=0, vmax=1)
colorbar = fig.colorbar(image, ax=ax)
colorbar.set_label("weight (0 = none, 1 = all)")
ax.set_xticks(range(len(tokens)), labels=tokens)
ax.set_yticks(range(len(tokens)), labels=tokens)
for i in range(len(tokens)):
    for j in range(len(tokens)):
        if weights[i, j] > 0.5:
            colour = "black"
        else:
            colour = "white"
        ax.text(j, i, f"{weights[i, j]:.2f}", ha="center", va="center", color=colour)
ax.set_xlabel("column: the word being looked at")
ax.set_ylabel("row: the word doing the looking")
ax.set_title("A 4 x 4 matrix as a heatmap (made-up weights)")
fig.savefig("math1c_heatmap.png", dpi=100, bbox_inches="tight")
plt.close(fig)
```

Line by line:

- `weights = np.array([[...], [...], ...])` builds a two-dimensional array from a list of rows. Each inner list is one row.
- `weights.shape` is `(4, 4)`: rows first, then columns.
- `for i, token in enumerate(tokens):` gives each row's position and word. `weights[i]` is the whole row i; `weights[i].sum()` adds its entries.
- `weights[2, 1]` picks one cell: row 2 ("sat"), column 1 ("cat").
- `image = ax.imshow(weights, cmap="viridis", vmin=0, vmax=1)` draws the heatmap. `imshow` means "image show": it treats the matrix as a picture with one coloured square per cell. `cmap` chooses the **colour map**, the scale from low to high colour; `"viridis"` runs from dark purple (low) to yellow (high) and stays readable in greyscale and for readers with the common forms of colour blindness ([`Axes.imshow`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.imshow.html) [from docs]; the colour-map design is Sources 9). `vmin=0, vmax=1` fixes the colour scale to the full range of possible weights, so the colours mean the same thing in every heatmap you draw this way.
- `colorbar = fig.colorbar(image, ax=ax)` adds the colour bar next to the axes, and `set_label` names what it measures.
- `ax.set_xticks(range(4), labels=tokens)` puts the words at the column positions 0 to 3; `set_yticks` does the same for rows.
- The double loop writes each value in its cell with `ax.text(j, i, ...)`. Note the order: the text position is (x, y) = (column j, row i), the reverse of the matrix index [i, j]. Dark cells get white text and bright cells black text, so the numbers stay readable.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/math/graphing.py table heatmap
```

```text
shape (rows, columns): (4, 4)
row 0  the: [1. 0. 0. 0.]   row sum = 1.00
row 1  cat: [0.3 0.7 0.  0. ]   row sum = 1.00
row 2  sat: [0.1 0.6 0.3 0. ]   row sum = 1.00
row 3 down: [0.05 0.15 0.5  0.3 ]   row sum = 1.00
cell [2, 1] = 0.6 -> row 'sat' puts 0.6 of its weight on column 'cat'
```

![A 4 by 4 heatmap with rows and columns labelled the, cat, sat, down; the upper-right triangle is dark purple (zeros), the top-left cell is yellow (1.00), and each cell shows its value; a colour bar on the right runs from 0 (dark purple) to 1 (yellow)](figures/math1c_heatmap.png)

**How to look at this figure.** Read the axis labels first: rows are the word doing the looking, columns the word being looked at. Read the colour bar: dark purple is 0, yellow is 1. Now the pattern: the upper-right triangle is uniformly dark (zeros: no word looks ahead). The top-left cell is yellow (1.00: "the" can only look at itself). Moving down the rows, the weight spreads out: row "down" has four non-zero cells, the largest 0.50 on "sat". Pick a cell and say it: row "sat", column "cat", value 0.60: "when processing 'sat', 60 % of the attention goes to 'cat'".

**Common mistake.** Reading a heatmap like a coordinate plane, with row 0 at the bottom. **How to catch it:** read the tick labels. In `imshow`, row 0 is at the **top** and rows count downward, like a table or a spreadsheet (the default `origin="upper"`). A second mistake is swapping row and column when describing a cell; always say "row first".

**Check yourself.** In the matrix above: (a) Which word does "cat" attend to most? (b) What is `weights[3, 0]`, and what does it mean in a sentence? (c) If a row summed to 1.2, what would you conclude?

<details><summary>Worked solution — open after you try</summary>

(a) Row "cat" is 0.30, 0.70, 0, 0: it attends most to itself, 0.70. (b) Row 3 is "down", column 0 is "the": the value is 0.05. "When processing 'down', 5 % of the attention goes to 'the'." (c) The numbers are not valid attention weights, which must sum to 1 in each row. Something upstream (the normalization step, Chapter 6) is broken, or the matrix means something else; check before interpreting it.

</details>

Next: [C.24 Before you share a graph: a checklist and the four pitfalls](#c24).

<a id="c24"></a>
## C.24 Before you share a graph: a checklist and the four pitfalls

> **Mental model:** A graph is a claim. Before anyone else sees it, check that a stranger could read every part of it without asking you, and that no plotting accident is pretending to be data.

**In plain words.** This unit collects what the lesson taught into one list to run through before you save a figure for anyone else, including your future self.

**The checklist.** Say each item aloud while looking at your figure.

1. **Title**: one line saying what the graph shows (C.3).
2. **Axis labels with units**: "training step", "loss (nats per token)", "accuracy (%)". An unlabelled axis forces guessing ([graphing primer, entry 1](00_primer_graphing.md)).
3. **Axis limits**: read them aloud. Is the y-axis zoomed? If so, does the caption say so (C.16)?
4. **Scale**: linear or log? On a log axis, read the ticks as values (C.17).
5. **Legend**: every line has a label, and the legend does not cover data (C.8).
6. **Points versus lines**: joined points claim values in between; are those claims true (C.4)?
7. **Samples**: enough points for the curve's wiggles? Refine and shift the sample grid; an unchanged picture alone does not prove accuracy (C.18).
8. **Undefined inputs**: no false lines across gaps or asymptotes (C.12), no silently dropped `nan` or zero values (C.11, C.17).
9. **Synthetic or measured**: say which, in the label or the title (C.16, C.20).
10. **Saved and closed**: `fig.savefig(name, dpi=100, bbox_inches="tight")`, then `plt.close(fig)`; open the PNG and look at it (C.3).

**The four pitfalls, with the real messages.**

| pitfall | what you see | where it was shown | fix |
|---|---|---|---|
| x and y lists of different lengths | `ValueError: x and y must have same first dimension, but have shapes (6,) and (5,)` | C.4 | print `len(xs)` and `len(ys)`; find the missing item |
| floor division where you meant division | no error; a wrong number (`rise // run = 2` instead of 2.5) | C.7 | use `/` for rates and slopes; `//` only for counting whole groups |
| a function plotted where it is undefined | an error (`math domain error`, `division by zero`), a warning plus `nan` or `inf`, or a false vertical line | C.11, C.12 | sample only inside the domain; split the plot at gaps |
| missing labels and units | no error at all | C.3, C.16 | `ax.set_xlabel`, `ax.set_ylabel`, `ax.set_title` on every axes |

Mismatched lengths and uncaught Python domain or division errors stop the program. C.11 and C.12 continue because their snippets catch those errors. Floor division, missing labels and NumPy's default warning cases can instead leave a misleading picture, which is why the checklist exists.

**Say it aloud.** Before sharing, describe the figure in two sentences without looking at your code: "This figure shows Y against X, on linear (or log) axes, from A to B. The main feature is …". If you cannot, the figure is not ready.

**How to think.** Ask: "If a stranger saw only this PNG, what would they misread first?" Fix that, then ask again.

**Check yourself.** A classmate shows you a plot titled "Results" with unlabelled axes, y from 0.48 to 0.52, and one smooth line through four points. Name four problems and the fix for each.

<details><summary>Worked solution — open after you try</summary>

(1) The title "Results" says nothing: state what is plotted, for example "Validation accuracy against learning rate". (2) The axes have no labels or units: add both. (3) The y range 0.48 to 0.52 is heavily zoomed, so small differences look large: either show a wider range or state the zoom and the actual change in numbers. (4) A smooth line through four points claims values between them that were never measured: draw markers, and join them with straight segments only if order matters, saying in the caption that the points are measurements. A fifth: four points from one run carry no measure of variation; say so, or repeat with several seeds ([graphing primer, rule 5](00_primer_graphing.md)).

</details>

<a id="act"></a>
## 📓 Act: the researcher's log

Finish the experiment from the [🔬 Do](#do) block, then write one entry in `work/day0/math_foundations_1c_graphing/log.md`, the log that `start.py` created. Use the [research log format](../code/research/research_log_template.md); this is the short Day 0 version:

```text
### Day 0: graphing 1C, how many samples a wave needs
Date (with timezone):
Question: how many equally spaced samples does sin(x) on [0, 4*pi] need before the drawing is within 0.01 everywhere, and how does the gap shrink?
Prediction (written before running): smallest count ____ ; per doubling the gap falls by ____
Setup: graphing.py experiment, default points 5 9 17 33 65 129; seeds 0-4; replicate seeds ____ ; outputs in work/day0/math_foundations_1c_graphing/experiment/ and replicate/
Result: first count with every seed below 0.01: ____ ; median gaps ____ ; factor per doubling ____ ; spread at 5 samples ____ (raw: experiment/results.csv)
Surprise:
Prediction score (hit = both parts right; near = one right; miss = neither): ____
Next (one change, for example a wigglier curve such as sin(3x), or a curve with a corner such as |x|):
Critique and my response:
```

**Score the prediction** against what you wrote before running, not against what you now believe. Keep a wrong prediction exactly as written; the pattern of your misses is the most useful record you will keep.

**Open questions** (one line each in your notes):

1. A curve with a corner, such as $|x|$ in C.11, has no bending everywhere except at one point. Does the gap still shrink by four per doubling? Replace both `np.sin` calls with `np.abs` in a copy of `max_gap` in your own code folder. Also put the corner between samples: use `phase=-1/3, start=0, stop=1` with 5, 9 and 17 samples. This tests $|x-1/3|$. With the original interval and non-negative phase, you would only test a straight branch. Include the corner in the check grid (for example, use `fine=3001`), and do not reuse the sine curve's bending bound for a corner. [Math 3A B.9](00_math_foundations_3a_change_to_gradient.md) explains why corners behave differently.
2. Real loss curves are noisy (C.20). When is the error from too few logged points smaller than the noise itself, so that logging more often adds nothing? [Chapter 18 §18.10](18_optimization_deep_dive.md) reads real curves.
3. On log-log axes, a straight line means a power law, like the gap falling as $h^2$ here. [The graphing primer's entry 8](00_primer_graphing.md) uses log-log axes for scaling, and [Chapter 49 §49.4](49_reproducing_papers.md) fits a relationship to real scaling measurements. What would make you distrust a fitted slope?

**Submit for critique.** Render the critique prompt with your entry and raw output, then paste it into Claude or Codex and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5, using the Day 0 variant of the TASK line from [critique_prompt.md](../code/research/critique_prompt.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: graphing 1C/,$p' work/day0/math_foundations_1c_graphing/log.md)" \
  ABSTRACT=none RESULTS=none RAW=work/day0/math_foundations_1c_graphing/experiment/results.csv \
  > work/day0/math_foundations_1c_graphing/critique_prompt.txt
```

Save the critique verbatim in `work/day0/math_foundations_1c_graphing/critique.md` with the model name and date, and add your three-line response: agree, disagree with evidence, next step ([MENTOR.md](../MENTOR.md)).

**Done when** this prints `ok`. It fails on a fresh clone and rejects a byte-for-byte copy of either author CSV. Use your own seeds for the replicate. These file and log checks do not validate the CSV contents or your reasoning:

```bash
D=work/day0/math_foundations_1c_graphing
test -s $D/experiment/results.csv && test -s $D/replicate/results.csv \
  && ! cmp -s $D/replicate/results.csv runs/math_graphing_20261208/reference/results.csv \
  && ! cmp -s $D/replicate/results.csv runs/math_graphing_20261208/reference/replicate_seeds11-15.csv \
  && test -s $D/code/math1c_heatmap.png && test -s $D/critique_prompt.txt \
  && sed -n '/^### Day 0: graphing 1C/,$p' $D/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

The check `test -s $D/code/math1c_heatmap.png` confirms only that a file with that name exists and is nonempty. It does not validate a PNG or prove that you typed or ran any earlier snippet. Open the heatmap and review your own scripts as well.

<a id="check"></a>
## ✅ Check yourself

1. How do you read the pair (−2, 5) aloud, and how do you plot it? *(“Negative two, five”, or “x equals negative two, y equals five”. From the origin go left 2, then up 5; the point is in quadrant II.)*
2. What makes a rule a function, and how does the vertical line idea test a graph? *(Each allowed input has exactly one output. A set of points is the graph of a function of x exactly when every vertical line meets it at most once.)*
3. What is the slope through (1, 2) and (5, 10), and what is the line's equation? *(Rise 8 over run 4 gives slope 2; b = 2 − 2 × 1 = 0; the line is y = 2x, through the origin.)*
4. Why does a vertical line have no slope? *(Its run is zero, and division by zero is undefined; it is also not the graph of any function of x.)*
5. Where are the roots and the vertex of y = (x − 1)(x − 5)? *(Roots at x = 1 and x = 5, where a factor is zero; the vertex is halfway, at x = 3, with y = (2)(−2) = −4.)*
6. Which way does y = f(x + 2) shift the graph of f? *(Left by 2: the inside x + 2 is zero at x = −2, where the old input 0 now happens.)*
7. Why does matplotlib draw a false vertical line on the graph of 1/x, and how do you remove it? *(plot joins neighbouring samples, including the last negative and first positive one; plot the two pieces separately or insert np.nan at the gap.)*
8. What do equal distances mean on a log axis, and what does an exponential look like there? *(Equal ratios; an exponential becomes a straight line.)*
9. Why did 5 samples of sin(x) from 0 to 4π draw a flat line? *(Every sample landed on a zero of sin: 0, π, 2π, 3π and 4π. The wave between them was never sampled.)*
10. Which chart answers “how are the values of one quantity spread out?” *(A histogram: it counts values in bins along a number line.)*
11. Why does a running mean lag behind a falling loss curve? *(It averages the last k values, which include older, higher losses.)*
12. In gradient descent on (w − 3)² with learning rate 0.25, why do the steps get shorter? *(The step is learning rate times slope, and the slope 2(w − 3) shrinks as w approaches 3; here each step halves the distance.)*
13. In an imshow heatmap, where is row 0, and what does cell [2, 1] mean? *(Row 0 is at the top. Cell [2, 1] is row 2, column 1, counting from 0: row first, then column.)*

## Sources

All URLs were opened on 2026-12-08. The Matplotlib pages describe release 3.11.2 and the NumPy pages release 2.5; the laptop runs Matplotlib 3.11.2 and NumPy 2.5.4. The Python pages describe 3.15; the laptop runs Python 3.13.5, and each cited rule was also run there. Unit numbers in brackets show where the lesson relies on a source.

**Primary sources**

1. *Backends*, Matplotlib documentation, <https://matplotlib.org/stable/users/explain/figure/backends.html>, and [`matplotlib.use`](https://matplotlib.org/stable/api/matplotlib_configuration_api.html): a backend displays figures or writes them to files; Agg makes a raster image; `use` "should be done before any figure is created"; a switch to a non-interactive backend is always possible (C.3).
2. [`matplotlib.pyplot.subplots`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html), Matplotlib documentation: one call returns the figure and one Axes or an array of Axes; extra keywords such as `figsize` pass to `pyplot.figure` (C.3, C.4, C.7, C.16).
3. [`matplotlib.axes.Axes.plot`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html), Matplotlib documentation: format strings (`"o"`, `"s"`, `"D"`, `"-"`, `"--"`, `":"`) and the `label` keyword (C.3, C.4, C.8).
4. [`matplotlib.figure.Figure.savefig`](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html), Matplotlib documentation: `dpi`, `bbox_inches="tight"`, format taken from the file extension (C.3, C.24).
5. *Customizing Matplotlib with style sheets and rcParams*, Matplotlib documentation, <https://matplotlib.org/stable/users/explain/customizing.html>: the defaults `figure.dpi: 100`, `figure.max_open_warning: 20`, `image.origin: upper`, `image.cmap: viridis`, `axes.grid: False` and the four spines shown (C.3, C.23).
6. *Quick start guide*, section "Parts of a Figure", Matplotlib documentation, <https://matplotlib.org/stable/users/explain/quick_start.html>: Figure, Axes and Axis, and the warning not to confuse Axes with Axis (C.3).
7. [`matplotlib.axes.Axes.annotate`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.annotate.html) and the [*Transformations tutorial*](https://matplotlib.org/stable/users/explain/artists/transforms_tutorial.html), Matplotlib documentation: `xy`, `xytext`, `textcoords="offset points"`, `arrowprops`; a typographic point is 1/72 inch (C.3, C.22).
8. [`matplotlib.axes.Axes.imshow`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.imshow.html), Matplotlib documentation: `origin="upper"` puts index [0, 0] in the upper left corner; pixel centres are at integer coordinates; `cmap`, `vmin`, `vmax` (C.23).
9. Stéfan van der Walt and Nathaniel Smith, the design page for the viridis colour map, <https://bids.github.io/colormap/>, with [*Choosing Colormaps in Matplotlib*](https://matplotlib.org/stable/users/explain/colors/colormaps.html), Matplotlib documentation: perceptually uniform, also when converted to black and white, and "relatively friendly to common forms of colorblindness" (C.23).
10. [`matplotlib.scale.LogScale`](https://matplotlib.org/stable/api/scale_api.html) and [`matplotlib.ticker.LogFormatter`](https://matplotlib.org/stable/api/ticker_api.html), Matplotlib documentation: non-positive values are masked or clipped to a very small positive number; `minor_thresholds` decides when minor ticks get labels (C.17, C.20).
11. *Plotting masked and NaN values*, Matplotlib gallery, <https://matplotlib.org/stable/gallery/lines_bars_and_markers/masked_demo.html>: a line is broken where a value is NaN (C.11, C.12).
12. [`Axes.set_aspect`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_aspect.html) and [`Axes.set_box_aspect`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_box_aspect.html), Matplotlib documentation: `"equal"` gives the same scaling for x and y; the box aspect is the ratio of height to width (C.5, C.13, C.16).
13. [`Axes.axhline`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.axhline.html), [`Axes.legend`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.legend.html) and [`Axes.hist`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.hist.html), Matplotlib documentation: a line across the whole Axes; legend entries taken from `label`; a sequence of `bins` gives the bin edges (C.3, C.8, C.19).
14. [`numpy.linspace`](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html) and [`numpy.arange`](https://numpy.org/doc/stable/reference/generated/numpy.arange.html), NumPy documentation: `linspace` includes `stop` by default; `arange` covers the half-open interval, its length is `ceil((stop - start)/step)`, and `linspace` is preferred for a non-integer step (C.5, C.6).
15. [*Universal functions (ufunc) basics*](https://numpy.org/doc/stable/user/basics.ufuncs.html), [`numpy.sqrt`](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html) and [`numpy.maximum`](https://numpy.org/doc/stable/reference/generated/numpy.maximum.html), NumPy documentation: element-by-element operation; `nan` for negative real inputs; element-wise maximum (C.6, C.11, C.21).
16. [`numpy.seterr`](https://numpy.org/doc/stable/reference/generated/numpy.seterr.html) and [*Miscellaneous: IEEE 754 floating point special values*](https://numpy.org/doc/stable/user/misc.html), NumPy documentation: `nan` and `inf`; division by zero gives an infinite result and an invalid operation a NaN, as IEEE 754 defines; `warn` prints a `RuntimeWarning` (C.11, C.12, C.13).
17. [*Random Generator*](https://numpy.org/doc/stable/reference/random/generator.html), NumPy documentation: `default_rng(seed)` and `Generator.normal`; the same seed gives the same numbers (the Do block, C.19, C.20).
18. The Python documentation, Python Software Foundation: [*Built-in Types*](https://docs.python.org/3/library/stdtypes.html) (`range`, sequence repetition `s * n`, `append`; C.4, C.6); [*Expressions*](https://docs.python.org/3/reference/expressions.html) (division of integers yields a float, the power operator with a negative exponent, list comprehensions; C.6, C.7, C.13); [`math`](https://docs.python.org/3/library/math.html) (`sqrt`, `log2`, `exp`, `tanh`, `ValueError` for invalid operations; C.11, C.13, C.21); [*Format Specification Mini-Language*](https://docs.python.org/3/library/string.html) (`+`, `>`, `f`, `g`; C.9, C.18, C.21); [*Built-in Functions*](https://docs.python.org/3/library/functions.html) (`max`, `len`; C.4, C.21); [*Floating-Point Arithmetic: Issues and Limitations*](https://docs.python.org/3/tutorial/floatingpoint.html) (stored decimals are binary fractions, IEEE 754 binary64; C.6, C.12).
19. PyTorch documentation, [`torch.nn.Sigmoid`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Sigmoid.html), [`torch.nn.Tanh`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Tanh.html) and [`torch.nn.ReLU`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.ReLU.html): the three activation formulas (C.21).
20. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin, *Attention Is All You Need*, NIPS 2017, arXiv:1706.03762v7; read in the local copy [paper/attention_is_all_you_need.txt](../paper/README.md): §3.2.1 (a softmax gives the attention weights), §3.1 and §3.2.3 (the decoder mask), equation 2 (`max(0, …)` in the feed-forward layer) (C.21, C.23).
21. Mary Domski, *Descartes' Mathematics*, Stanford Encyclopedia of Philosophy (first published 2011, revised 2025), <https://plato.stanford.edu/entries/descartes-mathematics/>: *La Géométrie* (1637) connects a curve with its algebraic equation. The entry also records that Descartes himself used oblique coordinates, not today's two perpendicular axes (C.2).
22. Jay Abramson, *College Algebra 2e* (OpenStax, 2021), section 2.1, <https://openstax.org/books/college-algebra-2e/pages/2-1-the-rectangular-coordinate-systems-and-graphs>: the Cartesian coordinate system and its link to Descartes, ordered pairs, quadrants numbered counterclockwise, x- and y-intercepts (C.2, C.8, C.9).
23. Praveen Chandrashekar, *Notes on Numerical Analysis*, section 7.9 "Piecewise polynomial interpolation", <https://cpraveen.github.io/numa/ppinterp>: the error of piecewise linear interpolation is at most $(h^2/8)\max|f''|$ (the Do block, C.18).
24. Eric W. Weisstein, "Affine Function", *MathWorld*, <https://mathworld.wolfram.com/AffineFunction.html>: an affine function is a linear part plus a constant term (C.8).

**Secondary sources to expand with**

- Claus O. Wilke, *Fundamentals of Data Visualization* (O'Reilly Media), free online at <https://clauswilke.com/dataviz/>: coordinate systems and nonlinear axes (chapter 3), amounts and distributions (chapters 6 to 9), logarithmic axes (section 17.2). It deepens C.16, C.17 and C.19.
- Nicolas P. Rougier, Michael Droettboom and Philip E. Bourne, "Ten Simple Rules for Better Figures", *PLOS Computational Biology* 10(9): e1003833 (2014), <https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003833>: a short checklist to set beside C.24, with matplotlib examples.
- Edward R. Tufte, *The Visual Display of Quantitative Information*, 2nd ed. (Graphics Press, 2001): the classic text on honest scales and on removing ink that carries no data (C.16, C.24). The edition details were confirmed in library and bookseller records; no page of the book was opened.
- Jake VanderPlas, *Python Data Science Handbook*, online edition at <https://jakevdp.github.io/PythonDataScienceHandbook/>: chapter 2 "Introduction to NumPy" and chapter 4 "Visualization with Matplotlib" give more practice with arrays and with every chart type in C.19.
- Jay Abramson, *College Algebra 2e* (OpenStax, 2021; primary source 22), the chapters after 2.1: more exercises on lines, functions, quadratics, exponentials and logarithms (C.5 to C.15).

**Unverified claims**

- "In school this is called a linear function" (C.8): source 24 supports the affine form only. No source was opened for the school usage.
- Descartes and the modern axes (C.2): the plane carries his name, but source 21 shows that his own coordinates were oblique. The lesson claims the name only.
- NumPy's default of a warning, not an error, for `np.sqrt(-1)`, `1 / 0` and `np.log2(0)` on arrays (C.11 to C.13): the lesson's own runs show it, and source 16 defines the `warn` treatment, but the page opened does not list the default settings.
- The time estimate in the header is labelled (unverified estimate) in place.

Next: [Math 3A: From a change to a gradient →](00_math_foundations_3a_change_to_gradient.md), which turns C.7's slope into a derivative and C.22's descent into a gradient step. Or return to [Math 1, Chapter C](00_math_foundations_1_numbers_algebra_functions.md#functions) for the compact, formal treatment of functions, composition, polynomials, exponentials and logarithms.
