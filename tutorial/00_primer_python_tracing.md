# Day 0 primer: Read, trace and debug a Python program, one line at a time

> **Level:** 101. Assumes you can open a terminal, change into this repository and run one command. No programming experience is assumed.
> **Goal:** Work out exactly what a short Python program prints, without running it. Do it by keeping a hand-written trace table: one row per line that runs, with the names, their values and the output. Then read a traceback and find a bug with `print`, `assert` and the debugger.
> **Code:** [trace_steps.py](../code/day0/trace_steps.py) (every example, plus a machine tracer) and [tests](../code/day0/test_trace_steps.py). · notebook: [notebooks/nb00p_python_tracing.ipynb](../notebooks/nb00p_python_tracing.ipynb)
> **Time:** Several short sittings (my estimate: 6 to 8 hours in total). Stop after any section whose Check yourself you cannot answer, and repeat it the next day.

This primer is the slow bridge into Python. The [Python primer](00_primer_python.md) shows twenty everyday features in ninety minutes. The [environment primer](00_primer_python_uv.md) shows where Python and its packages come from. Both assume you can already look at ten lines and say what they print. This primer teaches that skill on its own, one idea at a time. After it, the [Python primer](00_primer_python.md), [Chapter 4 §4.3](04_coding_from_zero.md) and the bridge [Python execution to PyTorch model calls](00_cs_foundations_python_model_calls.md) read as practice, not as a wall.

The central skill is **tracing**. To trace a program means to follow it the way Python does: one line at a time, in the order the lines run, writing down what each line changes. You say each line aloud before you run it. You write the result in a table. Then you run the program and compare. A mismatch is not a failure. A mismatch shows you exactly which idea to repair.

## How to use this primer

**Where you work.** Run every command from the repository root, `/home/learner/Research/file.transformer`. **[run here]** means the command ran on the laptop (the x86 workstation) and the output under it is the real output, pasted unchanged. Everything here runs on the CPU in under a second. Nothing needs the internet or a GPU.

**Your folder.** Your own files go in `work/day0/primer_python_tracing/`. Create it once:

**[run here]**

```bash
mkdir -p work/day0/primer_python_tracing/code
```

**The examples.** Every Python example in this primer is a named **item** in [trace_steps.py](../code/day0/trace_steps.py). The script can do four things with an item:

| Command ending | What it prints |
|---|---|
| `--item NAME --show` | The item's source, with every line numbered. Use this view to trace by hand. |
| `--item NAME` | Everything the item prints when it runs, exactly as `python name.py` prints it. |
| `--item NAME --trace` | A **machine trace table**: every line that ran, what it changed, and what it printed. |
| `--item NAME --compare FILE` | Your written prediction compared with the real output, line by line. |

`--list` prints every item name and the file name to save it under. Each item runs in a fresh, empty namespace, as if it were its own file.

**Two ways to run an example.** Way one: type the example into your editor, save it as the file name `--list` gives (for example `work/day0/primer_python_tracing/code/names.py`), and run `.venv/bin/python work/day0/primer_python_tracing/code/names.py`. Way two: run the script's item. Both print the same text. The tests in [test_trace_steps.py](../code/day0/test_trace_steps.py) check that, for every item, by running the saved file with the real interpreter. Type the examples yourself at least once. Typing forces you to read every character.

**The routine for every example.** Read it. Say each line aloud. Fill in a trace table on paper. Write your predicted output. Only then run it. This order is the whole method. Running first and explaining afterwards trains a different, weaker skill.

**The parts of every section.** Each idea gets the same seven parts, in the same order:

1. **In plain words**: the idea, before any symbol.
2. **Say it aloud**: the exact sentence to speak for the notation and the Python.
3. **How to think**: the questions to ask yourself, in order.
4. **Worked by hand**: a small example with every step written.
5. **Python, line by line**: an item whose output you work out first, then run.
6. **Common mistake**: the usual wrong reading and how to catch it.
7. **Check yourself**: a question with a worked solution, hidden until you try.

## 🔬 Do: predict, then let the machine check you

**Question.** Does keeping a trace table make your predictions of a program's output more exact? This is a **pre-test and post-test** design: you measure the same thing before and after one change, here the change is this primer.

**Hypothesis.** After working through the primer and writing a trace table, you will predict more output lines exactly than you do now, reading cold.

**Prediction: ____** Write it in your log before continuing: how many of the output lines of the four programs below you expect to get exactly right now (cold), and how many after the primer.

**Design.** The variable is your method: reading cold now versus a full trace table after the primer. Held fixed: the same four programs, the same rule for a match (the whole printed line, character for character), and no running before predicting. The four programs are items `mutable-default`, `aliasing`, `class-counter` and `bigrams`. They come from late in the primer on purpose. Print only their source now; do not run them:

**[run here]**

```bash
for item in mutable-default aliasing class-counter bigrams; do
  OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item $item --show
done
```

Write your cold prediction for each program in your editor, one printed line per line of text, in `work/day0/primer_python_tracing/before_<item>.txt` (for example `before_aliasing.txt`). After you finish T.21, write a trace table for each program on paper and save a fresh prediction as `after_<item>.txt`. Then let the script compare:

```bash
for item in mutable-default aliasing class-counter bigrams; do
  for when in before after; do
    printf '%s %s: ' "$item" "$when"
    OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item $item \
      --compare work/day0/primer_python_tracing/${when}_$item.txt | tail -n 1
  done
done | tee work/day0/primer_python_tracing/compare.txt
```

**Metric.** Agreement: the number of matching line positions, out of the number of positions in the longer of the actual output and your prediction (the last line of `--compare`, `agreement: k of n lines`). A position matches only if both lines exist and their complete text agrees. Extra predicted lines are errors; `(nothing)` labels a missing line in the report, but cannot earn a match for it. Add the four numerators and the four denominators separately for one before score and one after score. Keep each reported denominator: extra predictions can make the before and after denominators differ.

**Variance source.** The programs are deterministic, so running them again gives the same output; no seeds are involved. The spread comes from you and from the programs. Report the range of agreement across the four programs, before and after. Four programs and one reader cannot support a general claim about tracing; they describe your skill on these programs today.

**What would change your mind.** If your after score is not higher than your before score, the hypothesis is wrong for you on these programs. Then look at which lines you still missed and reread the section that teaches that idea. If your before score is already perfect, the experiment cannot show an improvement; choose harder programs, such as the exercise solutions in T.21.

**What this does not show.** It does not separate the trace table from simply having read the primer. A cleaner design would give two similar programs, one traced and one read cold, after the primer.

**Compare with the author's reference only after you have your own numbers.** There is no author's prediction to copy: the program outputs appear in the sections below, and your agreement score is yours alone. Record the result in the 📓 Act block at the end.

## T.1 The interpreter reads one statement, does it, and moves on

**In plain words.** A **program** is a text file of instructions. Each instruction is a **statement**. Python is the **interpreter**: a program that reads your file and carries out its statements. Python first checks the grammar of the whole file. A grammar mistake anywhere stops it with a `SyntaxError` before line 1 runs ([SyntaxError](https://docs.python.org/3.13/library/exceptions.html#SyntaxError) [from docs]; checked on this laptop in syntax_error_first.txt (local/historical artifact omitted)). Then it starts at the top. It reads one statement, does it completely, then moves to the next one. While it runs, it never looks ahead to see what is coming. It does not remember a statement once it has moved past it, except through the values the statement left behind. The file name usually ends in `.py`. The command `.venv/bin/python name.py` tells this repository's interpreter to run the file `name.py`.

> **Mental model:** Python is a careful reader with a finger on one line at a time. The finger starts at line 1. Each line gets done, completely, before the finger moves.

**Say it aloud.** For `print("first")` say: "call print with the text first." For `x = 2` say: "x is now bound to 2." For a whole program say: "line 1 runs, then line 2, then line 3", and do not skip ahead.

**How to think.**

1. Where is the finger now? Which line number?
2. What does this one line do, by itself?
3. What did it leave behind: a new name, a changed value, printed text?
4. Which line runs next? For now the answer is always the next line down. Later sections add statements that jump.

**Worked by hand.** Take this five-line program. Number its lines first; line numbers are not part of Python, they are how you point at a line.

```text
1 | print("first")
2 | x = 2
3 | print("second", x)
4 | x = x + 1
5 | print("third", x)
```

Line 1: print shows the text `first`. Line 2: the name `x` is now bound to the value 2. Line 3: print shows `second`, a space, then the value of `x`, which is 2. So it shows `second 2`. Line 4: work out the right side first. `x + 1` is 2 plus 1, which is 3. Then `x` is bound to 3. Line 5: print shows `third 3`. A comma between items in `print(...)` prints them with one space between.

**Python, line by line.** Item `statements`. Predict all three printed lines before you run it.

```python
print("first")
x = 2
print("second", x)
x = x + 1
print("third", x)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item statements
```

```text
first
second 2
third 3
```

Each output line came from one `print` line, in file order. Line 2 and line 4 print nothing. They only bind a name.

To see the line numbers that the rest of this primer uses, ask the script for the numbered source:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item statements --show
```

```text
1 | print("first")
2 | x = 2
3 | print("second", x)
4 | x = x + 1
5 | print("third", x)
```

**Common mistake.** Reading the program as a set of facts that are all true at once, as in mathematics. In mathematics, $x = 2$ and $x = x + 1$ together are a contradiction. In Python they are two steps at two different times. Catch it by asking "at which line?" every time you name a value.

**Check yourself.** Swap lines 3 and 4 in your head. What does the program print now?

<details><summary>Worked solution</summary>

After the swap the program runs `print("first")`, `x = 2`, `x = x + 1`, `print("second", x)`, `print("third", x)`, in that order. It prints `first`, then `second 3`, then `third 3`. The second line changed because `x` was already 3 when it ran.

</details>

## T.2 Values and their types

**In plain words.** A **value** is one piece of data: the number 7, the text `"hi"`, the answer True. Every value has a **type**. The type says what kind of value it is and which operations make sense on it. Five types appear everywhere:

| Type | Read it as | Examples | Used for |
|---|---|---|---|
| `int` | integer | `7`, `0`, `-3` | Whole numbers, counts, positions |
| `float` | floating-point number | `7.0`, `0.5`, `-2.25` | Numbers with a fractional part, stored approximately |
| `str` | string | `"7"`, `"hi"`, `""` | Text: a sequence of characters between quotes |
| `bool` | Boolean | `True`, `False` | The answer to a yes-or-no question |
| `NoneType` | none | `None` | "No value here" |

The built-in function `type(v)` gives the type of the value `v`. A **function** is a named piece of work you can ask Python to do; T.14 defines it fully. **Calling** a function means writing its name followed by parentheses with its inputs inside, as in `type(7)`.

**Say it aloud.** `7` is "the integer seven". `7.0` is "the float seven point zero". `"7"` is "the string containing the character seven". `True` is "the Boolean true". `None` is "None, the value that means no value". `type(7)` is "call type on seven" and its answer `<class 'int'>` is read "the int type". (Python says "class" for a type; T.19 explains the word.)

**How to think.**

1. Are there quotes? Then it is a string, even if it looks like a number.
2. Is there a decimal point (or an `e`, as in `1e3`)? Then it is a float.
3. Is it exactly `True` or `False`, with a capital letter? Then it is a bool.
4. Is it exactly `None`? Then it is `NoneType`.
5. Otherwise a plain whole number like `7` or `-3` is an int.

**Worked by hand.** `7` has no quotes and no point: int. `7.0` has a point: float. `"7"` has quotes: str. `True`: bool. `None`: NoneType. Now compare values. `7 == 7.0` asks "is the integer seven equal to the float seven point zero?" They name the same number, so Python answers `True`. `"7" == 7` asks whether a piece of text equals a number. Text never equals a number in Python, so the answer is `False` ([Comparisons](https://docs.python.org/3.13/library/stdtypes.html#comparisons) [from docs]).

**Python, line by line.** Item `value-types`. Predict each of the six lines.

```python
print(type(7))
print(type(7.0))
print(type("7"))
print(type(True))
print(type(None))
print(7 == 7.0, "7" == 7)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item value-types
```

```text
<class 'int'>
<class 'float'>
<class 'str'>
<class 'bool'>
<class 'NoneType'>
True False
```

**Common mistake.** Treating `"7"` as the number 7. A program that reads text from a file or a keyboard gets strings. `"7" + "1"` joins text and gives `"71"`; `7 + 1` gives 8. Catch it with `type(...)` whenever a number behaves strangely.

**Check yourself.** What is the type of each: `-0.5`, `"False"`, `False`, `100`?

<details><summary>Worked solution</summary>

`-0.5` has a decimal point: float. `"False"` has quotes: str, a five-character string, not a Boolean. `False`: bool. `100`: int. You can confirm each with `print(type(...))`.

</details>

## T.3 Names are bound to values

**In plain words.** A **name** (also called a variable) is a label that Python attaches to a value so you can use the value later. The statement `x = 3` is an **assignment**. It does two things, in this order. First it works out the value on the right side. Then it attaches the name on the left to that value. We say the name is **bound** to the value ([Assignment statements](https://docs.python.org/3.13/reference/simple_stmts.html#assignment-statements) [from docs]). Assigning to the same name again **rebinds** it: the label moves to the new value. The old value is not changed by that.

> **Mental model:** A name is a sticky label with an arrow. `x = 3` writes the label `x` and draws an arrow from it to the value 3. `x = 10` moves the arrow. Nothing else that pointed at 3 moves with it.

**Say it aloud.** Read `x = 3` as "x is now bound to 3". Never read it as "x equals 3". The word "equals" belongs to `==`, which asks a question. Read `y = x` as "y is now bound to the value x is bound to, which is 3". Read `x == 10` as "is x equal to 10?" and expect an answer, True or False.

**`=` versus `==`.** One `=` is assignment: a command that binds a name and produces no answer. Two `==` is comparison: a question that produces True or False and binds nothing. `x = 10` changes `x`. `x == 10` leaves `x` alone.

**How to think.**

1. Is the symbol `=` or `==`?
2. For `=`: work out the right side completely, using the values bound right now.
3. Then move the left name's arrow to that value.
4. For `==`: work out both sides and answer the question with True or False. No name moves.

**Worked by hand.** Line 1, `x = 3`: x is now bound to 3. Line 2, `y = x`: the right side is the value of x, which is 3, so y is now bound to 3. Line 3, `x = 10`: x is now bound to 10. Does y change? No. Line 2 bound y to the value 3, not to "whatever x is later". Line 4 prints `10 3`. Line 5 asks "is x equal to 10?": True. Line 6 asks "is y equal to 10?": y is 3, so False.

**Python, line by line.** Item `names`. Predict the three printed lines.

```python
x = 3
y = x
x = 10
print(x, y)
print(x == 10)
print(y == 10)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item names
```

```text
10 3
True
False
```

**Common mistake.** Expecting `y` to follow `x` after `y = x`, as a spreadsheet formula would. Assignment copies the arrow's current target, once. Catch it by writing the value, not the name, in your notes: write "y → 3", not "y → x".

**Check yourself.** After `a = 5`, `b = a + 1`, `a = b * 2`, what are a and b?

<details><summary>Worked solution</summary>

`a = 5`: a is now bound to 5. `b = a + 1`: the right side is 5 + 1 = 6, so b is now bound to 6. `a = b * 2`: the right side is 6 × 2 = 12, so a is now bound to 12. Final values: a is 12, b is 6.

</details>

## T.4 The trace table

**In plain words.** A **trace table** is a written record of a program run. It has one row for every line that runs, in the order it runs. The row says which line ran, what you say aloud for it, which names changed and to what, and what it printed. From this section on, every example gets a trace table. Fill yours in on paper before you look at the one in the text.

The columns are:

| Column | What you write |
|---|---|
| Line | The line number that runs. If the same line runs again, it gets a new row. |
| What I say aloud | The sentence you speak for this line, with the actual values put in. |
| Names → values | Only the names this line binds or changes, each as `name → new value`. Names you do not write keep the value from the row above. |
| Output | The exact text this line prints, if any. |

> **Mental model:** The table is the program's diary. Each row is one moment. To know a name's value at any moment, read up the Names column to the most recent row that mentions it.

**Say it aloud.** For a row, say three things: "line 3 runs", "total is now bound to 12", "nothing is printed". Speaking the values, not the names, is what catches errors.

**How to think.**

1. Write the line number of the line that runs now.
2. Read the line aloud with the current values substituted.
3. If it binds or changes a name, write `name → value`.
4. If it prints, write the exact text, spaces included.
5. Decide which line runs next, and start the next row.

**Worked by hand.** Item `trace-table` is six lines. Here is the full hand trace.

<!-- trace: trace-table -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "price is now bound to 4." | `price → 4` | |
| 2 | "count is now bound to 3." | `count → 3` | |
| 3 | "price times count is 4 times 3, which is 12; total is now bound to 12." | `total → 12` | |
| 4 | "count plus 1 is 3 plus 1, which is 4; count is now bound to 4." | `count → 4` | |
| 5 | "total plus price is 12 plus 4, which is 16; total is now bound to 16." | `total → 16` | |
| 6 | "print total and count: 16 and 4." | | `16 4` |

**Python, line by line.** Item `trace-table`. Your table predicts the output; run it.

```python
price = 4
count = 3
total = price * count
count = count + 1
total = total + price
print(total, count)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item trace-table
```

```text
16 4
```

**The machine's trace table.** The script can trace a program for you. It uses `sys.settrace`, a hook that lets Python call a small function of ours before every line it runs ([sys.settrace](https://docs.python.org/3.13/library/sys.html#sys.settrace) [from docs]). Before each line, our function records the names and values; when the next line starts, it writes down what changed. Here is its table for the same item:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item trace-table --trace
```

```text
step  line  code                   changes after the line  output
1     1     price = 4              price → 4
2     2     count = 3              count → 3
3     3     total = price * count  total → 12
4     4     count = count + 1      count → 4
5     5     total = total + price  total → 16
6     6     print(total, count)                            16 4
```

Its columns match yours, except that it shows the code instead of a spoken sentence; only you can do the speaking. Use the machine table to check your hand table, never to replace it. One detail: the machine reports a newly bound name, a change of object, or a change in the object's displayed contents. An **object** is a value stored in memory; T.12 explains how two objects can have equal contents. The machine shows nothing for an existing name only when it still refers to the same object and its displayed contents are unchanged. Your hand table may still note the assignment.

The tests in [test_trace_steps.py](../code/day0/test_trace_steps.py) check every hand trace table in this primer against the machine's table, row by row: the same line numbers, the same changes, the same output.

**Common mistake.** Writing a row for every line in the file instead of every line that runs. In this program they are the same. From T.7 on they differ: some lines are skipped, and some run many times. Catch it by asking, for every row, "did the finger really land here?"

**Check yourself.** Trace item `names` from T.3 as a table. How many rows does it have, and which rows have output?

<details><summary>Worked solution</summary>

Six lines run, once each, so six rows. Rows for lines 1, 2 and 3 bind names (`x → 3`, `y → 3`, `x → 10`) and print nothing. Rows for lines 4, 5 and 6 print `10 3`, `True` and `False`, and change no names. Check with `--item names --trace`.

<!-- trace: names -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "x is now bound to 3." | `x → 3` | |
| 2 | "y is now bound to the value of x, 3." | `y → 3` | |
| 3 | "x is now bound to 10. y does not move." | `x → 10` | |
| 4 | "print x and y: 10 and 3." | | `10 3` |
| 5 | "Is x equal to 10? Yes." | | `True` |
| 6 | "Is y equal to 10? y is 3, so no." | | `False` |

</details>

## T.5 Expressions and the order of operations

**In plain words.** An **expression** is anything Python can work out to a single value: `3`, `x`, `price * count`, `(2 + 3) * 4`. An **operator** is a symbol that combines values: `+`, `-`, `*` (multiply), `/` (divide). Python works out an expression in a fixed order, called **precedence**:

| Order | Operator | Name | Example | Value |
|---|---|---|---|---|
| 1 | `( )` | parentheses | `(2 + 3) * 4` | 20 |
| 2 | `**` | power | `2 ** 3` | 8 |
| 3 | `-x` | negation | `-7` | −7 |
| 4 | `*` `/` `//` `%` | multiply, true division, floor division, remainder | `7 // 2` | 3 |
| 5 | `+` `-` | add, subtract | `2 + 3 * 4` | 14 |
| 6 | `==` `<` `>` `<=` `>=` `!=` | comparisons | `3 < 4` | True |

Arithmetic operators on the same row group from left to right, except `**`, which groups from right to left ([Operator precedence](https://docs.python.org/3.13/reference/expressions.html#operator-precedence) [from docs]). Comparisons **chain**: `a < b < c` requires both `a < b` and `b < c`. Python evaluates `b` once and skips the second comparison if the first is false ([Comparisons](https://docs.python.org/3.13/reference/expressions.html#comparisons) [from docs]).

Three kinds of division matter. **True division** `/` always gives a float: `7 / 2` is `3.5`, and even `4 / 2` is `2.0`. **Floor division** `//` gives the largest integer that is less than or equal to the true quotient: `7 // 2` is 3. **Remainder** `%` (read "modulo" or "mod") gives what is left over: `7 % 2` is 1. For integers they always fit together: `(a // b) * b + a % b == a` ([Binary arithmetic operations](https://docs.python.org/3.13/reference/expressions.html#binary-arithmetic-operations) [from docs]).

**Say it aloud.** `7 // 2` is "seven floor-divided by two". `7 % 2` is "seven mod two" or "the remainder of seven divided by two". `2 ** 3` is "two to the power three". `2 + 3 * 4` is "two plus, three times four", with the pause showing that the multiplication happens first.

**How to think.**

1. Find the parentheses and work out their insides first.
2. Then powers, right to left.
3. Then `*`, `/`, `//`, `%`, left to right.
4. Then `+` and `-`, left to right.
5. Then comparisons.
6. Say the type of the result: `/` always gives a float; `//` and `%` on two ints give an int.

**Worked by hand.** 135 minutes in hours and minutes. `135 // 60`: 60 fits into 135 twice (120), so 2. `135 % 60`: 135 − 120 = 15. `135 / 60`: 2.25 exactly. Check: 2 × 60 + 15 = 135. For negative numbers floor division still rounds down, toward minus infinity: −7 / 2 is −3.5, and the largest integer at or below −3.5 is −4. Then `-7 % 2` must make the identity hold: −4 × 2 + r = −7, so r = 1.

**Python, line by line.** Item `operators`. Predict the one printed line, including the type of each number.

```python
minutes = 135
hours = minutes // 60
left = minutes % 60
share = minutes / 60
print(hours, left, share)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item operators
```

```text
2 15 2.25
```

<!-- trace: operators -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "minutes is now bound to 135." | `minutes → 135` | |
| 2 | "135 floor-divided by 60 is 2; hours is now bound to 2." | `hours → 2` | |
| 3 | "135 mod 60 is 15; left is now bound to 15." | `left → 15` | |
| 4 | "135 divided by 60 is 2.25, a float; share is now bound to 2.25." | `share → 2.25` | |
| 5 | "print hours, left and share." | | `2 15 2.25` |

Item `precedence` shows the order rules on their own. Predict all five lines.

```python
print(2 + 3 * 4)
print((2 + 3) * 4)
print(7 / 2, 7 // 2, 7 % 2)
print(-7 // 2, -7 % 2)
print(2 ** 3 ** 2)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item precedence
```

```text
14
20
3.5 3 1
-4 1
512
```

<!-- trace: precedence -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "three times four first, 12; two plus 12 is 14." | | `14` |
| 2 | "parentheses first, five; five times four is 20." | | `20` |
| 3 | "seven divided by two is 3.5; floor is 3; remainder is 1." | | `3.5 3 1` |
| 4 | "minus seven floor-divided by two rounds down to minus 4; the remainder is 1." | | `-4 1` |
| 5 | "power goes right to left: three squared is 9, then two to the 9 is 512." | | `512` |

**Common mistake.** Expecting `-7 // 2` to be −3 (cutting off the fraction). Floor division rounds down, and down from −3.5 is −4. A second common mistake is expecting `4 / 2` to print `2`; it prints `2.0` because `/` always gives a float. Catch both by saying the rule aloud: "floor means round down; slash means float".

**Check yourself.** Work out `10 - 4 * 2`, `(10 - 4) * 2`, `17 // 5`, `17 % 5` and `9 / 3`.

<details><summary>Worked solution</summary>

`10 - 4 * 2`: multiply first, 8, then 10 − 8 = 2. `(10 - 4) * 2`: parentheses first, 6, then 12. `17 // 5`: 5 fits three times (15), so 3. `17 % 5`: 17 − 15 = 2. Check: 3 × 5 + 2 = 17. `9 / 3`: true division always gives a float, `3.0`.

```python
print(10 - 4 * 2, (10 - 4) * 2, 17 // 5, 17 % 5, 9 / 3)
```

This line prints `2 12 3 2 3.0`.

</details>

## T.6 Strings, f-strings, and what `print` really does

**In plain words.** A **string** is text: a sequence of characters between quotes. `"Ada"` and `'Ada'` are the same string. `+` between two strings **concatenates** them (joins end to end). `*` between a string and an int repeats the string. An **f-string** is a string with the letter `f` before the opening quote; inside it, anything in curly braces `{...}` is worked out and its value is put into the text ([f-strings](https://docs.python.org/3.13/reference/lexical_analysis.html#f-strings) [from docs]).

`print(...)` is a function that **displays** text on the screen. It does not hand any useful value back. Every function call produces a value, called its **return value**; print's return value is `None`. Displaying and returning are different things, and T.14 builds on that difference.

**The REPL shows values; a file does not.** The **REPL** (read–evaluate–print loop) is the interactive Python you get by typing `.venv/bin/python` with no file name. Its prompt is `>>>`. After each expression you type, the REPL displays the expression's value, unless the value is `None` ([Expression statements](https://docs.python.org/3.13/reference/simple_stmts.html#expression-statements) [from docs]). In a file, Python does not automatically display an expression's result. These examples use `print` to display values; other output operations and error reports can also display text.

**Say it aloud.** `f"{name} has {n} letters"` is "f-string: name's value, then ' has ', then n's value, then ' letters'". `name + "!" * n` is "name, joined to the exclamation mark repeated n times". `result = print("hi")` is "call print with hi, which displays hi; result is now bound to print's return value, None".

**How to think.**

1. Is this a string? Look for quotes.
2. Inside an f-string, replace each `{...}` by its value.
3. For `+`, are both sides strings? Then join them. For `*` with an int, repeat.
4. For `print`: what text appears, and separately, what value comes back (always None)?
5. Am I in the REPL or in a file? Only the REPL shows bare expression values.

**Worked by hand.** `name` is bound to `"Ada"`, `n` to 3. The f-string becomes `Ada has 3 letters`. `"!" * 3` is `"!!!"`, and `"Ada" + "!!!"` is `"Ada!!!"`. `result = print("hi")` displays `hi` and binds `result` to None. `print(result)` then displays `None`.

**Python, line by line.** Item `strings`. Predict four printed lines.

```python
name = "Ada"
n = 3
line = f"{name} has {n} letters"
print(line)
print(name + "!" * n)
result = print("hi")
print(result)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item strings
```

```text
Ada has 3 letters
Ada!!!
hi
None
```

<!-- trace: strings -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "name is now bound to the string Ada." | `name → 'Ada'` | |
| 2 | "n is now bound to 3." | `n → 3` | |
| 3 | "fill the f-string: Ada has 3 letters; line is now bound to it." | `line → 'Ada has 3 letters'` | |
| 4 | "print line." | | `Ada has 3 letters` |
| 5 | "exclamation mark three times is !!!; join to Ada; print it." | | `Ada!!!` |
| 6 | "print hi, which displays hi; result is now bound to None." | `result → None` | `hi` |
| 7 | "print result, which is None." | | `None` |

The trace writes `'Ada'` with quotes because the quotes show that the value is a string. `print` shows a string's characters without quotes.

**The REPL, recorded.** This session was typed into the REPL. The `>>>` lines are typed; the other lines are what Python displayed. (Recorded in a pseudo-terminal with the plain REPL, `PYTHON_BASIC_REPL=1` ([PYTHON_BASIC_REPL](https://docs.python.org/3.13/using/cmdline.html#envvar-PYTHON_BASIC_REPL) [from docs]). The default REPL of Python 3.13 adds colour ([What's New In Python 3.13](https://docs.python.org/3.13/whatsnew/3.13.html#whatsnew313-better-interactive-interpreter) [from docs]); its displayed values should be the same (unverified).)

**[run here]** recorded session, saved in repl_session_pty.txt (local/historical artifact omitted):

```text
>>> 2 + 3
5
>>> print(2 + 3)
5
>>> x = print("hi")
hi
>>> x
>>> print(x)
None
>>> type(x)
<class 'NoneType'>
>>> exit()
```

`2 + 3` displayed 5 because the REPL shows values. `print(2 + 3)` displayed 5 because print displays. They look the same here, and that is the trap. In a file, the line `2 + 3` displays nothing at all. `>>> x` displayed nothing because x is None, and the REPL does not display None. `print(x)` does display it.

**Common mistake.** Expecting a bare expression in a file to display its value, because it did in the REPL. Catch it by asking "which operation displays this text?" for every output row in your trace table.

`len(w)` calls the built-in function `len`, which gives the number of elements in a collection. For a string, it counts characters. Say it aloud as "the length of w".

**Check yourself.** With `w = "ab"`, what does `print(w * 2 + "!", len(w))` print? What does `print(f"{w}{w}")` print?

<details><summary>Worked solution</summary>

`w * 2` is `"abab"`. Joined to `"!"` it is `"abab!"`. `len(w)` is the number of characters, 2. The first line prints `abab! 2`. The f-string puts w's value twice with nothing between: the second line prints `abab`.

```python
w = "ab"
print(w * 2 + "!", len(w))
print(f"{w}{w}")
```

</details>

## T.7 Choosing a path: `if`, `elif`, `else`, and truthiness

**In plain words.** An `if` statement lets the program choose which lines run. It has a **condition**, an expression that Python treats as true or false, followed by a colon and an indented **block**. A block is a group of lines that all start with the same extra spaces (Python's convention is four). Python checks the conditions from the top. It runs the block of the first condition that is true and skips every other block in the statement. `elif` means "else, if": a further condition checked only when every condition above it was false. `else` has no condition; its block runs when every condition above it was false. At most one block of the statement runs.

**Truthiness.** A condition does not have to be a bool. Python treats every value as true or false; this is its **truthiness**. The false values are: `False`, `None`, the number zero (`0`, `0.0`), and every empty collection (the empty string `""`, the empty list `[]`, the empty dictionary `{}`). Everything else is true, including `-1`, `"no"`, `" "` (one space) and `[0]` (a list holding a zero). `bool(v)` shows the truthiness of `v` ([Truth Value Testing](https://docs.python.org/3.13/library/stdtypes.html#truth-value-testing) [from docs]).

**Say it aloud.** `if temperature > 25:` is "if temperature is greater than 25, run the indented block". Then say the actual answer: "12 > 25 is False, so skip this block." For `elif` say "otherwise, if ...". For `else` say "otherwise". For `bool([0])` say "the truth value of a list holding a zero: true, because the list is not empty".

**How to think.**

1. Work out the first condition with today's values. Say True or False.
2. True: the finger enters that block. After the block it jumps past the whole statement.
3. False: the finger moves to the next `elif` and repeats step 1, or to `else`, or past the statement.
4. Write a row only for the lines the finger lands on. The `else:` line itself never gets a row: it contains no work, so Python goes straight into its block.

**Worked by hand.** Item `if-elif`, with temperature 12. Line 2 asks "12 > 25?" False: skip line 3. Line 4 asks "12 > 10?" True: enter line 5, bind advice to `"jacket"`. The statement is finished; lines 6 and 7 are skipped. Line 8 prints `jacket`. Rows: lines 1, 2, 4, 5, 8.

**Python, line by line.** Item `if-elif`. Predict the printed word and the list of line numbers that run.

```python
temperature = 12
if temperature > 25:
    advice = "shorts"
elif temperature > 10:
    advice = "jacket"
else:
    advice = "coat"
print(advice)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item if-elif
```

```text
jacket
```

<!-- trace: if-elif -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "temperature is now bound to 12." | `temperature → 12` | |
| 2 | "Is 12 greater than 25? False. Skip line 3." | | |
| 4 | "Otherwise, is 12 greater than 10? True. Enter the block." | | |
| 5 | "advice is now bound to the string jacket. The if statement is done." | `advice → 'jacket'` | |
| 8 | "print advice." | | `jacket` |

Item `truthiness` shows which values count as true. Predict all nine answers.

```python
print(bool(0), bool(7), bool(-1))
print(bool(""), bool("no"), bool(" "))
print(bool([]), bool([0]), bool(None))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item truthiness
```

```text
False True True
False True True
False True False
```

<!-- trace: truthiness -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "zero is false; 7 and minus 1 are non-zero, so true." | | `False True True` |
| 2 | "the empty string is false; no and a single space are non-empty, so true." | | `False True True` |
| 3 | "the empty list is false; a list holding zero is non-empty, so true; None is false." | | `False True False` |

**Common mistake.** Writing `if x = 3:`. One `=` is assignment, and Python refuses it here with a `SyntaxError`. The question is `if x == 3:`. A second common mistake: expecting `bool(-1)` or `bool("False")` to be False. Only zero, None, False and empty things are false. Catch both by saying the condition aloud as a question with a True/False answer.

**Check yourself.** Change line 1 of `if-elif` to `temperature = 5`. Which lines run, and what is printed?

<details><summary>Worked solution</summary>

Line 2: 5 > 25 is False. Line 4: 5 > 10 is False. Neither condition is true, so the `else` block runs: line 7 binds advice to `"coat"`. Line 6 (`else:`) gets no row. Line 8 prints `coat`. The lines that run are 1, 2, 4, 7, 8. This was checked with the machine tracer on a copy of the item with line 1 changed.

</details>

## T.8 Repeating while a condition holds: `while`

**In plain words.** A `while` loop repeats its block as long as its condition is true. The finger reaches the `while` line and checks the condition. True: it runs the block, then jumps back up to the `while` line and checks again. False: it jumps past the block and continues. Each pass through the block is one **iteration**. For the loop to end, something in the block must eventually make the condition false.

> **Mental model:** The `while` line is a gate with a question on it. Each time the finger arrives, it asks the question. Yes: walk through the block and come back to the gate. No: walk past.

**Say it aloud.** `while n > 0:` is "while n is greater than zero, repeat the block". Each time you reach it, say the actual check: "is 3 greater than 0? True, enter." The last check is the one that ends the loop: "is 0 greater than 0? False, leave."

**How to think.**

1. At the `while` line, work out the condition with today's values.
2. True: write rows for each line of the block, then return to the `while` line and write a new row for it.
3. False: write the row for the `while` line, then go to the first line after the block.
4. Before you start, ask what changes on each pass and whether it moves the condition toward false.

**Worked by hand.** Item `while` adds 3 + 2 + 1. Start: n is 3, total is 0. Check "3 > 0": True. total becomes 0 + 3 = 3; n becomes 2. Check "2 > 0": True. total becomes 5; n becomes 1. Check "1 > 0": True. total becomes 6; n becomes 0. Check "0 > 0": False. Leave. Print 6. The `while` line is checked four times: three Trues and one final False.

**Python, line by line.** Item `while`. Predict the printed value and the number of rows.

```python
n = 3
total = 0
while n > 0:
    total = total + n
    n = n - 1
print(total)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item while
```

```text
6
```

<!-- trace: while -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "n is now bound to 3." | `n → 3` | |
| 2 | "total is now bound to 0." | `total → 0` | |
| 3 | "Is 3 greater than 0? True, enter the block." | | |
| 4 | "total plus n is 0 plus 3; total is now bound to 3." | `total → 3` | |
| 5 | "n minus 1 is 2; n is now bound to 2. Back to the while line." | `n → 2` | |
| 3 | "Is 2 greater than 0? True, enter." | | |
| 4 | "3 plus 2 is 5; total is now bound to 5." | `total → 5` | |
| 5 | "n is now bound to 1. Back to the while line." | `n → 1` | |
| 3 | "Is 1 greater than 0? True, enter." | | |
| 4 | "5 plus 1 is 6; total is now bound to 6." | `total → 6` | |
| 5 | "n is now bound to 0. Back to the while line." | `n → 0` | |
| 3 | "Is 0 greater than 0? False, leave the loop." | | |
| 6 | "print total." | | `6` |

Compare with the machine:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item while --trace
```

```text
step  line  code               changes after the line  output
1     1     n = 3              n → 3
2     2     total = 0          total → 0
3     3     while n > 0:
4     4     total = total + n  total → 3
5     5     n = n - 1          n → 2
6     3     while n > 0:
7     4     total = total + n  total → 5
8     5     n = n - 1          n → 1
9     3     while n > 0:
10    4     total = total + n  total → 6
11    5     n = n - 1          n → 0
12    3     while n > 0:
13    6     print(total)                               6
```

**A loop that never ends.** Item `while-forever` starts n at 5 and subtracts 2 each time. The condition asks `n != 0`, read "n is not equal to 0". n takes the values 5, 3, 1, −1, −3, and so on. It jumps over 0 and is never equal to it, so the condition never becomes false. This is an **infinite loop**.

```python
n = 5
while n != 0:
    print(n)
    n = n - 2
```

The script stops it for you after 12 lines:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item while-forever
```

```text
5
3
1
-1
... stopped by trace_steps.py after 12 lines; this loop never ends on its own
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item while-forever --trace
```

```text
step  line  code                    changes after the line  output
1     1     n = 5                   n → 5
2     2     while n != 0:
3     3     print(n)                                        5
4     4     n = n - 2               n → 3
5     2     while n != 0:
6     3     print(n)                                        3
7     4     n = n - 2               n → 1
8     2     while n != 0:
9     3     print(n)                                        1
10    4     n = n - 2               n → -1
11    2     while n != 0:
12    3     print(n)                                        -1
13    !     stopped after 12 lines
```

**How to stop a running program.** Save the item as `work/day0/primer_python_tracing/code/while_forever.py` and run it with `.venv/bin/python`. Numbers scroll past without end. Press **Ctrl-C** (hold Control, press C). The terminal sends an interrupt; Python stops wherever it is and prints a `KeyboardInterrupt` traceback ([KeyboardInterrupt](https://docs.python.org/3.13/library/exceptions.html#KeyboardInterrupt) [from docs]). Here are the last lines of a real run, stopped after half a second. Your numbers will differ, because they depend on how far the loop got.

**[run here]** recorded in a pseudo-terminal; tail saved in ctrl_c_session_tail.txt (local/historical artifact omitted) (the folder part of the path is shortened to `…` here):

```text
-930499
-930501
^C-930503
Traceback (most recent call last):
  File "…/code/while_forever.py", line 3, in <module>
    print(n)
    ~~~~~^^^
KeyboardInterrupt
```

The loop had printed 465,255 numeric lines in that half second. The capture also contained five traceback lines, giving 465,260 lines in total. `^C` is how the terminal shows your Ctrl-C.

**Common mistake.** Forgetting the line that changes the loop's name (here `n = n - 2`), or changing it in a direction that skips the stopping value. Catch it before you run: in your trace table, check that the condition's name changes in every iteration and moves toward the value that makes the condition false. Prefer `n > 0` to `n != 0` when the value can jump past zero.

**Check yourself.** Trace this by hand. How many times does the `while` line run, and what is printed?

```python
k = 1
while k < 20:
    k = k * 3
print(k)
```

<details><summary>Worked solution</summary>

k is 1. Check 1 < 20: True; k becomes 3. Check 3 < 20: True; k becomes 9. Check 9 < 20: True; k becomes 27. Check 27 < 20: False; leave. The `while` line runs four times. It prints `27`, not a number below 20: the check happens before each pass, not continuously.

</details>

## T.9 Counting with `for` and `range`

**In plain words.** A `for` loop runs its block once for each item of a collection, binding a name to the next item each time. `range` produces a sequence of integers to loop over:

| Call | Read it as | Integers produced |
|---|---|---|
| `range(stop)` | "range up to stop" | 0, 1, ..., stop − 1 |
| `range(start, stop)` | "range from start up to stop" | start, start + 1, ..., stop − 1 |
| `range(start, stop, step)` | "range from start up to stop, in steps of step" | start, start + step, ... while still before stop |

The stop is **excluded**: `range(1, 4)` produces 1, 2, 3, never 4 ([Ranges](https://docs.python.org/3.13/library/stdtypes.html#ranges) [from docs]). With the default step of 1, `range(start, stop)` contains stop − start integers if stop is greater than start, and none otherwise. Equivalently, its length is `max(0, stop - start)`, where `max` selects the larger value. `range(stop)` is empty if stop is zero or negative. A positive step requires values below stop; a negative step requires values above stop. If the start already fails that requirement, the range is empty. A step of zero raises `ValueError`. `list(range(...))` turns the range into a visible list; T.11 defines lists.

**Say it aloud.** `for i in range(1, 4):` is "for i in the range from 1 up to, but not including, 4". Each time you reach the line, say "i is now bound to 1", then 2, then 3, then "no more items, leave the loop".

**How to think.**

1. Write out the integers the range produces. Stop before the stop value.
2. At the `for` line, bind the loop name to the next integer and enter the block.
3. After the block, go back to the `for` line.
4. When there are no integers left, the `for` line runs one last time, binds nothing, and the finger leaves the loop.
5. After a nonempty loop, the loop name keeps its last value. An empty loop makes no assignment: an existing name keeps its old value, and a name not yet bound remains unbound ([The for statement](https://docs.python.org/3.13/reference/compound_stmts.html#the-for-statement) [from docs]).

**Worked by hand.** Item `for-range`. The range produces 1, 2, 3. i → 1, total → 0 + 1 = 1. i → 2, total → 3. i → 3, total → 6. The range is used up; the `for` line runs one more time and the loop ends. Line 4 prints i and total: `3 6`. i is 3, not 4: the stop value is never produced.

**Python, line by line.** Item `range` first. Predict each list.

```python
print(list(range(5)))
print(list(range(2, 6)))
print(list(range(0, 10, 3)))
print(list(range(5, 0, -1)))
print(len(range(2, 6)))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item range
```

```text
[0, 1, 2, 3, 4]
[2, 3, 4, 5]
[0, 3, 6, 9]
[5, 4, 3, 2, 1]
4
```

<!-- trace: range -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "from 0 up to, not including, 5." | | `[0, 1, 2, 3, 4]` |
| 2 | "from 2 up to, not including, 6." | | `[2, 3, 4, 5]` |
| 3 | "from 0 in steps of 3, while below 10: 0, 3, 6, 9; 12 would pass 10." | | `[0, 3, 6, 9]` |
| 4 | "from 5 in steps of minus 1, while above 0: 5 down to 1." | | `[5, 4, 3, 2, 1]` |
| 5 | "how many integers from 2 up to 6? 6 minus 2 is 4." | | `4` |

Now item `for-range`. Predict the printed line.

```python
total = 0
for i in range(1, 4):
    total = total + i
print(i, total)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item for-range
```

```text
3 6
```

<!-- trace: for-range -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "total is now bound to 0." | `total → 0` | |
| 2 | "first item of range 1 to 4: i is now bound to 1." | `i → 1` | |
| 3 | "0 plus 1; total is now bound to 1." | `total → 1` | |
| 2 | "next item: i is now bound to 2." | `i → 2` | |
| 3 | "1 plus 2; total is now bound to 3." | `total → 3` | |
| 2 | "next item: i is now bound to 3." | `i → 3` | |
| 3 | "3 plus 3; total is now bound to 6." | `total → 6` | |
| 2 | "no items left; leave the loop. i stays 3." | | |
| 4 | "print i and total." | | `3 6` |

**The off-by-one error.** Item `off-by-one` is meant to add 1 + 2 + 3 + 4 + 5 = 15. Predict what it prints instead.

```python
total = 0
for k in range(1, 5):
    total = total + k
print(total)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item off-by-one
```

```text
10
```

<!-- trace: off-by-one -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "total is now bound to 0." | `total → 0` | |
| 2 | "k is now bound to 1." | `k → 1` | |
| 3 | "total is now bound to 1." | `total → 1` | |
| 2 | "k is now bound to 2." | `k → 2` | |
| 3 | "total is now bound to 3." | `total → 3` | |
| 2 | "k is now bound to 3." | `k → 3` | |
| 3 | "total is now bound to 6." | `total → 6` | |
| 2 | "k is now bound to 4." | `k → 4` | |
| 3 | "total is now bound to 10." | `total → 10` | |
| 2 | "range 1 to 5 is used up: 5 is the stop, so it is never produced." | | |
| 4 | "print total." | | `10` |

The loop ran four times, not five. An **off-by-one error** is a loop or index that is wrong by exactly one step. The fix is `range(1, 6)`: to include n, the stop must be n + 1.

**Common mistake.** Reading `range(1, 5)` as "1 to 5". Catch it by writing out the produced integers in your trace table before tracing the body, and by checking the count: stop − start = 4 iterations.

**Check yourself.** What does `list(range(3, 12, 4))` give, and how many times does `for j in range(10, 0, -3):` run its block?

<details><summary>Worked solution</summary>

From 3 in steps of 4, while below 12: 3, 7, 11; the next, 15, would pass 12. So `[3, 7, 11]`. From 10 in steps of −3, while above 0: 10, 7, 4, 1; the next, −2, would pass 0. So the block runs four times.

```python
print(list(range(3, 12, 4)), len(range(10, 0, -3)))
```

This prints `[3, 7, 11] 4`.

</details>

## T.10 Looping over a list, with `enumerate` and `zip`

**In plain words.** A `for` loop can walk over any collection, not only a range. Over a list it binds the loop name to each element in order. Two helpers make common loops shorter. `enumerate(items)` gives pairs (position, element), with positions starting at 0. `zip(a, b)` walks two collections side by side and gives pairs (element of a, element of b); it stops when the shorter one runs out ([zip](https://docs.python.org/3.13/library/functions.html#zip) [from docs]). Writing two names after `for`, as in `for i, word in ...`, **unpacks** each pair: the first name gets the first part, the second name the second part.

**Say it aloud.** `for word in words:` is "for each word in words". `for i, word in enumerate(words):` is "for each position i and word in words". `for word, c in zip(words, counts):` is "for each word and its matching count, side by side".

**How to think.**

1. What collection is being walked? Write its elements out.
2. For `enumerate`, write the pairs: (0, first), (1, second), ...
3. For `zip`, line the two collections up and write the pairs; stop at the shorter end.
4. Each time the `for` line runs, bind every name it lists. The final run of the `for` line binds nothing and leaves the loop.

**Worked by hand.** words is `["to", "be"]`, counts is `[2, 1]`. Loop 1 binds word to `"to"`, then `"be"`. Loop 2 pairs are (0, `"to"`), (1, `"be"`). Loop 3 pairs are (`"to"`, 2), (`"be"`, 1). Output: `to`, `be`, `0 to`, `1 be`, `to 2`, `be 1`.

**Python, line by line.** Item `for-list`. Predict all six lines.

```python
words = ["to", "be"]
counts = [2, 1]
for word in words:
    print(word)
for i, word in enumerate(words):
    print(i, word)
for word, c in zip(words, counts):
    print(word, c)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item for-list
```

```text
to
be
0 to
1 be
to 2
be 1
```

<!-- trace: for-list -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "words is now bound to the list to, be." | `words → ['to', 'be']` | |
| 2 | "counts is now bound to the list 2, 1." | `counts → [2, 1]` | |
| 3 | "first element: word is now bound to to." | `word → 'to'` | |
| 4 | "print word." | | `to` |
| 3 | "next element: word is now bound to be." | `word → 'be'` | |
| 4 | "print word." | | `be` |
| 3 | "no elements left; leave the loop." | | |
| 5 | "first pair from enumerate: position 0, word to." | `word → 'to'`, `i → 0` | |
| 6 | "print i and word." | | `0 to` |
| 5 | "next pair: position 1, word be." | `word → 'be'`, `i → 1` | |
| 6 | "print i and word." | | `1 be` |
| 5 | "no pairs left; leave the loop." | | |
| 7 | "first pair from zip: to with 2." | `word → 'to'`, `c → 2` | |
| 8 | "print word and c." | | `to 2` |
| 7 | "next pair: be with 1." | `word → 'be'`, `c → 1` | |
| 8 | "print word and c." | | `be 1` |
| 7 | "no pairs left; leave the loop." | | |

**Common mistake.** Expecting `enumerate` to count from 1. It counts from 0, the same as list positions (T.11). Catch it by writing the pairs in your table before tracing.

**Check yourself.** What does this print?

```python
for n, letter in zip([1, 2, 3], "ab"):
    print(n * letter)
```

<details><summary>Worked solution</summary>

A string is a collection of characters, so `"ab"` gives `"a"` then `"b"`. zip stops at the shorter one: pairs (1, `"a"`) and (2, `"b"`); the 3 is never used. `1 * "a"` is `a`; `2 * "b"` is `bb`. It prints `a`, then `bb`.

</details>

## T.11 Lists: positions, slices, and changing a list

**In plain words.** A **list** is an ordered collection of values written in square brackets: `[10, 20, 30, 40]`. Each value is an **element**. Each element has an **index**, its position, starting at 0. `xs[0]` is the first element. Negative indexes count from the end: `xs[-1]` is the last element. A **slice** `xs[a:b]` is a new list of the elements from index a up to, but not including, index b (the same "stop excluded" rule as `range`). `len(xs)` is the number of elements ([Common sequence operations](https://docs.python.org/3.13/library/stdtypes.html#common-sequence-operations) [from docs]). A list is **mutable**: it can be changed after it is made. `xs.append(v)` adds v to the end. `xs[0] = 99` replaces the element at index 0.

**Say it aloud.** `xs[0]` is "xs at index zero" or "element zero of xs". `xs[-1]` is "xs at minus one, the last element". `xs[1:3]` is "the slice of xs from index 1 up to 3". `xs.append(50)` is "append 50 to xs". `xs[0] = 99` is "element zero of xs is now bound to 99".

**How to think.**

1. Write the list with its indexes underneath: index 0, 1, 2, 3.
2. For `xs[i]`, point at index i. For a negative index, count back from the end, with −1 the last.
3. For a slice, include the start index and stop before the stop index.
4. For a change (`append`, `xs[i] = ...`), the same list object changes. Write the whole new list in your table.

**Worked by hand.** `xs` is `[10, 20, 30, 40]` with indexes 0 to 3. `xs[0]` is 10; `xs[-1]` is 40. `xs[1:3]` takes indexes 1 and 2: `[20, 30]`. After `append(50)` the list is `[10, 20, 30, 40, 50]`. After `xs[0] = 99` it is `[99, 20, 30, 40, 50]`, with length 5.

**Python, line by line.** Item `lists`. Predict three lines.

```python
xs = [10, 20, 30, 40]
print(xs[0], xs[-1])
print(xs[1:3])
xs.append(50)
xs[0] = 99
print(xs, len(xs))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item lists
```

```text
10 40
[20, 30]
[99, 20, 30, 40, 50] 5
```

<!-- trace: lists -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "xs is now bound to a new list 10, 20, 30, 40." | `xs → [10, 20, 30, 40]` | |
| 2 | "element 0 is 10; element minus 1, the last, is 40." | | `10 40` |
| 3 | "slice from index 1 up to 3: indexes 1 and 2." | | `[20, 30]` |
| 4 | "append 50 to the list xs is bound to." | `xs → [10, 20, 30, 40, 50]` | |
| 5 | "element 0 of that list is now 99." | `xs → [99, 20, 30, 40, 50]` | |
| 6 | "print the list and its length." | | `[99, 20, 30, 40, 50] 5` |

**Common mistake.** Using `xs[len(xs)]` for the last element. With four elements the nonnegative indexes are 0 to 3, so index 4 does not exist; Python raises `IndexError` (T.17 shows this error for real). For a nonempty list, the last element is `xs[len(xs) - 1]` or `xs[-1]`. An empty list has no last element; both expressions raise `IndexError`. Catch it by writing the indexes under the list.

**Check yourself.** With `ys = [5, 6, 7, 8, 9]`, what are `ys[2]`, `ys[-2]`, `ys[1:4]`, `ys[:2]` and `ys[3:]`? (A missing start means "from the beginning"; a missing stop means "to the end".)

<details><summary>Worked solution</summary>

Indexes 0 to 4 hold 5, 6, 7, 8, 9. `ys[2]` is 7. `ys[-2]` is the second from the end, 8. `ys[1:4]` takes indexes 1, 2, 3: `[6, 7, 8]`. `ys[:2]` takes indexes 0 and 1: `[5, 6]`. `ys[3:]` takes index 3 to the end: `[8, 9]`.

```python
ys = [5, 6, 7, 8, 9]
print(ys[2], ys[-2], ys[1:4], ys[:2], ys[3:])
```

This prints `7 8 [6, 7, 8] [5, 6] [8, 9]`.

</details>

## T.12 Two names, one list: aliasing

**In plain words.** A value lives in the computer's memory as an **object**. A name is bound to an object, not to a copy of it. `b = a` binds b to the same object that a is bound to. Now the one list has two names. This is **aliasing**: b is an **alias** of a. A change made through either name changes the one shared list, so both names see it. To get a separate list, make a copy: `c = a.copy()` builds a new list object with the same elements.

Two tools tell objects apart. `id(v)` gives a number that identifies the object v is bound to, unique among the objects alive at that moment ([id](https://docs.python.org/3.13/library/functions.html#id) [from docs]). `a is b` asks "are a and b bound to the same object?" `a == b` asks a different question: "do a and b hold equal values right now?" Two separate lists can be equal (`==` True) without being the same object (`is` False).

> **Mental model:** Draw each object as a box and each name as a label with an arrow. After `a = [1, 2]`, `b = a`, `c = a.copy()` there are two boxes. The box `[1, 2]` has two arrows pointing at it, from a and from b. A second box, also showing `[1, 2]`, has one arrow, from c. `b.append(3)` writes 3 into the box b points at, which is the box a points at too. c's box is untouched.

**Say it aloud.** `b = a` is "b is now bound to the same list object as a". `c = a.copy()` is "c is now bound to a new list, a copy of a". `b is a` is "is b the same object as a?" `c == a` is "does c hold the same values as a?"

**How to think.**

1. For each assignment, ask: does the right side make a new object (a list display `[...]`, `.copy()`, a slice, `+`), or name an existing one (a bare name like `a`)?
2. Draw the boxes and arrows in words: "a and b → box 1; c → box 2".
3. For each change (`append`, `xs[i] = ...`), find the box it writes into. Every name pointing at that box sees the change.
4. For `is`, compare arrows. For `==`, compare box contents.

**Worked by hand.** Line 1 makes box 1 holding `[1, 2]`; a points at it. Line 2: b points at box 1 too. Line 3: `a.copy()` makes box 2 holding `[1, 2]`; c points at it. Line 4: append 3 into box 1. Box 1 is now `[1, 2, 3]`, seen through a and through b. Box 2 still holds `[1, 2]`. Line 5 prints `[1, 2, 3] [1, 2, 3] [1, 2]`. Line 6: b and a share box 1, so `True`; c is box 2, so `False`. Line 7: c's contents `[1, 2]` are not equal to a's `[1, 2, 3]`, so `False`; c's contents are equal to a fresh `[1, 2]`, so `True`.

**Python, line by line.** Item `aliasing`. Predict three lines.

```python
a = [1, 2]
b = a
c = a.copy()
b.append(3)
print(a, b, c)
print(b is a, c is a)
print(c == a, c == [1, 2])
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item aliasing
```

```text
[1, 2, 3] [1, 2, 3] [1, 2]
True False
False True
```

<!-- trace: aliasing -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "make box 1 holding 1, 2; a is now bound to it." | `a → [1, 2]` | |
| 2 | "b is now bound to the same object as a, box 1." | `b → [1, 2] (same object as a)` | |
| 3 | "make box 2, a copy; c is now bound to it." | `c → [1, 2]` | |
| 4 | "append 3 into box 1; a and b both see it." | `a → [1, 2, 3] (same object as b)`, `b → [1, 2, 3] (same object as a)` | |
| 5 | "print all three." | | `[1, 2, 3] [1, 2, 3] [1, 2]` |
| 6 | "b is a: same box, True. c is a: different boxes, False." | | `True False` |
| 7 | "Is c equal to a? 1, 2 against 1, 2, 3: False. Is c equal to a new 1, 2? True." | | `False True` |

The machine tracer marks sharing for you: when a changed name is bound to the same object as another name, it adds `(same object as ...)`. Look at row 4: one `append` changed two names.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item aliasing --trace
```

```text
step  line  code                        changes after the line                                              output
1     1     a = [1, 2]                  a → [1, 2]
2     2     b = a                       b → [1, 2] (same object as a)
3     3     c = a.copy()                c → [1, 2]
4     4     b.append(3)                 a → [1, 2, 3] (same object as b); b → [1, 2, 3] (same object as a)
5     5     print(a, b, c)                                                                                  [1, 2, 3] [1, 2, 3] [1, 2]
6     6     print(b is a, c is a)                                                                           True False
7     7     print(c == a, c == [1, 2])                                                                      False True
```

**What `id()` shows.** `print(id(a), id(b))` prints two equal large numbers. The number itself changes from run to run. Two real runs of `a = [1, 2]; b = a; print(id(a), id(b), id(a) == id(b))` printed `140662762513536 140662762513536 True` and then `140676200162432 140676200162432 True` (id_two_runs.txt (local/historical artifact omitted)). That is why the items in this primer print `is` comparisons instead of the numbers: the answer to "same object?" is stable, the number is not.

**Rebinding is not changing.** Compare `b.append(3)` with `b = [9]`. The first writes into the box b points at. The second moves b's arrow to a new box and leaves the old box, and a, alone. The [Python primer, entry 2](00_primer_python.md) shows exactly this pair.

**Common mistake.** Believing `b = a` makes a copy. It never does ([An Informal Introduction to Python: Lists](https://docs.python.org/3.13/tutorial/introduction.html#lists) [from docs]). Catch it by drawing the arrows for every `name = other_name` line, and by asking "which box does this change write into?" for every `append` or index assignment.

**Check yourself.** Predict the output.

```python
p = [0, 0]
q = p
p[0] = 5
q = [7]
print(p, q, p is q)
```

<details><summary>Worked solution</summary>

Line 1: box 1 `[0, 0]`, p points at it. Line 2: q points at box 1 too. Line 3: write 5 into index 0 of box 1: `[5, 0]`, seen by both. Line 4: q is rebound to a new box 2 holding `[7]`; box 1 is untouched. Line 5 prints `[5, 0] [7] False`.

</details>

## T.13 Dictionaries: looking a value up by its key

**In plain words.** A **dictionary** (`dict`) stores **key–value pairs**: each key leads to one value. It is written in curly braces: `{"ada": 36, "alan": 41}`. Here `"ada"` is a key and 36 is its value. `d[key]` **looks up** the value for a key. `d[key] = value` **inserts** a new pair, or replaces the value if the key is already there; a key appears at most once. Looking up a key that is not there raises a `KeyError`. `d.get(key)` looks up without an error: it gives the value, or `None` if the key is missing. `d.get(key, default)` gives `default` instead of None. `d.items()` gives the (key, value) pairs, in the order the keys were first inserted ([Mapping types: dict](https://docs.python.org/3.13/library/stdtypes.html#mapping-types-dict) [from docs]). A dictionary is mutable, like a list.

**Say it aloud.** `ages["ada"]` is "ages at key ada" or "look up ada in ages". `ages["grace"] = 85` is "in ages, the key grace is now bound to 85". `ages.get("linus", 0)` is "get linus from ages, or 0 if it is missing".

**How to think.**

1. Write the dictionary as a two-column table: key, value.
2. For a lookup `d[k]`: is k in the key column? Yes: give its value. No: the program stops with `KeyError`.
3. For `d[k] = v`: if k is there, replace its value; if not, add a new row at the bottom.
4. For `d.get(k, default)`: the value if k is there, otherwise the default (None if no default is given).
5. For a loop over `d.items()`: walk the rows from top to bottom.

**Worked by hand.** Start: ada → 36, alan → 41. Look up ada: 36. Insert grace → 85: a new row at the bottom. Assign ada → 37: ada is already there, so its value is replaced and it stays in first place. `get("linus")`: missing, so None; `get("linus", 0)`: missing, so 0. The loop walks ada 37, alan 41, grace 85.

**Python, line by line.** Item `dicts`. Predict five lines.

```python
ages = {"ada": 36, "alan": 41}
print(ages["ada"])
ages["grace"] = 85
ages["ada"] = 37
print(ages.get("linus"), ages.get("linus", 0))
for name, age in ages.items():
    print(name, age)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item dicts
```

```text
36
None 0
ada 37
alan 41
grace 85
```

<!-- trace: dicts -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "ages is now bound to a dictionary: ada to 36, alan to 41." | `ages → {'ada': 36, 'alan': 41}` | |
| 2 | "look up ada: 36." | | `36` |
| 3 | "grace is not a key yet; insert grace to 85 at the end." | `ages → {'ada': 36, 'alan': 41, 'grace': 85}` | |
| 4 | "ada is already a key; its value is now 37." | `ages → {'ada': 37, 'alan': 41, 'grace': 85}` | |
| 5 | "get linus: missing, None. get linus or 0: missing, 0." | | `None 0` |
| 6 | "first pair: name is now bound to ada, age to 37." | `name → 'ada'`, `age → 37` | |
| 7 | "print name and age." | | `ada 37` |
| 6 | "next pair: alan and 41." | `name → 'alan'`, `age → 41` | |
| 7 | "print name and age." | | `alan 41` |
| 6 | "next pair: grace and 85." | `name → 'grace'`, `age → 85` | |
| 7 | "print name and age." | | `grace 85` |
| 6 | "no pairs left; leave the loop." | | |

**A missing key, for real.** Item `dict-missing` looks up a key that is not there. Predict how far it gets.

```python
ages = {"ada": 36, "alan": 41}
print(len(ages))
print(ages["linus"])
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item dict-missing
```

```text
2
Traceback (most recent call last):
  File "dict_missing.py", line 3, in <module>
    print(ages["linus"])
          ~~~~^^^^^^^^^
KeyError: 'linus'
```

<!-- trace: dict-missing -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "ages is now bound to a dictionary with two keys." | `ages → {'ada': 36, 'alan': 41}` | |
| 2 | "the number of keys is 2." | | `2` |
| 3 | "look up linus: not a key. The program stops with KeyError." | | |
| error | "KeyError: 'linus'. Nothing after this runs." | | |

Line 2 ran and printed 2. Line 3 stopped the program. The block of text that follows is a **traceback**: Python's report of where the program stopped and why. T.17 teaches how to read one. For now read only its last line: `KeyError: 'linus'` means "the key linus is not in the dictionary".

**Common mistake.** Using `d[k]` on a key that may be missing. Catch it by asking, at every lookup in your trace, "is this key in the key column right now?" If the answer can be no, use `d.get(k, default)` or check first with `if k in d:`.

**Check yourself.** Predict the final dictionary.

```python
counts = {}
for letter in "abca":
    counts[letter] = counts.get(letter, 0) + 1
print(counts)
```

<details><summary>Worked solution</summary>

Start empty. `a`: get gives 0 (missing), so a → 1. `b`: b → 1. `c`: c → 1. `a`: get gives 1, so a → 2; a keeps its first place. It prints `{'a': 2, 'b': 1, 'c': 1}`. This is the counting pattern the final program in T.21 uses.

</details>

## T.14 Functions: defining is not calling, and `return` is not `print`

**In plain words.** A **function** is a named, reusable block of lines. Two separate moments matter. **Defining** a function, with `def`, creates the function and binds its name; it does not run the body. **Calling** it, by writing its name with parentheses, runs the body. In `def double_return(x):` the name `x` is a **parameter**: a name that the body uses for its input. In the call `double_return(5)` the value 5 is an **argument**: the actual value supplied. At the call, each parameter is bound to its argument.

`return value` ends the call and hands `value` back to the place that called the function. The call expression then *is* that value: it can be bound to a name, printed, or used in arithmetic. A function that reaches the end of its body without `return` hands back `None` ([Defining functions](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions) [from docs]). `print` is different: it displays text on the screen and hands back nothing useful. A function that prints its answer has shown it to you, but the program cannot use it.

> **Mental model:** `return` puts the answer in the caller's hand. `print` shows the answer on the wall. The program can only keep what is in its hand.

**Say it aloud.** `def double_return(x):` is "define a function double_return with one parameter, x". Say "this does not run the body". `b = double_return(5)` is "call double_return with argument 5; b is now bound to whatever it returns". `return x * 2` is "return x times 2 to the caller".

**How to think.**

1. At a `def` line, write one row: the function's name is now bound to a function. Skip its body.
2. At a call, pause the current line. Bind each parameter to its argument. Run the body's lines.
3. At `return`, note the value, leave the body, and go back to the paused line. Put the value where the call was.
4. If the body ends without `return`, the value is None.
5. Separately, note every `print` the body runs: that output appears during the call.

**Worked by hand.** Item `functions`. Lines 1 and 4 define two functions; neither body runs yet. Line 7 calls `double_print(5)`: x is bound to 5; line 2 prints 10; the body ends without `return`, so the call's value is None, and a is now bound to None. Line 8 calls `double_return(5)`: x is bound to 5; line 5 returns 10; b is now bound to 10. Line 9 prints `None 10`.

**Python, line by line.** Item `functions`. Predict both printed lines.

```python
def double_print(x):
    print(x * 2)

def double_return(x):
    return x * 2

a = double_print(5)
b = double_return(5)
print(a, b)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item functions
```

```text
10
None 10
```

From here on, a call gets its own rows in the table, as a **nested block**. A row marked `call` opens the block and shows the parameters being bound. The rows inside the block carry the line numbers of the function's body. A row marked `return` closes the block. Then a row "back" returns to the line that made the call, where the returned value is used.

<!-- trace: functions -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "define double_print with parameter x. Do not run the body." | `double_print → function double_print` | |
| 4 | "define double_return with parameter x. Do not run the body." | `double_return → function double_return` | |
| 7 | "call double_print with 5. Pause line 7." | | |
| call | "enter double_print: x is bound to 5." | | |
| 2 (in double_print) | "print x times 2: display 10." | | `10` |
| return | "the body ends without return: hand back None." | | |
| 7 (back) | "back in line 7: a is now bound to None." | `a → None` | |
| 8 | "call double_return with 5. Pause line 8." | | |
| call | "enter double_return: x is bound to 5." | | |
| 5 (in double_return) | "return x times 2, which is 10." | | |
| return | "hand back 10." | | |
| 8 (back) | "back in line 8: b is now bound to 10." | `b → 10` | |
| 9 | "print a and b." | | `None 10` |

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item functions --trace
```

```text
step  line  code                       changes after the line                  output
1     1     def double_print(x):       double_print → function double_print
2     4     def double_return(x):      double_return → function double_return
3     7     a = double_print(5)
4     │ →   call double_print(x=5)
5     │ 2   print(x * 2)                                                       10
6     │ ←   double_print returns None
7     7     (back in line 7)           a → None
8     8     b = double_return(5)
9     │ →   call double_return(x=5)
10    │ 5   return x * 2
11    │ ←   double_return returns 10
12    8     (back in line 8)           b → 10
13    9     print(a, b)                                                        None 10
```

The `│` bar marks rows inside a call; `→` opens the call and `←` closes it.

**Common mistake.** Writing `print` where `return` was needed, then wondering why the result is None. This is a common beginner confusion in Python (my estimate). The output `10` *looks* like a result, but a holds None. Catch it in your trace: at every `return` row, write the value handed back; if the body has no `return`, write None.

**Check yourself.** What does this print?

```python
def f(n):
    print("in f")
    return n + 1

y = f(f(1))
print(y)
```

<details><summary>Worked solution</summary>

Python must know the argument before it can make the outer call, so the inner `f(1)` runs first: it prints `in f` and returns 2. Then the outer `f(2)` runs: it prints `in f` and returns 3. y is bound to 3. The output is `in f`, `in f`, `3`.

</details>

## T.15 The call frame: each call gets its own names

**In plain words.** Each call gets a fresh, private set of names called its **frame** (or call frame) ([Execution model](https://docs.python.org/3.13/reference/executionmodel.html#structure-of-a-program) [from docs]). The parameters and every name the body assigns are **local names**: they live in that frame only. When the call returns, its frame is thrown away, and its local names with it. The names assigned at the top level of the file live in the file's own frame; they are called **global names**. A local name can have the same spelling as a global name; they are still two different names in two different frames.

> **Mental model:** A call takes out a fresh sheet of paper. It writes its parameters at the top, does its work on that sheet, hands back the return value, and throws the sheet away. The file's own sheet stays on the desk underneath the whole time.

**Say it aloud.** "Call area: open a new frame; in it, width is bound to 3 and height to 4." At the return: "area returns 12; its frame, with width, height and result, is gone."

**How to think.**

1. At a call, start a nested block in your table, indented or labelled with the function's name.
2. Write the parameters as the block's first names.
3. Inside the block, look names up in this frame first.
4. At the return, close the block. None of its names exist any more.
5. Back in the caller, continue the paused line with the returned value.

**Worked by hand.** Item `call-frame` has two calls inside one line. Line 6 needs `area(w, 4)` first. Frame A: width → 3, height → 4; result → 12; return 12; frame A is gone. Then `area(2, 5)`. Frame B is a new sheet: width → 2, height → 5; result → 10; return 10; frame B is gone. Back in line 6: 12 + 10 = 22, so total → 22. The file's frame never contains `result`, `width` or `height`.

**Python, line by line.** Item `call-frame`. Predict the printed value.

```python
def area(width, height):
    result = width * height
    return result

w = 3
total = area(w, 4) + area(2, 5)
print(total)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item call-frame
```

```text
22
```

<!-- trace: call-frame -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "define area with parameters width and height." | `area → function area` | |
| 5 | "w is now bound to 3." | `w → 3` | |
| 6 | "to add, first call area with w, which is 3, and 4. Pause line 6." | | |
| call | "new frame: width is bound to 3, height to 4." | | |
| 2 (in area) | "3 times 4 is 12; result, a local name, is now bound to 12." | `result → 12` | |
| 3 (in area) | "return result, 12." | | |
| return | "area hands back 12; this frame is gone." | | |
| call | "second call, a new frame: width is bound to 2, height to 5." | | |
| 2 (in area) | "2 times 5 is 10; this frame's result is now bound to 10." | `result → 10` | |
| 3 (in area) | "return 10." | | |
| return | "area hands back 10; this frame is gone." | | |
| 6 (back) | "back in line 6: 12 plus 10 is 22; total is now bound to 22." | `total → 22` | |
| 7 | "print total." | | `22` |

The second frame shows `result → 10`, not a change from 12: it is a different, fresh `result` in a new frame.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item call-frame --trace
```

```text
step  line  code                             changes after the line  output
1     1     def area(width, height):         area → function area
2     5     w = 3                            w → 3
3     6     total = area(w, 4) + area(2, 5)
4     │ →   call area(width=3, height=4)
5     │ 2   result = width * height          result → 12
6     │ 3   return result
7     │ ←   area returns 12
8     │ →   call area(width=2, height=5)
9     │ 2   result = width * height          result → 10
10    │ 3   return result
11    │ ←   area returns 10
12    6     (back in line 6)                 total → 22
13    7     print(total)                                             22
```

**Common mistake.** Trying to use a local name after the call, for example `print(result)` on line 8. The file's frame never had a `result`, so Python raises `NameError: name 'result' is not defined`. Catch it in your table: a function's local names belong to that call, not to the caller. An `if`, `for` or `while` block uses the surrounding **scope**, the region where a name can be looked up; indentation alone does not create a new scope. That is why T.7 can read `advice` after the branch and T.9 can read `i` after its nonempty loop.

**Check yourself.** Predict the output.

```python
x = 1

def g(x):
    x = x + 10
    return x

print(g(x), x)
```

<details><summary>Worked solution</summary>

The file's frame binds x → 1 and g → a function. The call `g(x)` passes the value 1. The new frame binds its own local x → 1, then x → 11, and returns 11. The frame is thrown away. The file's x was never touched: it is still 1. It prints `11 1`.

</details>

## T.16 Changing an argument versus returning a new value; default arguments

**In plain words.** Calling a function binds its parameter to the *same object* as the argument; no copy is made (T.12). So a function that changes a mutable argument, with `append` or an index assignment, changes the caller's object too. That is **mutating** the argument. A function can instead build a new object and return it, leaving the argument alone. Both styles are legitimate. The danger is not knowing which one a function does.

A **default argument** is a value written in the `def` line, as in `def remember(item, seen=[]):`. If a call leaves that argument out, the parameter is bound to the default. Python makes the default value **once**, when the `def` line runs, not at every call ([Function definitions](https://docs.python.org/3.13/reference/compound_stmts.html#function-definitions) [from docs]). If the default is mutable, such as a list, every call that leaves it out gets the same single list. Changes pile up across calls. This is the **mutable-default pitfall**. The fix is to use `None` as the default and make a new list inside the body.

**Say it aloud.** `items.append(x)` inside a function is "append x to the caller's list, the object items is bound to". `return items + [x]` is "make a new list from items and x, and return it". `def remember(item, seen=[]):` is "define remember; its default for seen is one list, made now, shared by every call that leaves seen out".

**How to think.**

1. At the call, write which caller object each parameter shares.
2. Inside the body, does a line change that shared object (mutation) or make a new one?
3. Mutation: change the caller's names in your table too.
4. For a default, ask: is it mutable? Then it is one object, made at the `def` line; carry its contents from call to call.

**Worked by hand.** Item `mutate-vs-return`. a is bound to the list `[1]`. `add_mutating(a, 2)`: items is bound to that same list; `append(2)` makes it `[1, 2]`, which a sees. `add_returning(a, 3)`: `items + [x]` builds a new list `[1, 2, 3]` and returns it; a's list stays `[1, 2]`. b is bound to the new list. It prints `[1, 2] [1, 2, 3]`.

**Python, line by line.** Item `mutate-vs-return`. Predict the line.

```python
def add_mutating(items, x):
    items.append(x)

def add_returning(items, x):
    return items + [x]

a = [1]
add_mutating(a, 2)
b = add_returning(a, 3)
print(a, b)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item mutate-vs-return
```

```text
[1, 2] [1, 2, 3]
```

<!-- trace: mutate-vs-return -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "define add_mutating." | `add_mutating → function add_mutating` | |
| 4 | "define add_returning." | `add_returning → function add_returning` | |
| 7 | "a is now bound to a new list holding 1." | `a → [1]` | |
| 8 | "call add_mutating with a's list and 2." | | |
| call | "new frame: items is bound to the same list as a; x to 2." | | |
| 2 (in add_mutating) | "append 2 to that shared list." | `items → [1, 2] (same object as a in the file)` | |
| return | "no return statement: hand back None." | | |
| 8 (back) | "back in line 8: a's list now holds 1, 2." | `a → [1, 2]` | |
| 9 | "call add_returning with a's list and 3." | | |
| call | "new frame: items is bound to a's list; x to 3." | | |
| 5 (in add_returning) | "items plus the list holding 3 makes a new list, 1, 2, 3; return it." | | |
| return | "hand back the new list." | | |
| 9 (back) | "b is now bound to the new list." | `b → [1, 2, 3]` | |
| 10 | "print a and b." | | `[1, 2] [1, 2, 3]` |

The machine flags the sharing across frames: `(same object as a in the file)` means the parameter `items` and the global name `a` are bound to one list.

**The mutable-default pitfall, for real.** Item `mutable-default`. Predict both lines.

```python
def remember(item, seen=[]):
    seen.append(item)
    return seen

print(remember("a"))
print(remember("b"))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item mutable-default
```

```text
['a']
['a', 'b']
```

<!-- trace: mutable-default -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "define remember; make its default list now, empty. It is shared by every call that leaves seen out." | `remember → function remember` | |
| 5 | "call remember with a; leave seen out." | | |
| call | "item is bound to a; seen is bound to the default list, now empty." | | |
| 2 (in remember) | "append a to the default list." | `seen → ['a']` | |
| 3 (in remember) | "return that list." | | |
| return | "hand back the default list." | | |
| 5 (back) | "print it." | | `['a']` |
| 6 | "call remember with b; leave seen out." | | |
| call | "seen is bound to the same default list, which still holds a." | | |
| 2 (in remember) | "append b to it." | `seen → ['a', 'b']` | |
| 3 (in remember) | "return that list." | | |
| return | "hand back the default list." | | |
| 6 (back) | "print it." | | `['a', 'b']` |

Look at the second `call` row in the machine trace: `seen=['a']`. The "fresh" default was not fresh. The fix, item `default-fixed`:

```python
def remember(item, seen=None):
    if seen is None:
        seen = []
    seen.append(item)
    return seen

print(remember("a"))
print(remember("b"))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item default-fixed
```

```text
['a']
['b']
```

<!-- trace: default-fixed -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "define remember; its default for seen is None." | `remember → function remember` | |
| 7 | "call remember with a." | | |
| call | "item is bound to a; seen to None." | | |
| 2 (in remember) | "is seen None? Yes." | | |
| 3 (in remember) | "seen is now bound to a new empty list, made in this call." | `seen → []` | |
| 4 (in remember) | "append a." | `seen → ['a']` | |
| 5 (in remember) | "return it." | | |
| return | "hand back the list holding a." | | |
| 7 (back) | "print it." | | `['a']` |
| 8 | "call remember with b." | | |
| call | "item is bound to b; seen to None." | | |
| 2 (in remember) | "is seen None? Yes." | | |
| 3 (in remember) | "seen is now bound to another new empty list." | `seen → []` | |
| 4 (in remember) | "append b." | `seen → ['b']` | |
| 5 (in remember) | "return it." | | |
| return | "hand back the list holding b." | | |
| 8 (back) | "print it." | | `['b']` |

`seen is None` uses `is`, the identity test from T.12. There is only one None object ([None](https://docs.python.org/3.13/reference/datamodel.html#none) [from docs]), so `is None` is the standard way to ask "was this left out?"

**Common mistake.** Writing `def f(x, items=[]):` and expecting a new empty list at every call. Catch it at the `def` row of your trace: write "default list made now, once". The [Python primer, Check yourself 2](00_primer_python.md) asks the same question.

`result.sort()` reorders the list that `result` refers to, in place. For numbers, the default order is ascending, from smallest to largest. It returns `None`. Say it aloud as "sort this list in place".

**Check yourself.** Is `sort_copy` safe for the caller's list? What does the program print?

```python
def sort_copy(values):
    result = values.copy()
    result.sort()
    return result

data = [3, 1, 2]
s = sort_copy(data)
print(data, s)
```

<details><summary>Worked solution</summary>

`values` shares data's list. `values.copy()` makes a new list, and `result` is bound to it. `result.sort()` puts the new list in order: `[1, 2, 3]`. The caller's list was never touched. It prints `[3, 1, 2] [1, 2, 3]`. Without the `.copy()`, `sort()` would have reordered data itself.

</details>

## T.17 Reading a traceback from the bottom up

**In plain words.** When a line cannot be done, Python **raises an exception**: it stops the program and prints a **traceback**. A traceback lists the calls that were active when the error happened, in the order they were made. The first entry is the outermost: the line in the file that started everything. The last entry is the innermost: the line where the error actually happened. The very last line names the **exception type** (such as `KeyError`) and a message.

Read it **from the bottom up**: first the last line (what went wrong), then the entry just above it (where), then further up (how the program got there). Each entry has two lines: `File "...", line N, in NAME` says the file, line number and function (`<module>` means the top level of the file); the next line shows that source line. In Python 3.11 and later, the `~~~^^^` marks underline the part of the line that failed ([What's New In Python 3.11](https://docs.python.org/3.13/whatsnew/3.11.html#whatsnew311-pep657) [from docs]). In the tracebacks of this section, `^` marks the operation that failed and `~` the parts around it. The documentation shows these marks without a legend.

> **Mental model:** A traceback is the trace table's call stack at the moment of the crash, printed with the outermost call first. You read it the way you'd climb back out of nested calls: start inside, move outward.

**Say it aloud.** "The last line says TypeError: can only concatenate str, not int, to str. The entry above it says line 2, in describe. The entry above that says line 4, at the top level of the file, which called describe."

**How to think.** For every traceback, answer three questions in order:

1. **What is Python telling me?** Read the last line: the exception type and its message.
2. **Where do I look?** The entry just above the last line: file, line number, function name, and the underlined part.
3. **How do I fix it?** Trace the values on that line by hand. Find which value is not what the line needs. Then follow the entries upward to find where that value came from.

The five exception types you will meet most:

| Exception | What it means |
|---|---|
| `NameError` | A name is used that is not bound in any frame that can see it. Often a typo. |
| `TypeError` | An operation got a value of the wrong type, such as adding a string and an int. |
| `IndexError` | For a list of length n, an integer index is less than −n or greater than or equal to n. Negative indexes down to −n are valid; an empty list has no valid index. |
| `KeyError` | A dictionary lookup used a key that is not there. |
| `ZeroDivisionError` | A division (or `%`) by zero. |

**Worked by hand.** Before running anything, read the `err-type` traceback below as a sentence, bottom up. Last line: "TypeError: can only concatenate str (not int) to str", so `+` met a string on its left and an int on its right. Entry above: "line 2, in describe", the line `return name + " is " + age`. Trace that line with the call's values: name is `"Ada"`, age is 36. `"Ada" + " is "` is `"Ada is "`, a string; then `"Ada is " + 36` is string plus int. That is the failing `+`. Entry above that: "line 4, in `<module>`", the call `describe("Ada", 36)`, which is where the int came from. Three entries, three questions answered.

**Python, line by line.** Each example below ran for real. Predict the last line of each traceback before you run it. The script prints the traceback on standard output; a plain `python file.py` prints it on standard error ([sys.excepthook](https://docs.python.org/3.13/library/sys.html#sys.excepthook) [from docs]), and its `File` lines show the full path of your file instead of the bare file name. The tests check that the two are otherwise identical.

**1. NameError.** Item `err-name`.

```python
total = 0
for price in [3, 4]:
    total = total + price
print(totl)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item err-name
```

```text
Traceback (most recent call last):
  File "err_name.py", line 4, in <module>
    print(totl)
          ^^^^
NameError: name 'totl' is not defined. Did you mean: 'total'?
```

- *What Python is telling me:* no name `totl` exists. It even suggests `total`.
- *Where to look:* line 4, at the top level of the file; the underline is under `totl`.
- *How I fix it:* the loop bound `total`, not `totl`; this is a typo. Write `print(total)`. The program then prints 7.

**2. TypeError.** Item `err-type`.

```python
def describe(name, age):
    return name + " is " + age

print(describe("Ada", 36))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item err-type
```

```text
Traceback (most recent call last):
  File "err_type.py", line 4, in <module>
    print(describe("Ada", 36))
          ~~~~~~~~^^^^^^^^^^^
  File "err_type.py", line 2, in describe
    return name + " is " + age
           ~~~~~~~~~~~~~~^~~~~
TypeError: can only concatenate str (not "int") to str
```

- *What Python is telling me:* `+` was asked to join a string and an int, and refuses.
- *Where to look:* bottom entry, line 2 in `describe`. The `^` sits under the second `+`: the left side `name + " is "` is the string `"Ada is "`; the right side `age` is the int 36. The entry above shows the call on line 4 that passed 36.
- *How I fix it:* turn the number into text: `name + " is " + str(age)`, or use an f-string, `f"{name} is {age}"`. Either prints `Ada is 36`.

**3. IndexError.** Item `err-index`.

```python
def last_item(items):
    return items[len(items)]

print(last_item([4, 5, 6]))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item err-index
```

```text
Traceback (most recent call last):
  File "err_index.py", line 4, in <module>
    print(last_item([4, 5, 6]))
          ~~~~~~~~~^^^^^^^^^^^
  File "err_index.py", line 2, in last_item
    return items[len(items)]
           ~~~~~^^^^^^^^^^^^
IndexError: list index out of range
```

- *What Python is telling me:* an index is outside the list.
- *Where to look:* line 2 in `last_item`. Trace it: `len(items)` is 3, so the line asks for `items[3]`. The nonnegative indexes are 0, 1, 2.
- *How I fix it:* this is the off-by-one error from T.9 and T.11. Use `items[len(items) - 1]` or `items[-1]`. Either returns 6 for this list. Both still raise `IndexError` for an empty list, which has no last element.

**4. KeyError.** Item `err-key`. The first call works; predict where the second one fails.

```python
counts = {"a": 2, "b": 1}

def count_of(letter):
    return counts[letter]

print(count_of("a"))
print(count_of("c"))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item err-key
```

```text
2
Traceback (most recent call last):
  File "err_key.py", line 7, in <module>
    print(count_of("c"))
          ~~~~~~~~^^^^^
  File "err_key.py", line 4, in count_of
    return counts[letter]
           ~~~~~~^^^^^^^^
KeyError: 'c'
```

- *What Python is telling me:* the key `'c'` is not in the dictionary. The message of a `KeyError` is just the missing key.
- *Where to look:* line 4 in `count_of`, the lookup `counts[letter]`. The entry above shows line 7 passed `"c"`. Line 6 had already worked and printed 2: output before a traceback is real output.
- *How I fix it:* decide what a missing letter should mean. If it means "seen zero times", write `return counts.get(letter, 0)`. Then the second call prints 0.

`count_of` reads the global name `counts` without assigning it. A function can read a global name when it has no local name with that spelling.

`sum(values)` adds the numbers in `values`, starting from zero. For an empty list, there is nothing to add, so `sum([])` is zero. Say it aloud as "the sum of values".

**5. ZeroDivisionError.** Item `err-zero`.

```python
def mean(values):
    return sum(values) / len(values)

print(mean([2, 4]))
print(mean([]))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item err-zero
```

```text
3.0
Traceback (most recent call last):
  File "err_zero.py", line 5, in <module>
    print(mean([]))
          ~~~~^^^^
  File "err_zero.py", line 2, in mean
    return sum(values) / len(values)
           ~~~~~~~~~~~~^~~~~~~~~~~~~
ZeroDivisionError: division by zero
```

- *What Python is telling me:* something was divided by zero.
- *Where to look:* line 2 in `mean`; the `^` is under `/`. Trace it for the second call: `sum([])` is 0 and `len([])` is 0, so the line asks for 0 / 0.
- *How I fix it:* the mean of an empty list is not defined, so the function must decide. Either refuse clearly (T.18 shows `assert`), or return a marker such as `None` when `len(values) == 0`.

The machine tracer shows the same crash as rows: the call opens, line 2 runs, the call stops with an error instead of returning.

<!-- trace: err-zero -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "define mean." | `mean → function mean` | |
| 4 | "call mean with 2, 4." | | |
| call | "values is bound to the list 2, 4." | | |
| 2 (in mean) | "6 divided by 2 is 3.0; return it." | | |
| return | "hand back 3.0." | | |
| 4 (back) | "print 3.0." | | `3.0` |
| 5 | "call mean with the empty list." | | |
| call | "values is bound to the empty list." | | |
| 2 (in mean) | "0 divided by 0: Python raises ZeroDivisionError." | | |
| raise | "mean stops with an error; it returns nothing." | | |
| error | "ZeroDivisionError: division by zero. The program ends." | | |

**Common mistake.** Reading only the first entry of the traceback, which is usually your top-level call, and searching there for the bug. The error happened at the bottom entry. Catch it by always saying the last line aloud first.

**Check yourself.** This program fails. Without running it: which exception, at which line, and what is the fix?

```python
names = ["ada", "alan"]
for i in range(3):
    print(names[i])
```

<details><summary>Worked solution</summary>

`range(3)` produces 0, 1, 2. `names` has nonnegative indexes 0 and 1. The loop prints `ada`, then `alan`, then asks for `names[2]`: `IndexError: list index out of range`, at line 3, in `<module>`. Fix: use `for name in names:` with the body `print(name)`. Both lines change, because the loop now supplies the name itself. Or keep `print(names[i])` and change the loop header to `for i in range(len(names)):`, so the range always matches the list.

</details>

## T.18 Debugging: `print`, `assert`, and the debugger

**In plain words.** A **bug** is a difference between what a program does and what you meant. **Debugging** is finding the line that causes it. Every method below does the same thing as a trace table: it makes hidden values visible at a chosen moment. Three tools:

- **`print` debugging**: add `print` lines that show values while the program runs. Label them, so you can tell them from real output, and remove them afterwards.
- **`assert condition, message`**: a line that states something you believe must be true. If the condition is true, nothing happens. If it is false, Python raises `AssertionError` with your message and stops right there, close to the cause ([The assert statement](https://docs.python.org/3.13/reference/simple_stmts.html#the-assert-statement) [from docs]).
- **The debugger, `pdb`**: `breakpoint()` pauses the program at that line and gives you a `(Pdb)` prompt ([pdb](https://docs.python.org/3.13/library/pdb.html) [from docs]). There you can print any value and move one line at a time. It is a trace table you fill in live.

**Say it aloud.** `assert len(words) > 0, "need at least one word"` is "I claim words is not empty; if not, stop with the message need at least one word". `breakpoint()` is "pause here and let me look".

**How to think.**

1. Write down the value you expected, by hand, for one small input.
2. Find the first moment where the program's value differs from yours. That is the moment to look at.
3. Choose the cheapest tool that shows that moment: a labelled `print` first; an `assert` for a belief that should always hold; the debugger when you need to look at many values or step into calls.
4. Change one thing, rerun, compare again.

**Worked by hand.** `average_length(["hi", "there"])` should be (2 + 5) / 2 = 3.5. Item `debug-print` returns 2.5. Something about `total` is wrong. By hand, total should be 2 after "hi" and 7 after "there". The print lines will show what the program actually holds.

**Python, line by line.** First, `print` debugging. Item `debug-print`. The line `total = len(w)` is the bug; the `print` on line 5 is the debugging line.

```python
def average_length(words):
    total = 0
    for w in words:
        total = len(w)
        print("debug:", w, total)
    return total / len(words)

print(average_length(["hi", "there"]))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item debug-print
```

```text
debug: hi 2
debug: there 5
2.5
```

<!-- trace: debug-print -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "define average_length." | `average_length → function average_length` | |
| 8 | "call average_length with hi, there." | | |
| call | "words is bound to the list hi, there." | | |
| 2 (in average_length) | "total is now bound to 0." | `total → 0` | |
| 3 (in average_length) | "w is now bound to hi." | `w → 'hi'` | |
| 4 (in average_length) | "total is now bound to the length of hi, 2." | `total → 2` | |
| 5 (in average_length) | "debug print." | | `debug: hi 2` |
| 3 (in average_length) | "w is now bound to there." | `w → 'there'` | |
| 4 (in average_length) | "total is now bound to the length of there, 5. The 2 is lost: I expected 7." | `total → 5` | |
| 5 (in average_length) | "debug print." | | `debug: there 5` |
| 3 (in average_length) | "no words left." | | |
| 6 (in average_length) | "5 divided by 2 is 2.5; return it." | | |
| return | "hand back 2.5." | | |
| 8 (back) | "print 2.5." | | `2.5` |

The second debug line shows 5 where you expected 7. Line 4 replaces total instead of adding to it. The fix is `total = total + len(w)`.

**`assert`.** Item `debug-assert` has the fix, plus an `assert` that refuses an empty list with a clear message instead of a `ZeroDivisionError`.

```python
def average_length(words):
    assert len(words) > 0, "need at least one word"
    total = 0
    for w in words:
        total = total + len(w)
    return total / len(words)

print(average_length(["hi", "there"]))
print(average_length([]))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item debug-assert
```

```text
3.5
Traceback (most recent call last):
  File "debug_assert.py", line 9, in <module>
    print(average_length([]))
          ~~~~~~~~~~~~~~^^^^
  File "debug_assert.py", line 2, in average_length
    assert len(words) > 0, "need at least one word"
           ^^^^^^^^^^^^^^
AssertionError: need at least one word
```

<!-- trace: debug-assert -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "define average_length." | `average_length → function average_length` | |
| 8 | "call it with hi, there." | | |
| call | "words is bound to hi, there." | | |
| 2 (in average_length) | "I claim the list is not empty: 2 > 0, true, carry on." | | |
| 3 (in average_length) | "total is now bound to 0." | `total → 0` | |
| 4 (in average_length) | "w is now bound to hi." | `w → 'hi'` | |
| 5 (in average_length) | "0 plus 2; total is now bound to 2." | `total → 2` | |
| 4 (in average_length) | "w is now bound to there." | `w → 'there'` | |
| 5 (in average_length) | "2 plus 5; total is now bound to 7." | `total → 7` | |
| 4 (in average_length) | "no words left." | | |
| 6 (in average_length) | "7 divided by 2 is 3.5; return it." | | |
| return | "hand back 3.5." | | |
| 8 (back) | "print 3.5." | | `3.5` |
| 9 | "call it with the empty list." | | |
| call | "words is bound to the empty list." | | |
| 2 (in average_length) | "I claim 0 > 0: false. Raise AssertionError." | | |
| raise | "the call stops with an error." | | |
| error | "AssertionError: need at least one word." | | |

The traceback's last line is your own message. An `assert` turns "the program did something strange later" into "the program stopped here, and told me why".

**The debugger.** Item `debug-pdb` has the original bug, now in a helper `score`, and a `breakpoint()` inside the loop.

```python
def score(word):
    return len(word)

def total_score(words):
    total = 0
    for w in words:
        breakpoint()
        total = score(w)
    return total

print(total_score(["hi", "there"]))
```

Run straight through, it prints 5 instead of 7. The script runs it that way, as the environment setting `PYTHONBREAKPOINT=0` does, which turns `breakpoint()` off ([PYTHONBREAKPOINT](https://docs.python.org/3.13/using/cmdline.html#envvar-PYTHONBREAKPOINT) [from docs]):

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item debug-pdb
```

```text
5
```

Now save it as `work/day0/primer_python_tracing/code/debug_pdb.py` and run it yourself with `.venv/bin/python work/day0/primer_python_tracing/code/debug_pdb.py`. At each `(Pdb)` prompt, type one command and press Enter. The five commands you need:

| Command | Read it as | What it does |
|---|---|---|
| `p expr` | "print" | Show the value of an expression, for example `p total`. |
| `n` | "next" | Run the current line, including any calls in it, and stop at the next line of this function. |
| `s` | "step" | Run the current line, but stop inside the first call it makes. |
| `c` | "continue" | Run until the next breakpoint, or to the end. |
| `q` | "quit" | Stop the program now. |

Here is a real session, typed into a pseudo-terminal. Each `(Pdb)` line shows the command typed. Each `> ...` line says where the program is paused: file, line number in parentheses, and function. The `->` line shows the line that will run next.

**[run here]** recorded session, saved in pdb_session_pty.txt (local/historical artifact omitted) (the folders above `code/` are shortened to `…`):

```text
> …/code/debug_pdb.py(7)total_score()
-> breakpoint()
(Pdb) p w
'hi'
(Pdb) p total
0
(Pdb) n
> …/code/debug_pdb.py(8)total_score()
-> total = score(w)
(Pdb) s
--Call--
> …/code/debug_pdb.py(1)score()
-> def score(word):
(Pdb) n
> …/code/debug_pdb.py(2)score()
-> return len(word)
(Pdb) p word
'hi'
(Pdb) c
> …/code/debug_pdb.py(7)total_score()
-> breakpoint()
(Pdb) p w
'there'
(Pdb) p total
2
(Pdb) n
> …/code/debug_pdb.py(8)total_score()
-> total = score(w)
(Pdb) n
> …/code/debug_pdb.py(6)total_score()
-> for w in words:
(Pdb) p total
5
(Pdb) q
Traceback (most recent call last):
  File "…/code/debug_pdb.py", line 11, in <module>
    print(total_score(["hi", "there"]))
          ~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "…/code/debug_pdb.py", line 6, in total_score
    for w in words:
             ^^^^^
  File "/usr/lib/python3.13/bdb.py", line 102, in trace_dispatch
    return self.dispatch_line(frame)
           ~~~~~~~~~~~~~~~~~~^^^^^^^
  File "/usr/lib/python3.13/bdb.py", line 129, in dispatch_line
    if self.quitting: raise BdbQuit
                      ^^^^^^^^^^^^^
bdb.BdbQuit
```

Read it as a live trace table. The program paused on line 7, the `breakpoint()` line itself, in the first iteration: w is `'hi'`, total is 0. `n` moved to line 8. `s` stepped into the call `score(w)`: `--Call--` marks the new frame, paused on its `def` line. `n` moved to line 2, where `p word` shows the parameter, `'hi'`. `c` ran on to the breakpoint in the second iteration: w is `'there'` and total is 2, which is correct so far. Two `n` commands ran line 7 and line 8. Now `p total` shows 5. You expected 2 + 5 = 7. Line 8 replaced the total instead of adding to it: same bug, found without editing a single `print` into the file. `q` stopped the program. pdb stops a program by raising `BdbQuit` ([bdb.BdbQuit](https://docs.python.org/3.13/library/bdb.html#bdb.BdbQuit) [from docs]), so the traceback after `q` is the debugger ending the run, not a new bug in your code.

**Common mistake.** Leaving `print` debugging lines or `breakpoint()` in a program you hand to someone else. A forgotten `breakpoint()` pauses their run, waiting for input. Catch it by searching your file for `debug:` and `breakpoint` before you finish.

**Check yourself.** In the session above, the program sat at line 8, `total = score(w)`, twice. The first time, `s` entered `score`. The second time, `n` did not. Why?

<details><summary>Worked solution</summary>

`n` runs the whole current line, including every call in it, and stops at the next line of the *same* function. `s` stops at the first line that runs inside a call made by the current line. In the first iteration, `s` at line 8 stopped inside `score`, on its `def` line. In the second iteration, `n` at line 8 ran `score` completely without stopping in it and paused at line 6, the next line of `total_score`.

</details>

## T.19 A class in its smallest useful form

**In plain words.** A **class** is a blueprint for a new type of object. An **instance** is one object made from the blueprint. Calling the class, as in `Counter(10)`, makes a new instance. An **attribute** is a name stored on an instance, written `c.count` and read "c's count". A **method** is a function defined inside the class; you call it through an instance, as in `c.add(5)`.

The method `__init__` (read "dunder init", for "double underscore") is special: Python calls it automatically, right after it makes a new instance, to set the instance's first attributes ([object.\_\_init\_\_](https://docs.python.org/3.13/reference/datamodel.html#object.__init__) [from docs]). Every method's first parameter is, by convention, named `self` ([Classes: method objects](https://docs.python.org/3.13/tutorial/classes.html#method-objects) [from docs]). When you write `c.add(5)`, Python calls `add` with `self` bound to c and `amount` bound to 5. So `self.count` inside the method means "this instance's count". You will see exactly this shape in every PyTorch model: a class, an `__init__` that stores the layers as attributes, and a method that uses them ([Chapter 4 §4.7](04_coding_from_zero.md), [the model-calls bridge, B.3](00_cs_foundations_python_model_calls.md)).

**Say it aloud.** `class Counter:` is "define a class named Counter". `c = Counter(10)` is "make a new Counter instance, run its init with start bound to 10, and bind c to the instance". Inside a method, read `self` as "this instance": `self.count = start` is "this instance's count is now bound to start". `c.add(5)` is "call add on c, with self bound to c and amount bound to 5".

**How to think.**

1. At the `class` line, Python runs the class body once: each `def` inside it binds a method name. Then the class name is bound to the class.
2. At `Counter(10)`, Python makes an empty instance, then calls `__init__` with self bound to that instance. Trace `__init__` as a nested block.
3. At `c.add(5)`, trace `add` as a nested block with self bound to c's instance.
4. A change to `self.count` changes the instance, and every name bound to it sees the change (T.12).

**Worked by hand.** The class body binds `__init__` and `add`; then Counter is bound to the class. `Counter(10)`: a new empty instance; `__init__` binds self to it and sets its count to 10; c is bound to the instance. `c.add(5)`: self is c's instance; count becomes 15; it returns 15, which line 10 ignores. Line 11: Python works out the print arguments left to right. `c.count` is 15. Then `c.add(1)` makes count 16 and returns 16. It prints `15 16`.

**Python, line by line.** Item `class-counter`. Predict the printed line.

```python
class Counter:
    def __init__(self, start):
        self.count = start

    def add(self, amount):
        self.count = self.count + amount
        return self.count

c = Counter(10)
c.add(5)
print(c.count, c.add(1))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item class-counter
```

```text
15 16
```

<!-- trace: class-counter -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "define a class Counter: run its body once." | | |
| call | "run the class body." | | |
| 1 (in class body) | "start the class body." | | |
| 2 (in class body) | "define the method __init__." | `__init__ → function __init__` | |
| 5 (in class body) | "define the method add." | `add → function add` | |
| return | "the class Counter is made." | | |
| 1 (back) | "Counter is now bound to the class." | `Counter → class Counter` | |
| 9 | "make a new Counter with 10." | | |
| call | "__init__ runs: self is bound to the new, empty instance; start to 10." | | |
| 3 (in __init__) | "this instance's count is now bound to 10." | `self → Counter(count=10)` | |
| return | "__init__ hands back None; Python hands back the instance." | | |
| 9 (back) | "c is now bound to the instance." | `c → Counter(count=10)` | |
| 10 | "call add on c with 5." | | |
| call | "self is bound to c's instance; amount to 5." | | |
| 6 (in add) | "this instance's count, 10, plus 5: count is now 15." | `self → Counter(count=15) (same object as c in the file)` | |
| 7 (in add) | "return this instance's count, 15." | | |
| return | "hand back 15. Line 10 does nothing with it." | | |
| 10 (back) | "c's instance now has count 15." | `c → Counter(count=15)` | |
| 11 | "work out the print arguments left to right: c's count is 15; then call add on c with 1." | | |
| call | "self is bound to c's instance; amount to 1." | | |
| 6 (in add) | "15 plus 1: count is now 16." | `self → Counter(count=16) (same object as c in the file)` | |
| 7 (in add) | "return 16." | | |
| return | "hand back 16." | | |
| 11 (back) | "print 15 and 16." | `c → Counter(count=16)` | `15 16` |

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item class-counter --trace
```

```text
step  line  code                                                changes after the line                                   output
1     1     class Counter:
2     │ →   run the class body of Counter
3     │ 1   class Counter:
4     │ 2   def __init__(self, start):                          __init__ → function __init__
5     │ 5   def add(self, amount):                              add → function add
6     │ ←   class Counter created
7     1     (back in line 1)                                    Counter → class Counter
8     9     c = Counter(10)
9     │ →   call Counter.__init__(self=Counter(), start=10)
10    │ 3   self.count = start                                  self → Counter(count=10)
11    │ ←   Counter.__init__ returns None
12    9     (back in line 9)                                    c → Counter(count=10)
13    10    c.add(5)
14    │ →   call Counter.add(self=Counter(count=10), amount=5)
15    │ 6   self.count = self.count + amount                    self → Counter(count=15) (same object as c in the file)
16    │ 7   return self.count
17    │ ←   Counter.add returns 15
18    10    (back in line 10)                                   c → Counter(count=15)
19    11    print(c.count, c.add(1))
20    │ →   call Counter.add(self=Counter(count=15), amount=1)
21    │ 6   self.count = self.count + amount                    self → Counter(count=16) (same object as c in the file)
22    │ 7   return self.count
23    │ ←   Counter.add returns 16
24    11    (back in line 11)                                   c → Counter(count=16)                                    15 16
```

Row 9 shows `self=Counter()`: when `__init__` starts, the instance exists but has no attributes yet. The tracer writes an instance as `Counter(count=...)` to show its attributes; plain Python would print something like `<__main__.Counter object at 0x...>`.

**Common mistake.** Forgetting `self.` and writing `count = start` in `__init__`. That binds a local name in `__init__`'s frame, which is thrown away at the return (T.15); the instance gets no attribute, and `c.count` later raises `AttributeError`. Catch it in your table: only `self.something = ...` changes the instance.

**Check yourself.** Two instances: what does this print?

```python
class Counter:
    def __init__(self, start):
        self.count = start

    def add(self, amount):
        self.count = self.count + amount
        return self.count

a = Counter(0)
b = Counter(100)
a.add(1)
b.add(a.add(2))
print(a.count, b.count)
```

<details><summary>Worked solution</summary>

a's instance starts at 0 and b's at 100: two separate objects. `a.add(1)`: a's count is 1. On the next line, the argument `a.add(2)` runs first: a's count is 3, and it returns 3. Then `b.add(3)`: b's count is 103. It prints `3 103`. Each `self` is whichever instance the method was called on.

</details>

## T.20 Importing a module, and `if __name__ == "__main__":`

**In plain words.** A **module** is a Python file whose names other files can use. `import math` finds the module `math`, runs it once, and binds the name `math` in your file to the module ([The import statement](https://docs.python.org/3.13/reference/simple_stmts.html#the-import-statement) [from docs]). Then `math.sqrt` means "the name sqrt inside the module math". Your own file is a module too: `import greet` runs `greet.py` (from the same folder) and binds `greet`.

Every module has a global name `__name__`, set by Python. When you run a file directly (`python greet.py`), that file's `__name__` is the string `"__main__"`. When another file imports it, its `__name__` is the module's own name, `"greet"`. So the block under `if __name__ == "__main__":` runs only when the file is run directly, not when it is imported ([\_\_main\_\_](https://docs.python.org/3.13/library/__main__.html) [from docs]). This lets one file offer functions to others and also work as a program. Most scripts in this repository end with that line, [trace_steps.py](../code/day0/trace_steps.py) included.

**Say it aloud.** `import greet` is "run greet.py once and bind greet to the module". `greet.greet("Alan")` is "call the function greet inside the module greet". `if __name__ == "__main__":` is "if this file is the one being run directly".

**How to think.**

1. At an `import` line, the imported file runs from its top, once. Trace it as a nested block, with `__name__` set to the module's name.
2. Note which lines in it print: those prints happen during the import.
3. Then bind the module name in your file.
4. For a main guard, ask: is this file run directly (then `"__main__"`) or imported (then its own name)?

**Worked by hand.** Run `greet.py` directly: line 1 defines greet; line 4 prints `__name__ is __main__`; the guard is true, so it prints `hello Ada`. Now run `use_greet.py`, which imports greet. The import runs greet.py with `__name__` bound to `"greet"`: line 4 prints `__name__ is greet`; the guard is false, so `hello Ada` is not printed. Back in use_greet.py, the next line prints `hello Alan`.

**Python, line by line.** Item `greet`; save it as `work/day0/primer_python_tracing/code/greet.py`.

```python
def greet(name):
    return "hello " + name

print("__name__ is", __name__)
if __name__ == "__main__":
    print(greet("Ada"))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item greet
```

```text
__name__ is __main__
hello Ada
```

<!-- trace: greet -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "define greet." | `greet → function greet` | |
| 4 | "print the module's name: run directly, so __main__." | | `__name__ is __main__` |
| 5 | "is __name__ equal to __main__? Yes, enter." | | |
| 6 | "call greet with Ada and print the result." | | |
| call | "name is bound to Ada." | | |
| 2 (in greet) | "return hello joined to Ada." | | |
| return | "hand back hello Ada." | | |
| 6 (back) | "print it." | | `hello Ada` |

Item `use-greet`; save it beside greet.py as `use_greet.py` and run `use_greet.py`. (The script builds the module `greet` from the item above, as `import greet` would; the tests check this against the real two-file run.)

```python
import greet

print(greet.greet("Alan"))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item use-greet
```

```text
__name__ is greet
hello Alan
```

The first line came from greet.py's line 4, during the import. `hello Ada` did not appear: inside the import, `__name__` was `"greet"`, so the guarded block was skipped. `--trace` refuses this item, because its tracer follows one file only; trace it by hand as two blocks.

**Common mistake.** Naming your own file after a module you import, such as `random.py`. `import random` then finds your file first, because Python searches the script's own folder before the standard library ([The module search path](https://docs.python.org/3.13/tutorial/modules.html#the-module-search-path) [from docs]). Here is a real run of a two-line `random.py` that tries to use the standard library's `random`:

**[run here]** saved in shadow_random_module.txt (local/historical artifact omitted), folder shortened to `…`:

```text
Traceback (most recent call last):
  File "…/shadow/random.py", line 1, in <module>
    import random
  File "…/shadow/random.py", line 2, in <module>
    print(random.randint(1, 6))
          ^^^^^^^^^^^^^^
AttributeError: module 'random' has no attribute 'randint' (consider renaming '…/shadow/random.py' since it has the same name as the standard library module named 'random' and prevents importing that standard library module)
```

Read it from the bottom: the module `random` that Python found has no `randint`, because it is your own file, importing itself. Python 3.13 even names the cause ([What's New In Python 3.13: improved error messages](https://docs.python.org/3.13/whatsnew/3.13.html#improved-error-messages) [from docs]). Catch it by never giving a file the name of a module you use; this primer renamed its own items `value_types.py` and `if_elif.py` for that reason (`types` is a standard-library module).

**Check yourself.** A file `tools.py` contains `print("loading tools")`, a function `def twice(x): return 2 * x`, and a main guard that prints `twice(21)`. What does `python tools.py` print? What does a file containing `import tools` and `print(tools.twice(4))` print?

<details><summary>Worked solution</summary>

Run directly: `loading tools`, then the guard is true, so `42`. Imported: the import runs tools.py once with `__name__` equal to `"tools"`: it prints `loading tools`; the guard is false, so no 42. Then the importing file prints `8`.

</details>

## T.21 The whole program: counting characters and pairs

**In plain words.** This program puts every idea together. It reads the string `"banana"`. It counts how often each character appears. Then it counts each **bigram**: a pair of neighbouring characters, such as `"ba"` and `"an"`. Finally it finds the most common pair. Bigram counts are the first step toward a **language model**: a program that predicts the next character from the characters before it. If `"an"` and `"na"` are the only pairs seen, then after an `a` the model has only ever seen an `n`. [Chapter 0 §0.3](00_foundations_ai_ml_deep_learning.md) measures a character bigram model, and [Chapter 16 §16.7](16_probability_and_information_theory.md) builds smoothed bigram models from exactly these counts.

**Say it aloud.** `for ch in text:` is "for each character ch in text". `if ch in char_counts:` is "is ch already a key of char_counts?" `text[i] + text[i + 1]` is "the character at i joined to the character after it". `bigram_counts.get(pair, 0) + 1` is "pair's count so far, or 0 if it is new, plus 1". `if n > best_count:` is "is this pair's count strictly bigger than the best so far?"

**How to think.**

1. Read the whole program once, top to bottom, and name its three parts from their comments. A **comment** starts with `#`; Python ignores everything from `#` to the end of the line ([Comments](https://docs.python.org/3.13/reference/lexical_analysis.html#comments) [from docs]), so comment lines never get a row.
2. For each loop, write out what it walks over: the characters `b a n a n a`; the indexes `range(5)`, that is 0 to 4; the dictionary's pairs in insertion order.
3. Trace one iteration fully. Then trace the rest, watching only the names that change.
4. At the end, predict every printed line exactly, quotes and braces included.

**Worked by hand.** Part 1. `b` is new: b → 1. `a` new: a → 1. `n` new: n → 1. `a` seen: a → 2. `n` seen: n → 2. `a` seen: a → 3. So `{'b': 1, 'a': 3, 'n': 2}`. Part 2. `len("banana") - 1` is 5, so i runs over 0 to 4. The pairs are `ba`, `an`, `na`, `an`, `na`. Counts: `{'ba': 1, 'an': 2, 'na': 2}`. The last index is 4, because i + 1 must still be a valid index (5); this is why the range stops at len − 1. Part 3. Start with best count 0. `ba` has 1 > 0: best is `ba`, 1. `an` has 2 > 1: best is `an`, 2. `na` has 2 > 2? No: a tie does not replace. The first pair with the highest count wins. Print `most common pair: an 2`.

**Python, line by line.** Item `bigrams`. Print its numbered source with `--show`, write your full trace table, then predict all three lines.

```python
text = "banana"
# 1. Count each character.
char_counts = {}
for ch in text:
    if ch in char_counts:
        char_counts[ch] = char_counts[ch] + 1
    else:
        char_counts[ch] = 1

# 2. Count each neighbouring pair (a bigram).
bigram_counts = {}
for i in range(len(text) - 1):
    pair = text[i] + text[i + 1]
    bigram_counts[pair] = bigram_counts.get(pair, 0) + 1

# 3. Find the most common pair; the first one found wins a tie.
best_pair = ""
best_count = 0
for pair, n in bigram_counts.items():
    if n > best_count:
        best_pair = pair
        best_count = n
print(char_counts)
print(bigram_counts)
print("most common pair:", best_pair, best_count)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item bigrams
```

```text
{'b': 1, 'a': 3, 'n': 2}
{'ba': 1, 'an': 2, 'na': 2}
most common pair: an 2
```

The full trace. 54 rows; comment lines and blank lines get none.

<!-- trace: bigrams -->

| Line | What I say aloud | Names → values | Output |
|---|---|---|---|
| 1 | "text is now bound to banana." | `text → 'banana'` | |
| 3 | "char_counts is now bound to an empty dictionary." | `char_counts → {}` | |
| 4 | "first character: ch is now bound to b." | `ch → 'b'` | |
| 5 | "is b a key yet? No." | | |
| 8 | "else: insert b with count 1." | `char_counts → {'b': 1}` | |
| 4 | "ch is now bound to a." | `ch → 'a'` | |
| 5 | "is a a key? No." | | |
| 8 | "insert a with 1." | `char_counts → {'b': 1, 'a': 1}` | |
| 4 | "ch is now bound to n." | `ch → 'n'` | |
| 5 | "is n a key? No." | | |
| 8 | "insert n with 1." | `char_counts → {'b': 1, 'a': 1, 'n': 1}` | |
| 4 | "ch is now bound to a." | `ch → 'a'` | |
| 5 | "is a a key? Yes." | | |
| 6 | "a's count 1 plus 1: a is now 2." | `char_counts → {'b': 1, 'a': 2, 'n': 1}` | |
| 4 | "ch is now bound to n." | `ch → 'n'` | |
| 5 | "is n a key? Yes." | | |
| 6 | "n is now 2." | `char_counts → {'b': 1, 'a': 2, 'n': 2}` | |
| 4 | "ch is now bound to a." | `ch → 'a'` | |
| 5 | "is a a key? Yes." | | |
| 6 | "a is now 3." | `char_counts → {'b': 1, 'a': 3, 'n': 2}` | |
| 4 | "no characters left; leave the loop." | | |
| 11 | "bigram_counts is now bound to an empty dictionary." | `bigram_counts → {}` | |
| 12 | "range of 6 minus 1, so 0 to 4: i is now bound to 0." | `i → 0` | |
| 13 | "text at 0 joined to text at 1: b and a." | `pair → 'ba'` | |
| 14 | "ba's count so far is 0; plus 1." | `bigram_counts → {'ba': 1}` | |
| 12 | "i is now bound to 1." | `i → 1` | |
| 13 | "a and n." | `pair → 'an'` | |
| 14 | "an is new: 1." | `bigram_counts → {'ba': 1, 'an': 1}` | |
| 12 | "i is now bound to 2." | `i → 2` | |
| 13 | "n and a." | `pair → 'na'` | |
| 14 | "na is new: 1." | `bigram_counts → {'ba': 1, 'an': 1, 'na': 1}` | |
| 12 | "i is now bound to 3." | `i → 3` | |
| 13 | "a and n again." | `pair → 'an'` | |
| 14 | "an so far 1; plus 1 is 2." | `bigram_counts → {'ba': 1, 'an': 2, 'na': 1}` | |
| 12 | "i is now bound to 4." | `i → 4` | |
| 13 | "n and a again." | `pair → 'na'` | |
| 14 | "na so far 1; plus 1 is 2." | `bigram_counts → {'ba': 1, 'an': 2, 'na': 2}` | |
| 12 | "range used up; leave the loop." | | |
| 17 | "best_pair is now bound to the empty string." | `best_pair → ''` | |
| 18 | "best_count is now bound to 0." | `best_count → 0` | |
| 19 | "first pair: ba with count 1." | `pair → 'ba'`, `n → 1` | |
| 20 | "is 1 greater than 0? Yes." | | |
| 21 | "best_pair is now bound to ba." | `best_pair → 'ba'` | |
| 22 | "best_count is now bound to 1." | `best_count → 1` | |
| 19 | "next: an with 2." | `pair → 'an'`, `n → 2` | |
| 20 | "is 2 greater than 1? Yes." | | |
| 21 | "best_pair is now bound to an." | `best_pair → 'an'` | |
| 22 | "best_count is now bound to 2." | `best_count → 2` | |
| 19 | "next: na with 2. n is bound to 2 again, the same value." | `pair → 'na'` | |
| 20 | "is 2 greater than 2? No: skip lines 21 and 22." | | |
| 19 | "no pairs left; leave the loop." | | |
| 23 | "print char_counts." | | `{'b': 1, 'a': 3, 'n': 2}` |
| 24 | "print bigram_counts." | | `{'ba': 1, 'an': 2, 'na': 2}` |
| 25 | "print the best pair and its count." | | `most common pair: an 2` |

Two rows deserve a second look. On the third run of line 19, n is bound to 2 again; in this run the machine shows no change for n because both its object and its displayed value stayed the same (T.4). On the last run of line 20, the tie `2 > 2` is false, which is why `an`, found first, stays the best. Check your table against the machine's with `--item bigrams --trace`.

**Common mistake.** Writing `range(len(text))` in part 2. On the last index, 5, `text[i + 1]` asks for `text[6]`, which does not exist: `IndexError: string index out of range`. Catch it by tracing the last iteration of every loop that uses `i + 1`.

**Check yourself: three modifications, each with a worked solution.** Predict first; then run the item to check.

**Exercise 1.** Change `text` to `"abracadabra"` and keep only part 2. What is `bigram_counts`?

<details><summary>Worked solution</summary>

`"abracadabra"` has 11 characters, so i runs over 0 to 9, giving 10 pairs: `ab br ra ac ca ad da ab br ra`. New pairs are added in the order they first appear; repeats increase a count. Item `bigrams-ex1`:

```python
text = "abracadabra"
bigram_counts = {}
for i in range(len(text) - 1):
    pair = text[i] + text[i + 1]
    bigram_counts[pair] = bigram_counts.get(pair, 0) + 1
print(bigram_counts)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item bigrams-ex1
```

```text
{'ab': 2, 'br': 2, 'ra': 2, 'ac': 1, 'ca': 1, 'ad': 1, 'da': 1}
```

The counts add up to 10, one per pair position: 2 + 2 + 2 + 1 + 1 + 1 + 1 = 10.

</details>

**Exercise 2.** Turn the counts from Exercise 1 into next-character probabilities after `a`. The probability that character x follows `a` is the count of the pair `a`x divided by the total count of all pairs that start with `a`.

<details><summary>Worked solution</summary>

The pairs starting with `a` are `ab` (2), `ac` (1) and `ad` (1): total 4. So b follows a with probability 2/4 = 0.5, c with 1/4 = 0.25, d with 1/4 = 0.25. They add up to 1, as probabilities of all the possible next characters must. The program makes two passes over the pairs: first to add up the total, then to divide. `pair[0]` is the first character of the pair and `pair[1]` the second. Item `bigrams-ex2`:

```python
bigram_counts = {"ab": 2, "br": 2, "ra": 2, "ac": 1, "ca": 1, "ad": 1, "da": 1}
after_a = 0
for pair, n in bigram_counts.items():
    if pair[0] == "a":
        after_a = after_a + n
for pair, n in bigram_counts.items():
    if pair[0] == "a":
        print(pair[1], "follows a with probability", n / after_a)
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item bigrams-ex2
```

```text
b follows a with probability 0.5
c follows a with probability 0.25
d follows a with probability 0.25
```

This table of probabilities is a complete, tiny language model for "what comes after a".

</details>

**Exercise 3.** Move part 2 into a function `count_bigrams(text)` that returns the dictionary. Call it on `"banana"`, `"aaa"` and `"a"`. Predict all three results, including the edge cases.

<details><summary>Worked solution</summary>

Each call gets its own frame and its own empty `counts` (T.15), so results never mix. `"aaa"` has pairs at i = 0 and 1, both `aa`: `{'aa': 2}`. `"a"` has length 1, so `range(0)` is empty, the loop body never runs, and the function returns the empty dictionary `{}`. Item `bigrams-ex3`:

```python
def count_bigrams(text):
    counts = {}
    for i in range(len(text) - 1):
        pair = text[i] + text[i + 1]
        counts[pair] = counts.get(pair, 0) + 1
    return counts

print(count_bigrams("banana"))
print(count_bigrams("aaa"))
print(count_bigrams("a"))
```

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/trace_steps.py --item bigrams-ex3
```

```text
{'ba': 1, 'an': 2, 'na': 2}
{'aa': 2}
{}
```

Check the frames with `--item bigrams-ex3 --trace`: each `call` row starts a block whose first change is `counts → {}`. What would `count_bigrams("")` return? `len("") - 1` is −1, and `range(-1)` is empty, so again `{}`.

</details>

Now go back to the 🔬 Do block: write your trace tables for the four programs and save your `after_` predictions.

## 📓 Act: the researcher's log

Create or append to `work/day0/primer_python_tracing/log.md`, using the [research log format](../code/research/research_log_template.md):

```text
### Day 0: tracing Python, cold reading versus a trace table
Date (with timezone), machine:
Question: does a trace table make my output predictions more exact?
Prediction (written before running): before ____ of ____ lines; after ____ of ____ lines
Result: before ____ of ____ (range across programs ____); after ____ of ____ (range ____); raw: work/day0/primer_python_tracing/compare.txt
Surprise (the line I got wrong, and the idea behind it):
Prediction score (hit = both numbers within 2 lines; near = one within 2; miss = neither): ____
Next (the section I will reread, or a harder program to trace):
Critique and my response:
```

**Score the prediction** against the lines you wrote before running. Name the idea behind each line you missed: aliasing, default arguments, call frames, or tie-breaking.

**Open questions** (one line each):

1. How does Python decide which names a function can see: its own frame, the file's names, or both? The [model-calls bridge, B.1](00_cs_foundations_python_model_calls.md) and [Chapter 4 §4.3](04_coding_from_zero.md) take the next step.
2. Why does `dict` keep insertion order, and what changes for a `set`? The [CS foundations course](00_cs_foundations_1_complexity_and_data_structures.md) covers how these structures are stored.
3. How would you turn bigram counts into a program that generates new text, and what should it do with a pair it never saw? [Chapter 16 §16.7](16_probability_and_information_theory.md) introduces smoothing for exactly that case.

**Submit for critique.** Render the prompt with your log entry and comparison file, then paste it into Claude or Codex. Use the Day 0 variant of [critique_prompt.md](../code/research/critique_prompt.md) and ask for a review against [rubric.md](../code/research/rubric.md), dimensions 1 (claim precision) and 5 (next-step quality). Ask whether four programs support your claim.

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: tracing Python/,$p' work/day0/primer_python_tracing/log.md)" ABSTRACT=none RESULTS=none \
  RAW="$(cat work/day0/primer_python_tracing/compare.txt)" > work/day0/primer_python_tracing/critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry.

**Done when** this prints `ok` (it fails on a fresh clone):

```bash
test -s work/day0/primer_python_tracing/compare.txt && test -s work/day0/primer_python_tracing/critique_prompt.txt \
  && grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' work/day0/primer_python_tracing/log.md && echo ok
```

## ✅ Check yourself

1. Read `x = x + 1` aloud, correctly. *"Work out x plus 1 with x's current value; x is now bound to the result." Not "x equals x plus 1", which is false as a statement of mathematics.*
2. What is the difference between `=` and `==`? *`=` binds a name and produces no answer. `==` asks whether two values are equal and produces True or False.*
3. Why does a trace table have a row per line that runs, not per line in the file? *Because an `if` skips lines and a loop repeats them; the table records time, not the file's layout.*
4. What does `range(2, 7)` produce, and how many integers? *2, 3, 4, 5, 6: five integers, 7 − 2. The stop is excluded.*
5. After `b = a` with a list, does `b.append(1)` change `a`? *Yes: both names are bound to one list object. `b = a.copy()` would make a separate list.*
6. A function prints its result but has no `return`. What does the call evaluate to? *None. The printed text was shown, but nothing was handed back.*
7. Why is `def f(items=[]):` dangerous? *The default list is made once, at the `def` line, and shared by every call that omits the argument, so changes pile up.*
8. In which order do you read a traceback? *Bottom up: the last line says what went wrong; the entry above it says where; the entries further up say how the program got there.*
9. What do `n` and `s` do differently in pdb? *`n` runs the whole current line, calls included, and stops at the next line of the same function. `s` stops inside the first call the line makes.*
10. When does the block under `if __name__ == "__main__":` run? *Only when the file is run directly. When the file is imported, `__name__` is the module's name and the block is skipped.*

## Sources

All URLs were opened on 2026-12-08. The repository's interpreter is Python 3.13.5, so every documentation link goes to the 3.13 pages. Every program output in this primer came from a run on the laptop; the sources below support the statements about how Python behaves in general.

**Primary sources**

1. *The Python Language Reference*, release 3.13, Python Software Foundation, <https://docs.python.org/3.13/reference/index.html>. Pages used: [Lexical analysis](https://docs.python.org/3.13/reference/lexical_analysis.html) (comments, quotes, f-strings, float literals; T.2, T.6, T.21); [Data model](https://docs.python.org/3.13/reference/datamodel.html) (identity, type and value of an object, mutable and immutable types, the single `None` object, `__init__`; T.2, T.11, T.12, T.16, T.19); [Execution model](https://docs.python.org/3.13/reference/executionmodel.html) (names and binding, local and global names, `NameError`, execution frames; T.3, T.15, T.17); [Expressions](https://docs.python.org/3.13/reference/expressions.html) (left-to-right evaluation, operator precedence, `/`, `//` and `%`, comparisons, `is`, calls; T.5, T.12, T.14, T.19); [Simple statements](https://docs.python.org/3.13/reference/simple_stmts.html) (assignment, expression statements in interactive mode, `assert`, `return`, `import`; T.3, T.6, T.14, T.18, T.20); [Compound statements](https://docs.python.org/3.13/reference/compound_stmts.html) (`if`, `while`, `for`, function definitions and default values, class definitions; T.7 to T.10, T.14, T.16, T.19). The `assert` page also states that `assert` lines do nothing when Python runs with the `-O` option; this primer never uses `-O`.
2. *The Python Standard Library*, release 3.13, Python Software Foundation, <https://docs.python.org/3.13/library/index.html>. Pages used: [Built-in Functions](https://docs.python.org/3.13/library/functions.html) (`id`, `print`, `type`, `len`, `bool`, `enumerate`, `zip`, `breakpoint`; T.1, T.2, T.6, T.7, T.10, T.12, T.18); [Built-in Types](https://docs.python.org/3.13/library/stdtypes.html) (truth value testing, numeric operations, comparisons, sequence operations, lists, ranges, dictionaries and their insertion order, the null object; T.2, T.5, T.7, T.9, T.11, T.13, T.16); [Built-in Exceptions](https://docs.python.org/3.13/library/exceptions.html) (`SyntaxError`, `NameError`, `TypeError`, `IndexError`, `KeyError`, `ZeroDivisionError`, `AssertionError`, `AttributeError`, `KeyboardInterrupt`; T.1, T.7, T.8, T.13, T.17 to T.19); [sys](https://docs.python.org/3.13/library/sys.html) (`settrace`, `displayhook`, `excepthook`, `path`, `breakpointhook`; T.4, T.6, T.17, T.18, T.20); [pdb](https://docs.python.org/3.13/library/pdb.html) (the `(Pdb)` prompt and the commands `p`, `n`, `s`, `c`, `q`; T.18); [bdb](https://docs.python.org/3.13/library/bdb.html) (`BdbQuit`; T.18); [signal](https://docs.python.org/3.13/library/signal.html) (the interrupt signal becomes `KeyboardInterrupt`; T.8); [\_\_main\_\_](https://docs.python.org/3.13/library/__main__.html) (`__name__` and the main guard; T.20).
3. *The Python Tutorial*, release 3.13, Python Software Foundation, <https://docs.python.org/3.13/tutorial/index.html>. Pages used: [An Informal Introduction to Python](https://docs.python.org/3.13/tutorial/introduction.html) (`/` always returns a float, strings, indexes and slices, "simple assignment never copies data"; T.5, T.6, T.11, T.12); [More Control Flow Tools](https://docs.python.org/3.13/tutorial/controlflow.html) (`range`, a function without `return` returns `None`, the default value is evaluated only once, a new local symbol table for each call; T.9, T.14 to T.16); [Modules](https://docs.python.org/3.13/tutorial/modules.html) (a module runs once at its first import, the module search path; T.20); [Errors and Exceptions](https://docs.python.org/3.13/tutorial/errors.html) (the last line of a traceback says what happened; T.17); [Classes](https://docs.python.org/3.13/tutorial/classes.html) (aliasing, `self` as a convention, `__init__`; T.12, T.19); [Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3.13/tutorial/floatingpoint.html) (floats are stored approximately; T.2).
4. *Python Setup and Usage: Command line and environment*, release 3.13, Python Software Foundation, <https://docs.python.org/3.13/using/cmdline.html> (`PYTHONBREAKPOINT=0`, `PYTHON_BASIC_REPL`, the script's folder at the start of `sys.path`; T.6, T.18, T.20).
5. *What's New In Python 3.11*, <https://docs.python.org/3.13/whatsnew/3.11.html>, and *PEP 657: Include Fine Grained Error Locations in Tracebacks*, Pablo Galindo Salgado, Batuhan Taskaya and Ammar Askar, <https://peps.python.org/pep-0657/> (the marks under a traceback line; T.17).
6. *What's New In Python 3.13*, <https://docs.python.org/3.13/whatsnew/3.13.html> (the new default REPL with colour, and the error message for a script named like a standard-library module; T.6, T.20).
7. *PEP 8: Style Guide for Python Code*, Guido van Rossum, Barry Warsaw and Alyssa Coghlan, <https://peps.python.org/pep-0008/> (four spaces per indentation level; compare with `None` using `is`; T.7, T.16).
8. `termios(3)`, Linux man-pages, <https://man7.org/linux/man-pages/man3/termios.3.html> (the interrupt character sends the interrupt signal; the terminal echoes it as `^C`; T.8).

**Secondary sources to expand with**

- Allen B. Downey, *Think Python*, 3rd edition, free online at <https://allendowney.github.io/ThinkPython/>: a full first course at this level, from variables and functions to classes.
- Ned Batchelder, "Facts and myths about Python names and values" (2013), <https://nedbatchelder.com/text/names.html>: the longer treatment of T.3, T.12 and T.16 (names refer to values; assignment never copies data).
- *Python Tutor*, <https://pythontutor.com/>: an online tool that steps through a program and draws its variables, objects and stack frames. Use it to check your box-and-arrow drawings from T.12 and T.15, after you have drawn them by hand.
- John DeNero, *Composing Programs*, section 1.3 "Defining New Functions", <https://www.composingprograms.com/pages/13-defining-new-functions.html>: environment diagrams, a second notation for the call frames of T.15.
- Al Sweigart, *Automate the Boring Stuff with Python*, 3rd edition (No Starch Press, 2025), <https://automatetheboringstuff.com/>: Chapter 5, "Debugging", gives more practice with assertions and a debugger (T.18).
- Raymond Lister and co-authors, "A Multi-National Study of Reading and Tracing Skills in Novice Programmers", report of an ITiCSE 2004 working group, <https://doi.org/10.1145/1041624.1041673> (author's copy: <https://www.cs.auckland.ac.nz/~j-hamer/ITiCSE04-wg.pdf>): the research study behind the 🔬 Do block's question. It tested students from seven countries on predicting the output of short programs.

**Unverified claims**

- The default (coloured) REPL of Python 3.13 displays the same values as the plain REPL recorded in T.6: not recorded here; labelled (unverified) in the text.
- The meaning of `^` and `~` under a traceback line (T.17): read from this primer's own tracebacks. The Python documentation and PEP 657 show the marks without a legend.
- The `--Call--` line and the `> file(line)function()` line of a pdb session (T.18): described from the recorded session. The pdb pages opened today do not define them.
- "A common beginner confusion" (T.14) is the author's estimate, not a measured result.
- The 🔬 Do hypothesis, that a trace table improves your predictions, is a hypothesis for you to test. The Lister study shows that many beginners trace poorly; it does not test this primer's method.

Next: [Day 0 primer: Python →](00_primer_python.md), now as practice. Then [Chapter 4: Coding from zero](04_coding_from_zero.md) and the bridge [Python execution to PyTorch model calls](00_cs_foundations_python_model_calls.md).
