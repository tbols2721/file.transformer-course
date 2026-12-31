# 000 Python for the step-by-step layer: what the snippets in lessons 001 to 030 assume

<!-- steps-layer: 2026-12-08 -->

This page was written on 2026-12-08 for the step-by-step layer of the course. Lessons 001 to 030 show runnable Python from the first page, and the course's own Python lessons are 031 to 036. This page closes that gap. It teaches, from nothing, exactly the Python that the snippets in lessons 001 to 030 use: how to say each line, how to think about it, a trace by hand of what each line does to each name, the snippet run for real, the common mistake shown failing for real, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

The **repository** is this course's collection of files with their recorded version history. Your **checkout** is the copy on this computer. Its top folder is the **repository root**. The Python **interpreter** is the program that reads Python instructions and carries them out.

**Python version.** The step-by-step layer’s outputs were recorded with Python 3.13.5, the version printed by `.venv/bin/python --version` in this repository on 2026-12-08 and checked again on 2026-12-09. Use that repository interpreter for this page. The original course lessons and the historical parts of the environment guide describe a separate Python 3.14 environment. They do not ask you to replace this repository's interpreter. The [study guide's setup steps](../STUDY_GUIDE.md#set-up-once) apply to this checkout.

**How this page was scoped.** Every snippet of every lesson from 001 to 030 that carried the step-by-step layer on that day (30 lessons, 649 snippets; called "the surveyed lessons" below) was parsed, and every construct was counted. The counts are in `runs/prereq_steps_20261208/000_survey.md`. The sections below are ordered by how often and how early the lessons need each construct: `print` first (3,413 uses, in 30 of the 30 lessons), then names and arithmetic, then formatted text, lists, loops, and so on down to the few NumPy and SymPy calls. The page teaches reading and running. It does not replace lessons 031 to 036 and 059 to 064, which teach the same constructs with their full rules; the [lookup table](#lookup-table) at the end says which lesson to open for each one.

Files under `runs/` hold author evidence: survey counts, source checks and review decisions. They are optional records, not lessons or exercises. You do not need to open them to work through this page.

**How to use it.** Read it once from the top before lesson 001, or open the section a lesson points to when a line of code is unfamiliar. Three habits apply everywhere:

1. **Predict, then run.** Before you run a snippet, write on paper what you expect it to print. A wrong prediction shows you exactly which rule you do not have yet.
2. **Trace by hand.** Draw a table with one column per name. Go down the program one line at a time and update the table. The tables on this page show how.
3. **Say the line aloud.** Each construct has a spoken form. If you cannot say a line, you cannot yet read it.

**Words used on every line of this page.** A **program** is a sequence of instructions in a text file. A **statement** is one instruction; in the snippets, most statements are one line. An **expression** is a piece of code that produces a value, such as `2 + 3`. To **evaluate** an expression is to compute its value. A **value** is a piece of data, such as the number `5` or the text `"hello"`. Python's documentation calls every value an **object**: "Objects are Python's abstraction for data. All data in a Python program is represented by objects or by relations between objects." ([Data model](https://docs.python.org/3.13/reference/datamodel.html)). The **output** of a program is the text it prints.

## Running a snippet and reading its output

A snippet in a lesson has two parts: a block of Python, and under it the exact text that the program prints. Here is the first run, from opening a window to reading the result.

1. Open the **Terminal** application from your computer’s application menu. A terminal is a window for typing commands. The **shell** is the program that reads those commands. The command below belongs in that window, not inside a Python file.
2. Find the `file.transformer` folder in your file manager and copy its full location. In the terminal, type `cd "the full location you copied"`, replacing the words inside the quotes with that location, and press Enter. `cd` changes the shell’s current folder. Run `pwd` to print that folder and `ls -a` to list its contents. This repository folder contains `prereq` and `.venv`.
3. In that terminal, run `mkdir -p work/scratch`. This creates the practice folder and any missing parent folders; `-p` also accepts folders that already exist.
4. Open a plain-text editor, such as Text Editor or VS Code. Create a new file, paste only the Python block, and save it as `try.py` inside the repository's `work/scratch` folder. Keep the indentation. Do not paste the output or the backtick fence lines. Save plain text, not a word-processor document, and check that the name does not end in `.py.txt`.
5. Return to the terminal in the repository root, type the following command, and press Enter. Compare the printed lines with the lesson. After each edit, save the file before running the command again.

```text
OMP_NUM_THREADS=4 .venv/bin/python work/scratch/try.py
```

Here `.venv/bin/python` names the repository’s interpreter and `work/scratch/try.py` names its input file. `OMP_NUM_THREADS=4` passes a setting to this command that requests four threads (streams of instructions) for numerical libraries that use OpenMP to split calculations among threads. It does not limit every thread a program can create, and the plain Python arithmetic here does not use it. If either file is missing, check `pwd` and the names first. Save a missing `try.py` as in step 4. If the interpreter is missing, the environment is not ready; use the [study guide's setup checks](../STUDY_GUIDE.md#set-up-once) with the person helping you set up this checkout. The environment guide (not included in public edition) preserves a different machine's setup; its Python 3.14 and `uv` commands are not needed here.

**Your practice files.** `work/scratch/try.py` is a file you create, not a supplied lesson file. You can replace its contents for each snippet, including the later traceback example. `work/scratch/` holds throwaway work and is ignored by git, the program that records the repository's versions. A relative output filename uses the folder from which you start Python, not the folder containing `try.py`: the plotting snippet therefore writes `smallest_plot.png` in the repository root. After viewing it, move the picture into `work/scratch/` with your file manager or delete it. Move any program or picture you want to keep into `work/prereq/000/`.

**At the Python prompt.** Typing `OMP_NUM_THREADS=4 .venv/bin/python` in the shell opens the interactive `>>>` prompt. You can type a program there line by line, but the prompt also displays the value of each expression unless that value is `None`, so extra output lines can appear. Use the file route above to match the recorded output. Do not type the prompt signs; type `exit()` to return to the shell. Lesson 001 explains how to enter indented blocks at this prompt.

The **interpreter** is the program named `python` that reads your file and carries out its statements. It carries them out in order, from the top line to the bottom line, one at a time. In these first examples, `print` displays the computed values. Python can also display an error message when it cannot carry out an instruction.

Three rules cover this section.

- **`print`.** The documentation for [`print`](https://docs.python.org/3.13/library/functions.html#print) says: "Print objects to the text stream file, separated by sep and followed by end." With nothing else specified, the separator `sep` is one space and the ending `end` is a new line. So `print(a, b, c)` writes the three values on one line with one space between them, then moves to the next line.
- **Text in quotation marks.** Characters between a pair of quotation marks, such as `"hello"`, form a **string**: a value that is a piece of text. Python does not compute anything inside the quotation marks. Double quotes `"..."` and single quotes `'...'` both make strings. When `print` shows a string it leaves the quotation marks out; the tutorial says the `print()` function "produces a more readable output, by omitting the enclosing quotes" ([An Informal Introduction to Python](https://docs.python.org/3.13/tutorial/introduction.html#text)).
- **Comments.** "Comments in Python start with the hash character, #, and extend to the end of the physical line." ([An Informal Introduction to Python](https://docs.python.org/3.13/tutorial/introduction.html)). A comment is a note for the human reader. The interpreter skips it.

### Step by step: the first program, one line at a time

**Say it aloud.** Read `print("hello")` as "print the string hello". Read `print(2 + 3)` as "print two plus three"; by meaning, "compute two plus three, then show the result". Read `print("two plus three is", 2 + 3)` as "print the string 'two plus three is', then the value of two plus three". The parentheses after `print` are read as "of" or left silent; they hold what is to be printed. Do not read `print("2 + 3")` as "print two plus three": the quotation marks make it "print the string two-space-plus-space-three", and nothing is added.

**How to think about it.** Ask these questions of every line, in order.

1. *Is this line a comment, or does it do something?* A line that begins with `#` does nothing.
2. *What does the line evaluate?* Find each expression. `2 + 3` is an expression with value `5`. `"hello"` is an expression whose value is the text itself.
3. *What does the line do with the values?* `print` writes them to the screen. A line with only an expression computes the value and then discards it.
4. *What exactly appears?* One output line per `print`, the values in order, one space between them.
5. *What would break it?* A missing closing parenthesis or a missing closing quotation mark. Python then reports a `SyntaxError` and runs nothing.

**In Python, line by line.**

<!-- run:000-01 -->
```python
# A line that starts with # is a comment. Python skips it.
print("hello")
print(2 + 3)
print("two plus three is", 2 + 3)   # a comment can also follow code
print("a", "b", "c")
print()
print(7, 8.5, "text", True)
```
<!-- out:000-01 -->
```text
hello
5
two plus three is 5
a b c

7 8.5 text True
```

Line by line:

- Line 1 is a comment. It produces no output. Say: "comment: a line that starts with hash is a comment".
- `print("hello")` writes `hello`. The quotation marks are not printed; they only mark where the text starts and ends.
- `print(2 + 3)` evaluates `2 + 3` first, obtains `5`, and writes `5`.
- `print("two plus three is", 2 + 3)` is given two values separated by a comma: a string and a number. It writes them with one space between: `two plus three is 5`. The part after `#` on the same line is a comment and is skipped.
- `print("a", "b", "c")` is given three strings and writes `a b c`. The spaces come from `print`, not from the strings.
- `print()` is given nothing. It writes only the line ending, so an empty line appears. The lessons use it to separate groups of output.
- `print(7, 8.5, "text", True)` shows that the values can be of different kinds. Each is turned into text and written.

**By hand, every step.** Match each line of the program to the output it produces. This is the most basic trace: which statement wrote which line?

| Program line | What is evaluated | Output line it writes |
|---|---|---|
| 1 `# A line that ...` | nothing (comment) | none |
| 2 `print("hello")` | the string `hello` | `hello` |
| 3 `print(2 + 3)` | `2 + 3` gives `5` | `5` |
| 4 `print("two plus three is", 2 + 3)` | the string; `2 + 3` gives `5` | `two plus three is 5` |
| 5 `print("a", "b", "c")` | three strings | `a b c` |
| 6 `print()` | nothing | an empty line |
| 7 `print(7, 8.5, "text", True)` | four values | `7 8.5 text True` |

Check by a different route: count. The program has six `print` statements, so the output must have six lines, one of them empty. It does.

**Common mistake.** Putting the arithmetic inside the quotation marks, or leaving `print` out.

<!-- run:000-02 -->
```python
2 + 3
print("2 + 3")
print(2 + 3)
print("2 + 3 =", 2 + 3)
print("first", end=" ")
print("second")
print(1, 2, 3, sep=" < ")
```
<!-- out:000-02 -->
```text
2 + 3
5
2 + 3 = 5
first second
1 < 2 < 3
```

- Line 1, `2 + 3`, is a correct statement. Python computes `5` and discards it, because nothing asked for it to be shown. This successful arithmetic statement does not display its result in a file. (If you type `2 + 3` at Python's interactive prompt `>>>`, the prompt shows `5` for you. A file does not.)
- `print("2 + 3")` prints the characters `2 + 3`. Inside quotation marks, `+` is a character, not an operation.
- `print(2 + 3)` prints `5`.
- `print("2 + 3 =", 2 + 3)` uses both: the string is a label, the expression is the computed value. Most `print` lines in the lessons have this shape: a label in quotation marks, a comma, then the value.
- The last three lines show the two settings quoted from the documentation. `end=" "` replaces the line ending with a space, so the next `print` continues on the same line: `first second`. `sep=" < "` replaces the space between values: `1 < 2 < 3`. The lessons almost never use these, so you only need to recognise them.

Notice the mistake by comparing the output with your prediction: if you see the formula where you expected its value, look for quotation marks around it. If you see nothing where you expected a value, look for a missing `print`.

**Why a researcher cares.** A training run reports its progress as printed lines, and reading them is a daily task. The training script in this repository prints one line per logging step, with the label and the value side by side, in exactly the shape above ([code/train_gpu.py](../../code/train_gpu.py), line 215: `print(f"step {step + 1:5d} loss {mean_loss:.4f} lr {lr:.2e} ...")`). The section on [formatted strings](#f-strings-and-format-specifications) decodes that line character by character. A researcher who cannot say which statement produced which output line cannot find where a wrong number came from.

## Values and names

Every value has a **type**: the kind of thing it is, which decides what can be done with it. The snippets in lessons 001 to 030 use five built-in types constantly.

| Type | Written like | What it is | Uses in the surveyed lessons |
|---|---|---|---|
| `int` | `3`, `-7`, `1_000_000` | a whole number, positive, negative or zero, of any size | 11,180 literals |
| `float` | `0.75`, `3.0`, `1e-9` | a floating-point number, written here with a decimal point or an `e` exponent, stored in binary with limited precision | 1,150 literals |
| `str` | `"loss"`, `'a'` | a string: a piece of text | 6,273 literals |
| `bool` | `True`, `False` | a truth value: the answer to a yes-or-no question | 124 literals |
| `NoneType` | `None` | the single value that means "no value here" | 46 literals |

The documentation states: "There are three distinct numeric types: integers, floating-point numbers, and complex numbers. In addition, Booleans are a subtype of integers. Integers have unlimited precision." ([Built-in Types](https://docs.python.org/3.13/library/stdtypes.html#numeric-types-int-float-complex)). Underscores inside a number are for the reader's eye only: "Underscores are ignored for determining the numeric value of the literal. They can be used to group digits for enhanced readability." ([Lexical analysis](https://docs.python.org/3.13/reference/lexical_analysis.html#integer-literals)).

A **name** (also called a variable) is a word that refers to an object. The rule that governs names is one sentence from the language reference: "Names refer to objects. Names are introduced by name binding operations." ([Execution model](https://docs.python.org/3.13/reference/executionmodel.html#naming-and-binding)). The most common binding operation is the **assignment statement**, written with one equals sign: "Assignment statements are used to (re)bind names to values" ([Simple statements](https://docs.python.org/3.13/reference/simple_stmts.html#assignment-statements)). To **bind** a name is to make it refer to an object. To **rebind** it is to make it refer to a different object.

An assignment `name = expression` runs in two steps, always in this order:

1. Evaluate the expression on the right of the `=`. This produces one object.
2. Make the name on the left refer to that object.

The single `=` is therefore an instruction, not a statement of fact. The question "are these equal?" is written with a double `==`, and for built-in integers and floats it produces `True` or `False`. Later, NumPy will use the same comparison sign to compare every array entry.

### Step by step: types, assignment, and the difference between `=` and `==`

**Say it aloud.** Read `count = 3` as "count gets three", or "count now refers to three", or "bind count to three". Do not say "count equals three": in mathematics "equals" states a fact that stays true, and here the next line may change what `count` refers to. Read `x = x + 1` as "x gets x plus one"; by meaning, "compute the old x plus one, then make x refer to the result". Read `x == 6` as "x is equal to six?", with the question in your voice, or "x double-equals six". Read `type(count)` as "type of count". Read `0.75` as "zero point seven five" and `1e-9` as "one e minus nine". For `1e-9`, start at one and divide by ten nine times, giving `0.000000001`. The phrase "ten to the power minus nine" means one divided by the product of nine tens. Read `None` as "none".

**How to think about it.** Picture two columns. On the left are names. On the right are objects. Each name has exactly one arrow to one object. Ask of every assignment:

1. *What object does the right side produce?* Evaluate it completely, using the arrows as they are now.
2. *Which name's arrow moves?* Only the name on the left of the `=`. No other name changes.
3. *Was an object created, or was an existing one reused?* `y = x` creates nothing. It points `y` at the object that `x` already points at.
4. *Can this object change?* Numbers, strings, `True`, `False`, `None` and tuples (ordered groups whose entries are fixed; see Lists and tuples below) cannot be changed after they are made: they are **immutable**. A list can be changed in place: it is **mutable**. This matters only when two names point at one mutable object.
5. *What is it not saying?* `x = 5` does not say "x is 5 forever". `y = x` does not say "y follows x from now on". The link is from each name to an object, never from one name to another name.

**Picture.** Look at the left panel first. The three lines of code are printed above it. After `x = 5` and `y = x`, both names point at the object `5`: the dashed grey arrow shows where `x` pointed at that moment. The third line, `x = x + 1`, evaluates the right side (`5 + 1` gives a new object `6`) and moves the arrow of `x` to it. The arrow of `y` does not move, so `y` is still `5`. Now the right panel. `a = [1, 2, 3]` makes one list. `b = a` gives that same list a second name. `b.append(4)` changes the list in place, and since there is only one list, the change is visible through `a` as well. Conclude that assignment never copies an object: it only adds or moves an arrow.

![Two panels of names on the left and objects on the right joined by arrows: rebinding x leaves y unchanged, while two names for one list both see an append](../figures/000_names_and_objects.png)

**In Python, line by line.** First the five types.

<!-- run:000-03 -->
```python
count = 3
ratio = 0.75
label = "loss"
done = True
nothing = None

print(count, type(count).__name__)
print(ratio, type(ratio).__name__)
print(label, type(label).__name__)
print(done, type(done).__name__)
print(nothing, type(nothing).__name__)
print(type(count))
print(type(6 / 3).__name__, 6 / 3)
print(type(6 // 3).__name__, 6 // 3)
```
<!-- out:000-03 -->
```text
3 int
0.75 float
loss str
True bool
None NoneType
<class 'int'>
float 2.0
int 2
```

- `count = 3` binds the name `count` to the `int` object `3`. The next four lines bind four more names to a `float`, a `str`, a `bool` and `None`.
- `type(count)` asks for the type of the object that `count` refers to. Printed directly, a type looks like `<class 'int'>` (the sixth output line). `type(count).__name__` gives only the short name, `int`. The dot means "the attribute of": an **attribute** is a named piece of information that belongs to an object, and `__name__` (two underscores on each side) is the attribute that holds a type's name. Say: "type of count, dot, dunder name". **Dunder** means the double underscores on each side of `__name__`. The lessons use `type(e).__name__` in every error report (128 times), so learn this phrase now.
- `print(done, type(done).__name__)` prints `True bool`. `True` and `False` are written with a capital first letter and no quotation marks. `"True"` with quotation marks would be a string.
- `print(nothing, type(nothing).__name__)` prints `None NoneType`.
- The last two lines show a rule from the next section: `6 / 3` is the `float` `2.0`, and `6 // 3` is the `int` `2`. The type of a result depends on the operator, not only on the numbers.

Now assignment and rebinding.

<!-- run:000-04 -->
```python
x = 5
y = x
x = x + 1
print("x:", x, " y:", y)

red, blue = 3, 2
print("red:", red, " blue:", blue)
red, blue = blue, red
print("red:", red, " blue:", blue)

total = 10
total += 5
print("total:", total)

a = [1, 2, 3]
b = a
b.append(4)
print("a:", a, " b:", b, " same object:", a is b)

c = list(a)
c.append(5)
print("a:", a, " c:", c, " same object:", a is c, " equal:", a == c)
```
<!-- out:000-04 -->
```text
x: 6  y: 5
red: 3  blue: 2
red: 2  blue: 3
total: 15
a: [1, 2, 3, 4]  b: [1, 2, 3, 4]  same object: True
a: [1, 2, 3, 4]  c: [1, 2, 3, 4, 5]  same object: False  equal: False
```

**By hand, every step.** Trace the first block of that snippet. One column per name; one row per line; a dash means the name does not exist yet.

| Line | Right side evaluates to | `x` after | `y` after |
|---|---|---|---|
| `x = 5` | `5` | 5 | - |
| `y = x` | the object `x` refers to, `5` | 5 | 5 |
| `x = x + 1` | `5 + 1`, which is `6` | 6 | 5 |

The output `x: 6  y: 5` agrees with the last row. Now the remaining lines.

1. `red, blue = 3, 2` has two names on the left and two values on the right. Python evaluates the right side first, which makes the pair `(3, 2)`, and then binds the names in order: `red` to `3`, `blue` to `2`. The pair is a tuple: an ordered group whose entries are fixed. Giving its entries separate names is called **tuple unpacking**; the Lists and tuples section covers tuples in full. The surveyed lessons use it 344 times.
2. `red, blue = blue, red` evaluates the right side first, using the current arrows: `(2, 3)`. Then it binds `red` to `2` and `blue` to `3`. The two values have been swapped. The swap works because the whole right side is evaluated before any name is rebound.
3. `total = 10` binds `total` to `10`. `total += 5` is an **augmented assignment**: for this integer total, it has the effect of `total = total + 5`. This rewrite is not a rule for all types. With lists, `a += [3]` changes the existing list, so another name for it sees the change; `a = a + [3]` binds `a` to a new list and leaves the old list unchanged. Say "total plus-equals five", or "add five to total". After it, `total` is `15`. The lessons also use `-=` (subtract from) and `*=` (multiply by).
4. `a = [1, 2, 3]` makes a list (lists have their own section below) and binds `a` to it. `b = a` binds `b` to the same list. `b.append(4)` adds `4` to the end of that one list. Printing `a` shows `[1, 2, 3, 4]`. The expression `a is b` asks "do these two names refer to the very same object?" and prints `True`.
5. `c = list(a)` builds a new list with the same items: a copy. `c.append(5)` changes only the copy. `a` still has four items, `c` has five, `a is c` is `False`, and `a == c` (equal contents?) is also `False` now, because the contents differ.

Check by a different route: the picture above was drawn by running these same lines, and it shows `x` at `6`, `y` at `5` and one list `[1, 2, 3, 4]` with two names.

**Common mistake.** Using one `=` where a question was meant, and using a name before it has been bound.

The string passed to `compile` below contains `\n`, read “backslash n”. This is an **escape sequence**: two source characters that stand for one newline character inside a string. Thus the text after `\n` begins a second line when Python compiles that string; its four spaces indent `print`. The source file can hold that two-line program in one quoted line. To put a literal backslash in an ordinary string, write `\\`. The [lexical rules](https://docs.python.org/3.13/reference/lexical_analysis.html#escape-sequences) call `\n` “ASCII Linefeed (LF)”.

<!-- run:000-05 -->
```python
x = 6
print(x == 6)
print(x == 7)
print(x)

try:
    print(total)
except NameError as e:
    print(type(e).__name__ + ":", e)

source = "if x = 6:\n    print('six')"
try:
    compile(source, "example", "exec")
except SyntaxError as e:
    print(type(e).__name__ + ":", e.msg)
```
<!-- out:000-05 -->
```text
True
False
6
NameError: name 'total' is not defined
SyntaxError: invalid syntax. Maybe you meant '==' or ':=' instead of '='?
```

- `x = 6` binds `x`. `print(x == 6)` asks a question and prints the answer, `True`. `print(x == 7)` prints `False`. Neither comparison changed `x`: the third line prints `6`.
- `print(total)` uses a name that this program never bound. Python stops that line with a `NameError` and the message `name 'total' is not defined`. The three lines `try:`, `except NameError as e:` and the `print` under it mean "attempt this; if a NameError happens, print its type and message and carry on". For strings, `+` joins text end to end: `type(e).__name__ + ":"` adds a colon after the error name. The section on [errors](#errors-tracebacks-try-and-assert) explains `try` and `except` further. Every snippet on this page that shows an error uses that pattern, because a snippet must finish without stopping.
- The last block shows what Python says when `=` is written inside a question. The text `if x = 6:` is not valid Python, so it cannot be placed in the snippet directly; the snippet holds it as a string and asks Python to check it with `compile`. Python answers with a `SyntaxError`, and the message names the repair: `Maybe you meant '==' or ':=' instead of '='?`

- `compile(source, "example", "exec")` checks the program text in `source` and prepares code; it does not run that code. The second argument, `"example"`, is a filename label for error reports, not a file to open. The third, `"exec"`, selects a sequence of statements rather than a single expression. The name `e` holds the caught error. Its attribute `e.msg` contains the short syntax message; printing `e` also includes the filename label and line number here.

Notice the mistake by reading the line aloud. "If x gets six" is not a question. "If x is equal to six" is. A `NameError` almost always means one of three things: a spelling difference between the binding and the use (`total` and `totl`), a use that comes before the binding, or a missing `import` (see [imports](#imports-and-the-standard-library-the-lessons-use)).

Learn this properly in [lesson 031](../lessons/04_python/031_values_names_and_types.md), sections "A program evaluates expressions in an order" and "An object's type determines supported behavior". Mutation and copying are the subject of [lesson 033](../lessons/04_python/033_collections_mutation_and_copying.md), section "Mutation changes an existing collection".

## Arithmetic, comparison and logic

Python's arithmetic operators, with the number of times the snippets of the surveyed lessons use each:

| Operator | Meaning | Example | Result | Uses |
|---|---|---|---|---|
| `+` | add | `7 + 2` | `9` | 1,554 |
| `-` | subtract; with one operand, negate | `7 - 2`, `-7` | `5`, `-7` | 894 and 870 |
| `*` | multiply | `7 * 2` | `14` | 1,852 |
| `/` | divide; successful division of built-in ints or floats gives a float | `7 / 2` | `3.5` | 616 |
| `//` | floor division: divide, then round down to a whole number | `7 // 2` | `3` | 123 |
| `%` | remainder (say "modulo" or "mod") | `7 % 2` | `1` | 77 |
| `**` | raise to a power | `2 ** 10` | `1024` | 662 |

For its built-in integer and float examples, the tutorial states the division rules: "Division (/) always returns a float. To do floor division and get an integer result you can use the // operator; to calculate the remainder you can use %" and "it is possible to use the ** operator to calculate powers" ([An Informal Introduction to Python](https://docs.python.org/3.13/tutorial/introduction.html#numbers)). The table of numeric operations calls `x // y` the "floored quotient of x and y" ([Built-in Types](https://docs.python.org/3.13/library/stdtypes.html#numeric-types-int-float-complex)): floored means rounded toward minus infinity, not toward zero. For the remainder, "The modulo operator always yields a result with the same sign as its second operand (or zero)" ([Expressions](https://docs.python.org/3.13/reference/expressions.html#binary-arithmetic-operations)). For integer `a` and nonzero integer `b`, the two fit together exactly: `a == b * (a // b) + a % b`. With floats, rounding can break exact equality: for `a = -0.1`, `b = 0.7`, reconstruction gives `-0.09999999999999998`. Other number types have their own division rules. `Fraction(a, b)` represents the exact fraction `a/b` for integers `a` and nonzero `b`. It comes from the **standard library**, the ready-made tools shipped with Python; `from fractions import Fraction` makes its name available. The Imports section explains this in full. With that import, `Fraction(1, 2) / Fraction(3, 4)` gives the exact fraction `2/3`.

**Order of operations (precedence).** Parentheses set the grouping. Powers and unary signs (a `+` or `-` with one operand) come before `*`, `/`, `//` and `%`; then come `+` and `-` between two operands, comparisons, `not`, `and` and `or`. Power and unary minus need a two-sided rule: `-3 ** 2` means `-(3 ** 2)`, but `2 ** -2` means `2 ** (-2)`. On the left of `**`, the power binds more tightly than the sign; on the right, the sign belongs to the exponent. So the first result is `-9`; the second is `1 / (2 ** 2) = 0.25`. A negative exponent takes the reciprocal: one divided by the corresponding positive power. The [power rule](https://docs.python.org/3.13/reference/expressions.html#the-power-operator) states both sides. Arithmetic operators at the same level group from left to right, except `**`, which groups from right to left.

**Comparisons.** `==` (equal), `!=` (not equal), `<`, `<=`, `>`, `>=`. For built-in integers and floats, each produces `True` or `False`. Other types can return other results: a NumPy array comparison produces an array of truth values, as the NumPy section below will show. "There are eight comparison operations in Python. They all have the same priority (which is higher than that of the Boolean operations). Comparisons can be chained arbitrarily; for example, x < y <= z is equivalent to x < y and y <= z" ([Built-in Types](https://docs.python.org/3.13/library/stdtypes.html#comparisons)). The other two of the eight are `is` and `is not`, which compare identity (the same object), not value.

**Logic.** `and`, `or` and `not` combine truth values. `a and b` is true only when both are true. `a or b` is true when at least one is true. `not a` turns true into false and false into true. The documentation's table gives their exact results: for `x or y`, "if x is true, then x, else y"; for `x and y`, "if x is false, then x, else y"; for `not x`, "if x is false, then True, else False" ([Built-in Types](https://docs.python.org/3.13/library/stdtypes.html#boolean-operations-and-or-not)).

**Floats are approximate.** "Unfortunately, most decimal fractions cannot be represented exactly as binary fractions. A consequence is that, in general, the decimal floating-point numbers you enter are only approximated by the binary floating-point numbers actually stored in the machine." ([Floating-Point Arithmetic: Issues and Limitations](https://docs.python.org/3.13/tutorial/floatingpoint.html)). Two floats that should be equal on paper may differ in the last digit. Use a justified tolerance when the question is closeness. Exact `==` still asks a useful question about the stored values; this page uses it to expose rounding, including in the investigation.

### Step by step: evaluating an expression in the order Python does

**Say it aloud.** Read `7 // 2` as "seven floor-divided by two", or "seven integer-divide two"; by meaning, "how many whole twos fit in seven". Read `7 % 2` as "seven mod two"; by meaning, "what is left over after taking out the whole twos". Read `2 ** 10` as "two to the power ten" or "two star-star ten". Read `x != 5` as "x is not equal to five". Read `x <= 5` as "x is less than or equal to five". Read `0 < x < 10` as "zero is less than x and x is less than ten", or "x is strictly between zero and ten". Read `not done` as "not done". Do not read `%` as "percent" in code: it has nothing to do with percentages. Do not read `2 ^ 3` as "two to the third": in Python `^` is a different operation (see the mistake below).

**How to think about it.** For any expression, ask:

1. *Which operator runs last?* Find the operator with the lowest precedence that is outside all parentheses. It splits the expression into two smaller ones. Repeat on each part. In `2 + 3 * 4` the `+` runs last, so the expression is `2 + (3 * 4)`.
2. *What type will the result be?* `int` with `int` under `+`, `-`, `*`, `//`, `%`, `**` gives an `int` (for `**`, when the power is not negative). For built-in `int` and `float` operands, successful `/` gives a `float`. Mixing these types under `+`, `-`, `*`, `//` or `%` gives a `float` if the operation succeeds. A power can give another type: a negative base raised to a noninteger exponent, such as `(-1.0) ** 0.5`, gives a `complex` number (a number with a real and an imaginary part; lesson 018 teaches it). `Fraction` division stays exact when both operands are fractions or integers and at least one is a fraction. Comparisons between built-in integers and floats give a `bool`. Do not assume the result type for other objects.
3. *Is the result exact?* Results that are `int` are exact, whatever their size. Results that are `float` are rounded to about 16 significant digits. **Significant digits** count from the first nonzero digit. Zeros after it count when retained as part of the stated precision. **Decimal places** count positions after the decimal point. For `0.0012345`, three significant digits give `0.00123`; three decimal places give `0.001`. The leading zeros locate the decimal point; they do not count as significant digits.
4. *What would break it?* Division by zero (`/`, `//` or `%` with zero on the right) raises `ZeroDivisionError`. Mixing a string with a number under `+` raises `TypeError`.
5. *What is it not saying?* `//` does not mean "divide and round to nearest", and it does not mean "drop the digits after the point" for negative numbers. It means round down.

**By hand, every step.** Evaluate `2 + 3 * 4 ** 2 // 5 - -7 % 3`.

1. Find the highest-precedence operator: `**`. `4 ** 2` is `16`. The expression is now `2 + 3 * 16 // 5 - -7 % 3`. (Power first.)
2. Next level: the minus sign in front of 7. `-7` is the number minus seven. (Unary minus.)
3. Next level: `*`, `//`, `%`, from left to right. First `3 * 16` is `48`. The expression is `2 + 48 // 5 - -7 % 3`. (Multiplication.)
4. Next on that level: `48 // 5`. Five fits into 48 nine whole times (`5 * 9 = 45`, and `5 * 10 = 50` is too many). The result is `9`. The expression is `2 + 9 - -7 % 3`. (Floor division.)
5. Next on that level: `-7 % 3`. Find the floor quotient first: `-7 / 3` is about `-2.33`, and rounding down gives `-3`. The remainder is what must be added to `3 * -3 = -9` to reach `-7`: that is `2`. The expression is `2 + 9 - 2`. (Remainder; its sign follows the second operand, 3, which is positive.)
6. Last level: `+` and `-`, from left to right. `2 + 9` is `11`. Then `11 - 2` is `9`. (Addition, then subtraction.)

The value is `9`. Check by a different route: the identity `a == b * (a // b) + a % b` for step 5 gives `3 * (-3) + 2 = -7`, which is correct. The whole expression is checked by Python in practice problem 1 near the end of this page.

**In Python, line by line.**

<!-- run:000-06 -->
```python
print(7 + 2, 7 - 2, 7 * 2)
print(7 / 2, 6 / 2)
print(7 // 2, 7 % 2)
print(2 ** 10, 9 ** 0.5)
print(-7 // 2, -7 % 2)
print(divmod(17, 5))
print(2 + 3 * 4, (2 + 3) * 4)
print(-3 ** 2, (-3) ** 2, 2 ** -2)
print(2 ** 3 ** 2, (2 ** 3) ** 2)
print(abs(-4.5), round(3.14159, 2), int(3.99), float(3))
print(1e-3, 2.5e6, 1_000_000)
```
<!-- out:000-06 -->
```text
9 5 14
3.5 3.0
3 1
1024 3.0
-4 1
(3, 2)
14 20
-9 9 0.25
512 64
4.5 3.14 3 3.0
0.001 2500000.0 1000000
```

- Line 1: add, subtract, multiply. All three results are `int`.
- Line 2: `7 / 2` is `3.5`. `6 / 2` is `3.0`, not `3`: division of these built-in integers produces a float, even when it comes out even.
- Line 3: `7 // 2` is `3` and `7 % 2` is `1`. Together they say `7 = 2 * 3 + 1`.
- Line 4: `2 ** 10` is `1024`. `9 ** 0.5` raises nine to the power one half, which is the square root: `3.0`, a float because the power is a float.
- Line 5: `-7 // 2` is `-4`, not `-3`. The exact quotient is `-3.5`, and floor division rounds down, toward minus infinity. The remainder `-7 % 2` is `1`, because `2 * (-4) + 1 = -7`.
- Line 6: `divmod(17, 5)` returns the floor quotient and the remainder together as a pair: `(3, 2)`. Say "div-mod of seventeen and five".
- Line 7: `2 + 3 * 4` is `14` because `*` runs before `+`. Parentheses change the order: `(2 + 3) * 4` is `20`.
- Line 8: `-3 ** 2` is `-9`: the power runs first, then the minus sign on its left. `(-3) ** 2` is `9`. On the right of the power, the sign belongs to the exponent: `2 ** -2` is `2 ** (-2)`, or `1 / 4`, which prints `0.25`.
- Line 9: `2 ** 3 ** 2` is `2 ** (3 ** 2)`, which is `2 ** 9 = 512`: powers group from the right. `(2 ** 3) ** 2` is `64`.
- Line 10: four built-in functions. `abs(-4.5)` is the absolute value, `4.5`. `round(3.14159, 2)` rounds to two decimal places, `3.14`. `int(3.99)` turns a float into an `int` by cutting off the digits after the point: `3`, not `4`. `float(3)` turns an `int` into a float: `3.0`.
- Line 11: three ways to write numbers. `1e-3` is one times ten to the power minus three, `0.001`. `2.5e6` is `2500000.0`. Both are floats, because the `e` form always is. `1_000_000` is the `int` one million; the underscores are ignored.

Now comparisons, logic, and the float trap.

<!-- run:000-07 -->
```python
import math
from fractions import Fraction

x = 5
print(x == 5, x != 5, x < 10, x <= 5, x > 5, x >= 5)
print(0 < x < 10, 0 < x and x < 10)
print(True and False, True or False, not True)
print(x > 0 and x % 2 == 1)
print(1 == 1.0, "1" == 1)

print(0.1 + 0.2)
print(0.1 + 0.2 == 0.3)
print(math.isclose(0.1 + 0.2, 0.3))
print(abs((0.1 + 0.2) - 0.3) < 1e-9)
print(Fraction(1, 10) + Fraction(2, 10) == Fraction(3, 10))
```
<!-- out:000-07 -->
```text
True False True True False True
True True
False True False
True
True False
0.30000000000000004
False
True
True
True
```

- The first two lines load standard-library tools. `import math` loads a collection of mathematical tools under the name `math`, so its tools are called with a dot, such as `math.isclose`. `from fractions import Fraction` makes the name `Fraction` available directly. Say "import math" and "from fractions import Fraction". See the Imports section for both forms.
- Line with six comparisons: with `x` bound to `5`, the answers are `True False True True False True`. Check each one aloud: "five is equal to five: true. Five is not equal to five: false."
- `0 < x < 10` is a chained comparison. It means `0 < x and x < 10`, and the second print item shows the two forms agree.
- `True and False` is `False`; `True or False` is `True`; `not True` is `False`.
- `x > 0 and x % 2 == 1` asks "is x positive and odd?" The comparisons run before the `and`, so no parentheses are needed. It prints `True`.
- `1 == 1.0` is `True`: an `int` and a `float` with the same value compare equal. `"1" == 1` is `False`: a string is never equal to a number.
- `0.1 + 0.2` prints `0.30000000000000004`. Neither `0.1` nor `0.2` can be stored exactly in binary, and the two small errors show up in the last digit. So `0.1 + 0.2 == 0.3` is `False`.
- The last three lines are the three repairs the lessons use. `math.isclose(a, b)` asks "are these equal up to a tiny relative difference?" `abs(a - b) < 1e-9` asks "is the distance between them below a tolerance that I chose?" `Fraction` does exact arithmetic with fractions (see [imports](#imports-and-the-standard-library-the-lessons-use)), and with it one tenth plus two tenths is exactly three tenths.

**Common mistake.** Four wrong moves that produce wrong numbers or errors, run for real.

<!-- run:000-08 -->
```python
print(2 ^ 3, 2 ** 3)
print(10 / 2, 10 // 2)
print(round(0.5), round(1.5), round(2.5))
print("3" * 4, int("3") + 4, "3" + str(4))

try:
    print(1 / 0)
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)

try:
    print("3" + 4)
except TypeError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:000-08 -->
```text
1 8
5.0 5
0 2 2
3333 7 34
ZeroDivisionError: division by zero
TypeError: can only concatenate str (not "int") to str
```

- `2 ^ 3` prints `1`, not `8`. In Python `^` is "bitwise exclusive or", an operation on binary digits that the course does not need. The power operator is `**`. This mistake gives no error message, only a wrong number.
- `10 / 2` prints `5.0`. If a whole-number result is needed (to use as a position in a list, or as a count), use `//`, which prints `5`.
- `round(0.5), round(1.5), round(2.5)` prints `0 2 2`. Python's `round` sends an exact tie to the even neighbour: "if two multiples are equally close, rounding is done toward the even choice (so, for example, both round(0.5) and round(-0.5) are 0, and round(1.5) is 2)" ([Built-in Functions: `round`](https://docs.python.org/3.13/library/functions.html#round)). A reader who expects "half goes up" would predict `1 2 3`.
- `"3" * 4` prints `3333`: a string times a whole number repeats the string. `int("3") + 4` converts the text to a number first and prints `7`. `"3" + str(4)` converts the number to text first and joins the two strings: `34`. For strings, `+` means "join end to end".
- `1 / 0` raises `ZeroDivisionError: division by zero`.
- `"3" + 4` raises `TypeError: can only concatenate str (not "int") to str`. Python will not guess whether you meant `7` or `34`.

Notice these by predicting the type of each result before running, not only its value.

Learn this properly in [lesson 031](../lessons/04_python/031_values_names_and_types.md), sections "Arithmetic operators encode different questions", "Comparison, identity, and truth answer separate questions" and "Representation is part of numerical reasoning". Floats are studied in depth in [lesson 063](../lessons/07_scientific_python/063_floating_point_rounding_and_error.md).

## f-strings and format specifications

An **f-string** is a string with the letter `f` directly before its opening quotation mark. Inside it, each pair of curly braces holds an expression, and Python replaces the braces and their contents by the value of the expression, turned into text. The tutorial's words: "Formatted string literals (also called f-strings for short) let you include the value of Python expressions inside a string by prefixing the string with f or F and writing expressions as {expression}. An optional format specifier can follow the expression. This allows greater control over how the value is formatted." ([Input and Output](https://docs.python.org/3.13/tutorial/inputoutput.html#formatted-string-literals)).

One pair of braces with its contents is called a **replacement field**. The shape used here is

```text
{expression!conversion:format_spec}
```

where the last two parts are optional. The **conversion** the lessons use is `!r`: "'!a' applies ascii(), '!s' applies str(), and '!r' applies repr()" (same page). `repr` gives a representation for inspection. For many built-in values it resembles code: a string keeps its quotation marks. It need not be an expression you can run; the `Plain` class example later shows this limit. The **format specification** (format spec) comes after a colon and says how to lay the value out. The documentation gives its general form ([Format Specification Mini-Language](https://docs.python.org/3.13/library/string.html#format-specification-mini-language)):

```text
format_spec ::= [options][width][grouping]["." precision][type]
options     ::= [[fill]align][sign]["z"]["#"]["0"]
```

Every part is optional, and the parts always come in this order. The parts the lessons use, each with the documentation's own words:

| Part | Characters | Meaning (quoted from the documentation) |
|---|---|---|
| align | `<` | "Forces the field to be left-aligned within the available space (this is the default for most objects)." |
| align | `>` | "Forces the field to be right-aligned within the available space (this is the default for numbers)." |
| sign | `+` | "Indicates that a sign should be used for both positive as well as negative numbers." |
| width | digits, e.g. `8` | "The width is a decimal integer defining the minimum total field width, including any prefixes, separators, and other formatting characters." |
| grouping | `,` | "Inserts a comma every 3 digits for integer presentation type 'd' and floating-point presentation types" |
| precision | `.` and digits, e.g. `.3` | "The precision is a decimal integer indicating how many digits should be displayed after the decimal point for presentation types 'f' and 'F', or before and after the decimal point for presentation types 'g' or 'G'." |
| type | `d` | "Decimal Integer. Outputs the number in base 10." |
| type | `f` | "Fixed-point notation. For a given precision p, formats the number as a decimal number with exactly p digits following the decimal point." |
| type | `e` | "Scientific notation. For a given precision p, formats the number in scientific notation with the letter 'e' separating the coefficient from the exponent." |
| type | `%` | "Percentage. Multiplies the number by 100 and displays in fixed ('f') format, followed by a percent sign." |
| type | `g` | "General format. For a given precision p >= 1, this rounds the number to p significant digits and then formats the result in either fixed-point format or in scientific notation, depending on its magnitude." |

Spaces in a format spec are instructions, not visual separators. In `{value: .3f}`, the space is a sign option: it reserves a leading space for a non-negative number without a minus sign. In `{value:.3f }`, the trailing space makes the float spec invalid. The examples below show both.

Formatting produces text for the eye. It never changes the value stored under the name.

### Step by step: decoding a replacement field one character at a time

**Say it aloud.** Read `f"value is {value}"` as "f-string: value is, then the value of value". Read `{value:.3f}` as "value, formatted with three digits after the point". Read `{value:>8.3f}` as "value, right-aligned in a field eight characters wide, with three digits after the point, fixed-point". Read `{steps:,}` as "steps, with commas between thousands". Read `{rate:.2e}` as "rate, in scientific notation with two digits after the point". Read `{name!r}` as "the repr of name", or "name, bang r". Read `{share:.1%}` as "share, as a percentage with one digit after the point". Do not read the `f` at the end of `.3f` as "float" or as the `f` of "f-string": it is the type letter for fixed-point notation.

**How to think about it.** Decode every replacement field with the same five questions, from left to right.

1. *What is the expression?* Read a complete Python expression after `{`. It can be a name (`value`), arithmetic (`step + 1`), a comparison (`3 != 4`) or a call (`float(share)`). The `!` in `!=` belongs to the comparison. Punctuation inside a quoted string, brackets or parentheses belongs to that expression; it does not start a conversion or format spec.
2. *Is there a conversion?* After the expression, `!r` requests its `repr` representation for inspection. This need not be executable code.
3. *Is there a format spec?* The colon after the complete expression and any conversion starts it. Read it in the fixed order: alignment (`<` or `>`), sign (`+`), width (digits), grouping (`,`), precision (`.` and digits), type (one letter or `%`).
4. *How many characters will the result have?* At least the width. More, if the formatted value needs more: the width never cuts a value short.
5. *What is it not saying?* The spec does not round the stored value. `f"{x:.2f}"` builds a new string; `x` keeps all its digits.

**Picture.** Look first at the top row. It is the field `f"{x:>8.3f}"` cut into eleven boxes, one per part, each with a label under it: the `f` that makes the string an f-string, the two quotation marks that start and end the string, the braces that open and close the field, the expression `x`, the colon that starts the format spec, and then the four spec parts in their fixed order: align, width, precision, type. Then read the table underneath. Each row shows a field, the value given to it, and the result with one box per character; a grey box is a space added to reach the width. Compare the second and third rows: the same number in a field of width 8, pushed to the right by `>` and to the left by `<`. Conclude that every field can be read with one fixed checklist, and that the width counts every character, including the decimal point, the sign and the commas.

![Top: the field f"{x:>8.3f}" cut into labelled parts. Bottom: ten fields with their values and their results shown one character per box, with padding spaces in grey](../figures/000_format_spec_anatomy.png)

**By hand, every step.** Predict `f"[{value:>8.3f}]"` with `value = 3.14159265`.

1. The string starts with the character `[`. It is outside the braces, so it is copied as it is. (Text outside braces is literal.)
2. The field's expression is `value`: `3.14159265`. (Expression.)
3. Type `f` with precision `.3`: write the number with exactly three digits after the point. The digits after the point are `14159265`. Keep `141`; the next digit is `5` followed by more nonzero digits, so the value is above the halfway point and the last kept digit goes up: `3.142`. (Fixed-point with precision 3.)
4. Count the characters of `3.142`: `3`, `.`, `1`, `4`, `2`. Five characters. (Counting.)
5. Width `8` with alignment `>`: the field must be at least eight characters, with the content on the right. Eight minus five is three, so three spaces go on the left. (Width and alignment.)
6. The string ends with the character `]`. (Literal.)

Result: `[   3.142]`, which is ten characters: one bracket, three spaces, five characters of the number, one bracket. Check by a different route: the snippet below prints this field on its sixth line.

**In Python, line by line.** Every field below is wrapped in square brackets so the spaces show.

<!-- run:000-09 -->
```python
name = "loss"
value = 3.14159265
steps = 1234567

print("value is", value)
print(f"value is {value}")
print(f"{name} after {steps} steps: {value}")
print(f"{2 + 3} and {value * 2}")
print(f"[{value:.3f}]")
print(f"[{value:>8.3f}]")
print(f"[{value:<8.3f}]")
print(f"[{value:8.3f}]")
print(f"[{steps:,}]")
print(f"[{123456.789:.2e}] [{0.00012:.1e}]")
print(f"[{name!r}] [{name}]")
print(f"[{42:6d}] [{42:<6d}] [{42:6}] [{name:>8}] [{name:8}]")
print(f"[{0.75:.1%}] [{value:+.2f}] [{-value:+.2f}] [{1234567.891:,.0f}]")
print(f"[{0.5:g}] [{1e-7:g}] [{3.0:g}]")
places = 2
print(f"[{value:.{places}f}]")
print(f"{{value}} is {value:.1f}")
print(f"{3 != 4}")
print(f"{'a:b!'}")
```
<!-- out:000-09 -->
```text
value is 3.14159265
value is 3.14159265
loss after 1234567 steps: 3.14159265
5 and 6.2831853
[3.142]
[   3.142]
[3.142   ]
[   3.142]
[1,234,567]
[1.23e+05] [1.2e-04]
['loss'] [loss]
[    42] [42    ] [    42] [    loss] [loss    ]
[75.0%] [+3.14] [-3.14] [1,234,568]
[0.5] [1e-07] [3]
[3.14]
{value} is 3.1
True
a:b!
```

- The first three code lines bind `name`, `value` and `steps`; the fourth is blank. The numbers in the next three bullets count **output lines**, not code lines.
- Output lines 1 and 2 print the same text two ways: `print` with a comma, and one f-string. The f-string form gives control over the layout; the comma form does not.
- Output line 3: three fields in one string. The text between the fields is copied as it is.
- Output line 4: a field can hold any expression. `{2 + 3}` becomes `5`; `{value * 2}` becomes `6.2831853`.
- `{value:.3f}` gives `3.142`: three digits after the point.
- `{value:>8.3f}` gives three spaces and `3.142`. `{value:<8.3f}` gives `3.142` and three spaces. `{value:8.3f}` has no alignment character, and a number is right-aligned by default, so it matches `>`.
- `{steps:,}` gives `1,234,567`.
- `{123456.789:.2e}` gives `1.23e+05`. Read it "one point two three times ten to the power five". Decode: one digit before the point, two after (the precision), the letter `e`, then the power of ten with a sign and at least two digits. `{0.00012:.1e}` gives `1.2e-04`, which is 1.2 times ten to the power minus four.
- `{name!r}` gives `'loss'` with quotation marks; `{name}` gives `loss` without. The lessons use `!r` when it matters whether a value is the text `'3'` or the number `3`.
- `{42:6d}` gives four spaces and `42`: an integer right-aligned in six characters. `{42:<6d}` puts the spaces after it. `{42:6}` with no type letter does the same as `6d` for an `int`. `{name:>8}` right-aligns a string in eight characters. `{name:8}` has no alignment character, and a string is left-aligned by default.
- `{0.75:.1%}` gives `75.0%`: the value is multiplied by 100 and a percent sign is added. `{value:+.2f}` gives `+3.14`, and for the negative value `-3.14`: the `+` asks for a sign always. `{1234567.891:,.0f}` gives `1,234,568`: grouping with commas, zero digits after the point.
- `{0.5:g}`, `{1e-7:g}` and `{3.0:g}` give `0.5`, `1e-07` and `3`: for finite nonzero floats, general format uses a significant-digit precision (six by default). After rounding, it uses scientific notation if the decimal exponent is below -4 or at least that precision, and fixed notation otherwise. It drops unnecessary trailing zeros. This is not a shortest-string rule: `{100000.0:g}` gives `100000`, although `1e+05` has fewer characters.
- `{value:.{places}f}` has a field inside the spec: `{places}` is replaced first, by `2`, which makes the spec `.2f`. The result is `3.14`.
- `{{value}}` is how to print literal braces: doubled braces produce one brace each and are not a field. That line prints `{value} is 3.1`.
- The last two fields contain complete expressions: `3 != 4` produces `True`; the string `'a:b!'` produces `a:b!`. Neither the `!` of `!=` nor punctuation inside that string starts a formatting instruction.

The format specs that the surveyed lessons use most: `.6f` (41 uses), `.4f` (23), `>3` (20), `2d` (18), `>2` (16), `.1e` (12), `6` (11), `.3f` (10), `.0e` (9), `.3e` (9), `>4` (9), `.1f` (8), `.2f` (8). Every one of them is a combination of the parts above. (531 further fields have no spec at all, like `{value}`.)

A width earns its place when several lines must line up in columns:

<!-- run:000-10 -->
```python
rows = [("alpha", 3, 0.5), ("beta", 12, 0.125), ("gamma", 100, 0.0625)]

print(f"{'name':<6} {'n':>4} {'rate':>8}")
for name, n, rate in rows:
    print(f"{name:<6} {n:>4d} {rate:>8.3f}")

print()
for name, n, rate in rows:
    print(name, n, rate)
```
<!-- out:000-10 -->
```text
name      n     rate
alpha     3    0.500
beta     12    0.125
gamma   100    0.062

alpha 3 0.5
beta 12 0.125
gamma 100 0.0625
```

- `rows` is a list of three triples (lists come in the next section). The `for` line takes one triple per pass and binds `name`, `n` and `rate` to its three parts (loops have their own section too).
- The header line formats three strings with the same alignments and widths as the data lines: `<6`, `>4`, `>8`. Inside an f-string written with double quotes, the header texts use single quotes: `{'name':<6}`.
- In the data lines, `{name:<6}` pads each name on the right to six characters, `{n:>4d}` right-aligns the whole number in four, and `{rate:>8.3f}` right-aligns the rate in eight with three digits after the point. The columns line up.
- Read the last data line with care: the rate `0.0625` is shown as `0.062`, not `0.063`. The value `0.0625` is stored exactly, it lies exactly halfway between `0.062` and `0.063`, and formatting sends an exact tie to the even digit, as `round` does.
- After the empty line, the same rows are printed with commas and no widths. The values are the same and the columns do not line up.

**Common mistake.** Leaving out the `f`, treating formatted text as a number, giving a number format to a string, and adding a space to a format spec without reading its meaning.

<!-- run:000-11 -->
```python
value = 2.0 / 3.0
print("value is {value:.3f}")
print(f"value is {value:.3f}")

shown = f"{value:.3f}"
print(type(shown).__name__, shown == "0.667", value == 0.667)
print(value)

print(f"{2.675:.2f} {0.125:.2f} {0.375:.2f}")

try:
    print(f"{'abc':.3f}")
except ValueError as e:
    print(type(e).__name__ + ":", e)

print(f"[{value: .3f}]")
try:
    print(f"{value:.3f }")
except ValueError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:000-11 -->
```text
value is {value:.3f}
value is 0.667
str True False
0.6666666666666666
2.67 0.12 0.38
ValueError: Unknown format code 'f' for object of type 'str'
[ 0.667]
ValueError: Invalid format specifier '.3f ' for object of type 'float'
```

- Line 1 of the output: without the `f`, the braces are ordinary characters, and the line prints `value is {value:.3f}` exactly as typed. There is no error message. Notice it by seeing braces in the output.
- With the `f`, the line prints `value is 0.667`.
- `shown = f"{value:.3f}"` binds `shown` to a string. The type is `str`. `shown == "0.667"` is `True`. But `value == 0.667` is `False`: the name `value` still refers to the unrounded float, and the next line prints it, `0.6666666666666666`. Formatting changed what was displayed and nothing else.
- `f"{2.675:.2f} {0.125:.2f} {0.375:.2f}"` prints `2.67 0.12 0.38`. The float nearest to `2.675` is slightly below `2.675`, so it rounds down. `0.125` and `0.375` are stored exactly; each is an exact tie, and each goes to the even digit: `0.12` and `0.38`. Do not predict formatted digits from the school rule "five rounds up".
- The last two checks contrast a valid space sign option with an invalid trailing space. `[{value: .3f}]` shows a space before the positive number. The space after `f` in `{value:.3f }` raises `ValueError`; it is part of the spec, not padding around the code.
- `f"{'abc':.3f}"` raises `ValueError: Unknown format code 'f' for object of type 'str'`. The type letter `f` needs a number.

The repair for the second mistake is a rule the lessons follow: compute with the full values, and format only at the moment of printing.

**Why a researcher cares.** Format specs decide what a log or a results table can show. The training log line at [code/train_gpu.py](../../code/train_gpu.py), line 215, is `f"step {step + 1:5d} loss {mean_loss:.4f} lr {lr:.2e} |g| {float(gnorm):6.3f} "` and more. Decoded with the checklist: the step number as an integer right-aligned in five characters; the loss with four digits after the point; the learning rate in scientific notation with two digits after the point (learning rates are small numbers such as `3.00e-04`, which fixed-point with four digits would print as `0.0003`, or as `0.0000` for anything below `0.00005`); the gradient norm in six characters with three digits after the point. A loss printed with `.4f` can hide a change in its fifth decimal place: two runs can print the same loss and differ. Such a change can also cross a rounding boundary: `1.00004` rounds to `1.0000`, while `1.00006` rounds to `1.0001`. The main tutorial's [Chapter 40](../../tutorial/40_numerics_and_mixed_precision.md) studies what a stored float holds beyond what is printed. Practice problem 6 rebuilds this log line.

No later lesson of this course teaches format specs as a topic of their own; [lesson 031](../lessons/04_python/031_values_names_and_types.md), section "Representation is part of numerical reasoning", covers the difference between a value and its printed form.

## Lists and tuples

A **list** is an ordered collection of values, written with square brackets and commas: `[10, 20, 30]`. The values in it are its **items** (also called elements). The tutorial introduces it so: "The most versatile is the list, which can be written as a list of comma-separated values (items) between square brackets. Lists might contain items of different types, but usually the items all have the same type." ([An Informal Introduction to Python](https://docs.python.org/3.13/tutorial/introduction.html#lists)). A list can be changed after it is made: "Unlike strings, which are immutable, lists are a mutable type, i.e. it is possible to change their content" (same page).

A **tuple** is an ordered collection that cannot be changed after it is made. "A tuple consists of a number of values separated by commas" and "Tuples are immutable" ([Data Structures](https://docs.python.org/3.13/tutorial/datastructures.html#tuples-and-sequences)). The lessons write tuples with parentheses, `(3, 4)`, and use them for small fixed groups: a pair of coordinates, a numerator with its denominator, a row of a table. In a fraction `a/b`, the **numerator** `a` is the number being divided; the **denominator** `b` is the nonzero divisor. For `3/4`, divide one whole into four equal parts and take three of them.

The rules for positions are the same for lists, tuples and strings.

- **Indexing.** `values[i]` is the item at position `i`. Positions are counted from zero: the tutorial says of strings, and the same holds for lists, that they "can be indexed (subscripted), with the first character having index 0" and "Indices may also be negative numbers, to start counting from the right" ([An Informal Introduction to Python](https://docs.python.org/3.13/tutorial/introduction.html#text)). So `values[0]` is the first item and `values[-1]` is the last.
- **Slicing.** `values[start:stop]` selects items from position `start` up to, but not including, position `stop`. A list slice makes a new list. A tuple slice gives a tuple; a string slice gives a string. An immutable result need not be a distinct object. "Note how the start is always included, and the end always excluded." (same page). A missing `start` means "from the beginning"; a missing `stop` means "to the end".
- **Length.** `len(values)` is the number of items: "Return the length (the number of items) of an object." ([Built-in Functions: `len`](https://docs.python.org/3.13/library/functions.html#len)).
- **Membership.** For a list or tuple, `x in values` asks whether an item is the same object as `x` or equals it. For a string, `x in text` asks whether the string `x` occurs as a **substring**, a consecutive piece of text. Thus `"ab" in "abc"` is `True`, although `"ab"` is not one character. A non-string left operand such as `1 in "abc"` raises `TypeError`. See [Membership test operations](https://docs.python.org/3.13/reference/expressions.html#membership-test-operations).
- **Adding to the end.** `values.append(x)`: "Add an item to the end of the list." ([Data Structures](https://docs.python.org/3.13/tutorial/datastructures.html#more-on-lists)). The dot form `values.append(x)` calls a **method**: a function that belongs to an object and acts on it.
- **Summaries.** `sum(values)` adds the items ("Sums start and the items of an iterable from left to right and returns the total", [Built-in Functions: `sum`](https://docs.python.org/3.13/library/functions.html#sum)); `min(values)` and `max(values)` give the smallest and the largest; `sorted(values)` gives a new list in increasing order ("Return a new sorted list from the items in iterable", [Built-in Functions: `sorted`](https://docs.python.org/3.13/library/functions.html#sorted)).

How often the surveyed lessons use them: list displays in square brackets 1,694 times; subscripts `[...]` 2,299 times; `len` 390; `sum` 245; `.append` 109; `sorted` 69; `max` 42; `min` 19; slices 180; negative indices 35.

### Step by step: positions, cut points and the operations on a list

**Say it aloud.** Read `values[0]` as "values at zero", or "values sub zero", or "the item of values at index zero". Read `values[-1]` as "values at minus one"; by meaning, "the last item of values". Read `values[1:4]` as "values from one up to but not including four", or "values, slice one to four". Read `values[:2]` as "values up to two"; by meaning, "the first two items". Read `values[2:]` as "values from two on". Read `len(values)` as "len of values" or "the length of values". Read `values.append(60)` as "values dot append sixty"; by meaning, "add sixty to the end of values". Read `30 in values` as "thirty in values?" Do not call `values[1]` "the first item": it is the second. Say "the item at index one".

**How to think about it.**

1. *What kind of object is this?* A row of numbered cells. Each cell holds one arrow to a value. The numbering starts at 0, so a list with `n` items has the indices `0, 1, ..., n - 1`. The last index is `n - 1`, not `n`.
2. *Index or slice?* An index, `values[i]`, picks one cell and gives the item itself. A slice, `values[a:b]`, has a colon and gives a new list, even when it holds one item or none.
3. *For a slice, where are the cuts?* Think of the cut points between cells, numbered from 0 at the left edge to `n` at the right edge. `values[a:b]` is everything between cut `a` and cut `b`. Its length is `b - a` when `0 <= a <= b <= len(values)`. For the five-item list here, `values[4:1]` is empty, and `values[-2:4]` means `values[3:4]`, with one item. For a slice with step 1, first add the length to negative bounds, then clip each bound to the interval from 0 to the length. The length is the resulting stop minus start, or zero if that difference is negative. This is why the stop position is excluded.
4. *Does this operation change the list or make a new one?* `append` and `values[i] = x` change the list in place. A slice, `sorted(values)` and `values + other` make new lists and leave the original as it was.
5. *What would break it?* An index outside `0 ... n - 1` (and outside `-n ... -1`) raises `IndexError`. Trying to change a tuple raises `TypeError`.
6. *What is it not saying?* `len(values)` is not the last index. `values[-1]` is not "an error value"; it is the last item.

**Picture.** Look at the row of five cells first: it is the list `[10, 20, 30, 40, 50]`. Above each cell are its two indices: counting from the left starting at 0 (the lower row of numbers), and counting from the right starting at -1 (the upper row). Under the cells are the six cut points, numbered 0 to 5, each sitting on a boundary between cells. The double-headed arrow runs from cut 1 to cut 4, and the three hatched cells between those cuts are the slice `values[1:4]`, which is `[20, 30, 40]`. Conclude two things. An index names a cell, and the largest index is one less than the length. For the forward slice shown, both cuts lie within the list and the start is at most the stop, so its length is the stop minus the start.

![A list of five cells holding 10 to 50 with indices 0 to 4 and minus 5 to minus 1 above, cut points 0 to 5 below, and the slice from cut 1 to cut 4 hatched](../figures/000_list_index_positions.png)

**By hand, every step.** With `values = [10, 20, 30, 40, 50]`, find `values[-2]`, `values[1:4]`, `values[:2]`, `values[2:]` and `len(values[1:4])`.

1. The list has five items, so `n = 5`. (Counting.)
2. `values[-2]`: a negative index counts from the right, and `-2` is the same cell as index `n - 2 = 3`. The item at index 3 is `40`. (Negative index rule: index `-k` is index `n - k`.)
3. `values[1:4]`: cut 1 is after the first cell, cut 4 is after the fourth cell. Between them are the cells with indices 1, 2 and 3: `[20, 30, 40]`. (Slice: start included, stop excluded.)
4. `values[:2]`: the start is missing, so it is cut 0. From cut 0 to cut 2: indices 0 and 1: `[10, 20]`. (Missing start means the beginning.)
5. `values[2:]`: the stop is missing, so it is cut 5, the end. From cut 2 to cut 5: indices 2, 3 and 4: `[30, 40, 50]`. (Missing stop means the end.)
6. `len(values[1:4])` is `4 - 1 = 3`. (These bounds satisfy `0 <= 1 <= 4 <= 5`, so the slice length is stop minus start.)

Check by a different route: steps 4 and 5 cut the list at the same point, so joined together they must give back the whole list: `[10, 20] + [30, 40, 50]` is `[10, 20, 30, 40, 50]`. The tutorial states this property as "s[:i] + s[i:] is always equal to s".

**In Python, line by line.**

<!-- run:000-12 -->
```python
values = [10, 20, 30, 40, 50]
print(len(values))
print(values[0], values[1], values[4])
print(values[-1], values[-2], values[-5])
print(values[1:4], values[:2], values[2:])
print(values[::2], values[::-1])

values.append(60)
values[0] = 11
print(values)
print(sum(values), min(values), max(values))
print(sorted([3, 1, 2]), sorted([3, 1, 2], reverse=True))
print(30 in values, 35 in values, 35 not in values)

pair = (3, 4)
x, y = pair
print(pair, pair[0], x, y, len(pair))

grid = [[1, 2, 3], [4, 5, 6]]
print(len(grid), len(grid[0]), grid[1], grid[1][2])

print([1, 2] + [3], [0] * 3, list(range(4)), [])
print("abc"[0], "abc"[-1], len("abc"), "b" in "abc")
```
<!-- out:000-12 -->
```text
5
10 20 50
50 40 10
[20, 30, 40] [10, 20] [30, 40, 50]
[10, 30, 50] [50, 40, 30, 20, 10]
[11, 20, 30, 40, 50, 60]
211 11 60
[1, 2, 3] [3, 2, 1]
True False True
(3, 4) 3 3 4 2
2 3 [4, 5, 6] 6
[1, 2, 3] [0, 0, 0] [0, 1, 2, 3] []
a c 3 True
```

- `values = [10, 20, 30, 40, 50]` makes a list of five items. `len(values)` is `5`.
- `values[0], values[1], values[4]` are `10 20 50`: the first, the second and the fifth (last) item.
- `values[-1], values[-2], values[-5]` are `50 40 10`: the last, the one before the last, and the first.
- The three slices print `[20, 30, 40] [10, 20] [30, 40, 50]`, the hand results.
- `values[::2]` has a third number after a second colon: the **step**. It takes every second item from the beginning: `[10, 30, 50]`. `values[::-1]` uses a step of minus one: the whole list in reverse order.
- `values.append(60)` adds `60` at the end. `values[0] = 11` replaces the item at index 0. The list is now `[11, 20, 30, 40, 50, 60]`. Both changed the list in place.
- `sum(values), min(values), max(values)` are `211 11 60`.
- `sorted([3, 1, 2])` is `[1, 2, 3]`. With `reverse=True` the order is decreasing: `[3, 2, 1]`. The form `reverse=True` is a **keyword argument**: an input given by name.
- `30 in values` is `True`; `35 in values` is `False`; `35 not in values` is `True`.
- `pair = (3, 4)` makes a tuple. `x, y = pair` unpacks it into two names. A tuple is indexed like a list: `pair[0]` is `3`. `len(pair)` is `2`.
- `grid = [[1, 2, 3], [4, 5, 6]]` is a list whose two items are lists: a table with two rows. `len(grid)` is `2` (rows). `len(grid[0])` is `3` (items in the first row). `grid[1]` is the second row. `grid[1][2]` is read in two steps, left to right: first `grid[1]`, the row `[4, 5, 6]`; then `[2]` of that row, `6`.
- `[1, 2] + [3]` joins two lists into a new one. `[0] * 3` repeats a list: `[0, 0, 0]`. `list(range(4))` makes `[0, 1, 2, 3]` (`range` is explained in the next section). `[]` is the empty list, with length 0.
- Strings obey the same position rules: `"abc"[0]` is `a`, `"abc"[-1]` is `c`, `len("abc")` is `3`, and `"b" in "abc"` is `True`.

**Common mistake.** Using the length as an index, trying to change a tuple, and expecting `.sort()` to hand back a list.

<!-- run:000-13 -->
```python
values = [10, 20, 30, 40, 50]
n = len(values)
print("n:", n, " last index:", n - 1, " last item:", values[n - 1])

try:
    print(values[n])
except IndexError as e:
    print(type(e).__name__ + ":", e)

print(values[3:100], values[7:9])

pair = (3, 4)
try:
    pair[0] = 9
except TypeError as e:
    print(type(e).__name__ + ":", e)

numbers = [3, 1, 2]
result = numbers.sort()
print(result, numbers)
numbers = [3, 1, 2]
result = sorted(numbers)
print(result, numbers)

print("ab" in "abc")
try:
    print(1 in "abc")
except TypeError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:000-13 -->
```text
n: 5  last index: 4  last item: 50
IndexError: list index out of range
[40, 50] []
TypeError: 'tuple' object does not support item assignment
None [1, 2, 3]
[1, 2, 3] [3, 1, 2]
True
TypeError: 'in <string>' requires string as left operand, not int
```

- The first line prints `n: 5  last index: 4  last item: 50`. The last index is `n - 1`.
- `values[n]` is `values[5]`, and there is no cell with index 5. Python raises `IndexError: list index out of range`. This is the off-by-one error: counting from one in a language that counts from zero.
- A slice is more forgiving than an index, and that can hide a mistake: `values[3:100]` gives `[40, 50]` (it stops at the end of the list), and `values[7:9]` gives the empty list `[]` with no error.
- `pair[0] = 9` raises `TypeError: 'tuple' object does not support item assignment`. A tuple cannot be changed. Make a new tuple instead.
- `result = numbers.sort()` sorts the list in place (the documentation says "Sort the items of the list in place", [Data Structures](https://docs.python.org/3.13/tutorial/datastructures.html#more-on-lists)) and returns `None`. So `result` is `None` and `numbers` is now `[1, 2, 3]`. By contrast `sorted(numbers)` returns a new sorted list and leaves `numbers` as `[3, 1, 2]`. The surveyed lessons use `sorted` 69 times and `.sort()` 2 times.

- The final checks use string membership. `"ab"` is a substring of `"abc"`, so the first prints `True`. The integer `1` is not a valid substring to look for: Python raises `TypeError` instead of returning `False`.

Notice an off-by-one error by testing the smallest case by hand: for a list with one item, which index is valid? The only valid nonnegative index is 0; -1 names that same item.

Learn this properly in [lesson 033](../lessons/04_python/033_collections_mutation_and_copying.md), sections "Lists and tuples represent ordered positions" and "Slices describe a selection of positions".

## Loops: `for`, `range`, `enumerate`, `zip`, `while` and `break`

A **loop** runs a block of statements several times. The block is the group of lines under the loop's first line, moved to the right by four spaces: this is **indentation**, and in Python it is part of the grammar. The indented block is the loop's **body**. The first line that returns to the left margin is after the loop and runs once, when the loop has finished.

- **`for`.** "Python's for statement iterates over the items of any sequence (a list or a string), in the order that they appear in the sequence." ([More Control Flow Tools](https://docs.python.org/3.13/tutorial/controlflow.html#for-statements)). `for x in values:` binds `x` to the first item and runs the body; binds `x` to the second item and runs the body; and so on to the last item. Each run of the body is one **pass** (also called an iteration).
- **`range`.** `range(n)` supplies the whole numbers `0, 1, ..., n - 1`. "The given end point is never part of the generated sequence; range(10) generates 10 values, the legal indices for items of a sequence of length 10." (same page, section on `range`). `range(a, b)` supplies `a, a + 1, ..., b - 1`. `range(a, b, step)` moves in jumps of `step`.
- **`enumerate`.** `enumerate(values)` supplies pairs: a count and an item. It returns "a tuple containing a count (from start which defaults to 0) and the values obtained from iterating over iterable" ([Built-in Functions: `enumerate`](https://docs.python.org/3.13/library/functions.html#enumerate)).
- **`zip`.** `zip(a, b)` walks two lists side by side: "Iterate over several iterables in parallel, producing tuples with an item from each one." It stops with the shorter one: "By default, zip() stops when the shortest iterable is exhausted." ([Built-in Functions: `zip`](https://docs.python.org/3.13/library/functions.html#zip)).
- **`while`.** "The while statement is used for repeated execution as long as an expression is true" ([Compound statements](https://docs.python.org/3.13/reference/compound_stmts.html#the-while-statement)). The condition is tested before every pass.
- **`break` and `continue`.** "The break statement breaks out of the innermost enclosing for or while loop" and "The continue statement continues with the next iteration of the loop" ([More Control Flow Tools](https://docs.python.org/3.13/tutorial/controlflow.html#break-and-continue-statements)).

An **iterable** is any object that can supply its items one at a time: a list, a tuple, a string, a `range`, the result of `zip` or `enumerate`. A `for` loop accepts any iterable.

Uses in the surveyed lessons: `for` 681 times, in 30 lessons; `range` 722 (508 with one argument, 204 with two, 10 with three); `zip` 98; `enumerate` 18; `while` 26; `break` 8; `continue` 6.

### Step by step: tracing a loop one pass at a time

**Say it aloud.** Read `for x in values:` as "for x in values", or "for each x in values, do the following". Read `for i in range(5):` as "for i in range five"; by meaning, "for i from zero up to but not including five". Read `range(1, 6)` as "range from one to six", and add "six excluded" until it is automatic. Read `for name, score in zip(names, scores):` as "for name and score in zip of names and scores"; by meaning, "for each name together with its score". Read `for i, name in enumerate(names):` as "for i and name in enumerate of names"; by meaning, "for each name, with its position i". Read `while x > 1:` as "while x is greater than one". Read `total = total + x` as "total gets total plus x". Do not read `range(5)` as "one to five": it is zero to four.

**How to think about it.** Ask five questions of every loop before running it.

1. *What supplies the items, and what are they, written out?* Write the list: `range(1, 6)` is `1, 2, 3, 4, 5`. If you cannot write it out, you cannot predict the loop.
2. *How many passes?* If the loop does not exit early, the number of supplied items. For `range(a, b)` this is `max(0, b - a)`: `range(5, 2)` is empty. For `zip` it is the length of the shorter input.
3. *Which names does the loop line rebind on each pass?* The names between `for` and `in`.
4. *Which names does the body change, and what are their values before the first pass?* A name that collects a result (a running total, a list being filled) must be bound before the loop starts: `total = 0` or `found = []`. This pattern, start empty and add one piece per pass, is called an **accumulator**.
5. *Which lines are inside the body?* Only the indented ones. A `print` at the left margin runs once, after the last pass.

For a `while` loop, add: *how does it stop?* If it stops by making its condition false, some state read by that condition must change. It can also exit through `break`, through `return` from its function (a named block of code; `return` leaves that call, as Functions explains below), or through an exception (an error that interrupts normal flow, covered in Errors below). If its initial condition is false, it runs no passes. For example, `while True:` with an indented `break` runs once and exits without changing the condition.

**Picture.** Look first at the four lines of code at the left: a total that starts at 0 and a loop over the list `[3, 1, 4]`. The table has one row per pass and one column per name: which pass it is, what `x` is bound to on that pass, the value of `total` when the pass begins, what the right side of the assignment computes, and the value of `total` when the pass ends. The arrows show the one idea that makes a loop traceable: the "total after" of one pass is the "total before" of the next. Conclude that a loop is read by filling in this table row by row, and that the answer is in the bottom-right cell.

![A table tracing a loop that adds 3, 1 and 4 into a running total: three rows, one per pass, with arrows carrying each total after into the next row's total before](../figures/000_loop_passes.png)

**By hand, every step.** Trace this loop, which the first snippet below runs:

```text
total = 0
for x in [3, 1, 4]:
    before = total
    total = total + x
```

1. Before the loop: `total` is bound to `0`. (Assignment.)
2. The list has three items, so there will be three passes. (Counting.)
3. Pass 1: `x` is bound to the first item, `3`. `before = total` binds `before` to `0`. The right side `total + x` is `0 + 3 = 3`. `total` is rebound to `3`.
4. Pass 2: `x` is bound to the second item, `1`. `before` is `3`. The right side is `3 + 1 = 4`. `total` is rebound to `4`.
5. Pass 3: `x` is bound to the third item, `4`. `before` is `4`. The right side is `4 + 4 = 8`. `total` is rebound to `8`.
6. No items are left. The loop ends. `total` is `8`, and `x` is still bound to the last item, `4`.

| Pass | `x` | `total` before | right side | `total` after |
|---|---|---|---|---|
| 1 | 3 | 0 | 0 + 3 | 3 |
| 2 | 1 | 3 | 3 + 1 | 4 |
| 3 | 4 | 4 | 4 + 4 | 8 |

Check by a different route: `3 + 1 + 4 = 8`, and `sum([3, 1, 4])` is `8`.

**In Python, line by line.**

<!-- run:000-14 -->
```python
print(list(range(5)))
print(list(range(1, 6)))
print(list(range(0, 10, 2)))
print(list(range(5, 0, -1)))

total = 0
for x in [3, 1, 4]:
    before = total
    total = total + x
    print("x =", x, " total before:", before, " total after:", total)
print("final total:", total)

for i in range(3):
    print("pass with i =", i)
print("after the loop, i is still", i)
```
<!-- out:000-14 -->
```text
[0, 1, 2, 3, 4]
[1, 2, 3, 4, 5]
[0, 2, 4, 6, 8]
[5, 4, 3, 2, 1]
x = 3  total before: 0  total after: 3
x = 1  total before: 3  total after: 4
x = 4  total before: 4  total after: 8
final total: 8
pass with i = 0
pass with i = 1
pass with i = 2
after the loop, i is still 2
```

- The first four lines show what `range` supplies. `range(5)` on its own prints as `range(0, 5)`, a compact description; wrapping it in `list(...)` writes the numbers out. `range(5)` is `0` to `4`: five numbers, and 5 itself is excluded. `range(1, 6)` is `1` to `5`. `range(0, 10, 2)` goes in steps of two and stops before 10. `range(5, 0, -1)` counts down from 5 and stops before 0.
- `total = 0` starts the accumulator. The loop then prints one line per pass, and the three lines match the three rows of the hand table.
- `print("final total:", total)` is at the left margin, so it runs once, after the loop: `8`.
- `for i in range(3):` runs the body three times with `i` bound to `0`, then `1`, then `2`. This is the standard way to say "do this three times". When the count itself is not needed, the lessons name it `_` (an underscore), which is an ordinary name used by convention for "a value I will not use".
- The last line shows that the loop name survives the loop: `i` is still `2`.

Now the two helpers that the lessons use for walking through lists.

<!-- run:000-15 -->
```python
names = ["a", "b", "c"]
scores = [0.5, 0.25, 0.125]

for i, name in enumerate(names):
    print(i, name)

for name, score in zip(names, scores):
    print(name, score)

for i in range(len(names)):
    print(i, names[i], scores[i])

print(list(enumerate(names)))
print(list(zip(names, scores)))

for number, (name, score) in enumerate(zip(names, scores), start=1):
    print(f"{number}. {name}: {score}")
```
<!-- out:000-15 -->
```text
0 a
1 b
2 c
a 0.5
b 0.25
c 0.125
0 a 0.5
1 b 0.25
2 c 0.125
[(0, 'a'), (1, 'b'), (2, 'c')]
[('a', 0.5), ('b', 0.25), ('c', 0.125)]
1. a: 0.5
2. b: 0.25
3. c: 0.125
```

- `for i, name in enumerate(names):` supplies the pairs `(0, 'a')`, `(1, 'b')`, `(2, 'c')`. On each pass the pair is unpacked into `i` and `name`, exactly as `red, blue = 3, 2` unpacked a pair earlier.
- `for name, score in zip(names, scores):` supplies the pairs `('a', 0.5)`, `('b', 0.25)`, `('c', 0.125)`: the first items together, then the second items together, then the third.
- The third loop does the same work with positions: `range(len(names))` is `0, 1, 2`, and `names[i]`, `scores[i]` fetch the items. It prints the same information. The `zip` form says the intent ("each name with its score") without index arithmetic, which is why the lessons prefer it.
- `list(enumerate(names))` and `list(zip(names, scores))` write out the pairs that the two helpers supply.
- The last loop combines both: `enumerate(zip(names, scores), start=1)` supplies `(1, ('a', 0.5))`, then `(2, ('b', 0.25))`, then `(3, ('c', 0.125))`. The pattern `number, (name, score)` on the left unpacks the outer pair and the inner pair in one step. `start=1` makes the count begin at one.

And the loop that runs until a condition changes.

Each `if` below tests the comparison after it and runs its further-indented block only when the test is true. The `for` body has four spaces; the `print` and `break` inside its `if` have eight. In the final loop, `continue` has eight spaces, but `print("odd:", n)` has four: it belongs to the loop, outside the `if`. The Decisions section explains `if` in full.

<!-- run:000-16 -->
```python
x = 100.0
steps = 0
while x > 1:
    x = x / 2
    steps += 1
    print(steps, x)
print("stopped after", steps, "steps with x =", x)

for n in range(1, 100):
    if n * n > 50:
        print("first n with n * n > 50:", n)
        break
print("n after the loop:", n)

for n in range(6):
    if n % 2 == 0:
        continue
    print("odd:", n)
```
<!-- out:000-16 -->
```text
1 50.0
2 25.0
3 12.5
4 6.25
5 3.125
6 1.5625
7 0.78125
stopped after 7 steps with x = 0.78125
first n with n * n > 50: 8
n after the loop: 8
odd: 1
odd: 3
odd: 5
```

**By hand, every step.** Trace the `while` loop with a table. The condition is tested before each pass.

| Test `x > 1` | Pass | `x = x / 2` | `steps += 1` |
|---|---|---|---|
| `100.0 > 1` is True | 1 | 50.0 | 1 |
| `50.0 > 1` is True | 2 | 25.0 | 2 |
| `25.0 > 1` is True | 3 | 12.5 | 3 |
| `12.5 > 1` is True | 4 | 6.25 | 4 |
| `6.25 > 1` is True | 5 | 3.125 | 5 |
| `3.125 > 1` is True | 6 | 1.5625 | 6 |
| `1.5625 > 1` is True | 7 | 0.78125 | 7 |
| `0.78125 > 1` is False | loop ends | | |

The condition was tested eight times and the body ran seven times. Check by a different route: halving seven times divides by `2 ** 7 = 128`, and `100 / 128 = 0.78125`.

- In the second block, `for n in range(1, 100):` would run 99 passes, but the body tests `n * n > 50` on each pass. For `n` from 1 to 7 the test is false (`7 * 7 = 49`). At `n = 8` it is true (`8 * 8 = 64`): the `print` runs, and `break` leaves the loop at once. The line after the loop shows `n` is `8`: the remaining passes never happened.
- In the third block, `continue` skips the rest of the body for even `n` and moves to the next pass, so only the odd numbers 1, 3 and 5 are printed.

**Common mistake.** An end point that is one too small, a line with the wrong indentation, and two lists of different lengths.

<!-- run:000-17 -->
```python
n = 5
wrong = 0
for k in range(1, n):
    wrong = wrong + k
right = 0
for k in range(1, n + 1):
    right = right + k
print("range(1, n) gives", list(range(1, n)), "sum", wrong)
print("range(1, n + 1) gives", list(range(1, n + 1)), "sum", right)

total = 0
for x in [3, 1, 4]:
    total = total + x
    print("inside:", total)
print("outside:", total)

weights = [1, 2, 3]
values = [10, 20]
print(list(zip(weights, values)))
try:
    print(list(zip(weights, values, strict=True)))
except ValueError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:000-17 -->
```text
range(1, n) gives [1, 2, 3, 4] sum 10
range(1, n + 1) gives [1, 2, 3, 4, 5] sum 15
inside: 3
inside: 4
inside: 8
outside: 8
[(1, 10), (2, 20)]
ValueError: zip() argument 2 is shorter than argument 1
```

- To add the numbers 1 to 5, `range(1, n)` with `n = 5` supplies only `1, 2, 3, 4`, and the sum is `10`. The stop value is excluded, so the correct call is `range(1, n + 1)`, which gives `15`. Notice the mistake by writing the range out as a list, or by checking a small case against the answer you know (`1 + 2 + 3 + 4 + 5 = 15`).
- The second block prints `inside:` three times and `outside:` once. The only difference between the two `print` lines is the four spaces. An indented line belongs to the body and runs on every pass. A line at the margin runs once. When a loop prints too many or too few lines, check the indentation first.
- `zip(weights, values)` with three weights and two values supplies two pairs. The third weight is dropped, and there is no error message. A weighted sum computed from those pairs would be wrong without any warning. Adding `strict=True` turns the mismatch into `ValueError: zip() argument 2 is shorter than argument 1`. 3 of the surveyed lessons, the first of them lesson 021, use `strict=True` for this reason.

**Why a researcher cares.** Training a model is a loop: [code/train_gpu.py](../../code/train_gpu.py), line 179, is `for step in range(args.steps):`, and everything a training run does happens inside its body. `step` runs from `0` to `args.steps - 1`, which is why the log line prints `step + 1`. An off-by-one error in such a loop trains one step too few, or evaluates on the wrong step, and no error message appears. A silently truncated `zip` is the same kind of failure: predictions paired with the wrong number of labels give a metric that looks reasonable and is wrong.

Learn this properly in [lesson 032](../lessons/04_python/032_control_flow_and_invariants.md), sections "For loops visit supplied values", "An invariant explains every partial result", "While loops repeat while a condition remains true" and "Break and continue change a loop's path". What `zip`, `enumerate` and `range` really are is the subject of [lesson 059](../lessons/07_scientific_python/059_iterators_generators_and_batching.md).

## Decisions: `if`, `elif`, `else` and the conditional expression

An `if` statement runs a block only when a condition is true. The tutorial: "There can be zero or more elif parts, and the else part is optional. The keyword 'elif' is short for 'else if', and is useful to avoid excessive indentation." ([More Control Flow Tools](https://docs.python.org/3.13/tutorial/controlflow.html#if-statements)).

```text
if condition_1:
    block_1          runs when condition_1 is true
elif condition_2:
    block_2          runs when condition_1 is false and condition_2 is true
else:
    block_3          runs when every condition above is false
```

Python tests the conditions from the top and runs the block of the first one that is true. It then skips the rest of the chain. At most one block of a chain runs.

A **conditional expression** makes the same kind of choice inside one line and produces a value: `a if condition else b`. "The expression x if C else y first evaluates the condition, C rather than x. If C is true, x is evaluated and its value is returned; otherwise, y is evaluated and its value is returned." ([Expressions](https://docs.python.org/3.13/reference/expressions.html#conditional-expressions)).

Uses in the surveyed lessons: `if` statements 220; conditional expressions 31; `elif` 9.

### Step by step: which block runs

**Say it aloud.** Read `if x < 0:` as "if x is less than zero". Read `elif x == 0:` as "else if x is equal to zero". Read `else:` as "else", or "otherwise". Read `size = "small" if abs(x) < 3 else "large"` as "size gets small if the absolute value of x is less than three, else large". Note the word order of the one-line form: the value for the true case comes first, then the condition, then the value for the false case.

**How to think about it.**

1. *What are the conditions, in order?* List them. Each is an expression whose truth is tested. The built-in numeric comparisons here return `True` or `False`; other objects may need a different truth test.
2. *Which is the first true one for this input?* That block runs. Stop looking.
3. *Is there an `else`?* If yes, exactly one block of the chain runs for every input. If no, it is possible that none runs.
4. *Are these branches of one chain, or separate `if` statements?* Two `if` statements in a row are two independent questions, and both blocks can run. `if` followed by `elif` is one question with several answers.
5. *Do the branches cover every case, and in the right order?* Test one input for each branch and one at each boundary.

**By hand, every step.** Trace the chain in the snippet below for `x = -2`, `x = 0` and `x = 3`.

| `x` | `x < 0` | `x == 0` | block that runs | `label` | `abs(x) < 3` | `size` |
|---|---|---|---|---|---|---|
| -2 | True | not tested | first | `negative` | `2 < 3` is True | `small` |
| 0 | False | True | second | `zero` | `0 < 3` is True | `small` |
| 3 | False | False | `else` | `positive` | `3 < 3` is False | `large` |

For `x = -2` the first condition is true, so Python never tests `x == 0`. For `x = 3` the comparison `3 < 3` is false, because `<` is strict: the boundary value belongs to the `else` side.

**In Python, line by line.**

<!-- run:000-18 -->
```python
for x in [-2, 0, 3]:
    if x < 0:
        label = "negative"
    elif x == 0:
        label = "zero"
    else:
        label = "positive"
    size = "small" if abs(x) < 3 else "large"
    print(x, label, size)

x = 7
if x > 5:
    print("x is greater than 5")
if x > 100:
    print("this line does not run")
print("done")
```
<!-- out:000-18 -->
```text
-2 negative small
0 zero small
3 positive large
x is greater than 5
done
```

- The `for` line runs the chain three times, for `-2`, `0` and `3`. The three output lines match the hand table.
- `size = "small" if abs(x) < 3 else "large"` is one assignment. Its right side is a conditional expression that produces one of two strings.
- In the second block, `if x > 5:` has no `else`. With `x = 7` the condition is true and its line prints. `if x > 100:` is false, its block is skipped, and nothing is printed for it. `print("done")` is at the margin and always runs.

**Common mistake.** Putting a wide condition before a narrow one, and writing two `if` statements where a chain was meant.

The next snippet packages each chain in a **function**, a named block of code. `def grade_wrong(score):` defines the function; it does not run its body yet. The **parameter** `score` is the name the body uses for its input. A **call**, such as `grade_wrong(95)`, starts the body with the **argument** `95` bound to `score`. `return "pass"` ends that call and supplies the string `"pass"` to the expression that called it. The surrounding `print` then displays that result. Follow definition → call → returned value when tracing this snippet; the later functions section develops the full model.

<!-- run:000-19 -->
```python
def grade_wrong(score):
    if score >= 50:
        return "pass"
    elif score >= 90:
        return "excellent"
    else:
        return "fail"

def grade_right(score):
    if score >= 90:
        return "excellent"
    elif score >= 50:
        return "pass"
    else:
        return "fail"

for score in [95, 60, 10]:
    print(score, grade_wrong(score), grade_right(score))

x = 95
if x >= 50:
    print("first if ran")
if x >= 90:
    print("second if ran too")
```
<!-- out:000-19 -->
```text
95 pass excellent
60 pass pass
10 fail fail
first if ran
second if ran too
```

- `grade_wrong` tests `score >= 50` first. A score of 95 passes that test, so the function returns `"pass"`, and the body that returns `"excellent"` can never run: every score of at least 90 is also at least 50. The `elif` test itself is reached for scores below 50, such as 10, but then it is false. The output shows `95 pass excellent`: the wrong function says `pass`, the repaired one says `excellent`. (The section on [functions](#functions-def-parameters-return-and-lambda) gives a fuller call trace.)
- `grade_right` tests the narrowest condition first. Notice the mistake by testing one input for every branch: if some branch cannot be reached by any input, the order is wrong.
- The last block has two separate `if` statements. With `x = 95` both conditions are true and both lines print. If only one message was wanted, the second `if` should have been `elif`.

Learn this properly in [lesson 032](../lessons/04_python/032_control_flow_and_invariants.md), section "Branches choose which statements execute".

## Comprehensions and generator expressions

A **list comprehension** builds a list in one line by looping. "List comprehensions provide a concise way to create lists." and "A list comprehension consists of brackets containing an expression followed by a for clause, then zero or more for or if clauses. The result will be a new list resulting from evaluating the expression in the context of the for and if clauses which follow it." ([Data Structures](https://docs.python.org/3.13/tutorial/datastructures.html#list-comprehensions)).

```text
[ expression  for name in iterable  if condition ]
```

For the numeric examples below, this loop builds the same list. It differs in where its target name is bound. A **scope** is a region in which a name refers to a binding. A comprehension binds its target in a separate scope; an ordinary `for` loop binds its target in the surrounding scope. Keep that difference when expanding the list-building steps:

```text
result = []
for name in iterable:
    if condition:
        result.append(expression)
```

A **generator expression** has the same inside in round parentheses: `(v * v for v in values)`. When it is the only argument to a call, those extra parentheses can be omitted: `sum(v * v for v in values)`. Keep them when assigning the generator to a name or passing another argument, as in `sum((v * v for v in values), 10)`. It supplies the values one at a time to the function that is consuming them and does not build a list. "Generator expressions are more compact but less versatile than full generator definitions and tend to be more memory friendly than equivalent list comprehensions." ([Classes: generator expressions](https://docs.python.org/3.13/tutorial/classes.html#generator-expressions)).

Uses in the surveyed lessons: list comprehensions 620, in 26 lessons, from lesson 003 on; generator expressions 327, in 24 lessons. Most generator expressions sit inside `sum(...)`, `all(...)`, `any(...)`, `max(...)`, `min(...)` or `", ".join(...)`.

### Step by step: unfolding a comprehension's list-building steps

**Say it aloud.** Read `[v * v for v in values]` as "the list of v times v, for v in values"; by meaning, "the squares of the values, as a list". Read `[v for v in values if v % 2 == 0]` as "the list of v, for v in values, if v mod two is equal to zero"; by meaning, "the even values". Read `sum(v * v for v in values)` as "the sum of v times v, for v in values". This is the spoken form of the mathematical sum sign: `Σ v²` over the values. Read `all(v > 0 for v in values)` as "all of v greater than zero, for v in values"; by meaning, "every value is positive". Read `any(...)` as "at least one".

**How to think about it.** Read a comprehension from the middle outward, not from left to right.

1. *Find the `for`: what supplies the items, and what is each one called?* In `[v * v for v in values]`: the items of `values`, each called `v`.
2. *Is there an `if` at the end?* It is a filter: an item that fails the condition contributes nothing.
3. *Now read the expression at the front: what is made from each item that survives?* Here `v * v`.
4. *What is the result?* With square brackets: a new list, one entry per surviving item, in order. With round parentheses: a generator that supplies values as requested. Its own parentheses can be omitted when it is the only argument to a call.
5. *What else can happen?* The arithmetic and comparisons in these numeric examples only read `values`. A comprehension is not a promise against mutation: a call in its expression or filter can change an object. Its target `v` belongs to a separate scope, so it does not replace an existing outer `v`.

When a comprehension is hard to read, unfold its list-building steps: write the empty list, the `for` line, the `if` line and the `append` line, then trace the loop with a table. An ordinary loop leaves its final target binding outside the loop; a comprehension does not.

**By hand, every step.** Unfold and trace `[v * v for v in values if v % 2 == 0]` with `values = [1, 2, 3, 4, 5]`.

| Pass | `v` | `v % 2 == 0` | appended | `result` after |
|---|---|---|---|---|
| 1 | 1 | `1 == 0` is False | nothing | `[]` |
| 2 | 2 | `0 == 0` is True | `2 * 2 = 4` | `[4]` |
| 3 | 3 | False | nothing | `[4]` |
| 4 | 4 | True | `4 * 4 = 16` | `[4, 16]` |
| 5 | 5 | False | nothing | `[4, 16]` |

The result is `[4, 16]`. Check by a different route: the even values are 2 and 4, and their squares are 4 and 16.

**In Python, line by line.** Each comprehension is printed directly under the loop that builds the same list here, so the two outputs can be compared. The later check shows the different target bindings.

<!-- run:000-20 -->
```python
values = [1, 2, 3, 4, 5]

squares = []
for v in values:
    squares.append(v * v)
print(squares)
print([v * v for v in values])

evens = []
for v in values:
    if v % 2 == 0:
        evens.append(v)
print(evens)
print([v for v in values if v % 2 == 0])

total = 0
for v in values:
    total = total + v * v
print(total)
print(sum(v * v for v in values))

print(all(v > 0 for v in values), any(v > 4 for v in values))
print([(a, b) for a in [1, 2] for b in "xy"])
print([str(v) for v in values])
print(", ".join(str(v) for v in values))
print([w * x for w, x in zip([1, 2, 3], [10, 20, 30])])

print("empty all/any:", all([]), any([]))
v = 99
print("comprehension:", [v * v for v in [1, 2, 3]], "outer v:", v)
squares = []
for v in [1, 2, 3]:
    squares.append(v * v)
print("loop:", squares, "outer v:", v)
values = [1, 2]
result = [values.append(0) for _ in range(2)]
print("result:", result, "changed values:", values)
```
<!-- out:000-20 -->
```text
[1, 4, 9, 16, 25]
[1, 4, 9, 16, 25]
[2, 4]
[2, 4]
55
55
True True
[(1, 'x'), (1, 'y'), (2, 'x'), (2, 'y')]
['1', '2', '3', '4', '5']
1, 2, 3, 4, 5
[10, 40, 90]
empty all/any: True False
comprehension: [1, 4, 9] outer v: 99
loop: [1, 4, 9] outer v: 3
result: [None, None] changed values: [1, 2, 0, 0]
```

- The first loop builds the squares with an empty list and `append`. The comprehension on the next line prints the same list, `[1, 4, 9, 16, 25]`.
- The second loop keeps the even values with an `if`. The comprehension with `if v % 2 == 0` at the end prints the same list, `[2, 4]`.
- The third loop accumulates a sum of squares in `total`: `55`. `sum(v * v for v in values)` computes the same number for these integer inputs in one line. Floating-point accumulation can differ; practice problem 5 tests that limit. There are no square brackets inside `sum(...)`: this is a generator expression.
- `all(v > 0 for v in values)` is `True`: every value is positive. `any(v > 4 for v in values)` is `True`: at least one value (5) is greater than 4. `all` and `any` are the code forms of "for every" and "there exists".
- The empty check prints `True False`. `all([])` is `True` because no item fails the test. `any([])` is `False` because no item passes it. Thus `all` does not prove that data exists. If positive data must also be nonempty, check `len(values) > 0 and all(v > 0 for v in values)`.
- `[(a, b) for a in [1, 2] for b in "xy"]` has two `for` clauses. They nest in the order written: for each `a`, run through every `b`. The result has `2 * 2 = 4` pairs, with `a` changing slowest.
- `[str(v) for v in values]` turns each number into text: `['1', '2', '3', '4', '5']`. The quotation marks in the output show that the items are strings.
- `", ".join(str(v) for v in values)` joins strings with the separator `", "` between them: `1, 2, 3, 4, 5`. Read it "comma-space, dot, join". The separator comes first and the items go in the parentheses. `join` accepts only strings, which is why each `v` is passed through `str`.
- The line with `zip` combines it with a comprehension: `[w * x for w, x in zip([1, 2, 3], [10, 20, 30])]` multiplies matching items: `[10, 40, 90]`. Put `sum(...)` around the same inside and you have a dot product; lesson 022 does exactly that.
- In the scope check, the comprehension produces `[1, 4, 9]` and leaves the outer `v` at `99`. The ordinary loop produces the same list but leaves `v` at `3`. Equal list contents do not imply equal effects on names.
- In the mutation check, `range(2)` supplies two passes. Each expression calls `values.append(0)`, which changes `values` and returns `None`. The result list is `[None, None]`; the input becomes `[1, 2, 0, 0]`. A filter can also call a mutating method. Read the expression and filter before assuming the input stays unchanged.

**Common mistake.** Using a generator expression twice, asking for its length, or dropping its parentheses in a call with another argument.

<!-- run:000-21 -->
```python
values = [1, 2, 3]

squares = (v * v for v in values)
print(type(squares).__name__)
print(sum(squares))
print(sum(squares))

squares = [v * v for v in values]
print(type(squares).__name__)
print(sum(squares))
print(sum(squares))

try:
    print(len(v * v for v in values))
except TypeError as e:
    print(type(e).__name__ + ":", e)

print(sum((v * v for v in values), 10))
try:
    compile("sum(v * v for v in values, 10)", "example", "exec")
except SyntaxError as e:
    print(type(e).__name__ + ":", e.msg)
```
<!-- out:000-21 -->
```text
generator
14
0
list
14
14
TypeError: object of type 'generator' has no len()
24
SyntaxError: Generator expression must be parenthesized
```

- `squares = (v * v for v in values)` with round brackets is a generator expression bound to a name. Its type is `generator`. It is not a list.
- The first `sum(squares)` prints `14`. The second prints `0`. A generator supplies each value once. After the first `sum` consumed them, nothing is left, and the sum of nothing is zero. There is no error message.
- With square brackets, `squares` is a list. It can be read as many times as needed: both sums print `14`.
- `len(v * v for v in values)` raises `TypeError: object of type 'generator' has no len()`. A generator does not know how many values it will supply.

The repair: if a result is needed more than once, or its length is needed, build a list with square brackets. Omit the generator's own parentheses only when it is the sole argument to the call that consumes it. In the last two checks, `sum` starts at `10` and adds `1 + 4 + 9`, giving `24`. With that second argument, dropping the generator's parentheses raises `SyntaxError`.

Learn this properly in [lesson 033](../lessons/04_python/033_collections_mutation_and_copying.md), which uses comprehensions throughout, and [lesson 059](../lessons/07_scientific_python/059_iterators_generators_and_batching.md), sections "An iterable offers iteration; an iterator carries progress" and "A generator suspends a function between results".

## Dictionaries and sets

A **dictionary** (type `dict`) stores pairs: a **key** and the **value** that belongs to it. "It is best to think of a dictionary as a set of key: value pairs, with the requirement that the keys are unique (within one dictionary). A pair of braces creates an empty dictionary: {}." The key must be **hashable**: Python must be able to compute a stable integer hash for it, with equal keys having equal hashes. A hash helps Python locate a key. Strings and integers qualify; a tuple qualifies only if all its items qualify. A tuple containing a list does not: `{([1],): 1}` raises `TypeError: unhashable type: 'list'`. See [Data Structures](https://docs.python.org/3.13/tutorial/datastructures.html#dictionaries) and the [hashable definition](https://docs.python.org/3.13/glossary.html#term-hashable). It is written with curly braces and colons: `{"a": 3, "b": 1}`. `counts["a"]` looks up the value for the key `"a"`.

A **set** stores values with no order and no repeats. "A set is an unordered collection with no duplicate elements. Basic uses include membership testing and eliminating duplicate entries. Set objects also support mathematical operations like union, intersection, difference, and symmetric difference." and "to create an empty set you have to use set(), not {}; the latter creates an empty dictionary" ([Data Structures](https://docs.python.org/3.13/tutorial/datastructures.html#sets)). It is written with curly braces and no colons: `{1, 2, 3}`.

Uses in the surveyed lessons: dictionary displays 20, in 12 lessons; `.items()` 14; dictionary comprehensions 17; set displays 39, in 4 lessons, with `|` 18 times and `&` 31 times (lesson 009, on sets and logic, is where they start); `set(...)` 29; `.add` 9.

### Step by step: looking up by key and testing membership

**Say it aloud.** Read `counts["a"]` as "counts at a", or "counts of a"; by meaning, "the value stored under the key a". Read `counts["c"] = 5` as "counts at c gets five". Read `for key, value in counts.items():` as "for key and value in counts dot items"; by meaning, "for each key with its value". Read `{n: n * n for n in range(4)}` as "the dictionary that maps n to n times n, for n in range four". Read `2 in seen` as "two in seen?" Read `left | right` as "left union right", `left & right` as "left intersect right", and `left - right` as "left minus right", or "the items of left that are not in right".

**How to think about it.**

1. *List, dictionary or set?* Square brackets: a list (ordered positions). Curly braces with colons: a dictionary (keys to values). Curly braces without colons: a set (membership only).
2. *For a dictionary: what are the keys, and what does each value mean?* Say it as a sentence: "this maps each word to the number of times it appears".
3. *Is the key present?* `counts[key]` with a missing key raises `KeyError`. `key in counts` tests for presence. `counts.get(key, 0)` gives the value, or the default `0` when the key is missing.
4. *Does assignment add or replace?* `counts[key] = value` adds the key when it is new and replaces the value when the key exists. Keys are unique.
5. *For a set: do I only need to know whether something is in it?* A set has no positions, so `seen[0]` is an error. Print a set through `sorted(...)` so the output has a fixed order.

**By hand, every step.** Trace the first block of the snippet below.

| Line | What happens | `counts` after |
|---|---|---|
| `counts = {"a": 3, "b": 1}` | a dictionary with two keys is made | `{'a': 3, 'b': 1}` |
| `counts["a"]` | look up key `a` | value `3` (nothing changes) |
| `counts["c"] = 5` | key `c` is new, so it is added | `{'a': 3, 'b': 1, 'c': 5}` |
| `counts["a"] = counts["a"] + 1` | right side: `3 + 1 = 4`; key `a` exists, so its value is replaced | `{'a': 4, 'b': 1, 'c': 5}` |

Check by a different route: the dictionary started with two keys and one was added, so `len(counts)` must go from 2 to 3. The snippet prints `2` before the changes; three key-value lines are printed by the loop after them.

**In Python, line by line.**

<!-- run:000-22 -->
```python
counts = {"a": 3, "b": 1}
print(counts["a"], len(counts))
counts["c"] = 5
counts["a"] = counts["a"] + 1
print(counts)

for key, value in counts.items():
    print(key, value)
print(list(counts.keys()), list(counts.values()))
print("b" in counts, "z" in counts, counts.get("z", 0))

squares = {n: n * n for n in range(4)}
print(squares)

seen = {3, 1, 3, 2}
print(len(seen), sorted(seen), 2 in seen)
seen.add(7)
seen.add(1)
print(sorted(seen))
left = {1, 2, 3}
right = {3, 4}
print(sorted(left | right), sorted(left & right), sorted(left - right))
print(sorted(set([1, 1, 2, 2, 2])), len(set("banana")))
```
<!-- out:000-22 -->
```text
3 2
{'a': 4, 'b': 1, 'c': 5}
a 4
b 1
c 5
['a', 'b', 'c'] [4, 1, 5]
True False 0
{0: 0, 1: 1, 2: 4, 3: 9}
3 [1, 2, 3] True
[1, 2, 3, 7]
[1, 2, 3, 4] [3] [1, 2]
[1, 2] 3
```

- `counts["a"]` is `3` and `len(counts)` is `2`: two keys.
- After the two assignments, the dictionary prints as `{'a': 4, 'b': 1, 'c': 5}`. A dictionary keeps its keys in the order they were first added.
- `for key, value in counts.items():` supplies one `(key, value)` pair per pass: `a 4`, then `b 1`, then `c 5`.
- `counts.keys()` and `counts.values()` supply the keys alone and the values alone; `list(...)` writes them out.
- `"b" in counts` is `True`, `"z" in counts` is `False`: `in` tests the keys. `counts.get("z", 0)` is `0`: the default given for a missing key.
- `{n: n * n for n in range(4)}` is a **dictionary comprehension**: like a list comprehension, with `key: value` at the front and curly braces. It gives `{0: 0, 1: 1, 2: 4, 3: 9}`.
- `seen = {3, 1, 3, 2}` is a set. The repeated `3` is stored once, so `len(seen)` is `3`. `sorted(seen)` is the list `[1, 2, 3]`. `2 in seen` is `True`.
- `seen.add(7)` puts a new value in. `seen.add(1)` changes nothing, because `1` is already there.
- With `left = {1, 2, 3}` and `right = {3, 4}`: the union `left | right` holds everything in either, `[1, 2, 3, 4]`; the intersection `left & right` holds what is in both, `[3]`; the difference `left - right` holds what is in `left` and not in `right`, `[1, 2]`.
- `set([1, 1, 2, 2, 2])` turns a list into a set, which removes repeats: `[1, 2]` when sorted. `len(set("banana"))` counts the distinct letters of a word: `3` (b, a, n).

**Common mistake.** Looking up a key that is not there, writing `{}` for an empty set, and indexing a set.

<!-- run:000-23 -->
```python
counts = {"a": 3, "b": 1}
try:
    print(counts["z"])
except KeyError as e:
    print(type(e).__name__ + ":", e)
print(counts.get("z"), counts.get("z", 0))

print(type({}).__name__, type(set()).__name__, type({1}).__name__)

seen = {3, 1, 2}
try:
    print(seen[0])
except TypeError as e:
    print(type(e).__name__ + ":", e)
print(sorted(seen)[0])

for key in counts:
    print(key)
```
<!-- out:000-23 -->
```text
KeyError: 'z'
None 0
dict set set
TypeError: 'set' object is not subscriptable
1
a
b
```

- `counts["z"]` raises `KeyError: 'z'`. The message is the missing key itself. `counts.get("z")` returns `None` instead of raising, and `counts.get("z", 0)` returns the default `0`.
- `type({})` is `dict`: empty braces make an empty dictionary. An empty set is written `set()`. `{1}` with something inside and no colon is a set.
- `seen[0]` raises `TypeError: 'set' object is not subscriptable`. "Subscriptable" means "can be used with square brackets". A set has no first item. `sorted(seen)[0]` sorts into a list first and then indexes: `1`, the smallest item.
- A `for` loop over a dictionary supplies its keys: the last loop prints `a` and `b`.

Learn this properly in [lesson 033](../lessons/04_python/033_collections_mutation_and_copying.md), sections "Dictionaries map keys to values" and "Sets describe membership without positions". The mathematics of sets is [lesson 009](../lessons/02_algebra/009_sets_intervals_and_logic.md).

## Functions: `def`, parameters, `return` and `lambda`

A **function** is a named block of statements that runs when it is **called**. You have been calling functions since the first snippet: `print(...)`, `len(...)`, `sum(...)`. This section is about defining your own.

- **Defining.** "The keyword def introduces a function definition. It must be followed by the function name and the parenthesized list of formal parameters. The statements that form the body of the function start at the next line, and must be indented." ([More Control Flow Tools: defining functions](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions)). A **parameter** is a name in that list. Running the `def` statement only stores the body under the function's name. The body does not run yet.
- **Calling.** Writing the name with parentheses, `mean(scores)`, runs the body. The values in the parentheses are the **arguments**. Each parameter is bound to the matching argument, the body runs, and the call expression is replaced by the value the function returns.
- **Returning.** `return expression` ends the call and hands the value of the expression back to the caller. A function that reaches its end without `return` hands back `None`: "even functions without a return statement do return a value, albeit a rather boring one. This value is called None" (same page).
- **Local names.** Names bound inside the body exist only during the call: "all variable assignments in a function store the value in the local symbol table" (same page). The caller cannot see them.
- **Default values.** "The most useful form is to specify a default value for one or more arguments. This creates a function that can be called with fewer arguments than it is defined to allow." ([More Control Flow Tools: default argument values](https://docs.python.org/3.13/tutorial/controlflow.html#default-argument-values)). In `def mean(values, digits=2):` the parameter `digits` is `2` unless the call says otherwise.
- **Docstring.** "The first statement of the function body can optionally be a string literal; this string literal is the function's documentation string, or docstring." ([More Control Flow Tools: defining functions](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions)). The lessons write it in triple quotes, `"""..."""`. It has no effect on the result.
- **`lambda`.** "Small anonymous functions can be created with the lambda keyword. This function returns the sum of its two arguments: lambda a, b: a+b. Lambda functions can be used wherever function objects are required. They are syntactically restricted to a single expression." ([More Control Flow Tools: lambda expressions](https://docs.python.org/3.13/tutorial/controlflow.html#lambda-expressions)).

Uses in the surveyed lessons: `def` 304 times in 26 lessons, from lesson 003 on; `return` 331; calls to functions defined in the snippet 912; docstrings 81; `lambda` 37; functions with default arguments 8.

### Step by step: one call traced from the argument to the return value

**Say it aloud.** Read `def mean(values, digits=2):` as "define mean of values and digits, with digits defaulting to two". Read `return round(total / count, digits)` as "return the rounded value of total over count, to digits places". Read `result = mean(scores)` as "result gets mean of scores"; by meaning, "call mean with scores as its argument, and bind result to what comes back". Read `mean(scores, digits=0)` as "mean of scores with digits equal to zero"; inside a call, `name=value` gives an argument by name, and it is the one place where a single `=` is read "equal to" without being an assignment statement. Read `lambda x: x * x` as "lambda x, x times x"; by meaning, "the function that takes x and gives x times x". Say "parameter" for the name in the `def` line and "argument" for the value in the call.

**How to think about it.** Treat a call as a box.

1. *What goes in?* The arguments, matched to the parameters in order, or by name. Parameters with a default that received no argument take their default.
2. *What happens inside?* The body runs from its first line, with its own local names. Trace it with its own table.
3. *What comes out?* The value of the `return` expression. If no `return` runs, `None`.
4. *Where does the result go?* The call expression is replaced by the returned value in the caller's line. `result = mean(scores)` becomes `result = 3.33`.
5. *Does it print or return?* These are different. `print` shows text on the screen and gives the caller nothing to compute with. `return` gives the caller a value and shows nothing.
6. *What is it not doing?* A `def` statement does not run the body. The name without parentheses, `mean`, is the function itself; `mean(scores)` is a call.

**Picture.** Look at the left box first: it is the argument, the list `[2, 3, 5]`, which the caller passes in the line `result = mean(scores)`. The large box in the middle is the call. Read it from top to bottom: the parameter `values` is bound to the argument; the parameter `digits` received no argument and takes its default, 2; `total` becomes 10; `count` becomes 3; the `return` line computes `round(10 / 3, 2)`. The right box is the return value, 3.33, which replaces the call in the caller's line, so `result` is 3.33. Conclude that the caller sees only what goes in and what comes out; `total` and `count` live inside the box and vanish when the call ends.

![A call drawn as a box: the list 2, 3, 5 enters on the left, the parameters and local names are listed inside with their values, and the return value 3.33 leaves on the right](../figures/000_function_call_box.png)

**By hand, every step.** Trace `result = mean(scores)` from the snippet below.

1. The `def` statement runs first. It binds the name `mean` to a function. The body is stored, not run. (Definition.)
2. `scores = [2, 3, 5]` binds `scores` to a list. (Assignment.)
3. `result = mean(scores)`: the right side is a call, so it is evaluated first. (Assignment: right side first.)
4. Entering the call: the parameter `values` is bound to the argument, the list `[2, 3, 5]`. No second argument was given, so `digits` is bound to its default, `2`. (Parameter binding.)
5. `total = sum(values)`: `2 + 3 + 5 = 10`. The local name `total` is `10`.
6. `count = len(values)`: the list has three items. The local name `count` is `3`.
7. `return round(total / count, digits)`: `10 / 3` is `3.1234567890053335` as a float; rounded to 2 places it is `3.33`. The call ends and hands back `3.33`. (Return.)
8. Back in the caller: `result = 3.33`. The local names `values`, `digits`, `total` and `count` no longer exist.

| Inside the call | `values` | `digits` | `total` | `count` |
|---|---|---|---|---|
| on entry | `[2, 3, 5]` | 2 | - | - |
| after `total = sum(values)` | `[2, 3, 5]` | 2 | 10 | - |
| after `count = len(values)` | `[2, 3, 5]` | 2 | 10 | 3 |
| `return` hands back | `round(10 / 3, 2)`, which is `3.33` | | | |

Check by a different route: three times `3.33` is `9.99`, close to the total 10 and below it, as expected after rounding `3.333...` down.

**In Python, line by line.**

<!-- run:000-24 -->
```python
def mean(values, digits=2):
    """Return the arithmetic mean of values, rounded to digits places."""
    total = sum(values)
    count = len(values)
    return round(total / count, digits)

scores = [2, 3, 5]
result = mean(scores)
print(result)
print(mean(scores, 4), mean(scores, digits=0), mean([1, 2]))
print(mean.__name__, "-", mean.__doc__)

def low_and_high(values):
    return min(values), max(values)

low, high = low_and_high(scores)
print(low, high, low_and_high(scores))

square = lambda x: x * x
print(square(7))
print(sorted([-3, 1, -2], key=abs))
print(sorted(["bb", "a", "ccc"], key=lambda s: len(s)))
print(max(scores, key=lambda v: abs(v - 3.2)))
```
<!-- out:000-24 -->
```text
3.33
3.3333 3.0 1.5
mean - Return the arithmetic mean of values, rounded to digits places.
2 5 (2, 5)
49
[1, -2, -3]
['a', 'bb', 'ccc']
5
```

- Lines 1 to 5 define `mean`. The second line is the docstring. Nothing is printed by the definition.
- `result = mean(scores)` runs the call traced above; `print(result)` shows `3.33`.
- `mean(scores, 4)` gives the second argument by position: `digits` is `4`, and the result is `3.3333`. `mean(scores, digits=0)` gives it by name: `3.0`. `mean([1, 2])` uses the default again: `1.5`.
- `mean.__name__` is the function's name as a string and `mean.__doc__` is its docstring. Here `mean` is written without parentheses: the function itself, not a call.
- `low_and_high` returns two values separated by a comma. That makes one tuple, `(2, 5)`. The caller unpacks it: `low, high = low_and_high(scores)`.
- `square = lambda x: x * x` binds the name `square` to a small function written in one expression. It is the same as writing `def square(x): return x * x`. `square(7)` is `49`.
- `sorted([-3, 1, -2], key=abs)` sorts by the absolute value of each item: the function `abs` is given as the `key` argument, without parentheses, and `sorted` calls it on every item to decide the order. The result is `[1, -2, -3]`.
- `sorted(["bb", "a", "ccc"], key=lambda s: len(s))` sorts strings by their length. This is where the lessons use `lambda`: a short function made on the spot and handed to `sorted`, `max` or `min` as the `key`.
- `max(scores, key=lambda v: abs(v - 3.2))` returns the score that is farthest from `3.2`: the distances are `1.2`, `0.2` and `1.8`, so the answer is `5`. Note that `max` with a `key` returns the item, not the key value.

**Common mistake.** Printing where a value should be returned, using a local name outside its function, and calling with too few arguments.

<!-- run:000-25 -->
```python
def show_double(x):
    print(2 * x)

def double(x):
    return 2 * x

a = show_double(4)
b = double(4)
print("a:", a, " b:", b)
print(double(4) + 1)

try:
    print(show_double(4) + 1)
except TypeError as e:
    print(type(e).__name__ + ":", e)

print(type(double).__name__, type(double(4)).__name__)

def area(width, height):
    inside = width * height
    return inside

print(area(3, 4))
try:
    print(inside)
except NameError as e:
    print(type(e).__name__ + ":", e)

try:
    print(area(3))
except TypeError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:000-25 -->
```text
8
a: None  b: 8
9
8
TypeError: unsupported operand type(s) for +: 'NoneType' and 'int'
function int
12
NameError: name 'inside' is not defined
TypeError: area() missing 1 required positional argument: 'height'
```

- `show_double(4)` prints `8` on the screen and returns nothing, so `a` is `None`. `double(4)` prints nothing and returns `8`, so `b` is `8`. The second output line shows both: `a: None  b: 8`.
- `double(4) + 1` is `9`: a returned value can be used in further arithmetic.
- `show_double(4) + 1` first prints `8` (the fourth output line), then tries to add `None + 1`, which raises `TypeError: unsupported operand type(s) for +: 'NoneType' and 'int'`. Whenever an error message mentions `NoneType`, look for a function that prints instead of returning, or a missing `return`.
- `type(double).__name__` is `function`; `type(double(4)).__name__` is `int`. The name alone is the function. The name with parentheses is the result of calling it.
- `area(3, 4)` returns `12`. The name `inside` was bound during the call and does not exist outside it: `NameError: name 'inside' is not defined`.
- `area(3)` gives one argument to a function with two parameters and no defaults: `TypeError: area() missing 1 required positional argument: 'height'`. The message names the parameter that received nothing.

Learn this properly in [lesson 034](../lessons/04_python/034_functions_scope_and_contracts.md), sections "A definition creates an operation; a call executes it", "Scope keeps separate calls' local names distinct" and "Defaults are created at definition time". Functions given as arguments are in [lesson 059](../lessons/07_scientific_python/059_iterators_generators_and_batching.md), section "Functions can be arguments without being called immediately".

## Imports and the standard library the lessons use

Python comes with a **standard library**: a collection of **modules**, each a file of ready-made definitions. "A module is a file containing Python definitions and statements." ([Modules](https://docs.python.org/3.13/tutorial/modules.html)). A module's contents are not available until an `import` statement asks for them. The lessons use three forms.

| Form | What it does | How names are then written |
|---|---|---|
| `import math` | binds the name `math` to the module | `math.sqrt(16)` |
| `from fractions import Fraction` | binds the name `Fraction` directly to one thing inside the module | `Fraction(1, 3)` |
| `import numpy as np` | binds the short name `np` to the module | `np.array([1, 2])` |

For the third form the tutorial says: "If the module name is followed by as, then the name following as is bound directly to the imported module." ([Modules](https://docs.python.org/3.13/tutorial/modules.html#more-on-modules)). Imports go at the top of a snippet.

The modules that the snippets of the surveyed lessons import, with the number of snippets that do so:

| Module | Snippets | What the lessons use it for |
|---|---|---|
| `fractions` | 187 | `Fraction`: exact arithmetic with fractions (793 calls, in 27 lessons) |
| `math` | 134 | `sqrt` (125 calls), `log`, `sin`, `cos`, `comb`, `log2`, `hypot`, `exp`, `factorial`, `isclose`, `isqrt`, `gcd`, `pi` |
| `numpy` | 161 | arrays; see the last content section |
| `itertools` | 27 | `combinations`, `product`, `permutations`: listing all arrangements (lessons 009, 015, 019, 020, 022, 023, 030) |
| `sympy` | 20 | symbolic algebra; see the last content section |
| `cmath` | 9 | square roots and angles of complex numbers (lessons 018, 026) |
| `random` | 5 | seeded random numbers |
| `decimal` | 3 | `Decimal`: exact decimal digits and named rounding rules (lessons 005, 006, 013) |

**Why the lessons use `Fraction` before floats.** A float is an approximation, as the arithmetic section showed with `0.1 + 0.2`. A `Fraction` stores a numerator (the number being divided) and a denominator (the nonzero divisor) as two whole numbers, and Python's whole numbers are exact at any size, so every `+`, `-`, `*`, `/` on fractions is exact. "A Fraction instance can be constructed from a pair of rational numbers, from a single number, or from a string." ([`fractions`](https://docs.python.org/3.13/library/fractions.html)). An exact rational check avoids adding rounding while checking rational hand arithmetic. A floating-point check is also useful when its error and tolerance are accounted for: the earlier `abs(a - b) < 1e-9` tests closeness, not exact equality. So the early lessons compute with `Fraction` first and convert to a float only to show a decimal.

**Seeds.** A **pseudo-random** number generator produces numbers that look random and are computed by a fixed rule from a starting value, the **seed**. "By reusing a seed value, the same sequence should be reproducible from run to run as long as multiple threads are not running." ([`random`: notes on reproducibility](https://docs.python.org/3.13/library/random.html#notes-on-reproducibility)). Every snippet that uses random numbers sets a seed, so that the printed output is the same on every run.

### Step by step: asking a module for a tool

**Say it aloud.** Read `import math` as "import math". Read `math.sqrt(16)` as "math dot square root of sixteen". Read `from fractions import Fraction` as "from fractions import Fraction". Read `Fraction(1, 3)` as "the fraction one over three", or "Fraction of one and three". Read `import numpy as np` as "import numpy as n p". Read `random.seed(0)` as "random dot seed zero"; by meaning, "start the random number generator from the fixed state numbered zero". Read `math.pi` as "math dot pi": no parentheses, because it is a value, not a function.

**How to think about it.**

1. *Where does this name come from?* Every name in a snippet is one of three things: built in (`print`, `len`), bound by the snippet itself, or imported. For a name with a dot before it (`math.sqrt`), look at the top of the snippet for `import math`.
2. *Which form of import was used?* After `import math`, the short form `sqrt(16)` is a `NameError`; write `math.sqrt(16)`. After `from math import sqrt`, write `sqrt(16)`.
3. *What type does the tool return?* `math.sqrt` always returns a float, even for `16`. `math.isqrt` returns an `int`. For `Fraction` and `int` operands with at least one `Fraction`, successful `+`, `-`, `*`, `/` and `%` return a `Fraction`. Floor division `//` returns an `int`. A non-integer power returns a `float` or `complex` (a number type that can represent square roots of negative numbers). The examples below check these limits.
4. *Is the result exact?* The fraction-valued operations just listed and the integer functions (`math.gcd`, `math.comb`, `math.factorial`, `math.isqrt`) give exact results. `math.sqrt`, `math.sin`, `math.log`: floats, rounded.
5. *What would break it?* An input outside the function's domain: `math.sqrt(-1)` raises `ValueError`; `Fraction(1, 0)` raises `ZeroDivisionError`.
6. *What is it not doing?* `Fraction(0.1)` does not mean one tenth. The float `0.1` is already an approximation before `Fraction` sees it. Build fractions from whole numbers or from strings.

**By hand, every step.** Compute `Fraction(1, 3) + 1`, `Fraction(1, 3) * Fraction(3, 4)` and `Fraction(1, 2) ** 3` by hand, then compare with the snippet.

1. `1/3 + 1`: write 1 as `3/3`. (Common denominator.) `1/3 + 3/3 = 4/3`. (Add the numerators.)
2. `1/3 × 3/4`: multiply numerators, `1 × 3 = 3`; multiply denominators, `3 × 4 = 12`. So `3/12`. (Product of fractions.) Divide both by 3: `1/4`. (Lowest terms.)
3. `(1/2)³`: `1³ = 1` and `2³ = 8`. So `1/8`. (Power of a fraction.)

The snippet's eighth output line is `4/3 1/4 1/8`. Fraction-valued results are reduced to lowest terms automatically, as step 2 did by hand.

**In Python, line by line.**

<!-- run:000-26 -->
```python
import math
from fractions import Fraction

print(math.sqrt(16), math.isqrt(17), math.pi)
print(math.gcd(12, 18), math.factorial(5), math.comb(5, 2))
print(math.floor(-3.5), math.ceil(-3.5), math.hypot(3, 4))
print(math.log(math.e), math.sin(math.pi / 2), math.cos(0))

print(0.1 + 0.2)
print(Fraction(1, 10) + Fraction(2, 10))
print(Fraction(6, 8), Fraction(3, 4).numerator, Fraction(3, 4).denominator)
print(Fraction(1, 3) + 1, Fraction(1, 3) * Fraction(3, 4), Fraction(1, 2) ** 3)
print(float(Fraction(3, 4)), Fraction("0.75"), Fraction(3))
print(repr(Fraction(3, 4)), str(Fraction(3, 4)), [Fraction(3, 4)])

point = (3, 4)
print(math.hypot(*point), Fraction(*point))
```
<!-- out:000-26 -->
```text
4.0 4 3.141592653589793
6 120 10
-4 -3 5.0
1.0 1.0 1.0
0.30000000000000004
3/10
3/4 3 4
4/3 1/4 1/8
0.75 3/4 3
Fraction(3, 4) 3/4 [Fraction(3, 4)]
5.0 3/4
```

- `math.sqrt(16)` is `4.0`, a float. `math.isqrt(17)` is the integer square root, the largest whole number whose square is at most 17: `4`. `math.pi` is the float nearest to π.
- `math.gcd(12, 18)` is the greatest common divisor, `6`. `math.factorial(5)` is `5 × 4 × 3 × 2 × 1 = 120`. `math.comb(5, 2)` is the number of ways to choose 2 things from 5: `10`.
- `math.floor(-3.5)` rounds down to `-4`; `math.ceil(-3.5)` rounds up to `-3`; `math.hypot(3, 4)` is the length of the hypotenuse, `5.0`.
- These are previews of later mathematics. A **logarithm** asks which exponent gives a number; `log` uses the base **e**, the constant whose approximate value is stored in `math.e`. Thus `log(e)` asks for the exponent in `e**1 = e`. See [lesson 014](../lessons/02_algebra/014_exponentials_and_logarithms.md). **Sine** and **cosine** give the vertical and horizontal coordinates on a unit circle after an angle measured counterclockwise from its rightmost point. A **radian** measures an angle as arc length divided by radius; a full turn is `2π` radians. Thus `π/2` reaches the top, where sine is 1, and angle 0 starts at the right, where cosine is 1. See [lesson 017](../lessons/02_algebra/017_trigonometry_and_radians.md). `math.log(math.e)` is the natural logarithm of e, `1.0`. `math.sin(math.pi / 2)` is `1.0` and `math.cos(0)` is `1.0`. The trigonometric functions take angles in radians.
- The float sum `0.1 + 0.2` prints `0.30000000000000004`. The exact sum `Fraction(1, 10) + Fraction(2, 10)` prints `3/10`.
- `Fraction(6, 8)` prints `3/4`: reduced at once. `.numerator` and `.denominator` are attributes that hold the two whole numbers: `3` and `4`.
- The next line is the hand calculation: `4/3 1/4 1/8`. `Fraction(1, 3) + 1` works because addition of an `int` and a `Fraction` gives a `Fraction`.
- `float(Fraction(3, 4))` converts to the float `0.75`. `Fraction("0.75")` reads the decimal digits from a string and gives exactly `3/4`. `Fraction(3)` is the whole number three as a fraction; it prints as `3`.
- The line with `repr` shows the three ways a fraction can appear in output. `repr(Fraction(3, 4))` is `Fraction(3, 4)`: the form you would type. `str(...)` is `3/4`: the form `print` uses. Inside a list, items are shown in their `repr` form, so `[Fraction(3, 4)]` prints as `[Fraction(3, 4)]`. This is why the lessons write `[str(x) for x in fractions]` before printing a list of fractions.
- `math.hypot(*point)` has a star before the argument. The star **unpacks** the tuple into separate arguments: with `point = (3, 4)`, the call `math.hypot(*point)` is the call `math.hypot(3, 4)`. In the same way `Fraction(*point)` is `Fraction(3, 4)`. Say "hypot of star point"; by meaning, "spread the pair out into the two arguments". The surveyed lessons use the star 22 times.

Random numbers with a seed, listing arrangements, and exact decimals:

<!-- run:000-27 -->
```python
import random
from decimal import Decimal
from itertools import combinations, permutations, product

random.seed(0)
first = [random.randint(1, 6) for _ in range(5)]
random.seed(0)
second = [random.randint(1, 6) for _ in range(5)]
print(first, second, first == second)

rng = random.Random(1)
print(round(rng.random(), 6), rng.randint(1, 6))

print(list(product([0, 1], repeat=2)))
print(list(combinations("abc", 2)))
print(list(permutations([1, 2, 3], 2)))
print(len(list(product("HT", repeat=3))))

print(Decimal("0.1") + Decimal("0.2"))
print(Decimal(0.1))
```
<!-- out:000-27 -->
```text
[4, 4, 1, 3, 5] [4, 4, 1, 3, 5] True
0.134364 1
[(0, 0), (0, 1), (1, 0), (1, 1)]
[('a', 'b'), ('a', 'c'), ('b', 'c')]
[(1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2)]
8
0.3
0.1000000000000000055511151231257827021181583404541015625
```

- `random.seed(0)` fixes the starting state. `[random.randint(1, 6) for _ in range(5)]` rolls a six-sided die five times; `randint(1, 6)` includes both end points. After seeding with `0` again, the same five numbers come out, and `first == second` is `True`. Without the second `seed` call the next five numbers would be different.
- `rng = random.Random(1)` makes a separate generator with its own seed, so a snippet's randomness does not depend on anything else. `rng.random()` is a float from 0 up to but not including 1.
- `product([0, 1], repeat=2)` supplies every pair that can be built from the two values: four pairs. It is the same as two nested `for` loops; the documentation's table calls it "cartesian product, equivalent to a nested for-loop" ([`itertools`](https://docs.python.org/3.13/library/itertools.html)).
- `combinations("abc", 2)` supplies every way to choose two letters where order does not matter: three pairs. `permutations([1, 2, 3], 2)` supplies every ordered pair of different items: six.
- `len(list(product("HT", repeat=3)))` counts the outcomes of three coin flips: `8`.
- `Decimal("0.1") + Decimal("0.2")` is exactly `0.3`: "Decimal numbers can be represented exactly." ([`decimal`](https://docs.python.org/3.13/library/decimal.html)). `Decimal(0.1)`, built from a float and not from a string, prints the exact value that the float `0.1` stores: `0.1000000000000000055511151231257827021181583404541015625`. That number is the reason for everything said about floats on this page.

**Common mistake.** Calling a tool without its module name, giving it an input outside its domain, and building a `Fraction` from a float.

<!-- run:000-28 -->
```python
import math
from fractions import Fraction

try:
    print(sqrt(16))
except NameError as e:
    print(type(e).__name__ + ":", e)
print(math.sqrt(16))

try:
    print(math.sqrt(-1))
except ValueError as e:
    print(type(e).__name__ + ":", e)

try:
    print(Fraction(1, 0))
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)

print(Fraction(0.1))
print(Fraction("0.1"), Fraction(1, 10))
mixed = Fraction(1, 3) + 0.5
print(type(mixed).__name__, mixed)

quotient = Fraction(1, 2) // Fraction(1, 3)
root = Fraction(1, 2) ** Fraction(1, 2)
print(type(quotient).__name__, quotient)
print(type(root).__name__, root)
print(type(Fraction(-1, 2) ** 0.5).__name__)
```
<!-- out:000-28 -->
```text
NameError: name 'sqrt' is not defined
4.0
ValueError: math domain error
ZeroDivisionError: Fraction(1, 0)
3602879701896397/36028797018963968
1/10 1/10
float 0.8123456789005333
int 1
float 0.7071067811865476
complex
```

- After `import math`, the bare name `sqrt` is not bound: `NameError: name 'sqrt' is not defined`. The repair is `math.sqrt(16)`.
- `math.sqrt(-1)` raises `ValueError: math domain error`: minus one is outside the set of inputs for which a real square root exists.
- `Fraction(1, 0)` raises `ZeroDivisionError`, with the message `Fraction(1, 0)`.
- `Fraction(0.1)` prints `3602879701896397/36028797018963968`. That is the exact value of the float `0.1`, and it is not one tenth. The documentation warns of exactly this: "the argument to Fraction(1.1) is not exactly equal to 11/10" ([`fractions`](https://docs.python.org/3.13/library/fractions.html)). `Fraction("0.1")` and `Fraction(1, 10)` both give `1/10`.
- `Fraction(1, 3) + 0.5` is a float, `0.8123456789005333`: addition with a float converts the fraction to floating point, so the exact-arithmetic guarantee is lost without a message. The same conversion applies to `-`, `*`, `/`, `//` and `%` with a float operand; power can instead produce a `complex` result. Keep floats out of a calculation that is meant to be exact.
- The last checks separate value from type. `Fraction(1, 2) // Fraction(1, 3)` is the integer `1`. Raising `Fraction(1, 2)` to `Fraction(1, 2)` computes a square root as a float. A negative base with the float exponent `0.5` produces a complex result. Having a `Fraction` operand does not by itself guarantee a fraction-valued answer.

Learn this properly in [lesson 035](../lessons/04_python/035_errors_modules_and_testing.md), section "Modules give definitions an explicit home". `Fraction` itself is introduced with the mathematics in [lesson 004](../lessons/01_foundations/004_fractions.md). Seeded sampling is used in earnest from [lesson 051](../lessons/06_probability/051_sample_spaces_events_and_probability.md).

## Errors: tracebacks, `try`, and `assert`

When Python cannot carry out a statement, it **raises an exception**: it stops the normal flow and reports what went wrong. If nothing handles the exception, the program ends and prints a **traceback**. The tutorial explains how to read it: "The last line of the error message indicates what happened. Exceptions come in different types, and the type is printed as part of the message" and "The preceding part of the error message shows the context where the exception occurred, in the form of a stack traceback." ([Errors and Exceptions](https://docs.python.org/3.13/tutorial/errors.html#exceptions)).

The exception types that the snippets of the surveyed lessons catch, with the documentation's one-line definitions ([Built-in Exceptions](https://docs.python.org/3.13/library/exceptions.html)):

| Type | Caught | "Raised when ..." |
|---|---|---|
| `ValueError` | 56 times | "an operation or function receives an argument that has the right type but an inappropriate value" |
| `ZeroDivisionError` | 29 | "the second argument of a division or modulo operation is zero" |
| `TypeError` | 10 | "an operation or function is applied to an object of inappropriate type" |
| `SyntaxError` | 5 | the text is not valid Python (the parser cannot read it) |
| `IndexError` | 6 | "a sequence subscript is out of range" |
| `NameError` | 1 | "a local or global name is not found" |
| `KeyError` | 0 | "a mapping (dictionary) key is not found in the set of existing keys" |

**`try` and `except`.** A `try` statement lets a program handle an exception and continue. The tutorial describes the order of events: "First, the try clause (the statement(s) between the try and except keywords) is executed. If no exception occurs, the except clause is skipped and execution of the try statement is finished. If an exception occurs during execution of the try clause, the rest of the clause is skipped. Then, if its type matches the exception named after the except keyword, the except clause is executed, and then execution continues after the try/except block." ([Errors and Exceptions: handling exceptions](https://docs.python.org/3.13/tutorial/errors.html#handling-exceptions)). The surveyed lessons use `try` 116 times, in 30 lessons, almost always in this exact shape:

```text
try:
    something that fails
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

`as e` binds the name `e` to the exception object. `type(e).__name__` is the name of its type as a string, and printing `e` shows its message. The lessons need this shape because a snippet must run to its end; it shows an error by catching it and printing it.

**`raise`.** "The raise statement allows the programmer to force a specified exception to occur." (same page). A function uses it to refuse an input that makes no sense: `raise ValueError("b must not be zero")`. The surveyed lessons do this 40 times.

**`assert`.** "Assert statements are a convenient way to insert debugging assertions into a program" ([Simple statements: the assert statement](https://docs.python.org/3.13/reference/simple_stmts.html#the-assert-statement)). In normal execution, `assert condition` does nothing when the condition is true and raises `AssertionError` when it is false. `assert condition, message` attaches a message. An `assert` is a debugging check. Python omits it with `-O`, `-OO`, or an equivalent optimization setting: the documentation says it “emits no code” for an assertion then. Use an explicit `if` and `raise` for an input check that must run in either mode, as `safe_ratio` below does.

### Step by step: reading a traceback from the bottom up

**Say it aloud.** Read `ZeroDivisionError: division by zero` as "zero division error: division by zero". Read `File "work/scratch/try.py", line 4, in mean` as "in the file work slash scratch slash try dot p y, at line four, inside the function mean". Read `try:` as "try". Read `except ValueError as e:` as "except value error as e"; by meaning, "if a value error happens in the block above, call it e and do the following". Read `raise ValueError("...")` as "raise a value error with the message ...". Read `assert total == 6` as "assert total is equal to six"; by meaning, "I claim total is six here; stop if it is not". Say "raises" for what the failing line does and "catches" for what `except` does.

**How to think about it.** Read a traceback in this order.

1. *Last line first: what type of exception, and what message?* The type tells you the category of the problem. The message gives the detail.
2. *The entry directly above it: which line failed?* It names the file, the line number, the function, and shows the source line. In Python 3.13 a row of `~` and `^` marks sits under the part of the line that failed.
3. *The entries above that: how did the program get there?* Each earlier entry is a call that was still in progress. Read upward to find the line in your own code that started the chain.
4. *What were the values?* The traceback shows lines, not values. Work out, or print, what each name on the failing line was bound to.
5. *Is the failing line the cause, or only where the problem surfaced?* Often the bad value was created earlier. Here the division is where the error appears, and the empty list is the cause.

For a `try` statement ask: *which exact line can raise, which type, and what should the program do then?* Catch that type only.

**In Python, line by line.** The snippet below holds a nine-line program as a string, runs it, and prints the traceback that Python produces for it. The imports above that string and the code below it let this page show a traceback as normal output; read the program between the triple quotes. To run that inner program directly, save its nine lines, without the triple quotes, as `try.py` in `work/scratch/` and run `OMP_NUM_THREADS=4 .venv/bin/python work/scratch/try.py` from the repository root. On this Python 3.13.5, each `File` line then names the full path to your file instead of the snippet's label `work/scratch/try.py`. The line numbers, source lines and marks match. The direct run writes `start` to normal output and the traceback to **standard error**, a separate output stream that the terminal also displays. It ends with exit status 1, the program's signal to the shell that it failed; the snippet catches that failure and finishes successfully. You may delete your `work/scratch/try.py` after this check.

<!-- run:000-29 -->
```python
import linecache
import traceback

program = '''def mean(values):
    total = sum(values)
    count = len(values)
    return total / count

scores = []
print("start")
print(mean(scores))
print("end")
'''

linecache.cache["work/scratch/try.py"] = (len(program), None, program.splitlines(True), "work/scratch/try.py")
try:
    exec(compile(program, "work/scratch/try.py", "exec"))
except ZeroDivisionError as e:
    inner = e.__traceback__.tb_next
    print("".join(traceback.format_exception(type(e), e, inner)), end="")
```
<!-- out:000-29 -->
```text
start
Traceback (most recent call last):
  File "work/scratch/try.py", line 8, in <module>
    print(mean(scores))
          ~~~~^^^^^^^^
  File "work/scratch/try.py", line 4, in mean
    return total / count
           ~~~~~~^~~~~~~
ZeroDivisionError: division by zero
```

**How the capture lines work.** These lines arrange the display; the nine-line program above is the program being studied.

- `program` holds the text between the triple quotes, including its newlines. `program.splitlines(True)` makes a list of lines and keeps each line ending; `len(program)` counts the characters.
- `linecache.cache` is a dictionary of remembered source text. This example uses CPython's internal cache layout: the tuple stores the text length, `None` instead of a file-change time, the list of lines, and the filename label. The text here is ASCII, so its character count also matches its byte count. Registering it under `"work/scratch/try.py"` lets the traceback retrieve source lines although this snippet creates no such file. This is a display helper, not a general file-reading recipe.
- `compile(program, "work/scratch/try.py", "exec")` prepares the text as statements under that filename label, as in the earlier syntax-error example. `exec(...)` then runs the prepared code. The word `"exec"` inside `compile` is a mode; the call `exec(...)` performs execution.
- After the failure, `e.__traceback__` is the first entry in the recorded chain of active calls. Its `.tb_next` attribute selects the next entry. Here that skips the outer `exec` helper and starts at the inner program's call to `mean`. `inner` names that starting entry.
- `traceback.format_exception(type(e), e, inner)` returns the traceback as a list of strings, with their line endings. `"".join(...)` joins them without adding a separator. `print(..., end="")` displays that text without adding another newline.

The Python documentation describes [linecache](https://docs.python.org/3.13/library/linecache.html) as retrieving source lines for tracebacks and [format_exception](https://docs.python.org/3.13/library/traceback.html#traceback.format_exception) as returning formatted strings. The internal cache tuple was checked against this installed CPython; it is not a public interface to memorize.

**By hand, every step.** Read that output from the bottom up.

1. The first output line is `start`: the program's line 7 ran normally before anything failed. (Statements run in order.)
2. Last line: `ZeroDivisionError: division by zero`. Some division had zero on the right. (Type and message.)
3. The entry above it: `File "work/scratch/try.py", line 4, in mean`, with the source line `return total / count`. The marks `~~~~~~^~~~~~~` sit under `total / count`, and the `^` is under the `/`: this division failed. So `count` was `0`. (Where it failed.)
4. The entry above that: `File "work/scratch/try.py", line 8, in <module>`, with the source line `print(mean(scores))` and marks under `mean(scores)`. `<module>` means the top level of the file, outside any function. This is the call that was in progress. (How the program got there.)
5. Work out the values: `scores` is `[]` (line 6). Inside the call, `values` is `[]`, `sum([])` is `0` and `len([])` is `0`. So line 4 computed `0 / 0`. (Values on the failing line.)
6. The cause is the empty list on line 6. The repair belongs either there (do not pass an empty list) or at the top of `mean` (refuse an empty list with a clear message).
7. The word `end` is not in the output: line 9 never ran, because the exception ended the program at line 8.

The header `Traceback (most recent call last):` states the order: the most recent call is at the bottom. That is why reading starts at the bottom.

Now handling, raising and asserting.

<!-- run:000-30 -->
```python
import math

def safe_ratio(a, b):
    if b == 0:
        raise ValueError("b must not be zero")
    return a / b

print(safe_ratio(6, 3))
try:
    print(safe_ratio(6, 0))
    print("this line is skipped")
except ValueError as e:
    print(type(e).__name__ + ":", e)
print("the program continues")

attempts = [
    ("1 / 0", lambda: 1 / 0),
    ("int('abc')", lambda: int("abc")),
    ("[1, 2][5]", lambda: [1, 2][5]),
    ("{'a': 1}['z']", lambda: {"a": 1}["z"]),
    ("'3' + 4", lambda: "3" + 4),
    ("math.sqrt(-1)", lambda: math.sqrt(-1)),
    ("int('12')", lambda: int("12")),
]
for text, action in attempts:
    try:
        print(f"{text:<14} -> {action()}")
    except (ZeroDivisionError, ValueError, IndexError, KeyError, TypeError) as e:
        print(f"{text:<14} -> {type(e).__name__}: {e}")

total = sum([1, 2, 3])
assert total == 6
assert total == 6, "the sum should be 6"
print("both checks passed")
try:
    assert total == 7, f"expected 7, got {total}"
except AssertionError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:000-30 -->
```text
2.0
ValueError: b must not be zero
the program continues
1 / 0          -> ZeroDivisionError: division by zero
int('abc')     -> ValueError: invalid literal for int() with base 10: 'abc'
[1, 2][5]      -> IndexError: list index out of range
{'a': 1}['z']  -> KeyError: 'z'
'3' + 4        -> TypeError: can only concatenate str (not "int") to str
math.sqrt(-1)  -> ValueError: math domain error
int('12')      -> 12
both checks passed
AssertionError: expected 7, got 6
```

- `safe_ratio` tests its input and raises `ValueError` itself when `b` is zero, with a message that names the problem. `safe_ratio(6, 3)` returns `2.0`.
- In the first `try` block, `safe_ratio(6, 0)` raises. The rest of the block is skipped: the string `this line is skipped` is not in the output. The `except ValueError as e:` block runs and prints `ValueError: b must not be zero`. Then the program continues after the whole `try` statement.
- `attempts` is a list of pairs: a label, and a `lambda` with no parameters that holds a piece of code without running it. The loop runs each one with `action()` inside a `try`. `except (A, B, C) as e:` with a tuple of types catches any of them. Six lines show an exception type and its message; these are the messages you will meet most often. The seventh, `int('12')`, raises nothing and prints its result, `12`.
- Read the messages: `int('abc')` is a `ValueError` (right type, a string; unusable value). `'3' + 4` is a `TypeError` (wrong type for `+`). `[1, 2][5]` is an `IndexError`. `{'a': 1}['z']` is a `KeyError`.
- `assert total == 6` passes without output. So does the form with a message. `assert total == 7, f"expected 7, got {total}"` fails and raises `AssertionError` with the message `expected 7, got 6`. A failing assert tells you that something you believed about the program is false, at the exact line where the belief was stated.

**Common mistake.** Catching the wrong type, and catching so widely that a real mistake is hidden.

<!-- run:000-31 -->
```python
def ratio(a, b):
    try:
        return a / b
    except ValueError:
        return "caught"

try:
    print(ratio(1, 0))
except ZeroDivisionError as e:
    print("not caught inside ratio:", type(e).__name__)

def hides_everything(values):
    try:
        return sum(values) / len(valeus)
    except Exception:
        return 0.0

print(hides_everything([1, 2, 3]))

def shows_the_error(values):
    try:
        return sum(values) / len(valeus)
    except ZeroDivisionError:
        return 0.0

try:
    print(shows_the_error([1, 2, 3]))
except NameError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:000-31 -->
```text
not caught inside ratio: ZeroDivisionError
0.0
NameError: name 'valeus' is not defined
```

- `ratio` catches `ValueError`, but `1 / 0` raises `ZeroDivisionError`. An `except` clause catches only the type it names (and its subtypes), so the exception passes through `ratio` and is caught by the outer `try`: `not caught inside ratio: ZeroDivisionError`.
- `hides_everything` contains a spelling mistake: `valeus` for `values`. That raises `NameError`. The clause `except Exception:` catches almost every exception type, including this one, and the function returns `0.0`. The output shows `0.0`, a believable number. The mistake is invisible.
- `shows_the_error` has the same spelling mistake and catches only `ZeroDivisionError`, the one failure its author expected. The `NameError` is not caught there, reaches the outside, and is reported: `NameError: name 'valeus' is not defined`. The mistake can now be repaired.

The rule: name the exception type you expect, and let everything else stop the program with its traceback. A program that stops with an error can be repaired; a program that prints a wrong number cannot be trusted.

**Why a researcher cares.** Most of a researcher's debugging starts from a traceback, and long experiments make the reading order matter: the last line says what failed, and the first entry inside your own code says where to look. Asserts are how research code states what it believes about its data. A check such as `assert len(predictions) == len(labels)` costs one line and, when assertions are enabled, stops a run at the moment a batch has the wrong size, where a silent mismatch would produce a wrong metric hours later. For a required input check, use `if len(predictions) != len(labels):` with an indented `raise ValueError("lengths differ")`; optimization will not remove it. The broad `except Exception: return 0.0` pattern is the opposite: it converts a crash into a plausible number, and plausible wrong numbers end up in tables. The main tutorial's [Chapter 42](../../tutorial/42_evaluation.md) is about what it takes to trust a reported number.

Learn this properly in [lesson 035](../lessons/04_python/035_errors_modules_and_testing.md), sections "An error can occur at different levels", "Catch the failure you can actually interpret" and "Tests need an independent reason to expect their answer".

## Classes: making your own type

A number such as `3` stores an amount. Later programs also need to keep the inputs that produced an amount. A **class** defines a new type whose values carry data and operations together. An **instance** is one object of that type. Its **attributes** hold its data; its **methods** are functions you call through the object. The methods are defined once on the class, not copied into each instance. The [Python tutorial on classes](https://docs.python.org/3.13/tutorial/classes.html) calls this “bundling data and functionality together”.

This section teaches enough to read the classes in [DOC01](../documents/01_automatic_differentiation/TUTORIAL.md). Read [lesson 060, Classes, methods, and object contracts](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) for the full treatment. Here the examples use ordinary classes, integer data and small calculations. Each snippet starts again in a fresh interpreter; a repeated class name defines the version needed by that snippet.

The labels in this section describe the evidence. **[run here]** means the example ran on the laptop and the output below records that run. **[from docs]** means the rule comes from the linked documentation. These labels are text, not controls to click. Run each snippet yourself as described at the start of this page.

### Step by step: a class of your own, as far as the layer uses one

#### 1. Make a type, then make one object

**Say it aloud.** Read `class Reading:` as “define the type Reading”. Read `a = Reading(3)` as “a gets a new Reading initialized with three”. Read `self.data = data` as “self dot data gets data”; by meaning, “store this call's input on this object”. Read `a.data` as “a dot data”, or “the data attribute of a”. Do not say “a is the class”: `Reading` is the class; `a` refers to one instance.

**How to think about it.** Start with the need: keep a value and the operations that know how to use it together. Ask what belongs to each object. Here it is one integer named `data`, with no physical unit. Ask what varies: each construction can supply a different integer. Ask what is shared: the method definitions. A dictionary could store the data too, but a class also lets us define what calling a method or writing `+` means for that data.

`class` starts an indented body. The `def` inside it defines a method. Python recognizes the exact name `__init__`: two underscores, `init`, two underscores. Say “dunder init”; **dunder** abbreviates “double underscore”. Such names are called **special methods** because Python calls them for specified operations. `__init__` initializes an object after Python creates it; it does not return the new object. The [data model](https://docs.python.org/3.13/reference/datamodel.html#object.__init__) says “Called after” creation and requires an initializer to return `None`. Falling off its end does that.

`self` is the conventional name for the instance received as the first parameter. It is an ordinary local name, not a keyword and not the name of the class. During initialization, `data` is another local parameter. `self.data` is an attribute on the instance. The dot is what makes the two uses of `data` different.

**By hand, every step.** Trace `a = Reading(start)` in the program below. Call the new object A on paper; A is a drawing label, not a Python name or an address.

| Step and rule | What each name holds | Object A |
|---|---|---|
| Execute the `class` statement: define a type | `Reading` refers to the class; its `__init__` body has not run | no instance yet |
| Execute `start = 3`: bind a name | `start` refers to integer `3` | no instance yet |
| Evaluate `Reading(start)`: evaluate the argument | argument value is `3`; `a` is not bound yet | Python creates A |
| Enter `__init__`: bind parameters | `self` refers to A; local `data` refers to `3` | no `data` attribute yet |
| Execute `self.data = data`: assign an attribute | `self` still refers to A; local `data` still refers to `3` | A's `data` refers to `3` |
| Reach the end of `__init__`: return `None` | this method call ends | A keeps its attribute |
| Finish `Reading(start)`: return the instance | the class call's result is A | A still holds `data = 3` |
| Finish `a = ...`: bind the caller's name | `a` refers to A; `start` still refers to `3` | reachable through `a` |

Check another route: read `a.data` after construction. Then rebind `start` to `9`. That moves the arrow of `start`; it does not execute `self.data = data` again. The attribute still gives `3`.

**In Python, line by line.** [run here]

<!-- run:000-44 -->
```python
class Reading:
    def __init__(self, data):
        self.data = data

start = 3
a = Reading(start)
print(type(a).__name__)
print(a.data)
start = 9
print(start, a.data)
```
<!-- out:000-44 -->
```text
Reading
3
9 3
```

- `class Reading:` defines the type. The four spaces before `def` put the method inside it. The eight spaces before `self.data` put that assignment inside the method.
- `def __init__(self, data):` stores the initialization instructions. Say “define dunder init with self and data”. The ordinary name `init` would not receive this automatic call.
- `self.data = data` runs during each construction. It keeps the input as an attribute after the local call ends.
- `start = 3` and `a = Reading(start)` perform the construction traced in the table.
- `type(a).__name__` prints `Reading`; `a.data` prints `3`. These inspect type and stored data separately.
- `start = 9` changes that name alone. The last line prints `9 3`, checking that the object kept its own attribute.

**Picture.** Reuse the names-and-arrows picture from “Values and names”: draw `a` pointing to a box labelled Reading A, and put `data → 3` inside that box. Put `Reading` outside it as the type that holds the method definition. The later figure in this section extends this drawing to several objects.

**Common mistake.** Expecting `start = 9` to update A as if a live formula linked the two. The real output is `9 3`. Construction stored the argument then; it did not store a rule to follow the name `start`.

**Why a researcher cares.** A model keeps its settings and learned values on objects. [Chapter 4's classes introduction](../../tutorial/04_coding_from_zero.md#classes-important-since-every-pytorch-model-is-one) uses the same initialization pattern. In [code/transformer.py](../../code/transformer.py), `PositionwiseFeedForward.__init__` assigns `self.w_1` and `self.w_2`; `forward` later reads them. Confusing a local name with an attribute loses data between calls.

#### 2. Call a method with the object as its first argument

**Say it aloud.** `a.plus(2)` is “a dot plus two”; by meaning, “run Reading's plus operation with a as self and two as x”. `Reading.plus(a, 2)` says those two arguments explicitly. Do not say “self supplies an extra number”: it supplies the object.

**How to think about it.** The new method returns an integer. It reads `self.data` and leaves that attribute unchanged. For the ordinary methods here, `obj.method(x)` is `Class.method(obj, x)`, where `Class` is the object's class. The [tutorial's Method Objects section](https://docs.python.org/3.13/tutorial/classes.html#method-objects) describes the two spellings as “exactly equivalent”.

**By hand, every step.** Trace `a.plus(2)` for `a = Reading(3)`. The method is `def plus(self, x):` with the body `return self.data + x`, shown in full below. Call the instance A on paper.

1. Read the object before the dot: `a` refers to A. (Name lookup.)
2. Find the method `plus` on `Reading`. (Method lookup.)
3. Bind `self` to A. (Automatic first argument.)
4. Bind `x` to `2`. (Explicit argument.)
5. Read `self.data`: `3`. (Attribute access.)
6. Add `3 + 2`: `5`. (Integer addition.)
7. Return `5` to the caller. (Return.)

Check by calling the function on the class with both arguments written out. Both calls below give `5`; reading the attribute afterwards gives `3`.

**In Python, line by line.** [run here]

<!-- run:000-45 -->
```python
class Reading:
    def __init__(self, data):
        self.data = data

    def plus(self, x):
        return self.data + x

a = Reading(3)
print(a.plus(2))
print(Reading.plus(a, 2))
print(a.data)
```
<!-- out:000-45 -->
```text
5
5
3
```

- The initializer is unchanged. `def plus(self, x):` defines a second method at the same indentation.
- `return self.data + x` reads the stored integer and returns the sum. It contains no attribute assignment.
- `a = Reading(3)` constructs A. Each following `print` calls or inspects that same A.
- The first call inserts `a` for you; the second writes it explicitly. `print(a.data)` checks for an unintended change.

**Picture.** Draw two arrows into the function-call box from the earlier section: A enters as `self`, and `2` enters as `x`. The integer `5` leaves through `return`. A stays outside the box after the call.

**Common mistake.** Thinking a method must change its object. This method returns `5` while the stored value stays `3`. Read the body: an assignment such as `self.data = ...` would be a separate decision to change it.

**Why a researcher cares.** Reading `self` tells you which model or recorded value a call uses. The `forward(self, x)` method linked above reads its own stored layers for this reason.

#### 3. Decide how an object appears as text

**Say it aloud.** `__repr__` is “dunder repr”, where **dunder** abbreviates “double underscore”. `return f"Shown(data={self.data})"` means “return text describing this object's data”. Do not say “print the object” for that return line: returning text and displaying text are separate actions.

**How to think about it.** The [data model's `__repr__` entry](https://docs.python.org/3.13/reference/datamodel.html#object.__repr__) calls this the “official” representation. The [default prompt display](https://docs.python.org/3.13/library/sys.html#sys.displayhook) uses `repr` for a non-`None` expression result. `print` uses `str`; for our classes, which do not define `__str__`, that falls back to `__repr__`. These are separate routes that produce the same text here, not a rule that `print` always calls `__repr__` directly.

**By hand, every step.** Compare two objects whose `data` is `3`.

1. The class `Plain` defines no custom display method, so `Plain(3)` uses the default. (Default representation.)
2. Its display identifies the class and an object address, but does not show `data`. (Observed default in this interpreter.) The angle-bracket description is a representation for inspection, not a Python expression that reconstructs the object.
3. The class `Shown` defines `__repr__`, so `Shown(3)` uses it. (Custom representation.)
4. That method reads `self.data`: `3`. (Attribute access.)
5. The f-string places it inside `Shown(data=...)`. (String formatting.)
6. The method returns the string `Shown(data=3)`. (Return.)

Check both display routes, not only a direct call to `repr`.

**In Python, line by line.** [run here] The capture code is here only to remove the changing address. A **text buffer** holds output in memory. `StringIO()` makes one. The [`with` statement](https://docs.python.org/3.13/reference/compound_stmts.html#the-with-statement) runs setup and exit actions around an indented block. A **context manager** supplies those actions. Here `redirect_stdout(captured)` is that manager: it sends output into the buffer during the block and restores ordinary output afterwards, even if the block raises an exception. Say “with output redirected to captured, run this block”. `captured.getvalue()` retrieves that text.

The default display has the shape `<__main__.Plain object at 0x...>`. This is a sketch: the dots stand for changing address digits. The prefix `0x` marks a [**hexadecimal**](https://docs.python.org/3.13/reference/lexical_analysis.html#integer-literals), or base-sixteen, number; its digits use `0`–`9` and `a`–`f`. We do not need to calculate the address. `text.partition(" at 0x")` splits the display into the part before that separator, the separator itself, and the part after it. If found, `separator` holds `" at 0x"`; otherwise it holds the empty string `""`. The helper tests `separator != ""`, keeps the class description, and replaces the address suffix with `>` and a newline. No data value is removed.

<!-- run:000-46 -->
```python
import sys
from contextlib import redirect_stdout
from io import StringIO

class Plain:
    def __init__(self, data):
        self.data = data

class Shown:
    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return f"Shown(data={self.data})"

def without_address(text):
    before, separator, after = text.partition(" at 0x")
    if separator != "":
        return before + ">\n"
    return text

for obj in [Plain(3), Shown(3)]:
    captured = StringIO()
    with redirect_stdout(captured):
        print(obj)
    print("print:", without_address(captured.getvalue()), end="")
    captured = StringIO()
    with redirect_stdout(captured):
        sys.displayhook(obj)
    print("prompt:", without_address(captured.getvalue()), end="")
```
<!-- out:000-46 -->
```text
print: <__main__.Plain object>
prompt: <__main__.Plain object>
print: Shown(data=3)
prompt: Shown(data=3)
```

- The imports load the buffer, temporary redirection and the prompt display function from the standard library.
- `Plain` stores `data` only. `Shown` adds `__repr__` at the same indentation as `__init__`.
- `without_address` returns cleaned text, or the original text if there was no address separator. The comparison `separator != ""` gives `True` when the separator was found and `False` otherwise.
- The loop makes one instance of each class, then selects it as `obj`.
- The first capture block actually runs `print(obj)`. The second actually runs `sys.displayhook(obj)`, the default function used to display a bare expression at the Python prompt. Labels are added after capture.
- Each final `print(..., end="")` uses the newline already in the captured text. `__main__` names the running script's module. The two `Plain` lines above have had only the address removed; the two `Shown` lines need no removal.

**Picture.** Draw one object with two outgoing labels: “print → str” and “prompt → repr”. For `Shown`, both reach the text `Shown(data=3)`. Neither arrow changes the object's `data`.

**Common mistake.** Reading a default object address as its numeric value. The `Plain` output does not contain the stored `3`. Read `.data` or supply `__repr__` when you need a useful display.

**Why a researcher cares.** A short representation lets you inspect recorded values in a calculation. DOC01's `Dual.__repr__` follows this pattern to show both pieces of its data; it does not perform the calculation itself.

#### 4. Give operators their methods, including the right-hand case

**Say it aloud.** `a + b` is “a plus b”; for the class below, “call a's add method with b”. `2 + a` is “two plus a”; after the integer declines, “call a's reflected add method with two”. **Reflected** means that the method receives the right-hand object as `self`. `a * b` is “a times b”; `a - b` is “a minus b”; `-a` is “negate a”. Do not read `__rsub__` as “subtract the left value from self” (`self - other`): it must compute the original left value minus self (`other - self`).

**How to think about it.** An **operand** is a value an operator acts on. A **binary** operator has two operands; a **unary** operator has one. **Operator overloading** means defining an operator's behavior for a new type. For these classes, `a + b` calls `a.__add__(b)`. Python looks up implicit special methods on the type, so the precise spelling is `type(a).__add__(a, b)`.

The following rules come from the [Python 3.13 data model](https://docs.python.org/3.13/reference/datamodel.html#emulating-numeric-types), opened for this section. [from docs] It groups addition, multiplication and subtraction as “binary arithmetic operations”; the reflected methods act with “reflected (swapped) operands”. Its negation entry names “unary arithmetic operations”. Each row links the specific methods that implement those rules.

| Expression | Method for the ordinary case | Right-hand method if the different left type declines | Source |
|---|---|---|---|
| `a + b`; `2 + a` | “`__add__`”: `a.__add__(b)` | “`__radd__`”: `a.__radd__(2)` | [Addition rule](https://docs.python.org/3.13/reference/datamodel.html#object.__add__) and [reflection rule](https://docs.python.org/3.13/reference/datamodel.html#object.__radd__) |
| `a * b`; `2 * a` | “`__mul__`”: `a.__mul__(b)` | “`__rmul__`”: `a.__rmul__(2)` | [Multiplication rule](https://docs.python.org/3.13/reference/datamodel.html#object.__mul__) and [reflection rule](https://docs.python.org/3.13/reference/datamodel.html#object.__rmul__) |
| `a - b`; `2 - a` | “`__sub__`”: `a.__sub__(b)` | “`__rsub__`”: `a.__rsub__(2)` | [Subtraction rule](https://docs.python.org/3.13/reference/datamodel.html#object.__sub__) and [reflection rule](https://docs.python.org/3.13/reference/datamodel.html#object.__rsub__) |
| `-a` | “`__neg__`”: `a.__neg__()` | none: there is one operand | [Negation rule](https://docs.python.org/3.13/reference/datamodel.html#object.__neg__) |

A method declines an unsupported pair by returning the special value `NotImplemented`: the [arithmetic rule](https://docs.python.org/3.13/reference/datamodel.html#object.__add__) says it “should return NotImplemented”. It is neither an exception nor `None`. Python can then try the other type's reflected method; if neither type supports this arithmetic, Python raises `TypeError`. The [data model's `NotImplemented` entry](https://docs.python.org/3.13/reference/datamodel.html#notimplemented) specifies that signal.

This left-then-right description fits our unrelated types `int` and `Number`. A **subclass** is a type defined by extending another type. The data model gives a subclass's different reflected implementation priority over its parent type's method. We do not define subclasses here; lesson 060 treats that wider setting. Nor does Python retry a reflected method on the same type after its ordinary method declines.

**By hand, every step.** Let `a.data` be `3` and `b.data` be `4`.

1. For `a + b`, set `self` to a and `other` to b. (Method arguments.)
2. Read their `data` attributes: `3` and `4`. (Attribute access.)
3. Add the integers: `7`. (Integer addition.)
4. Construct `Number(7)`. (Class call.)
5. Return that new object. (Return.)

For the reversed subtraction `2 - a`:

1. The integer method cannot subtract this `Number`. (Decline.)
2. Python tries `a.__rsub__(2)`: `self` is a, `other` is `2`. (Reflection.)
3. Construct `Number(2)` for the original left operand. (Conversion chosen by our code.)
4. Evaluate `Number(2) - self`. (Our `__sub__`.)
5. Subtract the stored integers: `2 - 3` gives `-1`. (Integer subtraction.)
6. Construct `Number(-1)`. (Class call.)
7. Return that object. (Return.)

Check the order independently: adding the subtracted `3` back to `-1` gives `2`. Swapping the subtraction would instead give `1`.

**In Python, line by line.** [run here] This example accepts another `Number` or an ordinary integer as the other operand. Construct its objects from integers. It does not try to be a general replacement for every numeric type.

`type(other)` returns the object's type. `type(other) is int` asks whether that type is the exact `int` object; `==` would ask for equality instead of identity. We choose an exact-type rule here. [`isinstance(other, int)`](https://docs.python.org/3.13/library/functions.html#isinstance) also accepts subclasses, including `bool`. Our test excludes `True` and `False`, whose type is `bool`, and floats such as `2.5`, whose type is `float`. The methods below return `NotImplemented` for these types. This restriction belongs to our example, not to Python arithmetic in general.

<!-- run:000-47 -->
```python
class Number:
    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return f"Number({self.data})"

    def __add__(self, other):
        if type(other) is int:
            other = Number(other)
        if type(other) is not Number:
            return NotImplemented
        return Number(self.data + other.data)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if type(other) is int:
            other = Number(other)
        if type(other) is not Number:
            return NotImplemented
        return Number(self.data * other.data)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __sub__(self, other):
        if type(other) is int:
            other = Number(other)
        if type(other) is not Number:
            return NotImplemented
        return Number(self.data - other.data)

    def __rsub__(self, other):
        if type(other) is not int:
            return NotImplemented
        return Number(other) - self

    def __neg__(self):
        return Number(-self.data)

a = Number(3)
b = Number(4)
print("add:", a + b, a + 2, 2 + a)
print("multiply:", a * b, a * 2, 2 * a)
print("subtract:", a - b, a - 2, 2 - a)
print("negate:", -a)
print("inputs:", a, b)
print("decline:", a.__add__("two") is NotImplemented)
for other in ["two", True, 2.5]:
    print("declined type:", type(other).__name__,
          a.__add__(other) is NotImplemented,
          a.__radd__(other) is NotImplemented,
          a.__mul__(other) is NotImplemented,
          a.__rmul__(other) is NotImplemented)
try:
    print(a + "two")
except TypeError as e:
    print(type(e).__name__ + ":", e)
try:
    print(2.5 + a)
except TypeError as e:
    print(type(e).__name__ + ":", e)
```
<!-- out:000-47 -->
```text
add: Number(7) Number(5) Number(5)
multiply: Number(12) Number(6) Number(6)
subtract: Number(-1) Number(1) Number(-1)
negate: Number(-3)
inputs: Number(3) Number(4)
decline: True
declined type: str True True True True
declined type: bool True True True True
declined type: float True True True True
TypeError: unsupported operand type(s) for +: 'Number' and 'str'
TypeError: unsupported operand type(s) for +: 'float' and 'Number'
```

- `__init__` stores the integer. `__repr__` returns text such as `Number(3)`.
- In each ordinary binary method, `type(other) is int` asks whether the other object has exactly type `int`. If so, `Number(other)` wraps it in our type. This changes the method's local name `other`, not the caller's integer.
- The next test accepts exactly `Number`. Every other type returns `NotImplemented` before any `.data` is read.
- Each successful `return Number(...)` computes with the two stored integers, then constructs a new object. It leaves both input objects unchanged.
- `__radd__` calls `self.__add__(other)` directly. For supported inputs, reversing this integer addition gives the same sum. For unsupported inputs, the method returns `NotImplemented` to Python. Writing `self + other` here would start operator dispatch again: it could raise an error before returning the decline signal or recurse with another class's reflected method. `__rmul__` calls `self.__mul__(other)` for the same reasons. Reusing these methods depends on addition and multiplication commuting here; Python does not assume that for every class.
- `__rsub__` cannot use that shortcut: it puts `Number(other)` on the left and `self` on the right. `__neg__` takes no `other` and returns a new object with the negative integer.
- The first three prints exercise both operand orders and two `Number` objects. The next two inspect negation and the unchanged inputs.
- The explicit `a.__add__("two")` returns the decline signal. Each `declined type` line checks ordinary addition, reflected addition, ordinary multiplication and reflected multiplication, in that order. All four decline a string, a Boolean and a float.
- The expression `a + "two"` asks Python to finish operator dispatch; no method can finish it, so the caught error names `Number` and `str`. In `2.5 + a`, both types also decline. Its error names `float` then `Number`, preserving the original operand order.

Now watch the fallback itself. This smaller class supplies only reflected addition, so the path cannot hide a call to its ordinary add method.

<!-- run:000-48 -->
```python
class Number:
    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return f"Number({self.data})"

    def __radd__(self, other):
        if type(other) is not int:
            return NotImplemented
        print("inside __radd__: self.data =", self.data, "other =", other)
        return Number(other + self.data)

a = Number(3)
print("left method:", int.__add__(2, a))
result = 2 + a
print("result:", result)
print("integer check:", result.data == 2 + 3)
```
<!-- out:000-48 -->
```text
left method: NotImplemented
inside __radd__: self.data = 3 other = 2
result: Number(5)
integer check: True
```

**By hand, every step.** Trace `result = 2 + a`, with `a = Number(3)`:

1. Evaluate the left operand: integer `2`. (Expression evaluation.)
2. Evaluate the right operand: the object named `a`. (Name lookup.)
3. Try the integer's addition method with that object. It returns `NotImplemented`, as the explicit probe `int.__add__(2, a)` shows. (Unsupported pair.)
4. The operand types differ, so try `Number.__radd__(a, 2)`. (Reflected dispatch.)
5. Inside that call, `self` refers to a and `other` refers to `2`. The printed trace reports `self.data = 3 other = 2`. (Parameter binding.)
6. Evaluate `other + self.data`: integer `2 + 3` gives `5`. (Integer addition.)
7. Construct `Number(5)`. (Class call.)
8. Return it to the operator expression. (Return.)
9. Bind `result` to it. (Assignment.)

The first printed line is a separate probe of the integer method; the `2 + a` expression tries that method again. The last comparison checks the stored result against ordinary integer arithmetic. Python does not turn `NotImplemented` into `5`; our reflected method computes `5`.

**Picture.** Draw the path as `2 + a → int addition → NotImplemented → a.__radd__(2) → Number(5)`. The two arrows out of the integer and reflected methods carry return values. No input object changes along the path.

**Common mistake.** Copying `__radd__`'s shortcut into `__rsub__`. The `subtract:` line in snippet 000-47, before the fallback example 000-48, distinguishes `a - 2`, which gives `Number(1)`, from `2 - a`, which gives `Number(-1)`. Addition and multiplication commute here; subtraction does not.

**Why a researcher cares.** DOC01 uses these names to let ordinary-looking arithmetic operate on recorded values. Test `2 + a` as well as `a + 2`: supporting one order does not implement the other. DOC01 also writes `__radd__ = __add__` inside its class: that binds two method names to the same function, a shorter reuse when the function is valid in both orders.

#### 5. Distinguish one object with two names from two equal objects

**Say it aloud.** `a is alias` asks “are these the same object?” `a == equal` asks “does this type's equality rule consider them equal?” `__eq__` is “dunder equal”. Do not say “same object” merely because two `.data` values match.

**How to think about it.** We choose a small equality rule: two `Amount` instances compare equal if their stored integers match. The [data model](https://docs.python.org/3.13/reference/datamodel.html#object.__eq__) assigns `==` to `__eq__`; [identity](https://docs.python.org/3.13/reference/datamodel.html#objects-values-and-types) is the separate question asked by `is`. Without a custom equality method, the ordinary classes here compare by identity. An equality method is a design choice, not a command to compare every attribute automatically.

**By hand, every step.**

1. `a = Amount(3)` constructs A. (Construction.)
2. `alias = a` gives A another name. (Binding; no copy.)
3. `equal = Amount(3)` constructs B. (New construction.)
4. `a is alias` gives `True`: both arrows reach A. (Identity.)
5. `a is equal` gives `False`: A and B differ. (Identity.)
6. `a == equal` calls our rule on the two integers `3` and `3`, giving `True`. (Value comparison.)
7. `alias.data = 9` changes A's attribute. (Attribute assignment.)
8. B still holds `3`; our equality rule now gives `False`. (Compare the changed data.)

Check by reading all three names' attributes: the two names for A show `9`; B shows `3`.

**In Python, line by line.** [run here]

<!-- run:000-49 -->
```python
class Amount:
    def __init__(self, data):
        self.data = data

    def __eq__(self, other):
        if type(other) is not Amount:
            return NotImplemented
        return self.data == other.data

a = Amount(3)
alias = a
equal = Amount(3)
print("one object:", a is alias, a == alias)
print("two objects:", a is equal, a == equal)
alias.data = 9
print("data:", a.data, alias.data, equal.data)
print("after change:", a is alias, a == equal)
print("unrelated:", a == 9)
```
<!-- out:000-49 -->
```text
one object: True True
two objects: False True
data: 9 9 3
after change: True False
unrelated: False
```

- `__eq__` first checks the other type, then returns the Boolean result of the integer comparison. It declines unrelated types.
- The three assignments create two objects and three names, as the hand trace shows.
- The first two prints distinguish identity from equality. The next assignment changes only A.
- The last comparison with integer `9` is false: this class accepts only another `Amount` for equality. If both sides decline `==`, Python falls back to identity; it does not raise the arithmetic `TypeError` shown earlier.

**Picture.** Draw `a` and `alias` pointing into one box A, and `equal` into a second box B. Before the change both boxes contain `3`; after it, cross out only A's `3` and write `9`. Two matching labels inside boxes do not merge the boxes.

**Common mistake.** Using `is` to test the result of arithmetic. The line `two objects: False True` is a counterexample: separately constructed objects can compare equal. Conversely, an alias remains the same object even after its data changes.

**Why a researcher cares.** A computation must distinguish reusing one input from making a new input with an equal value. That difference is the reason the next example checks parent links with `is`. Its `Value` class deliberately keeps default identity comparison; it does not copy this `Amount.__eq__` rule.

#### 6. Grow a number that remembers its inputs, in three steps

**Say it aloud.** `total = a + b` means “total gets a new value computed from a and b”. `parents = (self, other)` is “parents gets the tuple containing self and other”; by meaning, “keep references to both inputs”. A **parent** here is an input object used directly to compute another object. It does not mean a parent class. `()` is the empty tuple: an original input has no recorded parents.

**How to think about it.** Ask two separate questions: what number was computed, and which objects supplied it? A plain integer result answers the first alone. A **computation graph** is a collection of recorded values and links showing which values used which inputs. We will keep `data`, a tuple of `parents`, and an `operation` label such as `"+"`. The label distinguishes adding two parents from multiplying them. This is the storage idea used by DOC01's calculation records and by the `Value` class it discusses from lesson 046. It is not yet automatic differentiation.

**By hand, every step.** Trace `total = a + b` and then `result = total * a`, for `a = Value(3)` and `b = Value(4)`. Grow the representation without changing these expressions.

1. Make a with data `3`. (Construction.)
2. Make b with data `4`. (Construction.)
3. Read a's data: `3`. (Attribute access.)
4. Read b's data: `4`. (Attribute access.)
5. Add the two integers: `3 + 4` gives `7`. (Integer addition.)
6. Put that calculation inside `__add__`. (Define an operator method.)
7. Make its result a new `Value(7)` and bind `total` to it. (Construction and assignment.)
8. Extend the result to store `(self, other)`. (Record input references.)
9. Store `"+"` as its operation. (Attribute assignment.)
10. Read the total's data: `7`. (Attribute access.)
11. Read the original a's data: `3`. (Attribute access.)
12. Multiply the integers: `7 * 3` gives `21`. (Integer multiplication.)
13. Construct a new result with data `21`. (Construction.)
14. Store the total and a as its parent tuple. (Record input references.)
15. Store `"*"` as its operation. (Attribute assignment.)

Check the numeric result by another route: `3 * 3` gives `9`; `4 * 3` gives `12`; `9 + 12` gives `21`. This checks the distributive expansion for these integers. The `is` checks below separately check the stored connections. Neither check proves a differentiation algorithm.

**In Python, line by line.** [run here] **Step A: data and a readable display.**

<!-- run:000-50 -->
```python
class Value:
    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return f"Value(data={self.data})"

a = Value(3)
b = Value(4)
print(a, b)
print("ordinary sum:", a.data + b.data)
```
<!-- out:000-50 -->
```text
Value(data=3) Value(data=4)
ordinary sum: 7
```

- `Value.__init__` stores `data`; `Value.__repr__` returns the display string.
- `a` and `b` refer to separate inputs. Their attributes are ordinary integers.
- The last line adds those integers outside the class. Its result `7` has no record of the objects it came from.

**Step B: make addition return a Value.** This complete version adds one method.

<!-- run:000-51 -->
```python
class Value:
    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data + other.data)

a = Value(3)
b = Value(4)
total = a + b
print(total)
print("new object:", total is not a, total is not b)
print("inputs:", a, b)
```
<!-- out:000-51 -->
```text
Value(data=7)
new object: True True
inputs: Value(data=3) Value(data=4)
```

- The first two methods are unchanged from Step A.
- `__add__` accepts another `Value`, reads both attributes, and returns a new `Value`. Unsupported pairs return `NotImplemented`.
- `total = a + b` binds `total` to the returned object, whose data is `7`.
- The two identity tests show it is neither input. The final print shows both input values stayed as they were. This version still does not keep their links.

**Step C: keep parents and the operation.** We also add multiplication to make a second recorded operation.

Before reading the output lines, unpack `tuple(p.data for p in total.parents)`. The generator expression `p.data for p in total.parents` reads one parent's data at a time, in tuple order. The constructor [`tuple(...)`](https://docs.python.org/3.13/library/stdtypes.html#tuple) collects those values into a tuple, as `list(...)` earlier collected values into a list. For the sum's parents a and b, it collects `3` then `4`, giving `(3, 4)`. Say “make a tuple of each parent's data”.

<!-- run:000-52 -->
```python
class Value:
    def __init__(self, data, parents=(), operation="input"):
        self.data = data
        self.parents = parents
        self.operation = operation

    def __repr__(self):
        return f"Value(data={self.data}, operation={self.operation!r})"

    def __add__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data * other.data, (self, other), "*")

a = Value(3)
b = Value(4)
total = a + b
result = total * a
print("inputs:", a.parents, b.parents)
print(total)
print(result)
print("sum parent data:", tuple(p.data for p in total.parents))
print("product parent data:", tuple(p.data for p in result.parents))
print("same inputs:", total.parents[0] is a, total.parents[1] is b)
print("reused a:", result.parents[1] is total.parents[0])
print("arithmetic check:", result.data == 3 * 3 + 4 * 3)
```
<!-- out:000-52 -->
```text
inputs: () ()
Value(data=7, operation='+')
Value(data=21, operation='*')
sum parent data: (3, 4)
product parent data: (7, 3)
same inputs: True True
reused a: True
arithmetic check: True
```

- The initializer now has two defaults. `parents=()` means no recorded inputs; `operation="input"` marks an original value. Each `self...` line stores one argument on this instance.
- `__repr__` shows the data and operation. `!r` keeps the quotation marks around the operation string. It does not print the whole graph.
- `__add__` still computes the sum, but passes two extra arguments to the constructor: `(self, other)` and `"+"`. The tuple holds the actual objects, not copies of their data.
- `__mul__` does the same for a product, with the label `"*"`. Both methods here accept only `Value` operands; a constant must be written as `Value(2)` before combining it with one.
- `total = a + b` creates the sum object. `result = total * a` creates the product object and reuses the original a.
- `a.parents` and `b.parents` print `()`. The two generator expressions read the data of each recorded parent in order and collect them into tuples.
- `total.parents[0] is a` and `total.parents[1] is b` check the sum's inputs by identity. `result.parents[1] is total.parents[0]` checks that both routes reach the same a.
- The final line compares the product's data with the expanded integer expression, independently of the stored graph.

**Picture.** Look first at the left panel: `a` and `alias` point to one object, while `equal` points to a separate object with matching data. The right panel shows Step C. Blue boxes are the two original inputs; orange boxes are results. Each arrow points **from a result to a stored parent**, and its label names the tuple position. The product points to the sum and to a; the sum points to a and b. Both arrows to a reach one box. This is a diagram, with no numerical axes: box position only separates the objects, and text labels carry the meaning as well as colour.

![Left: two names share one Amount object, while a second Amount has equal data. Right: a product Value stores references to the sum Value and the original a; the sum stores a and b.](../figures/000_classes_and_parents.png)

**Common mistake.** Storing `(self.data, other.data)` instead of `(self, other)`. That keeps only integers and loses the links needed to inspect earlier calculations. Also, a tuple cannot replace its entries, but the objects it refers to can still change. Keep the recorded inputs unchanged: assigning new data to a would not recompute `total.data` or `result.data`.

**Why a researcher cares.** A stored calculation is the starting point for [DOC01's automatic differentiation tutorial](../documents/01_automatic_differentiation/TUTORIAL.md). This example checks values and connections only. It has no gradients, no backward pass, no graph traversal and no claim to implement differentiation. Those need the later mathematics. The tuple records direct parents, not a flattened copy of every earlier input.

#### 7. Recognize three mistakes at the class boundary

**Say it aloud.** “The method receives self before my explicit arguments.” “A default is made when def runs.” “An operator method must return its result.” Do not say “the addition printed a number, so it returned that number”.

**How to think about it.** Reuse the earlier function-call checklist. Count incoming arguments. Ask when each mutable object was created. Identify the actual returned value. Methods obey those same rules.

**By hand, every step.**

1. A call `obj.plus(2)` supplies obj and `2`. (Method binding.)
2. A definition `def plus(x):` has space for one argument, not both. (Parameter matching.)
3. A default `parents=[]` creates one list when its `def` executes. (Default evaluation.)
4. Two constructions that omit `parents` receive that same list. (Default reuse.)
5. Appending through one object's attribute changes the list both refer to. (Mutation.)
6. An operator body without `return` reaches its end and returns `None`. (Function return rule.)

The [default-argument documentation](https://docs.python.org/3.13/tutorial/controlflow.html#default-argument-values) says “The default value is evaluated only once.” The [function documentation](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions) gives the no-return rule. Check these predictions by running both each mistake and its repair.

**In Python, line by line.** [run here] First, forget `self` in an ordinary method.

<!-- run:000-53 -->
```python
class Wrong:
    def __init__(self, data):
        self.data = data

    def plus(x):
        return x + 2

class Right:
    def __init__(self, data):
        self.data = data

    def plus(self, x):
        return self.data + x

try:
    print(Wrong(3).plus(2))
except TypeError as e:
    print(type(e).__name__ + ":", e)
print("repaired:", Right(3).plus(2))
```
<!-- out:000-53 -->
```text
TypeError: Wrong.plus() takes 1 positional argument but 2 were given
repaired: 5
```

- Both classes store the same input. `Wrong.plus` declares only `x`, yet the method call supplies the object and `2`.
- The `try` block catches the real `TypeError`; the message counts two arguments.
- `Right.plus(self, x)` has both parameters and reads `self.data`. Its call returns `5`.

Next, use one mutable list as a default. The repair uses `None`, the single “no value here” object introduced under “Values and names”. `parents is None` asks whether the argument is that exact object. Use identity because we are detecting this marker; `==` could call a supplied object's custom equality method. If the marker is present, make a fresh list for this call.

<!-- run:000-54 -->
```python
class Shared:
    def __init__(self, data, parents=[]):
        self.data = data
        self.parents = parents

a = Shared(3)
b = Shared(4)
a.parents.append("one link")
print("shared:", a.parents, b.parents, a.parents is b.parents)

class Separate:
    def __init__(self, data, parents=None):
        self.data = data
        if parents is None:
            parents = []
        self.parents = parents

c = Separate(3)
d = Separate(4)
c.parents.append("one link")
print("separate:", c.parents, d.parents, c.parents is d.parents)
```
<!-- out:000-54 -->
```text
shared: ['one link'] ['one link'] True
separate: ['one link'] [] False
```

- `Shared.__init__` assigns its default list to each object's `parents` attribute. The attributes are separate; their list is shared.
- Appending through a produces the same contents when read through b. The `is` test confirms one list.
- `Separate.__init__` defaults to `None`. On each omitted argument it executes a fresh `[]`, then stores that new list.
- The second append affects c alone. The final identity test is false. If a caller explicitly passes the same list twice, this repair still shares that caller's list; it addresses omitted arguments.
- Step C used the immutable empty tuple `()` instead. Each result received an explicitly built tuple of its parents, so there was no shared mutable default to append to.

Finally, omit the operator's return. [`AttributeError`](https://docs.python.org/3.13/library/exceptions.html#AttributeError) reports a failed attribute access. Here `None` has no `data` attribute, so reading `bad.data` will raise it. The `except` block catches that error so the repaired example can still run.

<!-- run:000-55 -->
```python
class Wrong:
    def __init__(self, data):
        self.data = data

    def __add__(self, other):
        self.data + other.data

class Right:
    def __init__(self, data):
        self.data = data

    def __add__(self, other):
        return Right(self.data + other.data)

bad = Wrong(3) + Wrong(4)
print("missing return:", bad)
try:
    print(bad.data)
except AttributeError as e:
    print(type(e).__name__ + ":", e)
print("repaired:", (Right(3) + Right(4)).data)
```
<!-- out:000-55 -->
```text
missing return: None
AttributeError: 'NoneType' object has no attribute 'data'
repaired: 7
```

- `Wrong.__add__` calculates the integer sum and discards it, like a bare expression in a script. Falling off the method returns `None`.
- `bad` therefore holds `None`. Reading `.data` on it raises the caught `AttributeError`.
- `Right.__add__` returns a newly constructed object. Reading its `.data` gives `7`. These last two tiny classes assume the other operand is the same class; the fuller examples above include explicit type checks.

**Picture.** For the shared-default case, draw two object boxes, each with `parents` pointing at the same list box. For the repair, draw two list boxes. For the missing return, put `None` on the outgoing arrow of the function-call box: that is what reaches the assignment.

**Common mistake.** Stopping at the first plausible printed value. Check the returned type, the stored data and whether any objects unexpectedly share a mutable attribute. The three outputs above identify different failures; each repair addresses the rule that failed.

**Why a researcher cares.** Shared mutable state can mix records from separate examples. A missing return can break a later arithmetic line far from its cause. These tiny cases let you locate the failure before applying the same class pattern to a longer experiment. The documented language rules are stated here; the runs check the displayed cases, not every possible class design. Continue to [lesson 060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) for the full treatment.


## First NumPy, SymPy and Matplotlib

Three libraries that are not part of Python itself appear in the early lessons. This section does not teach them. It says what each line that the lessons use asks for, so the line can be read, and it points to where each library is taught or used properly.

**NumPy** (imported as `np`) provides the **array**: a grid of numbers of one type, with arithmetic that acts on the whole grid at once. The NumPy guide says the library "contains multidimensional array data structures, such as the homogeneous, N-dimensional ndarray" ([NumPy: the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html)). The rules needed to read the early lessons:

- `np.array([...])` builds an array from a list ("Create an array.", [`numpy.array`](https://numpy.org/doc/stable/reference/generated/numpy.array.html)). The surveyed lessons call it 287 times, in 25 lessons.
- `.shape` is the size along each direction: "The shape of an array is a tuple of non-negative integers that specify the number of elements along each dimension." ([absolute basics](https://numpy.org/doc/stable/user/absolute_beginners.html)). The surveyed lessons read `.shape` 245 times.
- Arithmetic acts entry by entry: "Arithmetic operators on arrays apply elementwise. A new array is created and filled with the result." ([NumPy quickstart](https://numpy.org/doc/stable/user/quickstart.html#basic-operations)).
- `np.arange(start, stop, step)` uses a step size. For a positive step, it targets the interval from `start` up to but excluding `stop`, but float rounding can include the stop or overshoot it. For example, `np.arange(0.1, 0.4, 0.1)` includes `0.4`. The [`arange` documentation](https://numpy.org/doc/stable/reference/generated/numpy.arange.html) warns that the output length “might not be numerically stable”.
- `np.linspace(start, stop, num)`: "Return evenly spaced numbers over a specified interval. Returns num evenly spaced samples, calculated over the interval [start, stop]." ([`numpy.linspace`](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html)). With the default `endpoint=True` and at least two samples, both distinct end points are included. One sample gives only the start; zero samples gives an empty array.
- `axis=` in a call such as `m.sum(axis=0)` names the direction along which the operation runs: "Axis or axes along which a sum is performed. The default, axis=None, will sum all of the elements of the input array." ([`numpy.sum`](https://numpy.org/doc/stable/reference/generated/numpy.sum.html)).
- `a @ b` is the matrix product ("Matrix product of two arrays.", [`numpy.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html)). It appears 273 times, only from lesson 022 on, where it is defined.

**SymPy** (imported as `sympy` or `sp`) does algebra with symbols instead of numbers.

- `symbols`: "in SymPy, variables are not defined automatically. To define variables, we must use symbols." and "symbols takes a string of variable names separated by spaces or commas, and creates Symbols out of them." ([SymPy tutorial: Gotchas](https://docs.sympy.org/latest/tutorials/intro-tutorial/gotchas.html)).
- `Eq`: "In SymPy, == represents exact structural equality testing." and "There is a separate object, called Eq, which can be used to create symbolic equalities" (same page).
- `expand`: "expand() is one of the most common simplification functions in SymPy"; here it multiplies out brackets. `factor`: "factor() takes a polynomial and factors it into irreducible factors over the rational numbers." ([SymPy tutorial: Simplification](https://docs.sympy.org/latest/tutorials/intro-tutorial/simplification.html)).
- `solve`: "Algebraically solves equations and systems of equations." ([Solvers](https://docs.sympy.org/latest/modules/solvers/solvers.html)).

**Matplotlib** draws figures. No snippet in lessons 001 to 030 imports it; the figure scripts and the notebooks do. "The simplest way of creating a Figure with an Axes is using pyplot.subplots. We can then use Axes.plot to draw some data on the Axes" ([Matplotlib quick start guide](https://matplotlib.org/stable/users/explain/quick_start.html)). `ax.plot(x, y)` will "Plot y versus x as lines and/or markers." ([`Axes.plot`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html)), and `fig.savefig(name)` will "Save the current figure as an image or vector graphic to a file." ([`Figure.savefig`](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html)).

### Step by step: what each library line asks for

**Say it aloud.** Read `a = np.array([1, 2, 3])` as "a gets n p dot array of the list one, two, three". Read `m.shape` as "m dot shape"; by meaning, "the size of m along each axis". Read `(2, 3)` as a shape as "two by three": two rows, three columns. Read `m[0, 1]` as "m at zero, one"; by meaning, "row zero, column one". Read `m[:, 0]` as "m, all rows, column zero". Read `m.sum(axis=0)` as "m dot sum over axis zero"; by meaning, "add down the rows, one total per column". Read `np.linspace(0, 1, 5)` as "linspace from zero to one, five points". Read `x = sp.symbols("x")` as "x gets the symbol x". Read `sp.Eq(2 * x + 3, 11)` as "the equation two x plus three equals eleven". Read `sp.solve(equation, x)` as "solve the equation for x". Read `fig, ax = plt.subplots()` as "fig and ax get p l t dot subplots"; by meaning, "make a figure and one set of axes to draw on".

**How to think about it.**

1. *Is this plain Python, NumPy or SymPy?* Check the import or assignment that bound the name, and the object’s type. `np` and `sp` are conventional aliases, not rules of the language. After `from numpy import array`, the unprefixed `array` is a NumPy function. `m.sum()` is NumPy because `m` was built by `np.array`. The same symbol means different things: `[1, 2] + [3, 4]` joins two lists, and `np.array([1, 2]) + np.array([3, 4])` adds entry by entry.
2. *For an array: what is its shape?* Say the shape before reading any operation on it. A list of three numbers becomes shape `(3,)`. A list of two rows of three becomes shape `(2, 3)`.
3. *For an operation on arrays: do the shapes fit, and what shape comes out?* Entry-by-entry arithmetic needs compatible shapes, a rule called **broadcasting**. Compare axis lengths from the right: each pair must be equal or contain a 1; missing leading axes act as length 1. A length-1 axis reuses its value across the matching axis. Thus shapes `(2, 1)` and `(3,)` produce `(2, 3)`, so a valid operation can still produce a larger array than intended. A sum along an axis removes that axis by default; `keepdims=True` keeps it with length 1. See the [broadcasting rules](https://numpy.org/doc/stable/user/basics.broadcasting.html).
4. *For `axis=`: which direction disappears?* Axis 0 runs down the rows. `sum(axis=0)` adds along it, so the rows disappear and one number per column remains.
5. *For SymPy: is this name a symbol or a number?* A symbol stands for an unknown. Expressions built from symbols are not computed to a number; they are rearranged. Ask whether a line builds an expression, rewrites one (`expand`, `factor`) or solves an equation (`solve`).
6. *Exact or approximate?* NumPy arrays of floats are approximate, like all floats. SymPy is exact as long as no float is put in.

**Picture.** Look at the grid of six cells first: it is the array `m`, with shape `(2, 3)`. Each cell shows its value and, in small grey type, its index pair. The arrow on the left points down and is labelled axis 0; the arrow on top points across and is labelled axis 1. Under the grid is `m.sum(axis=0)`: each column has been added downward, giving three numbers, 5, 7 and 9. To the right is `m.sum(axis=1)`: each row has been added across, giving two numbers, 6 and 15. Conclude that the axis you name is the direction that is added away. The result has one axis fewer, and its length is the length of the axis that remains.

![A two by three array with axis 0 pointing down and axis 1 pointing across; the column sums 5, 7, 9 are shown below it and the row sums 6 and 15 beside it](../figures/000_array_axes.png)

**By hand, every step.** With `m = [[1, 2, 3], [4, 5, 6]]` as an array, find `m.shape`, `m.sum(axis=0)`, `m.sum(axis=1)` and `m.sum()`.

1. Count the rows: the outer list has 2 items. Count the columns: each inner list has 3 items. The shape is `(2, 3)`. (Shape: one number per axis, outermost first.)
2. `axis=0` adds down each column. Column 0: `1 + 4 = 5`. Column 1: `2 + 5 = 7`. Column 2: `3 + 6 = 9`. Result `[5, 7, 9]`, shape `(3,)`. (Sum along axis 0.)
3. `axis=1` adds across each row. Row 0: `1 + 2 + 3 = 6`. Row 1: `4 + 5 + 6 = 15`. Result `[6, 15]`, shape `(2,)`. (Sum along axis 1.)
4. No axis: add everything. `1 + 2 + 3 + 4 + 5 + 6 = 21`. (Sum of all entries.)

Check by a different route: the column sums and the row sums must both add up to the total. `5 + 7 + 9 = 21` and `6 + 15 = 21`.

**In Python, line by line.** NumPy first.

<!-- run:000-32 -->
```python
import numpy as np

a = np.array([1, 2, 3])
b = np.array([10, 20, 30])
print(a + b, a * b, a * 2, a ** 2)
print(a.shape, len(a), a.sum(), a.tolist())

m = np.array([[1, 2, 3], [4, 5, 6]])
print(m)
print(m.shape, m.ndim, m.size)
print(m[0, 1], m[1], m[:, 0], m.T.shape)
print(m.sum(), m.sum(axis=0), m.sum(axis=1), m.max(axis=1))

print(np.arange(5), np.arange(0, 1, 0.25))
print(np.linspace(0, 1, 5))
print(np.zeros(3), np.ones((2, 2)).shape, np.array([1, 2, 3], dtype=float))
print(np.arange(6).reshape(2, 3).tolist(), m.mean(), np.round(np.array([1.23456, 2.71828]), 2))
print(np.sqrt(np.array([1.0, 4.0, 9.0])), m @ np.array([1, 0, 1]))
print(np.array_equal(a * 2, a + a), np.allclose(np.array([0.1 + 0.2]), np.array([0.3])))

rng = np.random.default_rng(0)
print(rng.integers(1, 7, size=5))
```
<!-- out:000-32 -->
```text
[11 22 33] [10 40 90] [2 4 6] [1 4 9]
(3,) 3 6 [1, 2, 3]
[[1 2 3]
 [4 5 6]]
(2, 3) 2 6
2 [4 5 6] [1 4] (3, 2)
21 [5 7 9] [ 6 15] [3 6]
[0 1 2 3 4] [0.   0.25 0.5  0.75]
[0.   0.25 0.5  0.75 1.  ]
[0. 0. 0.] (2, 2) [1. 2. 3.]
[[0, 1, 2], [3, 4, 5]] 3.5 [1.23 2.72]
[1. 2. 3.] [ 4 10]
True True
[6 4 4 2 2]
```

- `a + b` adds matching entries: `[11 22 33]`. `a * b` multiplies matching entries: `[10 40 90]`. `a * 2` multiplies every entry by 2. `a ** 2` squares every entry. No loop is written; the loop happens inside NumPy. An array prints without commas, which is how to tell it from a list in output.
- `a.shape` is `(3,)`: one axis of length 3. The comma shows that it is a tuple with one item. `len(a)` is `3`. `a.sum()` is `6`. `a.tolist()` converts back to a plain list, `[1, 2, 3]`, with commas again.
- `m` is built from a list of two rows. Printed, it shows as two rows. `m.shape` is `(2, 3)`, `m.ndim` (the number of axes) is `2`, and `m.size` (the number of entries) is `6`.
- `m[0, 1]` is row 0, column 1: `2`. One pair of brackets holds both indices, separated by a comma. `m[1]` is the whole of row 1. `m[:, 0]` is column 0: the colon alone means "every row". `m.T` is the transpose, rows and columns exchanged; its shape is `(3, 2)`.
- The three sums match the hand results: `21 [5 7 9] [ 6 15]`. `m.max(axis=1)` is the largest entry of each row: `[3 6]`.
- `np.arange(5)` is `[0 1 2 3 4]`. `np.arange(0, 1, 0.25)` is `[0. 0.25 0.5 0.75]`: the stop value 1 is excluded. `np.linspace(0, 1, 5)` is five evenly spaced points with both ends included: `[0. 0.25 0.5 0.75 1.]`.
- `np.zeros(3)` is three zeros (floats: they print as `0.`). `np.ones((2, 2))` takes a shape as a tuple, hence the double parentheses. `np.array([1, 2, 3], dtype=float)` asks for float entries although the list holds whole numbers: `dtype` ("data type") is the one type that all entries of an array share, and the result prints as `[1. 2. 3.]`.
- `np.arange(6).reshape(2, 3)` takes the six numbers 0 to 5 and arranges them as two rows of three, filling row by row; `.tolist()` shows the result as nested lists. `m.mean()` is the mean of all six entries of `m`, `21 / 6 = 3.5`. `np.round(array, 2)` rounds every entry to two places: `[1.23 2.72]`. The surveyed lessons wrap many results in `np.round` (84 uses) so that the printed digits do not depend on the last bits of a float.
- `np.sqrt` acts on every entry. `m @ np.array([1, 0, 1])` is a matrix-vector product: row 0 gives `1×1 + 2×0 + 3×1 = 4`, row 1 gives `4×1 + 5×0 + 6×1 = 10`.
- `np.array_equal` tests whether two arrays have the same shape and the same entries. `np.allclose` tests closeness at every entry, but its defaults and formula differ from `math.isclose`. For finite values, NumPy defaults to `abs(a - b) <= 1e-8 + 1e-5 * abs(b)`; `math.isclose` defaults to `abs(a - b) <= 1e-9 * max(abs(a), abs(b))`. So `np.allclose([1e-9], [0])` is `True`, while `math.isclose(1e-9, 0)` is `False`. Choose tolerances for the numerical question; do not assume the defaults are interchangeable. See [`allclose`](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html) and [`isclose`](https://docs.python.org/3.13/library/math.html#math.isclose).
- `np.random.default_rng(0)` makes NumPy's seeded random generator, and `rng.integers(1, 7, size=5)` draws five whole numbers from 1 to 6. For this method the stop value 7 is excluded, unlike `random.randint`.

**Common mistake.** Expecting lists to behave like arrays, and mixing shapes.

<!-- run:000-33 -->
```python
import numpy as np

print([1, 2, 3] + [10, 20, 30])
print(np.array([1, 2, 3]) + np.array([10, 20, 30]))
print([1, 2, 3] * 2)
print(np.array([1, 2, 3]) * 2)

try:
    print(np.array([1, 2, 3]) + np.array([10, 20]))
except ValueError as e:
    print(type(e).__name__ + ":", e)

print(np.arange(0, 1, 0.25), len(np.arange(0, 1, 0.25)))
print(np.linspace(0, 1, 5), len(np.linspace(0, 1, 5)))

m = np.array([[1, 2, 3], [4, 5, 6]])
print(m.sum(axis=0).shape, m.sum(axis=1).shape)
try:
    print(m.sum(axis=2))
except ValueError as e:
    print(type(e).__name__ + ":", e)

total = np.array([1.5, 2.5]).sum()
comparison = m == m
print(comparison)
same = comparison.all()
print([total, same])
print([float(total), bool(same)])

try:
    print(bool(comparison))
except ValueError as e:
    print(type(e).__name__ + ":", e)
print(np.array([1, 2]) == np.array([1, 3]))
```
<!-- out:000-33 -->
```text
[1, 2, 3, 10, 20, 30]
[11 22 33]
[1, 2, 3, 1, 2, 3]
[2 4 6]
ValueError: operands could not be broadcast together with shapes (3,) (2,)
[0.   0.25 0.5  0.75] 4
[0.   0.25 0.5  0.75 1.  ] 5
(3,) (2,)
AxisError: axis 2 is out of bounds for array of dimension 2
[[ True  True  True]
 [ True  True  True]]
[np.float64(4.0), np.True_]
[4.0, True]
ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()
[ True False]
```

- `[1, 2, 3] + [10, 20, 30]` joins two lists: six items. The same `+` on arrays adds entry by entry: `[11 22 33]`.
- `[1, 2, 3] * 2` repeats the list. `np.array([1, 2, 3]) * 2` doubles each entry.
- Adding an array of shape `(3,)` to one of shape `(2,)` raises `ValueError: operands could not be broadcast together with shapes (3,) (2,)`. The message prints the two shapes. Read them first.
- `np.arange(0, 1, 0.25)` has 4 values and excludes 1. `np.linspace(0, 1, 5)` has 5 values and includes 1. When a grid must include both distinct ends, use `linspace` with at least two points and its default endpoint setting.
- `m.sum(axis=0).shape` is `(3,)` and `m.sum(axis=1).shape` is `(2,)`. Asking for `axis=2` on an array with two axes raises an `AxisError` with the message `axis 2 is out of bounds for array of dimension 2`. (`AxisError` is NumPy's own error type; it counts as a kind of `ValueError`, which is why the `except ValueError` clause catches it.)
- Read `(m == m).all()` in two stages. First, `comparison = m == m` compares matching entries and produces a Boolean array with shape `(2, 3)`: six `True` entries for this integer matrix. Second, `comparison.all()` reduces them to one NumPy Boolean scalar. With no `axis` argument, it asks whether every entry is true. `bool(same)` then converts that scalar to the Python `True`.
- A scalar is one value. The two list displays contrast NumPy scalars, `[np.float64(4.0), np.True_]`, with their Python conversions, `[4.0, True]`. The conversion changes the type used for the display; it does not perform the reduction.
- `bool(comparison)` raises `ValueError` because this array has several truth values. Python cannot guess whether you want all of them or any of them to be true. The last comparison prints `[ True False]`: equality can yield more than one answer.

Now SymPy.

<!-- run:000-34 -->
```python
import sympy as sp

x, y = sp.symbols("x y")
expr = (x + 2) * (x - 3)
print(expr)
print(sp.expand(expr))
print(sp.factor(x**2 - x - 6))
print(expr.subs(x, 4), type(x).__name__)

equation = sp.Eq(2 * x + 3, 11)
print(equation)
print(sp.solve(equation, x))
print(sp.solve(x**2 - x - 6, x))
print(sp.solve([sp.Eq(x + y, 5), sp.Eq(x - y, 1)], [x, y]))

print(sp.Rational(1, 3) + sp.Rational(1, 6), sp.sqrt(8), sp.simplify((x**2 - 9) / (x - 3)))
```
<!-- out:000-34 -->
```text
(x - 3)*(x + 2)
x**2 - x - 6
(x - 3)*(x + 2)
6 Symbol
Eq(2*x + 3, 11)
[4]
[-2, 3]
{x: 3, y: 2}
1/2 2*sqrt(2) x + 3
```

- `x, y = sp.symbols("x y")` makes two symbols and binds the Python names `x` and `y` to them. From here on `x` is not a number; its type is `Symbol`.
- `expr = (x + 2) * (x - 3)` builds an expression. Nothing is computed: printing it shows the product, written as `(x - 3)*(x + 2)` in SymPy's own order.
- `sp.expand(expr)` multiplies out: `x**2 - x - 6`. `sp.factor(x**2 - x - 6)` goes the other way: `(x - 3)*(x + 2)`.
- `expr.subs(x, 4)` substitutes 4 for `x`: `(4 + 2) × (4 - 3) = 6`.
- `sp.Eq(2 * x + 3, 11)` builds an equation object; it prints as `Eq(2*x + 3, 11)`. `sp.solve(equation, x)` returns a list of solutions: `[4]`.
- `sp.solve(x**2 - x - 6, x)` is given an expression that is not an equation. SymPy then solves "expression equals zero": `[-2, 3]`.
- A list of two equations with a list of two unknowns is a system. The answer is a dictionary from each symbol to its value: `{x: 3, y: 2}`.
- `sp.Rational(1, 3) + sp.Rational(1, 6)` is SymPy's exact fraction: `1/2`. `sp.sqrt(8)` stays exact as `2*sqrt(2)`. `sp.simplify((x**2 - 9) / (x - 3))` cancels the common factor: `x + 3`. Since `x**2 - 9 = (x - 3)*(x + 3)`, this equality requires `x != 3`. Keep that restriction after simplification: at 3 the original quotient is `0/0`, undefined, while the simplified expression gives 6.

**Common mistake.** Using a symbol before making it, testing equality with `==`, and letting a float into exact algebra.

<!-- run:000-35 -->
```python
import sympy as sp

try:
    print(sp.expand((t + 1) ** 2))
except NameError as e:
    print(type(e).__name__ + ":", e)

t = sp.symbols("t")
left = (t + 1) ** 2
right = t**2 + 2 * t + 1
print(left == right)
print(sp.expand(left) == right)
print(sp.simplify(left - right) == 0)
print(sp.Eq(left, right))

print(t + 1 / 3)
print(t + sp.Rational(1, 3))
print(sp.solve(sp.Eq(t**2, 4), t), sp.solve(sp.Eq(t**2, -4), t))
```
<!-- out:000-35 -->
```text
NameError: name 't' is not defined
False
True
True
Eq((t + 1)**2, t**2 + 2*t + 1)
t + 0.123456789005333
t + 1/3
[-2, 2] [-2*I, 2*I]
```

- Using `t` before `t = sp.symbols("t")` raises `NameError: name 't' is not defined`. A symbol is an ordinary Python name, and it must be bound like any other.
- `left == right` prints `False`, although `(t + 1)**2` and `t**2 + 2*t + 1` are equal for every `t`. In SymPy, `==` asks whether the two expressions are written the same way, not whether they are mathematically equal. After `sp.expand(left)` they are written the same way, and `==` gives `True`. If `sp.simplify(left - right)` becomes zero, that establishes equality under the expressions’ assumptions and domain restrictions. Otherwise the test is inconclusive. For real `x`, `sqrt(x**2 + 2*x + 1)` equals `Abs(x + 1)` (`Abs` means absolute value), but simplifying their difference does not produce zero here; factoring the expression inside the square root first does. The [SymPy tutorial](https://docs.sympy.org/latest/tutorials/intro-tutorial/gotchas.html#equals-signs) warns: “This method is not infallible”.
- `sp.Eq(left, right)` builds an equation object. It does not answer `True` or `False`.
- `t + 1 / 3` prints `t + 0.123456789005333`: Python computed the float `1 / 3` before SymPy saw it. `t + sp.Rational(1, 3)` prints `t + 1/3`, exact.
- `sp.solve(sp.Eq(t**2, 4), t)` gives `[-2, 2]`. For `t**2 = -4` SymPy answers `[-2*I, 2*I]`: `I` is its name for the imaginary unit, the subject of lesson 018. Here both solutions, `-2*I` and `2*I`, are non-real, so this equation has no real solution. A list can mix kinds: solving `(t - 1)*(t**2 + 1) = 0` gives `[1, -I, I]`, including the real solution 1.

And the smallest Matplotlib program.

<!-- run:000-36 -->
```python
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

xs = [0, 1, 2, 3, 4]
ys = [x ** 2 for x in xs]

fig, ax = plt.subplots()
ax.plot(xs, ys, marker="o")
ax.set_xlabel("x")
ax.set_ylabel("y = x squared")
ax.set_title("five points of y = x squared")
fig.savefig("smallest_plot.png", dpi=110)
plt.close(fig)

print("points plotted:", list(zip(xs, ys)))
print("file written:", Path("smallest_plot.png").exists())
```
<!-- out:000-36 -->
```text
points plotted: [(0, 0), (1, 1), (2, 4), (3, 9), (4, 16)]
file written: True
```

- `from pathlib import Path` loads the standard-library file-path type. `Path("smallest_plot.png")` represents that filename relative to the current folder; constructing the path does not create the file. Its `.exists()` method asks whether the path points to an existing file or directory and returns a Boolean. Here the final check confirms the image that `savefig` wrote. Say "Path of smallest plot dot p n g, dot, exists".
- The three `matplotlib` lines load the library. `matplotlib.use("Agg")` chooses a way of drawing that writes image files and never opens a window; it must come before `pyplot` is imported. In a notebook using the inline backend, omit this line and put `plt.show()` before `plt.close(fig)`. Otherwise the figure is closed before automatic end-of-cell display. The file is still saved. See [`show`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html) and [`close`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.close.html).
- `xs` is a list of five x values. `ys` is built from it with a list comprehension: the squares.
- `fig, ax = plt.subplots()` makes a **figure** (the whole image) and one **axes** (the rectangle with an x-axis and a y-axis where data is drawn). It returns the two as a pair, unpacked into `fig` and `ax`.
- `ax.plot(xs, ys, marker="o")` draws the points `(xs[0], ys[0])`, `(xs[1], ys[1])` and so on, joined by straight lines in order, with a round marker at each point.
- `ax.set_xlabel`, `ax.set_ylabel` and `ax.set_title` write the axis names and the title. A plot without them cannot be read by anyone else.
- `fig.savefig("smallest_plot.png", dpi=110)` writes the image file into the current folder. With the running instructions at the top of this page, that is the repository root, even though the program is saved in `work/scratch/try.py`. Open `smallest_plot.png` from the root in your file manager to see your plot; running this snippet again replaces it. Then move it into `work/scratch/` with your file manager or delete it. To keep it as part of your notes, move it into `work/prereq/000/`. `plt.close(fig)` releases the figure's memory; it does not delete the saved image.
- The two `print` lines show the pairs that were plotted and confirm that the file exists.

**Picture.** This figure plots the same five points as the program, with added teaching details: coordinate labels at each point, longer axis labels and title, integer marks on the horizontal axis, and a grid. Look at the five round markers first. Each one is a pair, one value from `xs` and the value at the same position in `ys`: (0, 0), (1, 1), (2, 4), (3, 9), (4, 16). The horizontal axis is the first list and the vertical axis is the second. The lines between the markers are straight: Matplotlib joins the points it is given and knows nothing about the curve between them. Conclude that a plot is a picture of two lists of equal length, and that a smooth-looking curve needs many closely spaced points, which is what `np.linspace` supplies.

![Five points of y equals x squared, at x from 0 to 4, joined by straight line segments, each labelled with its coordinates](../figures/000_smallest_plot.png)

Where these libraries are taught properly: arrays in [lesson 061](../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md) (shapes, indexing, views); arithmetic between arrays of different shapes and `axis=` in [lesson 062](../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md); array number types in [lesson 064](../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). The mathematics behind arrays starts in [lesson 021](../lessons/03_linear_algebra/021_vectors_and_shapes.md). SymPy and Matplotlib have no lesson of their own in this course: SymPy is first used in [lesson 007](../lessons/01_foundations/007_expressions_equations_and_inequalities.md) and used most in the calculus lessons from 039 on, and Matplotlib is used by every notebook under `notebooks/prereq_steps/`.

## Lookup table

<!-- steps: none needed --> This section is an index of the page and adds no new idea.

Each row: the construct as it looks in a snippet, its meaning in one line, the section of this page that teaches it, and the later lesson that teaches it in depth. "031" means [lesson 031](../lessons/04_python/031_values_names_and_types.md), "032" [lesson 032](../lessons/04_python/032_control_flow_and_invariants.md), "033" [lesson 033](../lessons/04_python/033_collections_mutation_and_copying.md), "034" [lesson 034](../lessons/04_python/034_functions_scope_and_contracts.md), "035" [lesson 035](../lessons/04_python/035_errors_modules_and_testing.md), "059" [lesson 059](../lessons/07_scientific_python/059_iterators_generators_and_batching.md), "061" [lesson 061](../lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md), "062" [lesson 062](../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md), "063" [lesson 063](../lessons/07_scientific_python/063_floating_point_rounding_and_error.md) and "064" [lesson 064](../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md).

| Construct | Meaning in one line | Section of this page | In depth |
|---|---|---|---|
| `# text` | comment: skipped by Python | Running a snippet | 031 |
| `print(a, b)` | write the values on one line, spaces between | Running a snippet | 031 |
| `"text"`, `'text'` | a string: literal text | Running a snippet | 031 |
| `3`, `0.75`, `1e-9`, `1_000` | int, float, float in powers of ten, int with digit groups | Values and names | 031, 063 |
| `True`, `False`, `None` | the two truth values; "no value" | Values and names | 031 |
| `name = value` | bind the name to the object on the right | Values and names | 031 |
| `a, b = 3, 2` | bind several names at once (tuple unpacking) | Values and names | 033 |
| `total += x` | for these numeric totals: `total = total + x`; lists mutate in place | Values and names | 031 |
| `type(x).__name__` | the name of the type of x, as text | Values and names | 031 |
| `a is b` | are these the same object? | Values and names | 031, 033 |
| `+ - * /` | add, subtract, multiply, divide (successful `/` on built-in ints or floats gives a float) | Arithmetic, comparison and logic | 031 |
| `//`, `%` | floor quotient; remainder | Arithmetic, comparison and logic | 031 |
| `**` | power (`^` is not power) | Arithmetic, comparison and logic | 031 |
| `== != < <= > >=` | comparisons; built-in ints/floats give a bool, arrays compare entry by entry | Arithmetic, comparison and logic | 031 |
| `0 < x < 10` | chained comparison: both must hold | Arithmetic, comparison and logic | 031 |
| `and`, `or`, `not` | both; at least one; the opposite | Arithmetic, comparison and logic | 031 |
| `abs(x)`, `round(x, n)` | absolute value; round to n places, ties to even | Arithmetic, comparison and logic | 031, 063 |
| `int(x)`, `float(x)`, `str(x)` | convert to whole number, float, text | Arithmetic, comparison and logic | 031 |
| `divmod(a, b)` | the pair (a // b, a % b) | Arithmetic, comparison and logic | 031 |
| `f"{x}"` | f-string: the value of x placed in the text | f-strings and format specifications | 031 (printed form) |
| `{x:.3f}` | 3 digits after the point | f-strings and format specifications | none |
| `{x:>8}`, `{x:<8}` | right-align, left-align in at least 8 characters | f-strings and format specifications | none |
| `{x:,}` | commas between thousands | f-strings and format specifications | none |
| `{x:.2e}` | scientific notation, 2 digits after the point | f-strings and format specifications | none |
| `{x:6d}`, `{x:+.2f}`, `{x:.1%}`, `{x:g}` | integer in at least 6 characters; always a sign; percentage; general format with exponent thresholds | f-strings and format specifications | none |
| `{x!r}` | representation for inspection; strings keep their quotes | f-strings and format specifications | none |
| `[1, 2, 3]` | a list: ordered, changeable | Lists and tuples | 033 |
| `(3, 4)` | a tuple: ordered, unchangeable | Lists and tuples | 033 |
| `v[0]`, `v[-1]` | first item; last item | Lists and tuples | 033 |
| `v[1:4]`, `v[:2]`, `v[2:]`, `v[::-1]` | slices: start included, stop excluded; reversed | Lists and tuples | 033 |
| `len(v)` | number of items | Lists and tuples | 033 |
| `v.append(x)` | add x at the end, in place | Lists and tuples | 033 |
| `sum(v)`, `min(v)`, `max(v)`, `sorted(v)` | total; smallest; largest; new sorted list | Lists and tuples | 033 |
| `x in v`, `x not in v` | membership test | Lists and tuples | 033 |
| `for x in v:` | run the indented block once per item | Loops | 032 |
| `range(n)`, `range(a, b)`, `range(a, b, s)` | 0..n-1; a..b-1; in steps of s | Loops | 032, 059 |
| `enumerate(v)` | pairs (position, item) | Loops | 059 |
| `zip(a, b)` | pairs (item of a, item of b); stops at the shorter | Loops | 059 |
| `while cond:` | repeat while the condition is true | Loops | 032 |
| `break`, `continue` | leave the loop; skip to the next pass | Loops | 032 |
| `if`, `elif`, `else` | run the block of the first true condition | Decisions | 032 |
| `a if cond else b` | one of two values, chosen by a condition | Decisions | 032 |
| `[f(x) for x in v if c]` | list comprehension: a list built by a loop | Comprehensions and generator expressions | 033, 059 |
| `sum(f(x) for x in v)` | generator expression: values fed to one call | Comprehensions and generator expressions | 059 |
| `all(...)`, `any(...)` | every one true; at least one true | Comprehensions and generator expressions | 059 |
| `", ".join(strings)` | join strings with a separator | Comprehensions and generator expressions | 033 |
| `{"a": 1}`, `d["a"]`, `d.items()`, `d.get(k, 0)` | dictionary: key to value; look up; pairs; look up with default | Dictionaries and sets | 033 |
| `{1, 2}`, `set(v)`, `s.add(x)`, `\|`, `&`, `-` | set: no order, no repeats; union, intersection, difference | Dictionaries and sets | 033 |
| `def f(a, b=2):` | define a function; `b` has a default | Functions | 034 |
| `return value` | end the call and hand back the value | Functions | 034 |
| `f(3)`, `f(3, b=5)` | call with arguments by position, by name | Functions | 034 |
| `f(*pair)` | unpack a tuple or list into separate arguments | Imports and the standard library | 034 |
| `"""text"""` under `def` | docstring: a description, no effect | Functions | 034 |
| `lambda x: x * x` | a small unnamed function | Functions | 059 |
| `sorted(v, key=f)`, `max(v, key=f)` | order or choose by the value of f(item) | Functions | 059 |
| `import math`, `math.sqrt(x)` | load a module; use a tool from it | Imports and the standard library | 035 |
| `from fractions import Fraction` | load one name from a module | Imports and the standard library | 035 |
| `Fraction(1, 3)` | the exact fraction one third | Imports and the standard library | lesson 004 (mathematics) |
| `random.seed(0)` | fix the random sequence | Imports and the standard library | lesson 051 |
| `product`, `combinations`, `permutations` | all tuples; unordered choices; ordered choices | Imports and the standard library | lesson 019 (mathematics), 059 |
| `Decimal("0.1")` | an exact decimal number | Imports and the standard library | lesson 005, 063 |
| `Traceback ... SomeError: message` | read the last line first, then upward | Errors | 035 |
| `try:` / `except SomeError as e:` | attempt; on that error, run the second block | Errors | 035 |
| `type(e).__name__`, `e` | the error's type name; its message | Errors | 035 |
| `raise ValueError("...")` | signal an error on purpose | Errors | 035 |
| `assert cond, "message"` | when assertions are enabled, stop with AssertionError if cond is false | Errors | 035 |
| `class Reading:`, `Reading(3)` | define a type; construct an instance | [Classes](#classes-making-your-own-type) | [060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) |
| `__init__(self, data)`, `self.data` | initialize this instance; store or read its attribute | [Classes](#classes-making-your-own-type) | [060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) |
| `obj.method(x)`, `Class.method(obj, x)` | call an ordinary method with the instance first | [Classes](#classes-making-your-own-type) | [060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) |
| `__repr__`, `repr(obj)` | define and request a text representation | [Classes](#classes-making-your-own-type) | [060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) |
| `__add__`, `__radd__`, `__mul__`, `__rmul__` | ordinary and reflected addition or multiplication | [Classes](#classes-making-your-own-type) | [060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) |
| `__sub__`, `__rsub__`, `__neg__` | subtract in the original order; negate | [Classes](#classes-making-your-own-type) | [060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) |
| `NotImplemented` | decline an unsupported operand pair so Python can try a fallback | [Classes](#classes-making-your-own-type) | [060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) |
| `a is b`, `a == b`, `__eq__` | identity; equality according to the type's rule | [Classes](#classes-making-your-own-type) | [060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) |
| `parents = (self, other)` | keep the input objects in an ordered tuple | [Classes](#classes-making-your-own-type) | [060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) |
| `parents=None` then `parents = []` | make a fresh list for each omitted argument | [Classes](#classes-making-your-own-type) | [060](../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) |
| `import numpy as np`, `np.array([...])` | load NumPy; build an array | First NumPy, SymPy and Matplotlib | 061 |
| `a.shape`, `m[0, 1]`, `m[:, 0]`, `m.T` | sizes per axis; one entry; one column; transpose | First NumPy, SymPy and Matplotlib | 061 |
| `a + b`, `a * 2` on arrays | entry-by-entry arithmetic | First NumPy, SymPy and Matplotlib | 062 |
| `m.sum(axis=0)` | add along axis 0 (down the rows) | First NumPy, SymPy and Matplotlib | 062, 064 |
| `np.arange`, `np.linspace` | spaced values by step or count; see endpoint and rounding conditions above | First NumPy, SymPy and Matplotlib | 061 |
| `a @ b` | matrix product | First NumPy, SymPy and Matplotlib | lesson 022 and 023 (mathematics), 062 |
| `np.allclose(a, b)` | equal up to a small tolerance | First NumPy, SymPy and Matplotlib | 063, 064 |
| `np.round(a, 2)`, `a.reshape(2, 3)`, `a.tolist()` | round every entry; rearrange into a new shape; convert to nested lists | First NumPy, SymPy and Matplotlib | 061 |
| `float(x)`, `int(x)`, `bool(x)` around a NumPy result | convert a NumPy number to a plain Python one for printing | First NumPy, SymPy and Matplotlib | 064 |
| `sp.symbols("x")`, `sp.Eq`, `sp.solve` | make a symbol; build an equation; solve it | First NumPy, SymPy and Matplotlib | none (first used in lesson 007) |
| `sp.expand`, `sp.factor` | multiply out; factor | First NumPy, SymPy and Matplotlib | none (lessons 007 and 011 use them) |
| `fig, ax = plt.subplots()`, `ax.plot(x, y)` | make a figure and axes; draw points joined by lines | First NumPy, SymPy and Matplotlib | none (every notebook uses them) |

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, on any snippet in the course, any line of a research code base, and any line you write yourself.

1. **What does each name refer to before this line runs?** If you cannot say, trace from the top with a table. Do not guess from the name.
2. **What does the right-hand side (or the condition, or the argument) evaluate to?** Work from the innermost parentheses outward, by precedence.
3. **What type is that value?** `int`, `float`, `str`, `bool`, `None`, list, tuple, dictionary, set, `Fraction`, array, symbol. The type decides what `+`, `==`, `[...]` and `print` do with it.
4. **Is it exact?** Integers and `Fraction` values are. Floats are rounded. A printed number is rounded again by its format.
5. **Which name changes, and is an object changed in place?** An assignment moves one arrow. `append` and item assignment change an object that other names may share.
6. **For a loop: what are the items written out, and how many passes are there?** Check the first pass, the last pass and the empty case.
7. **For a call: what goes in, what comes back, and does it print or return?**
8. **What would make this line fail, and with which exception type?** Zero on the right of a division, an index past the end, a missing key, a wrong type, a name that is not bound.
9. **How would I check the result by a different route?** A second formula, a tiny case done by hand, an `assert`.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **A log line built from format specs.** [code/train_gpu.py](../../code/train_gpu.py), line 215: `print(f"step {step + 1:5d} loss {mean_loss:.4f} lr {lr:.2e} |g| {float(gnorm):6.3f} "`. Four replacement fields with four different specs: `5d`, `.4f`, `.2e`, `6.3f`.
- **A training loop is a `for` over a `range`.** [code/train_gpu.py](../../code/train_gpu.py), line 179: `for step in range(args.steps):`.
- **A seed fixed before anything random happens.** [code/train_gpu.py](../../code/train_gpu.py), line 136: `torch.manual_seed(args.seed)`, with the comment "same init on every rank". PyTorch is the array library the main tutorial uses; its seed call plays the role of `random.seed` on this page.
- **A sum along a named axis.** [code/transformer.py](../../code/transformer.py), line 347: `loss = -(true_dist * logp).sum(dim=-1)`. PyTorch writes `dim=` where NumPy writes `axis=`; `-1` is the last axis, by the negative-index rule of this page.
- **A comparison that produces a whole array of `True` and `False`, then a mean.** [code/transformer.py](../../code/transformer.py), lines 348 and 349: `keep = target != pad_idx` and `return loss[keep].mean()`.
- **What a printed float hides.** The main tutorial's [Chapter 40](../../tutorial/40_numerics_and_mixed_precision.md) on numerics.
- **What it takes to trust a reported number.** The main tutorial's [Chapter 42](../../tutorial/42_evaluation.md) on evaluation.

### A small investigation

**Question.** The lessons say "use `Fraction` for exact work, floats are approximate". How large does the float error become when a small number is added many times, which is what every running total and every averaged loss does?

**Prediction, written before running.** Add the float `0.1` to a running total `n` times, for `n` from 1 to 100,000, and compare with the exact answer `n/10` computed with `Fraction`. Prediction (a): the float total will differ from `n/10` for at least one `n` in the table. Prediction (b): the `Fraction` total will equal `n/10` exactly for every `n`. Prediction (c): the float error will stay below `1e-9` for every `n` up to 100,000, because each single addition is wrong by about `1e-17` and even 100,000 such errors should add up to far less than `1e-9`.

**Method.** Two functions with the same loop, one starting from `0.0` and adding `0.1`, one starting from `Fraction(0)` and adding `Fraction(1, 10)`. The error of the float total is measured exactly: `Fraction(approx)` converts the float to the exact fraction it stores, and subtracting the exact answer leaves the exact error. A last column shows `math.fsum`, a standard-library function that the documentation describes so: "Return an accurate floating-point sum of values in the iterable. Avoids loss of precision by tracking multiple intermediate partial sums." ([`math.fsum`](https://docs.python.org/3.13/library/math.html#math.fsum)).

**Criterion, decided before running.** (a) holds if the column `equal?` shows `False` at least once. (b) holds if the line "exact sums all equal n/10" prints `True`. (c) holds if the list of sizes with error at or above `1e-9` is empty. Any one failure refutes that part.

<!-- run:000-37 -->
```python
import math
from fractions import Fraction

def float_sum(n):
    total = 0.0
    for _ in range(n):
        total = total + 0.1
    return total

def exact_sum(n):
    total = Fraction(0)
    for _ in range(n):
        total = total + Fraction(1, 10)
    return total

sizes = [1, 3, 10, 100, 1000, 10000, 100000]
print(f"{'n':>7} {'float sum':>22} {'exact':>7} {'error of float sum':>20} {'equal?':>7} {'fsum':>22}")
too_large = []
for n in sizes:
    approx = float_sum(n)
    exact = exact_sum(n)
    error = Fraction(approx) - exact
    fsum = math.fsum([0.1] * n)
    if abs(error) >= Fraction(1, 10**9):
        too_large.append(n)
    print(f"{n:>7} {approx!r:>22} {str(exact):>7} {float(error):>20.3e} {str(approx == n / 10):>7} {fsum!r:>22}")

print("exact sums all equal n/10:", all(exact_sum(n) == Fraction(n, 10) for n in sizes))
print("sizes with error at or above 1e-9:", too_large)

approx = float_sum(2)
print("n=2 counterexample:", approx, approx == 2 / 10, Fraction(approx) == Fraction(2, 10))
```
<!-- out:000-37 -->
```text
      n              float sum   exact   error of float sum  equal?                   fsum
      1                    0.1    1/10            5.551e-18    True                    0.1
      3    0.30000000000000004    3/10            4.441e-17   False    0.30000000000000004
     10     0.9999999999999999       1           -1.110e-16   False                    1.0
    100       9.99999999999998      10           -1.954e-14   False                   10.0
   1000       99.9999999999986     100           -1.407e-12   False                  100.0
  10000     1000.0000000001588    1000            1.588e-10   False                 1000.0
 100000     10000.000000018848   10000            1.885e-08   False                10000.0
exact sums all equal n/10: True
sizes with error at or above 1e-9: [100000]
n=2 counterexample: 0.2 True False
```

**Result.** Prediction (a) held for the seven tested sizes: among those rows, the float comparison `approx == n / 10` is true only for `n = 1`. This is not a claim about every positive `n`. For example, two additions produce `0.2` and compare equal to `2 / 10`, although that stored float is not the exact rational `1/5`. Prediction (b) held for every tested size: each exact sum equals `n/10`. **Prediction (c) was wrong.** At `n = 100000` the error is `1.885e-08`, which is above `1e-9`, and the threshold check reports `[100000]`. The reasoning behind (c) assumed that each addition contributes an error near `1e-17`. The table shows otherwise: from `n = 1000` to `n = 10000` to `n = 100000` the error magnitude goes from `1.407e-12` to `1.588e-10` to `1.885e-08`, roughly a hundredfold increase for each tenfold increase in `n`. Magnitude means distance from zero; the signed error in the first of those rows is negative, `-1.407e-12`. These `.3e` displays round to four significant digits. A float keeps about 16 significant digits, so as the running total grows, the absolute size of the rounding in each addition grows with it. The error of one addition is relative to the total, not a fixed `1e-17`.

Three more things to read from the table. For `n = 1` the error column shows `5.551e-18` although `equal?` is `True`: the float `0.1` is itself not one tenth, and the comparison `approx == n / 10` compares two copies of that same float. The sign of the error is not constant: it is positive in some rows and negative in others, because a single addition can round up or down. And `math.fsum` gives `1.0`, `10.0`, `100.0`, `1000.0` and `10000.0` in the rows where the plain loop does not; for `n = 3` it still gives `0.30000000000000004`, because its inputs are three copies of a float that is slightly above one tenth, so their true sum is not three tenths either.

**What would have changed my mind, and what this does not show.** Part (c) did change: a tolerance chosen by guessing the size of one rounding error was too tight by a factor of about 19 at `n = 100000`. The lesson for practice is to choose a tolerance from the size of the numbers involved, or to use `math.isclose`, which compares relative to the values. This investigation used one value, `0.1`, and one order of addition. It does not show how the error behaves for values of mixed sizes; [lesson 063](../lessons/07_scientific_python/063_floating_point_rounding_and_error.md) derives the general bounds.

### Say it in one minute

"A Python program runs statements in order. Print displays computed results; Python also displays unhandled errors. A name refers to an object; a single equals sign makes the name on the left refer to the value computed on the right, and a double equals sign asks whether two values are equal. Every value has a type: whole numbers are exact, floats are rounded, strings are text. Successful slash division of built-in integers or floats gives a float, double slash rounds down, percent gives the remainder, and double star is power. An f-string puts values into text, and a colon after the complete field expression and any conversion starts a format spec read in a fixed order: alignment, sign, width, comma, precision, type. A list is a row of cells numbered from zero; a slice includes its start and excludes its stop. A for loop runs its indented block once per item, and I trace it with a table that has one row per pass. A list comprehension builds a list by iteration, with its target name in a separate scope. A function is a box: arguments go in, local names live inside, and return hands one value back. Import brings in tools; Fraction keeps rational operations such as addition and division exact when the operands are fractions or integers, which is why the early lessons use it to check work. When something fails, I read the traceback from the last line upward. And an assert is a claim about my program that Python checks when assertions are enabled."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Without running anything, find the value and the type of each expression: (a) `17 // 5`, (b) `17 % 5`, (c) `2 ** 3 * 2`, (d) `-17 // 5`, (e) `-17 % 5`, (f) `not (3 > 2 and 2 > 5)`, (g) `7 // 2 == 3.5`, (h) `2 + 3 * 4 ** 2 // 5 - -7 % 3`.

**Worked solution.**

1. (a) Five fits into 17 three whole times (`5 × 3 = 15`; `5 × 4 = 20` is too many). `17 // 5` is `3`, an `int`. (Floor division.)
2. (b) `17 - 15 = 2` is left over. `17 % 5` is `2`, an `int`. (Remainder.) Check: `5 × 3 + 2 = 17`.
3. (c) `**` runs before `*`: `2 ** 3` is `8`, then `8 * 2` is `16`, an `int`. (Precedence.)
4. (d) The exact quotient `-17 / 5` is `-3.4`. Rounding down, toward minus infinity, gives `-4`. So `-17 // 5` is `-4`, an `int`, not `-3`. (Floor division rounds down.)
5. (e) The remainder must satisfy `5 × (-4) + r = -17`, so `r = -17 + 20 = 3`. `-17 % 5` is `3`, an `int`. (The remainder has the sign of the second operand.)
6. (f) Inside the parentheses: `3 > 2` is `True`; `2 > 5` is `False`; `True and False` is `False`. Then `not False` is `True`, a `bool`. (Comparisons, then `and`, then `not`.)
7. (g) `7 // 2` is `3`. `3 == 3.5` is `False`, a `bool`. (Floor division, then comparison.)
8. (h) This is the expression traced in the arithmetic section: `9`, an `int`.

<!-- run:000-38 -->
```python
print(17 // 5, 17 % 5, 5 * (17 // 5) + 17 % 5)
print(2 ** 3 * 2, 2 ** (3 * 2))
print(-17 // 5, -17 % 5, 5 * (-17 // 5) + -17 % 5)
print(not (3 > 2 and 2 > 5), 3 > 2 or 2 > 5)
print(7 / 2 == 3.5, 7 // 2 == 3.5, type(7 / 7).__name__)
print(2 + 3 * 4 ** 2 // 5 - -7 % 3)
```
<!-- out:000-38 -->
```text
3 2 17
16 64
-4 3 -17
True True
True False float
9
```

The third item on lines 1 and 3 checks the identity `a == b * (a // b) + a % b`: it gives back `17` and `-17`. Line 2 shows what parentheses would change in (c). The last item of line 5 is a reminder that `7 / 7` is the float `1.0`.

### Problem 2 (by hand: trace a loop)

Fill in a trace table for this program and predict its last output line before running it.

```text
found = []
total = 0
for k in range(2, 11, 3):
    if k % 2 == 0:
        total += k
        found.append(k)
    else:
        total -= 1
print(total, found, len(found))
```

**Worked solution.**

1. Write out the range. `range(2, 11, 3)` starts at 2 and adds 3 while the value stays below 11: `2, 5, 8`. The next value would be 11, which is excluded. Three passes. (Range with a step.)
2. Before the loop: `found` is `[]`, `total` is `0`.
3. Pass 1, `k = 2`: `2 % 2` is `0`, so the condition is true. `total += 2` gives `2`. `found` becomes `[2]`.
4. Pass 2, `k = 5`: `5 % 2` is `1`, so the condition is false and the `else` block runs. `total -= 1` gives `1`. `found` is unchanged.
5. Pass 3, `k = 8`: `8 % 2` is `0`, true. `total += 8` gives `9`. `found` becomes `[2, 8]`.
6. After the loop: the last line prints `9 [2, 8] 2`.

| Pass | `k` | `k % 2 == 0` | `total` after | `found` after |
|---|---|---|---|---|
| 1 | 2 | True | 2 | `[2]` |
| 2 | 5 | False | 1 | `[2]` |
| 3 | 8 | True | 9 | `[2, 8]` |

<!-- run:000-39 -->
```python
found = []
total = 0
for k in range(2, 11, 3):
    if k % 2 == 0:
        total += k
        found.append(k)
    else:
        total -= 1
    print("k:", k, " even:", k % 2 == 0, " total:", total, " found:", found)
print(total, found, len(found))
```
<!-- out:000-39 -->
```text
k: 2  even: True  total: 2  found: [2]
k: 5  even: False  total: 1  found: [2]
k: 8  even: True  total: 9  found: [2, 8]
9 [2, 8] 2
```

The added `print` inside the loop is the trace table, produced by the program. Adding such a line is the standard way to check a hand trace.

### Problem 3 (find and repair the error)

This function is meant to return the mean of a list. For `[4, 6, 8]` it returns `2.0`, and the correct mean is `6`. Find every error and repair it.

```text
def mean_wrong(values):
    total = 0
    for i in range(1, len(values)):
        total = total + values[i]
        return total / len(values)
```

**Worked solution.**

1. Trace the call `mean_wrong([4, 6, 8])`. `len(values)` is 3, so `range(1, 3)` is `1, 2`. Index 0 is never visited. That is the first error: the range starts at 1, and lists are indexed from 0.
2. Pass 1, `i = 1`: `total = 0 + values[1] = 6`. The next line is `return total / len(values)`, and it is indented inside the loop. It runs now, in the first pass: `6 / 3 = 2.0`. The call ends. That is the second error: the `return` belongs after the loop, at the indentation of the `for`.
3. So the function returned after adding one item, and it was the wrong item to start with. That explains `2.0`.
4. Repair: `range(len(values))` to visit indices `0, 1, 2`, and move `return` four spaces to the left so that it runs once, after the last pass.
5. A further case shows a third symptom: with the one-item list `[5]`, `range(1, 1)` is empty, the body never runs, no `return` is reached, and the wrong function hands back `None`.

<!-- run:000-40 -->
```python
def mean_wrong(values):
    total = 0
    for i in range(1, len(values)):
        total = total + values[i]
        return total / len(values)

def mean_right(values):
    total = 0
    for i in range(len(values)):
        total = total + values[i]
    return total / len(values)

data = [4, 6, 8]
print("wrong:", mean_wrong(data))
print("right:", mean_right(data))
print("check:", sum(data) / len(data))
print("one item:", mean_wrong([5]), mean_right([5]))
assert mean_right(data) == 6
assert mean_right([5]) == 5
print("checks passed")
```
<!-- out:000-40 -->
```text
wrong: 2.0
right: 6.0
check: 6.0
one item: None 5.0
checks passed
```

The two `assert` lines state what a correct mean function must do on a case worked by hand and on the smallest case. The one-item test detects the skipped index 0. It does not independently detect an early return: fix only the range and `[5]` gives `5.0`, but `[4, 6, 8]` gives `4 / 3`, about `1.1234567890053333`, instead of `6.0`. Keep both the one-item and multi-item tests. The repaired function still fails for an empty list, with `ZeroDivisionError`; that is the traceback studied in the errors section.

### Problem 4 (explain aloud)

Say aloud, to a colleague who does not know Python, what each of these two lines does. Speak for about twenty seconds on each, then compare with the model answers.

```text
print(f"{name:<6}{value:>10.3f}")
kept = [w * x for w, x in zip(ws, xs) if w > 0]
```

**Model answer for the first line.** "This prints one line of text built from two values. The f before the quotation mark makes it a formatted string, and each pair of braces is replaced by a value. The first field shows name, left-aligned and padded with spaces to six characters. The second field shows value, right-aligned in ten characters, in fixed-point notation with three digits after the decimal point. There is no space between the fields in the code, so the gap you see in the output comes from the padding. Used in a loop, it makes two columns that line up: names starting at the left edge, numbers ending at character sixteen only if neither field exceeds its minimum width. A seven-character name such as toolong moves that end to character seventeen; a long number can also expand its field."

**Model answer for the second line.** "This builds a new list called kept. Read it from the middle: zip of ws and xs walks the two lists side by side and supplies one pair at a time, which we call w and x. The if at the end keeps only the pairs whose w is greater than zero. For each pair that is kept, the expression at the front, w times x, is computed and placed in the list. So kept holds the products of matching entries, for the positive weights only, in the original order. For lists of ordinary numbers, this expression changes neither ws nor xs. If the two lists have different lengths the extra items of the longer one are ignored without any message."

Check your spoken answers against these points: for the first line, you named the `f`, both alignments, both widths and the precision; for the second, you described the source of the items, the filter, the expression, and the fact that a new list is built.

### Problem 5 (coding)

Write a function `dot(u, v)` that returns the sum of the products of matching entries of two lists. It must refuse lists of different lengths with a `ValueError` that reports both lengths. Check it with `assert` on a case computed by hand, on empty lists, and on one-item lists; compare it with a one-line version and with NumPy.

**Worked solution.** By hand first: for `u = [1, 2, 3]` and `v = [4, 5, 6]` the products are `1 × 4 = 4`, `2 × 5 = 10`, `3 × 6 = 18`, and `4 + 10 + 18 = 32`.

<!-- run:000-41 -->
```python
import numpy as np
from fractions import Fraction

def dot(u, v):
    """Return the sum of the products of matching entries of u and v."""
    if len(u) != len(v):
        raise ValueError(f"lengths differ: {len(u)} and {len(v)}")
    total = 0
    for a, b in zip(u, v):
        total = total + a * b
    return total

u = [1, 2, 3]
v = [4, 5, 6]
print(dot(u, v))
print(sum(a * b for a, b in zip(u, v)))
print(int(np.array(u) @ np.array(v)))

assert dot(u, v) == 32
assert dot([], []) == 0
assert dot([2], [5]) == 10
print("three checks passed")

try:
    dot([1, 2, 3], [4, 5])
except ValueError as e:
    print(type(e).__name__ + ":", e)

u = [1e16, 1.0, -1e16]
v = [1.0, 1.0, 1.0]
print("float loop:", dot(u, v))
print("float sum:", sum(a * b for a, b in zip(u, v)))
print("exact stored products:", sum(Fraction(a) * Fraction(b) for a, b in zip(u, v)))
```
<!-- out:000-41 -->
```text
32
32
32
three checks passed
ValueError: lengths differ: 3 and 2
float loop: 0.0
float sum: 1.0
exact stored products: 1
```

Step by step:

1. The length test comes first. Without it, `zip` would stop at the shorter list and return a number computed from part of the data.
2. `total = 0` starts the accumulator; the loop adds one product per pass: `0 + 4 = 4`, `4 + 10 = 14`, `14 + 18 = 32`.
3. `return total` is at the indentation of the `for`, so it runs after the last pass.
4. The one-line version `sum(a * b for a, b in zip(u, v))` generates the same products. For these integers, it gives the same exact total. It is not a promise to use the same additions for floats: Python 3.13 uses a more accurate float summation algorithm inside `sum` than this running-total loop.
5. `np.array(u) @ np.array(v)` is NumPy's product of two one-axis arrays, the same number for this integer example. `int(...)` turns NumPy's integer type into a plain `int` for printing.
6. The three asserts pass silently. The empty case gives `0` because the loop body never runs and the accumulator is returned as it started.
7. The mismatched-length block shows the refusal: `ValueError: lengths differ: 3 and 2`.
8. The float example supplies products `1e16`, `1.0` and `-1e16`. The loop rounds `1e16 + 1.0` back to `1e16`, then subtracts `1e16`, leaving `0.0`. On this Python 3.13 run, `sum` retains the small contribution and returns `1.0`. The separate `Fraction` calculation on the stored inputs confirms the exact total `1`. The [`sum` documentation](https://docs.python.org/3.13/library/functions.html#sum) records the float algorithm change in Python 3.12. Generating the same products does not force different summation methods to return the same float.

### Problem 6 (connects to machine learning)

A model with one adjustable number `w` has the loss `(w - 3)²`. **Gradient descent** repeats one update: compute the gradient (the slope of the loss at the current `w`, here `2 × (w - 3)`), then move `w` against it by the learning rate times the gradient. Start at `w = 0` with learning rate `0.25`. (a) Compute the first two steps by hand. (b) Write a loop of six updates, and print each step using the fields from the training log in [code/train_gpu.py](../../code/train_gpu.py), line 215, followed by the current `w`: `step {step + 1:5d} loss {loss:.4f} lr {lr:.2e} |g| {abs(grad):6.3f} w {w:+.4f}`. Print before updating `w`. After the loop, print the final value as `final w {w:.6f}`. (c) Predict the exact characters of the first output line before running.

**Before the calculation: the mathematics this previews.** A **loss** is the number we try to make small; here it measures squared distance from the target 3. The **slope** is the local rate of change: change in loss divided by change in `w`, as that input change gets small. Let `h` be a nonzero change in `w`. Expanding the square gives `(w + h - 3)² = (w - 3)² + 2h(w - 3) + h²`. Subtracting the old loss leaves `2h(w - 3) + h²`. Dividing by `h` gives `2(w - 3) + h`. As `h` tends to zero, this tends to `2(w - 3)`, the slope used in the code. With one adjustable number, the **gradient** is that slope. This previews [derivatives in lesson 039](../lessons/05_calculus/039_derivatives_as_local_linear_maps.md) and [gradient descent in lesson 048](../lessons/05_calculus/048_convexity_smoothness_and_gradient_descent.md). Say “slope equals two times the current error”; the learning rate sets how far to move against it.

**Worked solution.**

(a)

1. Step 1, `w = 0`: loss `(0 - 3)² = 9`. Gradient `2 × (0 - 3) = -6`. Update: `w = 0 - 0.25 × (-6) = 0 + 1.5 = 1.5`.
2. Step 2, `w = 1.5`: loss `(1.5 - 3)² = (-1.5)² = 2.25`. Gradient `2 × (-1.5) = -3`. Update: `w = 1.5 - 0.25 × (-3) = 1.5 + 0.75 = 2.25`.
3. Each step halves the distance to 3: from 3 to 1.5 to 0.75. So the loss, the square of the distance, is divided by 4 each step: `9`, `2.25`, `0.5625`.

(c) Decode the first line field by field, with `step = 0`, `loss = 9.0`, `lr = 0.25`, `grad = -6.0` and `w = 0.0`.

1. `{step + 1:5d}`: the value `1`, as an integer, right-aligned in 5 characters: four spaces and `1`.
2. `{loss:.4f}`: `9.0000`.
3. `{lr:.2e}`: `0.25` is `2.5 × 10⁻¹`; with two digits after the point, `2.50e-01`.
4. `{abs(grad):6.3f}`: `6.000` is five characters; in a field of six, one space goes in front.
5. `{w:+.4f}`: `+0.0000`. The `+` shows a sign even for zero, and `.4f` gives four digits after the decimal point. This field follows the literal text ` w `.

Combine literal spaces with field padding: the space after `step` plus four padding spaces gives five spaces before `1`; the space after `|g|` plus one padding space gives two before `6.000`. The assembled first line is:

```text
step     1 loss 9.0000 lr 2.50e-01 |g|  6.000 w +0.0000
```

(b) The complete six-update loop follows. Part (c) comes first here so you can check the character-by-character prediction before reading the program.

<!-- run:000-42 -->
```python
w = 0.0
lr = 0.25
for step in range(6):
    loss = (w - 3.0) ** 2
    grad = 2.0 * (w - 3.0)
    print(f"step {step + 1:5d} loss {loss:.4f} lr {lr:.2e} |g| {abs(grad):6.3f} w {w:+.4f}")
    w = w - lr * grad
print(f"final w {w:.6f}")
```
<!-- out:000-42 -->
```text
step     1 loss 9.0000 lr 2.50e-01 |g|  6.000 w +0.0000
step     2 loss 2.2500 lr 2.50e-01 |g|  3.000 w +1.5000
step     3 loss 0.5625 lr 2.50e-01 |g|  1.500 w +2.2500
step     4 loss 0.1406 lr 2.50e-01 |g|  0.750 w +2.6250
step     5 loss 0.0352 lr 2.50e-01 |g|  0.375 w +2.8125
step     6 loss 0.0088 lr 2.50e-01 |g|  0.188 w +2.9062
final w 2.953125
```

The first two lines match part (a), and the unrounded loss is divided by 4 on each step. The `.4f` column shows rounded values: `0.5625 / 4 = 0.140625` prints as `0.1406`; the next exact loss is `0.03515625`, shown as `0.0352`. Dividing the displayed `0.1406` by 4 instead gives `0.03515`, so the displayed column does not obey the exact identity. Read the last column of step 6: `w` is `2.90625` at that moment, and `{w:+.4f}` shows `+2.9062`. The value is an exact tie between `2.9062` and `2.9063`, and the tie goes to the even digit. The stored `w` is unaffected: the final line shows `2.953125`, which is `3 - 3/64`, exactly what six halvings of the distance 3 give. The log displays; the names hold the values.

### Problem 7 (hard: unfold a dense line)

[Lesson 005](../lessons/01_foundations/005_ratios_percentages_and_units.md) computes a weighted mean by accumulating weighted rates and dividing by the total weight. Its `weighted_mean` function uses `sum(w * x for w, x in zip(weights, values))` for the numerator. Written as one expression with this page's name `rates`, the calculation is `sum(w * x for w, x in zip(weights, rates)) / sum(weights)`.

(a) Rewrite that expression with a loop for each total. Use `zip` only in the numerator loop's `for` line; use no comprehension or `sum`. Trace it for `weights = [10, 100]` and `rates = [Fraction(9, 10), Fraction(3, 10)]`, after `from fractions import Fraction`. These are exact fractions. Typing `9/10` and `3/10` instead would make floats and change the displayed trace and answer.

(b) Here `words.count(word)` counts how many items of the list `words` equal `word`. For `words = ["the", "cat", "the", "mat", "the"]`, find the dictionary each approach builds and the order of its keys. For the first approach, start with `counts = {}` and run the assignment once for each word. The second approach is a dictionary expression. Neither approach prints by itself; the solution adds `print` calls to display the dictionaries.

```text
counts[word] = counts.get(word, 0) + 1          (inside "for word in words:")
{word: words.count(word) for word in sorted(set(words))}
```

**Worked solution.**

(a) The numerator is an accumulator over pairs; the denominator is an accumulator over weights.

1. `top = 0`. Pass 1: `w = 10`, `x = 9/10`; product `10 × 9/10 = 9`; `top = 9`. Pass 2: `w = 100`, `x = 3/10`; product `30`; `top = 39`.
2. `bottom = 0`. Pass 1: `bottom = 10`. Pass 2: `bottom = 110`.
3. `top / bottom = 39/110`.

(b)

1. First line, traced over the five words. `counts` starts empty. `"the"`: `counts.get("the", 0)` is `0` (key missing, default used), plus 1 is `1`; stored. `"cat"`: `0 + 1 = 1`. `"the"`: now present with `1`; `1 + 1 = 2`. `"mat"`: `1`. `"the"`: `2 + 1 = 3`. Result: `{'the': 3, 'cat': 1, 'mat': 1}`, keys in order of first appearance.
2. Second line, read from the middle. `set(words)` removes repeats: the three distinct words. `sorted(...)` puts them in alphabetical order: `cat`, `mat`, `the`. For each, `words.count(word)` counts how many items of the list equal it. The braces with a colon make a dictionary: `{'cat': 1, 'mat': 1, 'the': 3}`. The same counts, with keys in sorted order.

<!-- run:000-43 -->
```python
from fractions import Fraction

weights = [10, 100]
rates = [Fraction(9, 10), Fraction(3, 10)]

short = sum(w * x for w, x in zip(weights, rates)) / sum(weights)

top = 0
for w, x in zip(weights, rates):
    product = w * x
    top = top + product
    print("w:", w, " x:", x, " product:", product, " top:", top)
bottom = 0
for w in weights:
    bottom = bottom + w
long = top / bottom

print(short, long, short == long)

words = ["the", "cat", "the", "mat", "the"]
counts = {}
for word in words:
    counts[word] = counts.get(word, 0) + 1
print(counts)
print({word: words.count(word) for word in sorted(set(words))})
print(max(counts, key=lambda word: counts[word]))
```
<!-- out:000-43 -->
```text
w: 10  x: 9/10  product: 9  top: 9
w: 100  x: 3/10  product: 30  top: 39
39/110 39/110 True
{'the': 3, 'cat': 1, 'mat': 1}
{'cat': 1, 'mat': 1, 'the': 3}
the
```

The short and the long forms agree exactly, `39/110`, because both use `Fraction`. The last line combines three ideas from this page: `max` over a dictionary runs over its keys; `key=` gives the rule for comparing them; the `lambda` looks up each word's count. It returns the key with the largest count, `the`.

### Problem 8 (by hand: trace objects and parents)

Use Step C's `Value` class. Trace `a = Value(2)`, `alias = a`, `b = Value(5)`, `total = alias + b`, `result = total * a`. Draw each object once. Find both result values and the objects in both parent tuples. Does using `alias` create a new input?

**Worked solution.**

1. Construct A with data `2` and no parents. Bind `a` to it. (Construction.)
2. Bind `alias` to A. No construction occurs. (Assignment.)
3. Construct B with data `5` and no parents. Bind `b` to it. (Construction.)
4. In the addition, `self` refers to A and `other` to B. (Method binding.)
5. Add `2 + 5`: `7`. (Integer addition.)
6. Construct the total with data `7`, parents `(A, B)`, operation `"+"`. (Record the operation.)
7. In the multiplication, `self` is that total and `other` is A. (Method binding.)
8. Multiply `7 * 2`: `14`. (Integer multiplication.)
9. Construct the result with data `14`, parents `(total, A)`, operation `"*"`. (Record the operation.)

Independent arithmetic check: expand `(2 + 5) * 2`. First `2 * 2` gives `4`; then `5 * 2` gives `10`; finally `4 + 10` gives `14`. The alias creates no additional input. The code below repeats the class so that the check can run alone.

<!-- run:000-56 -->
```python
class Value:
    def __init__(self, data, parents=(), operation="input"):
        self.data = data
        self.parents = parents
        self.operation = operation

    def __repr__(self):
        return f"Value(data={self.data}, operation={self.operation!r})"

    def __add__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data * other.data, (self, other), "*")

a = Value(2)
alias = a
b = Value(5)
total = alias + b
result = total * a
print("values:", total.data, result.data)
print("identity:", alias is a, total.parents[0] is a, result.parents[1] is a)
print("independent check:", 2 * 2 + 5 * 2)
```
<!-- out:000-56 -->
```text
values: 7 14
identity: True True True
independent check: 14
```

The three identity tests check the alias and the two saved references to A. A matching value alone would not check those connections.

### Problem 9 (coding: keep a repeated parent twice)

Write `square_with_history(x)` using Step C's class. Its result must hold the square of x's data, and its two parent slots must both refer to x. Check `x = Value(5)`, check that the result is new, and check that x remains an original input. Do not replace the parent tuple with a set: the two operand positions matter.

**Worked solution.**

1. Write `return x * x`: both operands refer to the same input object. (Function return and multiplication.)
2. Inside `__mul__`, `self` and `other` therefore refer to that same object. (Parameter binding.)
3. Multiply the data `5 * 5`: `25`. (Integer multiplication.)
4. Construct the result with parents `(x, x)` and operation `"*"`. The tuple has two slots, each pointing at x. (Record operand positions.)
5. Check the number by repeated addition: `5 + 5 + 5 + 5 + 5` gives `25`. (Independent arithmetic route.)
6. Check each parent with `is`, and check x's empty tuple separately. (Identity and input preservation.)

<!-- run:000-57 -->
```python
class Value:
    def __init__(self, data, parents=(), operation="input"):
        self.data = data
        self.parents = parents
        self.operation = operation

    def __repr__(self):
        return f"Value(data={self.data}, operation={self.operation!r})"

    def __add__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data * other.data, (self, other), "*")

def square_with_history(x):
    return x * x

a = Value(5)
square = square_with_history(a)
print(square)
print("parent count:", len(square.parents))
print("both slots keep a:", square.parents[0] is a, square.parents[1] is a)
assert square.data == sum([5, 5, 5, 5, 5])
assert square is not a
assert square.parents[0] is a
assert square.parents[1] is a
assert a.parents == ()
print("checks passed")
```
<!-- out:000-57 -->
```text
Value(data=25, operation='*')
parent count: 2
both slots keep a: True True
checks passed
```

The function's `return` hands back the object made by multiplication. Each `assert` checks a different part of the request: the numeric result, a new result object, each input position, and the original input's unchanged parents. This checks a recorded square; it does not compute its derivative.


## Notebook

The companion notebook is [pq000_python_for_the_step_by_step_layer.ipynb](../../notebooks/prereq_steps/pq000_python_for_the_step_by_step_layer.ipynb). It follows this page in order. Its Step 11b covers this page's “Classes: making your own type”, between the errors step and the NumPy step. Each code cell is preceded by what it does, a “Say it aloud” line and a “Predict first” prompt, and is followed by “What to notice”. Values you can change are marked `# <- edit me`. The notebook draws this page's figures, includes a plot whose function and range you can change, and ends with six “Try it” exercises with worked answers that run. The last exercise builds a square that keeps both references to its input. Its paired `.py` file stores the cell source; the `.ipynb` also stores the outputs.

**Open it from the repository root.** Keep the terminal in the folder containing `prereq`, `notebooks` and `.venv`. JupyterLab is already installed in this checkout. Run:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m jupyterlab notebooks/prereq_steps/
```

Here `-m jupyterlab` asks this interpreter to start the JupyterLab application. `OMP_NUM_THREADS=4` passes the OpenMP thread setting explained at the start of this page. Leave the terminal running. In the browser tab, double-click `pq000_python_for_the_step_by_step_layer.ipynb`. If no tab opens, copy the local URL printed in the terminal into your browser. Select the Python 3 kernel if prompted; the **kernel** is the Python process that runs the cells. Start at Step 0 and press Shift+Enter on each cell after predicting its output. To stop JupyterLab, return to the terminal, press Ctrl+C and answer its shutdown prompt. The [general notebook guide](../../notebooks/README.md#running-them-locally) describes other starting points; you can skip its `cd file.transformer`, activation and installation lines for the command above.

## Sources

The documentation links below support the language rules. The linked dispositions are author review records, not required reading; each says what was checked on its own date. The earlier access dates are historical checks, not claims that every URL was reopened for the latest repair.

**Sources checked for the second review, 2026-12-08.** The second-review disposition (local/historical artifact omitted) records the opened pages, supporting words and captured counterexamples for these repairs. Python’s [expression rules](https://docs.python.org/3.13/reference/expressions.html), [f-string grammar](https://docs.python.org/3.13/reference/lexical_analysis.html#f-strings) and [built-in functions](https://docs.python.org/3.13/library/functions.html) supply the language rules. NumPy’s [array comparison rules](https://numpy.org/doc/stable/reference/arrays.ndarray.html#comparison-operators) and [`ndarray.all`](https://numpy.org/doc/2.5/reference/generated/numpy.ndarray.all.html) supply the comparison and reduction rules. The source records below describe earlier checks; this second pass does not claim to have reopened all of them.

Every URL below was opened on 2026-12-08, and each quoted sentence was found on the page. The Python pages are those of version 3.13 (the pages identify themselves as 3.13.18; the interpreter installed here is 3.13.5). The NumPy pages are the v2.5 manual (installed: 2.5.4), the SymPy pages are the 1.14.0 documentation (installed: 1.14.0), and the Matplotlib pages are the 3.11.2 documentation (installed: 3.11.2). The list of each quotation with its page is in `runs/prereq_steps_20261208/000_sources_checked.md`.

**Primary sources**

1. Python Software Foundation, *The Python Tutorial*, "3. An Informal Introduction to Python", <https://docs.python.org/3.13/tutorial/introduction.html>, accessed 2026-12-08. Comments, `/`, `//`, `%`, `**`, assignment with `=`, strings, indexing from 0, negative indices, slices, lists. Used in "Running a snippet", "Arithmetic, comparison and logic", "Lists and tuples".
2. *The Python Tutorial*, "4. More Control Flow Tools", <https://docs.python.org/3.13/tutorial/controlflow.html>, accessed 2026-12-08. `if`/`elif`/`else`, `for`, `range`, `break`, `continue`, `def`, `return` and `None`, default argument values, docstrings, `lambda`. Used in "Loops", "Decisions", "Functions".
3. *The Python Tutorial*, "5. Data Structures", <https://docs.python.org/3.13/tutorial/datastructures.html>, accessed 2026-12-08. `list.append`, `list.sort`, list comprehensions, tuples, sets, dictionaries. Used in "Lists and tuples", "Comprehensions", "Dictionaries and sets".
4. *The Python Tutorial*, "7. Input and Output", <https://docs.python.org/3.13/tutorial/inputoutput.html>, accessed 2026-12-08. Formatted string literals and the conversions `!a`, `!s`, `!r`. Used in "f-strings and format specifications".
5. *The Python Tutorial*, "6. Modules", <https://docs.python.org/3.13/tutorial/modules.html>, accessed 2026-12-08. What a module is; `import ... as`. Used in "Imports".
6. *The Python Tutorial*, "8. Errors and Exceptions", <https://docs.python.org/3.13/tutorial/errors.html>, accessed 2026-12-08. Reading the last line of an error message, the stack traceback, how `try`/`except` runs, `raise`. Used in "Errors".
7. *The Python Tutorial*, "9. Classes", section 9.10 "Generator Expressions", <https://docs.python.org/3.13/tutorial/classes.html#generator-expressions>, accessed 2026-12-08. Used in "Comprehensions and generator expressions".
8. *The Python Tutorial*, "15. Floating-Point Arithmetic: Issues and Limitations", <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. Decimal fractions and binary fractions. Used in "Arithmetic, comparison and logic" and the investigation.
9. *The Python Standard Library*, "Built-in Functions", <https://docs.python.org/3.13/library/functions.html>, accessed 2026-12-08. `print`, `len`, `sum`, `sorted`, `enumerate`, `zip`, `round`. Used throughout.
10. *The Python Standard Library*, "Built-in Types", <https://docs.python.org/3.13/library/stdtypes.html>, accessed 2026-12-08. Numeric types, the table of numeric operations, comparisons, Boolean operations, `x in s`. Used in "Values and names", "Arithmetic, comparison and logic", "Lists and tuples".
11. *The Python Standard Library*, "`string`: Format Specification Mini-Language", <https://docs.python.org/3.13/library/string.html#format-specification-mini-language>, accessed 2026-12-08. The grammar of a format spec and the meaning of each alignment, sign, width, grouping, precision and type character. Used in "f-strings and format specifications".
12. *The Python Standard Library*, "Built-in Exceptions", <https://docs.python.org/3.13/library/exceptions.html>, accessed 2026-12-08. One-line definitions of `ValueError`, `ZeroDivisionError`, `TypeError`, `IndexError`, `NameError`, `KeyError`. Used in "Errors".
13. *The Python Standard Library*, "`math`", <https://docs.python.org/3.13/library/math.html>; "`fractions`", <https://docs.python.org/3.13/library/fractions.html>; "`random`", <https://docs.python.org/3.13/library/random.html>; "`itertools`", <https://docs.python.org/3.13/library/itertools.html>; "`decimal`", <https://docs.python.org/3.13/library/decimal.html>; all accessed 2026-12-08. Used in "Imports and the standard library" and the investigation (`math.fsum`).
14. *The Python Language Reference*, "Data model", <https://docs.python.org/3.13/reference/datamodel.html>; "Execution model", <https://docs.python.org/3.13/reference/executionmodel.html>; "Lexical analysis", <https://docs.python.org/3.13/reference/lexical_analysis.html>; "Expressions", <https://docs.python.org/3.13/reference/expressions.html>; "Simple statements", <https://docs.python.org/3.13/reference/simple_stmts.html>; "Compound statements", <https://docs.python.org/3.13/reference/compound_stmts.html>; all accessed 2026-12-08. Objects, names and binding, underscores in numbers, operator rules (modulo sign, power and unary minus, conditional expressions), assignment, `assert`, `while`. Used in "Values and names", "Arithmetic, comparison and logic", "Decisions", "Loops", "Errors".
15. NumPy Developers, NumPy v2.5 Manual: "NumPy: the absolute basics for beginners", <https://numpy.org/doc/stable/user/absolute_beginners.html>; "NumPy quickstart", <https://numpy.org/doc/stable/user/quickstart.html>; "`numpy.array`", <https://numpy.org/doc/stable/reference/generated/numpy.array.html>; "`numpy.arange`", <https://numpy.org/doc/stable/reference/generated/numpy.arange.html>; "`numpy.linspace`", <https://numpy.org/doc/stable/reference/generated/numpy.linspace.html>; "`numpy.sum`", <https://numpy.org/doc/stable/reference/generated/numpy.sum.html>; "`numpy.matmul`", <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>; all accessed 2026-12-08. Used in "First NumPy, SymPy and Matplotlib".
16. SymPy Development Team, SymPy 1.14.0 documentation: "Gotchas", <https://docs.sympy.org/latest/tutorials/intro-tutorial/gotchas.html>; "Simplification", <https://docs.sympy.org/latest/tutorials/intro-tutorial/simplification.html>; "Solvers", <https://docs.sympy.org/latest/modules/solvers/solvers.html>; all accessed 2026-12-08. `symbols`, `==` against `Eq`, `expand`, `factor`, `solve`. Used in "First NumPy, SymPy and Matplotlib".
17. The Matplotlib development team, Matplotlib 3.11.2 documentation: "Quick start guide", <https://matplotlib.org/stable/users/explain/quick_start.html>; "`matplotlib.axes.Axes.plot`", <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.plot.html>; "`matplotlib.figure.Figure.savefig`", <https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html>; all accessed 2026-12-08. Used in "First NumPy, SymPy and Matplotlib".

18. Python Software Foundation, *The Python Tutorial*, [Classes](https://docs.python.org/3.13/tutorial/classes.html#class-objects), accessed 2026-12-08. Used in “Classes: making your own type”: the class call creates an instance and invokes its initializer; [Method Objects](https://docs.python.org/3.13/tutorial/classes.html#method-objects) supplies the equivalence between instance and class spellings of a method call; Random Remarks identifies `self` as a convention. Supporting words are quoted beside those rules above.
19. Python Software Foundation, *The Python Language Reference*, [Data model](https://docs.python.org/3.13/reference/datamodel.html#emulating-numeric-types), accessed 2026-12-08. Used in the classes section: initialization versus creation; representation and the default `str` fallback; ordinary and reflected arithmetic, the decline signal, differing-type and subclass conditions, unary negation, identity and custom equality. The operator table quotes each relied-on method name and links its rule. These are language rules; the snippets separately record checks of our concrete implementations.
20. Python Software Foundation, *The Python Standard Library*, [sys.displayhook](https://docs.python.org/3.13/library/sys.html#sys.displayhook), accessed 2026-12-08. Used in snippet 000-46. Supporting words: “prints repr(value)” and “interactive Python session”; the display function handles the evaluated expression at the prompt.
21. Python Software Foundation, *The Python Standard Library*, [contextlib.redirect_stdout](https://docs.python.org/3.13/library/contextlib.html#contextlib.redirect_stdout), [io.StringIO](https://docs.python.org/3.13/library/io.html#io.StringIO), and [str.partition](https://docs.python.org/3.13/library/stdtypes.html#str.partition), accessed 2026-12-08. Used only in snippet 000-46's output capture and address removal. Supporting words, respectively: “temporarily redirecting sys.stdout”, “in-memory stream for text”, and “Split the string at the first occurrence of sep”.
22. Python Software Foundation, *The Python Tutorial*, [Default Argument Values](https://docs.python.org/3.13/tutorial/controlflow.html#default-argument-values) and [Defining Functions](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions), accessed 2026-12-08. Used in the classes section's shared-list and missing-return examples: defaults are evaluated once at definition, and reaching the end without returning a result returns `None`. The supporting default-value sentence is quoted there; these same rules apply to methods.

**Secondary sources to expand with**

- Allen B. Downey, *Think Python*, 3rd edition, <https://allendowney.github.io/ThinkPython/>: a free beginner's book whose chapters follow nearly the order of this page (2 Variables and Statements, 3 Functions, 5 Conditionals and Recursion, 7 Iteration and Search, 9 Lists, 10 Dictionaries, 11 Tuples); use it for more exercises on any section.
- Ned Batchelder, "Facts and myths about Python names and values", <https://nedbatchelder.com/text/names.html>: a longer treatment of the names-and-arrows model of this page's second section, starting from "Fact: Names refer to values."
- Python Tutor, <https://pythontutor.com/>: an online tool that runs a short program one line at a time and draws the names and objects after each line, the same picture as this page's first figure, made automatically.
- Scientific Python Lectures, <https://lectures.scientific-python.org/>: free lecture notes that continue from "The Python language" into "NumPy: creating and manipulating numerical data" and "Matplotlib: plotting"; the next step after this page's last content section.

**Sources checked for the review repairs, 2026-12-08.** The review disposition records the calculations and supporting quotations. The added broadcasting rule comes from [NumPy’s broadcasting guide](https://numpy.org/doc/stable/user/basics.broadcasting.html): matching dimensions must be “equal” or “one of them is 1”. The comparison formulas come from [`numpy.allclose`](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html) and [`math.isclose`](https://docs.python.org/3.13/library/math.html#math.isclose). The [Python glossary](https://docs.python.org/3.13/glossary.html#term-hashable) defines a hashable object by a hash that “never changes during its lifetime”. The [assert rules](https://docs.python.org/3.13/reference/simple_stmts.html#the-assert-statement) specify that optimized execution “emits no code” for an assertion. The [format specification](https://docs.python.org/3.13/library/string.html#format-specification-mini-language) also now confirms the tie rule: “The rounding mode for float matches that of the round() builtin.” The notebook display guidance follows [`show`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html) and [`close`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.close.html), which says “unregister it from pyplot”. Each of these pages was opened in this repair job on the date above.

**Sources checked for the third review repairs, 2026-12-09.** The third-review disposition (local/historical artifact omitted) records the pages opened, supporting words, calculations and sentence origins for these repairs. The [generator-expression rule](https://docs.python.org/3.13/reference/expressions.html#generator-expressions) supplies the parentheses condition; the [format mini-language](https://docs.python.org/3.13/library/string.html#format-specification-mini-language) defines the space sign option. The [`compile` entry](https://docs.python.org/3.13/library/functions.html#compile) explains its three arguments; [`Path.exists`](https://docs.python.org/3.13/library/pathlib.html#pathlib.Path.exists) explains the file check. Earlier source audits above retain their original dates.

**Sources checked for the fourth review repairs, 2026-12-09.** The fourth-review disposition (local/historical artifact omitted) records the opened pages and supporting quotations: Python's [integer division examples](https://docs.python.org/3.13/tutorial/introduction.html#numbers), its [standard-error documentation](https://docs.python.org/3.13/library/sys.html#sys.stderr), and [starting JupyterLab](https://jupyterlab.readthedocs.io/en/stable/getting_started/starting.html). The captured runs there check the exact and float exercise inputs, direct traceback, notebook cells and additional exercise repairs.

**Sources checked after the fourth repair, 2026-12-09.** The disposition of the later check (local/historical artifact omitted) records the executed counterexamples, permitted notebook inputs and sentence origins. Its source audit quotes the pages opened for this pass: Python's [`linecache`](https://docs.python.org/3.13/library/linecache.html), [`str.splitlines`](https://docs.python.org/3.13/library/stdtypes.html#str.splitlines), [`exec`](https://docs.python.org/3.13/library/functions.html#exec), [traceback objects](https://docs.python.org/3.13/reference/datamodel.html#traceback-objects), [`traceback.format_exception`](https://docs.python.org/3.13/library/traceback.html#traceback.format_exception) and [`sys.displayhook`](https://docs.python.org/3.13/library/sys.html#sys.displayhook), plus the OpenMP specification's [`OMP_NUM_THREADS`](https://openmp.org/spec-html/5.2/openmpsu277.html). Earlier source records keep their own dates.

**Unverified**

- The counts quoted on this page describe the lessons as they stood when the survey ran on 2026-12-08; other writers were still editing some lessons, so the counts in a later survey will differ. Every lesson from 001 to 030 carried the layer at the final count.
- The documentation pages for NumPy, SymPy and Matplotlib were read at their "stable" or "latest" addresses, which will show newer versions in the future. On the access date they showed the versions named above.
- Whether the output of `rng.integers` in snippet 000-32 and of `random.randint` in snippet 000-27 is identical on other Python or NumPy versions was not tested; the outputs shown are from Python 3.13.5 and NumPy 2.5.4.
