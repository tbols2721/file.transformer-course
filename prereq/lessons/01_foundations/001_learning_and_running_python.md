# Learning mathematics and running Python calculations

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each content section is now followed by a "Step by step" part that slows the section down: how to say each line aloud, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, a picture, the usual mistake, and where a researcher meets the idea. Every block marked `run:` is a complete program and the block marked `out:` under it is what that program printed when it was run for this lesson. Run every snippet yourself: write your prediction on paper first, then compare.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

Mathematics lets you describe a problem precisely, calculate consequences, and test whether an answer makes sense. Python lets you repeat calculations and inspect larger examples. You will learn the mathematics before depending on a program to provide an answer.

## Prerequisites

None. You need access to this folder, a terminal, and Python. A terminal is a window in which you type commands. A file is stored information with a name. A folder, also called a directory, groups files. Paper is useful because you can see the intermediate steps of your reasoning.

**How to run a snippet from a file.** Use a plain-text editor, a program for editing unformatted text, such as Text Editor or VS Code. In the terminal, a **shell** reads your commands. Keep your practice file separate from the supplied lab.

1. Open a terminal in the repository's top folder, which contains `AGENTS.md`, `prereq` and `.venv`. If needed, copy that folder's full location from your file manager and type `cd "the location you copied"`, replacing the quoted words with that location. `cd` changes the shell's current folder; `pwd` displays it.
2. In that terminal, run `mkdir -p work/scratch`. This creates your practice folder if it is missing; `-p` also creates missing parent folders and accepts folders that already exist.
3. In the editor, make a new file. Copy only the snippet's Python code into it, preserving the leading spaces at the start of each line (the **indentation**). If you read the raw Markdown file, leave out the lines of three backticks that surround the code. Also leave out the `run:`/`out:` markers, prompt signs such as `>>>`, and output. Save it as `try.py` inside the repository's `work/scratch` folder, as plain text rather than `try.py.txt`. Save again after each edit.
4. From the shell in the repository's top folder, run:

```bash
OMP_NUM_THREADS=4 .venv/bin/python work/scratch/try.py
```

`OMP_NUM_THREADS=4` is a setting passed to the program started by this command. A **thread** is one stream of instructions within a running program. Some **numerical libraries**, collections of code for calculations, use a tool called OpenMP to split work among a group of threads. This setting requests four threads for that group; it is not a limit on every thread a program can create. The plain Python arithmetic here does not use it, which is why some command examples below omit it. Keep the prefix for your Python runs, including those that later load numerical libraries. It belongs in the shell command, not in your Python file. `.venv/bin/python` names the interpreter; `work/scratch/try.py` names your file. The later setup enters `prereq`. If your shell is already there, use this command instead, without changing directory:

```bash
OMP_NUM_THREADS=4 ../.venv/bin/python ../work/scratch/try.py
```

Both paths gain `../`, which means go up to the containing folder. They still name the same interpreter and file. If you see Python's `>>>` prompt, type `exit()` first to return to the shell. The sections "Shell and Python" and "Running a file" explain these parts in detail.

## Learning goals

By the end, you should be able to distinguish a shell command from a Python calculation, run a supplied program, predict an arithmetic result, and check an answer with an independent calculation.

## What a calculation means

Suppose you have three notebooks and receive two more. Adding combines the counts: `3 + 2 = 5`. The part `3 + 2` is an **expression**, something you can evaluate. The complete statement `3 + 2 = 5` is an **equation**: it says two expressions have the same value. Here the left expression, `3 + 2`, and the right expression, `5`, denote the same count.

The result needs context. Five notebooks is different from five seconds. If you add three notebooks to two seconds, the arithmetic expression has no useful physical meaning. Throughout the course, ask what the numbers count or measure before calculating.

Checking a result requires more than repeating exactly the same procedure. For `3 + 2 = 5`, removing the two new notebooks should leave the original three: `5 - 2 = 3`. This is an **inverse operation**, an operation that undoes another under the appropriate conditions. Later, you will check derivatives with finite differences and training runs with held out data. The same habit starts here.

### Step by step: what a calculation means

The section above contains three ideas. Take them one at a time: (1) an expression and an equation are different kinds of thing; (2) a number in a calculation counts or measures something; (3) a result is checked by a second, different calculation.

#### Idea 1: an expression has a value; an equation makes a claim

**Say it aloud.**

- `3 + 2` — symbol by symbol: "three plus two". By meaning: "the count you get when you combine a count of three with a count of two".
- `3 + 2 = 5` — symbol by symbol: "three plus two equals five". By meaning: "combining three and two gives the same count as five".
- `5 - 2 = 3` — "five minus two equals three". By meaning: "removing two from a count of five leaves a count of three".
- How not to say it: do not read `=` as "makes", "gives the answer" or "now calculate". The sign `=` states that the left side and the right side have the same value. It does not point from a question to an answer. `5 = 3 + 2` says the same thing as `3 + 2 = 5`, and it is read "five equals three plus two".

**How to think about it.** Ask these questions, in this order, every time you meet a line of mathematics.

1. *What kind of object is each part?* `3`, `2` and `5` are numbers. `+` is an operation: it takes two numbers and produces one number. `3 + 2` is an expression: it is built from numbers and an operation, and it has a value. `3 + 2 = 5` is an equation: it is a statement, and a statement is true or false.
2. *What is its value, or its truth?* The numerical expression `3 + 2` has the value five; it does not assert anything. The equation `3 + 2 = 5` is true. The equation `3 + 2 = 6` is also an equation; it is false. A Python comparison is also an expression: `3 + 2 == 5` has the value `True`, while `3 + 2 == 6` has the value `False`. An equation on paper never "equals five"; its two sides have values that it claims are equal.
3. *What is fixed and what varies?* Nothing varies here: every part is a specific number. Later lessons put letters in the place of numbers; then you will ask this question again.
4. *What is the smallest example?* `0 + 0 = 0`: combine nothing with nothing and you have nothing. `1 + 0 = 1`: adding zero changes nothing.
5. *What is it not saying?* `3 + 2 = 5` does not say what is counted. It does not say that the five things are alike. It does not say how you found five. Those come from the situation, not from the symbols.

**By hand, every step.** The goal is to evaluate `3 + 2` using only counting. The rule used is *counting on*: adding one to a count gives the next counting number.

1. Write the starting count: 3. (This is the left number of the expression.)
2. The right number is 2, so you will count on two times. Make two tally marks so you can cross one off per step: `| |`.
3. First count on: the counting number after 3 is 4. Cross off one tally. One tally remains.
4. Second count on: the counting number after 4 is 5. Cross off one tally. No tally remains.
5. No tallies remain, so stop. The last number you said is the value: `3 + 2` has the value 5.
6. Write the claim as an equation: `3 + 2 = 5`.

Check by a different route (start from the other number): begin at 2 and count on three times: 3, 4, 5. The value is again 5. Two different procedures give the same value, which is evidence that the value is right. (That the order of the two numbers does not matter for addition is a property that the next lesson names and uses.)

**In Python, line by line.** Python can evaluate an expression, and it can test whether an equation is true. The test uses two equals signs, `==`, typed with no space between them.

<!-- run:001-01 -->
```python
print(3 + 2)
print(3 + 2 == 5)
print(3 + 2 == 6)
print(5 - 2)
print(5 - 2 == 3)
```

<!-- out:001-01 -->
```text
5
True
False
3
True
```

- Line 1, `print(3 + 2)`: Python first evaluates the expression inside the parentheses, `3 + 2`, to the value 5. Then `print` displays that value. Say: "print three plus two".
- Line 2, `print(3 + 2 == 5)`: Python evaluates `3 + 2` to 5, then compares 5 with 5. The comparison `==` produces one of two special values, `True` or `False`. Here it produces `True`, and `print` displays it. Say: "print whether three plus two equals five".
- Line 3: the same comparison against 6. Five is not six, so the value is `False`. A false equation is not an error. It is a statement whose truth value is false.
- Line 4, `print(5 - 2)`: evaluates the inverse calculation and displays 3.
- Line 5: tests the equation `5 - 2 = 3` and displays `True`.

This is plain Python: no extra library is used. Notice the mapping: the mathematical sign `=` (a claim of equality) is written `==` in Python.

**Picture.**

![Two number lines. On the top line, a circle at 3 and two arrows hopping right to a square at 5, labelled three plus two equals five. On the bottom line, two dashed arrows hop left from the square at 5 back to the circle at 3, labelled five minus two equals three.](../../figures/001_counting_on.png)

Look first at the top line. The circle marks the start, 3. Each curved arrow is one count-on step; there are two, because the right number is 2. The square marks where you land, 5. The horizontal position is the count of notebooks; there is no vertical quantity. Now look at the bottom line: the dashed arrows are the same two steps taken backwards, from the square at 5 to the circle at 3. Conclude two things. Addition is movement to the right by that many steps. Subtraction of the same number retraces exactly those steps, which is why it can check the addition. The circle and the square carry the meaning as well as the colours do, so the picture still reads in black and white.

**Common mistake.** Typing the mathematical equation into Python as it is written. In Python a single `=` does not mean "equals"; it has a different job (storing a value under a name, shown later in this lesson). The snippet below hands Python the text `3 + 2 = 5` and catches the error so that the program can print it.

<!-- run:001-02 -->
```python
typed = "3 + 2 = 5"
try:
    compile(typed, "typed_line", "exec")
except SyntaxError as e:
    print(type(e).__name__)
    print(e.msg)
```

<!-- out:001-02 -->
```text
SyntaxError
cannot assign to expression here. Maybe you meant '==' instead of '='?
```

- Line 1 stores the text `3 + 2 = 5` under the name `typed`. Text in quotation marks is called a **string**: Python keeps it as characters and does not calculate with it.
- Lines 2 to 6 are a `try` block. Read it as: "try the indented line; if it fails with this kind of error, call the error `e` and run the lines under `except` instead of stopping". You do not need to write `try` blocks yet. They are used in this lesson only so that a program can show you an error message and still finish.
- Line 3, `compile(...)`, asks Python to check and prepare the text without running it. `"typed_line"` is a label for error reports, not a file to open. `"exec"` selects the mode for a sequence of instructions; it does not execute them. Here the check fails.
- Lines 5 and 6 print the kind of error, `SyntaxError`, and its message. `type(e)` gives the error's **type**, the kind of object it is. A dot selects a named part of an object: `.__name__` selects the type's name as text, and `e.msg` selects the error's message. Say them as "the name of the type of e" and "the message of e". A **syntax error** means the line is not a legal Python sentence; nothing was calculated.

How to notice it: the message itself says what to do, `Maybe you meant '==' instead of '='?`. The repair: write `3 + 2 == 5` when you want to test an equation.

#### Idea 2: numbers count or measure something

**Say it aloud.** "Five notebooks", not "five". "Five seconds", not "five". When the unit is known, say it every time. For `3 notebooks + 2 notebooks = 5 notebooks` say "three notebooks plus two notebooks equals five notebooks". A **unit** is the thing that one of the count stands for: one notebook, one second, one record.

**How to think about it.**

1. *What does each number count or measure?* Three notebooks; two notebooks.
2. *Are the units the same?* Yes: both are notebooks. Then the sum has that unit too.
3. *What would break it?* Different units. Three notebooks and two seconds have no common unit, so the sum 5 has nothing to be five of.
4. *What is it not saying?* The arithmetic `3 + 2 = 5` stays true as arithmetic. What fails is the meaning. The symbols cannot protect you from this; only you can.

**Common mistake.** Trusting a result because Python printed it. Python adds the numbers it is given and knows nothing about what they count.

<!-- run:001-03 -->
```python
notebooks = 3
seconds = 2
print(notebooks + seconds)
```

<!-- out:001-03 -->
```text
5
```

- Line 1, `notebooks = 3`: this is an **assignment**. It stores the value 3 under the name `notebooks`. Say: "notebooks is assigned three" or "let notebooks be three". Do not say "notebooks equals three" in the sense of a test; no test happens. After this line the name `notebooks` holds 3.
- Line 2: the name `seconds` holds 2.
- Line 3: Python looks up both names, finds 3 and 2, adds them and displays 5.

Python printed 5 with no warning. The names said "notebooks" and "seconds", but a name is only a label for the person who reads the program; Python does not read meaning into it. How to notice the mistake: say the sentence with units aloud, "three notebooks plus two seconds equals five …", and listen for the unit that will not come. The repair: before you add, write the unit beside each number and check that the units match.

#### Idea 3: check with a different calculation

**Say it aloud.** "Five minus two equals three, so the addition checks." By meaning: "undoing the addition returns the number I started from". An **inverse operation** is said "the operation that undoes it": subtraction of two undoes addition of two.

**How to think about it.**

1. *What claim am I checking?* `3 + 2 = 5`.
2. *What second route does not reuse the first?* Counting on from 3 again would repeat the same procedure and could repeat the same slip. Removing 2 from 5 is a different procedure.
3. *What must the second route produce if the claim is true?* The starting number, 3.
4. *What does agreement show, and what does it not show?* Agreement makes an arithmetic slip unlikely. It does not show that addition was the right operation for the situation, and it does not show that the units made sense.

**By hand, every step.** Check the claim `3 + 2 = 5` by the inverse operation. The rule used is *counting back*: subtracting one from a count gives the previous counting number.

1. Start from the claimed result: 5.
2. The number that was added is 2, so count back two times. Tally: `| |`.
3. First count back: the counting number before 5 is 4. One tally remains.
4. Second count back: the counting number before 4 is 3. No tally remains.
5. The value of `5 - 2` is 3.
6. Compare with the number the addition started from: 3. They are the same, so the check passes.

Now see the check catch an error. Suppose a slip gave the claim `3 + 2 = 6`. Start from 6 and count back two: 5, then 4. The result 4 is not the starting number 3, so the check fails and tells you to redo the addition.

**Why a researcher cares.** Checking a result by an independent route is the daily habit of numerical research. Two places where this exact habit appears later in this repository:

- A program that computes derivatives (rates of change, taught much later) is checked against a second, slower calculation that does not share its code. The function `finite_difference_check` at line 313 of [code/00_foundations.py](../../../code/00_foundations.py) does this, and [Chapter 15, section 15.10](../../../tutorial/15_backprop_by_hand.md) explains the method. The slower calculation is an approximation, so even correct programs can disagree. If the difference exceeds the expected approximation and rounding error, investigate both calculations and their inputs. Disagreement alone does not identify a faulty route.
- A trained model is checked on data that it never saw during training, called a validation set. [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md) describes this under "Generalization and overfitting". A model that is only checked on the data it was trained on is like an addition that is only checked by repeating the same addition.

What goes wrong when this is misunderstood: a researcher reruns the same program, gets the same number twice and reports it as confirmed. The second run repeated the procedure; it did not check it.

## Shell and Python

**Start here in this checkout.** Open a terminal in the repository's top folder: the folder containing `AGENTS.md`, `prereq` and `.venv`. If you are elsewhere, use `cd` with the path where you saved this repository first. Run these commands one at a time:

```bash
cd prereq
pwd
../.venv/bin/python --version
../.venv/bin/python
```

The `pwd` result should end in `file.transformer/prereq` if you kept the repository's folder name. The last command opens Python. At `>>>`, type `2 + 3`, then `exit()` to return to the shell; do not type the prompt. Keep that shell in `prereq`. Use this route in place of the historical path and `uv` commands in the original setup text below. The step-by-step part explains the paths and the separate Python versions.

The **shell** is the program that interprets terminal commands. In a Bash shell, `pwd` reports the current directory, `ls` lists its contents, and `cd` changes the current directory. The environment manager **uv** selects this course's Python interpreter. In `uv run --offline python`, `run` launches the selected command and `--offline` prevents uv from using the network. The environment guide (not included in public edition) explains setup. Type the following in your terminal, one command per line:

```bash
cd /home/learner/file.oai
pwd
uv run --offline python --version
```

The first command changes location. The second should show `/home/learner/file.oai`. The third asks Python to report its version. A path starting with `/` is an **absolute path**, which specifies a location from the filesystem's root. A **relative path**, such as `labs/foundations/01_arithmetic.py`, is interpreted from the current directory.

Now start interactive Python:

```bash
uv run --offline python
```

Python's prompt is `>>>`. Type `2 + 3` and press Enter. Python should display `5`. Do not type the `>>>` characters; they identify where Python accepts your input. Type `exit()` to return to the shell. An **interpreter** is a program that executes instructions in a language. Here the interpreter executes Python expressions. See the [official introduction](https://docs.python.org/3.12/tutorial/introduction.html) for the interactive interface.

### Step by step: two programs that read what you type

**A correction to the text above.** The original `cd /home/learner/file.oai` names an old course location that is absent in this checkout. Here the course is `prereq` inside the repository. Starting at the repository's top folder, `cd prereq` enters it, and `../.venv/bin/python` reaches the repository interpreter by going up one folder. These are the replacement commands given before the historical block.

The section above introduces two programs, the shell and the Python interpreter, and the idea of a path. Most confusion in the first week comes from typing a line into the wrong one of the two programs. So this part goes slowly.

#### Where the course folder is on this machine

The commands in the original text name the folder `/home/…/file.oai`. That is where this course was stored when the lesson was written. In this repository the course is the folder `prereq`, and the repository also carries its own Python interpreter at `.venv/bin/python`. The transcript below was run for this lesson from the top folder of the repository. The lines that start with `$` are what was typed (do not type the `$`); the other lines are what the shell or Python displayed.

```text
$ cd prereq
$ pwd
…/file.transformer/prereq
$ ls labs/foundations
01_arithmetic.py
02_fractions.py
03_rates_and_scale.py
04_lines.py
README.md
$ ../.venv/bin/python --version
Python 3.13.5
```

The `…` stands for the folders above the repository, which differ from machine to machine. In the last command, the two dots `..` are a special folder name that means "the folder that contains the current one"; so `../.venv/bin/python` says "go up one folder, then into `.venv`, then into `bin`; there, the program `python`". The course's own command, `uv run --offline python --version`, does the same job through the tool `uv`; it was not run while this layer was written, because its first use creates an environment folder inside `prereq`. For this layer, use the repository interpreter: its recorded version is 3.13.5. Seeing that version is not a setup error. The separate `prereq` project requests Python 3.14 in `.python-version` and `pyproject.toml`; the original text's uv instructions refer to that environment. Its linked Python 3.12 introduction is an older documentation edition, not a request to install 3.12. The Sources below use 3.13 documentation for this layer. Outputs here were checked with 3.13.5; the uv route was not rerun for this layer.

#### Idea 1: the shell, and its three location commands

**Say it aloud.**

- `pwd` — spell the letters: "p w d". By meaning: "print working directory: show the folder I am in".
- `ls` — "l s". By meaning: "list what is in this folder".
- `cd prereq` — "c d prereq". By meaning: "change directory to prereq: make the folder prereq my current folder".
- `uv run --offline python --version` — "u v run, dash dash offline, python, dash dash version". By meaning: "uv, start the course's Python without using the network, and have Python report its version". A word that starts with `--` is an **option**: it adjusts what a command does.
- How not to say it: `cd` is not "see dee the file". It changes where you are; it does not open, show or run anything.

**How to think about it.**

1. *Which program is reading my keys?* Look at the last line of the terminal. In this lesson, `$` marks the shell prompt and `>>>` marks the Python prompt. A real shell prompt can use another ending or be customized; `$` is a convention, not a requirement. Never type before you have looked.
2. *Where am I?* The shell always has exactly one **current directory** (also called the working directory). `pwd` shows it. If you do not know it, you cannot predict what a relative path means.
3. *What kind of thing is each word of the command?* In `cd prereq`, the first word `cd` is the command and the second word `prereq` is its **argument**: the thing the command acts on. Spaces separate these unquoted words. Quotation marks can keep spaces inside one argument: `cd "folder with spaces"` asks for one folder with that whole name. Keep the quotes around a copied location that contains spaces.
4. *What changes and what stays?* `pwd` and `ls` change nothing; they only report. `cd` changes the current directory and displays nothing when it succeeds. Silence after `cd` means success.
5. *What would break it?* A folder name that does not exist, a spelling error, or a capital letter in the wrong place (`Labs` and `labs` name different folders on a case-sensitive filesystem, as in this checkout; other filesystems can treat them as the same name).

#### Idea 2: absolute and relative paths

**Say it aloud.** `/course/labs/foundations/01_arithmetic.py` — "slash course slash labs slash foundations slash zero one underscore arithmetic dot p y". By meaning: "from the root, go into course, then labs, then foundations; there, the file 01_arithmetic.py". `labs/foundations/01_arithmetic.py` — "labs slash foundations slash zero one underscore arithmetic dot p y". This drops the whole prefix "slash course slash". By meaning: "from where I am now, go into labs, then foundations; there, the file". The first `/` of an absolute path is read "the root"; every later `/` is read "then into" or "slash".

**How to think about it.**

1. *Does the path start with `/`?* If yes, it is absolute and means the same thing wherever you are. If no, it is relative and its meaning depends on the current directory.
2. *What is the current directory?* A relative path is completed by putting the current directory in front of it.
3. *What is it not saying?* A path is a name for a location. Writing a path does not create the file and does not prove that the file exists.

**By hand, every step.** Turn the relative path `labs/foundations/01_arithmetic.py` into an absolute path when the current directory is `/course`. (The short name `/course` stands for your real course folder.)

1. Write the current directory: `/course`. (Given.)
2. Look at the first character of the path to resolve: `l`. It is not `/`, so the path is relative. (Definition of an absolute path: it starts with `/`.)
3. Write the current directory, then one `/`, then the relative path: `/course` + `/` + `labs/foundations/01_arithmetic.py`. (Rule: a relative path is interpreted from the current directory.)
4. Join the pieces: `/course/labs/foundations/01_arithmetic.py`.
5. Read it back as a walk: root, into `course`, into `labs`, into `foundations`, the file `01_arithmetic.py`.

Check by a different route (count the names): the current directory contributes one name after the root (`course`); the relative path contributes three (`labs`, `foundations`, `01_arithmetic.py`); one plus three is four, and the joined path has four names after the root. The count agrees.

Now change one thing: the current directory is `/course/labs`. Steps 3 and 4 give `/course/labs/labs/foundations/01_arithmetic.py`. That path has `labs` twice and names a file that does not exist. The same relative path, typed in a different current directory, names a different location. This is the most common reason for "cannot open file".

**In Python, line by line.** Python's standard library (the modules that are installed together with Python) has a tool that works with paths as pure text, without looking at the disk. It lets you check the hand calculation.

<!-- run:001-04 -->
```python
from pathlib import PurePosixPath

current = PurePosixPath("/course")
relative = PurePosixPath("labs/foundations/01_arithmetic.py")
print(current.is_absolute())
print(relative.is_absolute())
print(current.joinpath(relative))
print(len(current.joinpath(relative).parts) - 1)
print(PurePosixPath("/course/labs").joinpath(relative))
```

<!-- out:001-04 -->
```text
True
False
/course/labs/foundations/01_arithmetic.py
4
/course/labs/labs/foundations/01_arithmetic.py
```

- Line 1, `from pathlib import PurePosixPath`: Python keeps extra tools in **modules**. This line fetches the tool named `PurePosixPath` from the module `pathlib` so that the following lines can use it. Say: "from pathlib import pure posix path".
- Line 3: builds a path object from the text `/course` and stores it under the name `current`.
- Line 4: the same for the relative path, under the name `relative`.
- Line 5, `current.is_absolute()`: asks the path object a question. The dot means "ask this object"; the empty parentheses mean "do it now, with no further input". The answer is `True` because `/course` starts with `/`.
- Line 6: `False`, because `labs/…` does not start with `/`.
- Line 7, `current.joinpath(relative)`: performs steps 3 and 4 of the hand calculation and gives the absolute path.
- Line 8: `.parts` is a **tuple**, an ordered sequence whose entries cannot be replaced in place. It holds the pieces of the path, with the root `/` as the first piece. `len(...)` counts the pieces; subtracting 1 removes the root from the count. The result 4 is the count from the hand check.
- Line 9: the changed case, with the current directory `/course/labs`. The output shows the doubled `labs`.

This is plain Python (standard library only).

**Picture.**

![A folder tree drawn as boxes: the root, then the folder course marked as the current directory, then labs, then foundations, then the file 01_arithmetic.py. A solid arrow goes from the root to course; dashed arrows go from course down to the file. The absolute path and the relative path are written out underneath.](../../figures/001_path_tree.png)

Look first at the box with the thick border labelled `course`: that is the current directory. The dashed arrows start there and end at the file; they are the relative path. The solid arrow from the root to `course` is the part that an absolute path adds in front. The picture has no axes: position only shows which folder contains which. Conclude that the absolute path is the current directory followed by the relative path, and that moving the "you are here" box changes where the dashed arrows start.

#### Idea 3: the Python prompt

**Say it aloud.** `>>>` is called "the Python prompt" or "the primary prompt"; you do not pronounce the three signs and you never type them. `exit()` — "exit, open paren, close paren", or "call exit". By meaning: "leave Python and return to the shell".

**How to think about it.**

1. *What kind of thing is the interpreter?* A program. The shell starts it; while it runs, it reads your lines instead of the shell.
2. *What does it do with a line?* It executes a complete Python instruction. For an expression, it automatically displays the value unless that value is `None`, Python's marker for no meaningful result. The assignment `total = 3 + 2` stores 5 without displaying it; entering `total` next displays 5. Entering `None` displays nothing. After a complete instruction it shows `>>>` again; an unfinished instruction needs more input at `...`.
3. *How do I get back?* Type `exit()` and press Enter. The parentheses call the action. Python has a classic **basic prompt** and a newer prompt with multi-line editing, used by default in Python 3.13 on supported terminals. In the newer prompt, bare `exit` also works; `exit()` works in both.
4. *What is it not?* The prompt is not part of the language. A line copied with `>>>` in front is not legal Python.

**In Python, line by line.** The next snippet plays the part of a person at the `>>>` prompt. It feeds six lines to an interactive Python console and shows what the console displays. The first four are Python instructions; some display nothing. The last two are shell commands typed into the wrong program.

<!-- run:001-05 -->
```python
import code
import sys

sys.stderr = sys.stdout
console = code.InteractiveConsole()
for line in ["2 + 3", "total = 3 + 2", "total", "None", "ls", "uv run --offline python"]:
    print(">>> " + line)
    console.push(line)
```

<!-- out:001-05 -->
```text
>>> 2 + 3
5
>>> total = 3 + 2
>>> total
5
>>> None
>>> ls
Traceback (most recent call last):
  File "<console>", line 1, in <module>
NameError: name 'ls' is not defined
>>> uv run --offline python
  File "<console>", line 1
    uv run --offline python
       ^^^
SyntaxError: invalid syntax
```

- Lines 1 and 2 fetch two standard modules: `code` (which contains an interactive console) and `sys` (which holds settings of the running interpreter).
- Line 4 sends error messages to the same place as ordinary output, so that the out block can show them.
- Line 5 creates a console that behaves like the `>>>` prompt and stores it under the name `console`.
- Line 6 starts a **loop**: the two indented lines under it run once for each string in the square brackets, with the name `line` holding that string. Say: "for each line in this list".
- Line 7 displays the prompt and the typed line, as the terminal would show them. Between two strings, `+` joins their characters end to end: `">>> " + "2 + 3"` gives `">>> 2 + 3"`. This is called **concatenation**. Between numbers, `+` adds instead.
- Line 8 hands the line to the console, which executes it. Expression values other than `None` are displayed automatically; an assignment has no automatic display. An invalid instruction produces an error message.

Read the output from the top. `2 + 3` displays `5`. The assignment displays nothing, `total` displays the stored 5, and `None` displays nothing. `ls` produces a `NameError`: Python treats the word `ls` as a name, looks for a value stored under it, and finds none. The lines that begin with `Traceback` and `File` say where the failing line was; the last line names the kind of error and gives the message, so read the last line first. `uv run --offline python` produces a `SyntaxError`: the two ordinary names `uv` and `run` are adjacent with no operator or Python keyword connecting them. Spaces themselves are allowed: `from pathlib import PurePosixPath` above is a valid instruction because `from` and `import` give it Python grammar. The marks `^^^` under `run` point at the first place where Python could not continue. In both cases Python did nothing to your files; it refused the line.

**How to run a snippet at the prompt.** You can instead type its lines one at a time at the `>>>` prompt. A multi-line instruction, such as `try`/`except` or a `for` loop, continues at the `...` prompt. Keep the indentation shown: it tells Python which lines belong together. Align `except` with `try`. When typing into the basic prompt, omit blank lines inside an unfinished block: a blank line can end it too early. After the complete block, press Enter on an empty line before typing the next instruction that starts at the left margin. Do not type either prompt. The prompt also displays expression values that a file run leaves undisplayed; for example, writing a file can return a character count. Use the file route to match the recorded output blocks without these extra values.

**Picture.**

![A diagram of one terminal window above two boxes. The left box is the shell, with a prompt ending in a dollar sign and the commands pwd, ls, cd labs and uv run offline python. The right box is the Python interpreter, with the prompt of three greater-than signs and the lines 2 + 3, print(5 - 2), 3 + 2 == 5 and exit(). An arrow from the shell to Python is labelled start Python; a dashed arrow back is labelled exit().](../../figures/001_two_programs.png)

Look first at the two example prompts: `$` in the left box and `>>>` in the right box. The shell prompt shown is one common convention. Then read the list of lines inside each box: each program accepts only its own kind of line. The solid arrow is the moment you start Python from the shell; the dashed arrow is `exit()`. Conclude that there is one window and two listeners, and that the prompt tells you which one is listening.

**Common mistake.** The mirror image of the snippet above: typing Python into the shell. This was run in Bash 5.2 for this lesson:

```text
$ print(2 + 3)
bash: syntax error near unexpected token `2'
$ 2 + 3
bash: 2: command not found
```

In the second case the shell split `2 + 3` into three words and tried to find a command named `2`. How to notice: the message begins with `bash:`. The program that wrote the message is the program that read your line. The repair: start Python first, wait for `>>>`, then type the calculation.

A second mistake of the same family is a spelling slip in a command name. Typing `pwdd` gives `bash: pwdd: command not found`. Read the name in the message letter by letter and compare it with what you meant.

**Why a researcher cares.** Every experiment in this repository is started from a shell: a command names an interpreter, a script and usually some relative paths to data and output folders. [Chapter 4, section 4.1](../../../tutorial/04_coding_from_zero.md) lists the same handful of commands as this lesson, and the [Linux and Bash primer](../../../tutorial/00_primer_linux_bash.md) builds on them ("a shell interprets your command in its current directory on the machine hosting that shell"). When the current directory is misunderstood, a training script started from the wrong folder either fails with "No such file or directory" or, worse, finds a different file with the same relative name and trains on the wrong data without any error. The first question in that situation is the one from this lesson: where am I, and which program printed this message?

## Calculating with Python

In Python, `+` adds, `-` subtracts, `*` multiplies, `/` divides, and `**` raises a number to a power. Parentheses group operations. Write multiplication explicitly: `3 * 4`, rather than `3(4)`.

The following block is Python, not a shell command. You can type each line at the Python prompt. `print` displays a result. The parentheses after `print` enclose the expression whose value you want displayed.

```python
print(3 + 2)
print(5 - 2)
print(3 * 4)
print(12 / 4)
print(2 ** 3)
```

The displayed values are `5`, `3`, `12`, `3.0`, and `8`. The `.0` in `3.0` concerns Python's representation of division; it does not change the fact that twelve divided by four is three. Later lessons explain integers and floating point in detail. You can understand the arithmetic now without knowing every programming detail.

### Step by step: the five operations, one at a time

The section above lists five operators and one display command. Each operator is a small machine: two numbers go in, one number comes out. This part takes each one, says it, computes it by hand from counting, and then runs it.

**Say it aloud.**

| Python | Symbol by symbol | By meaning | Mathematics on paper |
| --- | --- | --- | --- |
| `3 + 2` | "three plus two" | combine a count of three and a count of two | `3 + 2` |
| `5 - 2` | "five minus two" | remove two from a count of five | `5 - 2` |
| `3 * 4` | "three times four" (the sign is called "star") | three equal groups of four | `3 × 4` |
| `12 / 4` | "twelve divided by four" (the sign is called "slash") | how many fours make twelve | `12 ÷ 4` or `12/4` |
| `2 ** 3` | "two to the power three" (typed "star star") | multiply three twos together | `2³` |
| `print(3 + 2)` | "print, open paren, three plus two, close paren" | evaluate three plus two, then display the value | (no symbol) |

How not to say it: `2 ** 3` is not "two times three" and not "two times times three"; the two stars form one sign. `12 / 4` is not "twelve over four equals three point oh" as if `3.0` were a different answer; say "twelve divided by four is three, which Python displays as three point zero". `print` puts nothing on paper; it displays text in the terminal.

**How to think about it.**

1. *What kind of object goes in, and what comes out?* Two numbers go in. One number comes out. The whole expression can then be used wherever a number can be used.
2. *What does the operation mean in terms of counting?* For the whole-number examples here (counts 0, 1, 2, and so on), addition is counting on, subtraction is counting back, and multiplication is repeated addition of equal groups. The subtractions remove no more than the starting count. The divisions use a positive **divisor**, the number after `/`, and have a whole-number result. The powers use a positive whole-number **exponent**, the number after `**`; it counts the factors. These conditions make the counting procedures below work. Counting by twos gives 0, 2, 4, 6 and passes 5 without reaching it, although `5 / 2` is 2.5. Fractions and zero or negative exponents need further rules; they are not covered by these counting procedures.
3. *What is displayed, and what is the value?* The value is a number inside the running program. The display is the text that `print` writes. `3.0` and `3` are two displays of the same quantity, three.
4. *In what order does Python work?* Inside out: it evaluates what is inside the parentheses of `print(...)` first, then displays. When one expression contains several operators, the order matters; the snippet 001-07 below shows it.
5. *What would break it?* Dividing by zero (the next lesson explains why no answer exists), a missing `*`, or a sign that means something else in Python, such as `^`.

**By hand, every step.** Each calculation uses only counting and the meaning of the operation.

*`3 * 4`: three groups of four.*

1. Write three groups of four as a sum: `4 + 4 + 4`. (Meaning of multiplication: equal groups.)
2. Add the first two groups: `4 + 4 = 8`. (Count on four from 4: 5, 6, 7, 8.)
3. Add the third group: `8 + 4 = 12`. (Count on four from 8: 9, 10, 11, 12.)
4. So `3 * 4` has the value 12.

Check by a different route: count the same dots by columns instead of rows. Four columns of three is `3 + 3 + 3 + 3`: 3, 6, 9, 12. Again 12.

*`12 / 4`: how many fours make twelve.*

1. Start at 0 and add 4 repeatedly, counting the additions. (Meaning of division: how many equal groups fit.)
2. After one addition: 4.
3. After two additions: 8.
4. After three additions: 12. This is the target, so stop.
5. Three additions were needed, so `12 / 4` has the value 3.

Check by a different route (the inverse operation): `3 * 4 = 12` from the calculation above. Multiplying the result by the divisor returns the number that was divided.

*`2 ** 3`: three twos multiplied together.*

1. Write the power as a product: `2 * 2 * 2`. (Meaning of a power: the upper number says how many copies of the lower number are multiplied.)
2. Multiply the first two copies: `2 * 2 = 4`. (Two groups of two: `2 + 2 = 4`.)
3. Multiply by the third copy: `4 * 2 = 8`. (Four groups of two: `2 + 2 + 2 + 2 = 8`.)
4. So `2 ** 3` has the value 8.

Check by a different route: each multiplication by 2 doubles. Start at 2; double once: 4; double again: 8. Two doublings after the first 2 make three factors, and the value is 8. Notice what the power is not: it is not `2 * 3`, which is 6.

**In Python, line by line.** The snippet prints each result with a label, and beside it the independent check from the hand calculation.

<!-- run:001-06 -->
```python
print("3 + 2  =", 3 + 2)
print("5 - 2  =", 5 - 2)
print("3 * 4  =", 3 * 4, "   check, repeated addition:", 4 + 4 + 4)
print("12 / 4 =", 12 / 4, "  check, multiply back:", 3 * 4)
print("2 ** 3 =", 2 ** 3, "    check, repeated multiplication:", 2 * 2 * 2)
```

<!-- out:001-06 -->
```text
3 + 2  = 5
5 - 2  = 3
3 * 4  = 12    check, repeated addition: 12
12 / 4 = 3.0   check, multiply back: 12
2 ** 3 = 8     check, repeated multiplication: 8
```

- Each line calls `print` with several things separated by commas. `print` displays them in order with one space between them.
- The parts in quotation marks are strings. `print` displays the characters the string contains, without evaluating arithmetic written in that text. So `"3 + 2  ="` appears as text, while the `3 + 2` after the comma is evaluated to 5. A string's source spelling can differ from its characters; the next example shows how.
- Line 3 shows 12 twice: once from `3 * 4`, once from `4 + 4 + 4`. Two routes, one value.
- Line 4 shows `3.0`. For Python integers, successful division with `/` produces a **float**, a floating-point number. Ordinary-sized results display a decimal point, even when the division comes out even. Very small or large floats can display in exponent notation instead, such as `1e-05` for `1 / 100000`; the type is still `float`. Other number types, such as the exact fractions used below, have their own division rules. The quantity is three. (Lesson 004 on fractions and lesson 031 on Python values explain the two kinds of number.)
- Line 5 shows 8 twice: from `2 ** 3` and from `2 * 2 * 2`.

Say line 3 aloud: "print the text three star four equals, then the value of three times four, then the text check comma repeated addition colon, then the value of four plus four plus four."

**In Python, line by line.** An **escape sequence** uses a backslash to represent a character in a quoted string. In the ordinary string below, Python reads the two source characters `\n` as one newline character when it creates the string. Predict the displayed lines before running.

<!-- run:001-16 -->
```python
print("3 + 2\n5")
```

<!-- out:001-16 -->
```text
3 + 2
5
```

The one call to `print` displays `3 + 2` on one line and `5` on the next. The addition inside the quotation marks stays text. The `\n` does not appear as a backslash and an `n`; it moves the display to a new line. Say: "print the text three plus two, a newline, and the character five". Keep the code on one source line, with the backslash before `n`. The later file example uses this same escape to put separate instructions into a file.

Python groups arithmetic by **operator precedence**, the rules that give some operators priority over others. Multiplication has priority over addition. Addition and subtraction have equal priority and group from left to right, so `8 - 3 + 2` means `(8 - 3) + 2`. Multiplication and division also share a priority and group from left to right. Parentheses can change the grouping. Lesson 003 teaches this order in full; for now, see it happen and use parentheses whenever you are unsure.

<!-- run:001-07 -->
```python
print(2 + 3 * 4)
print(2 + (3 * 4))
print((2 + 3) * 4)
print(8 - 3 + 2)
print((8 - 3) + 2)
print(8 - (3 + 2))
```

<!-- out:001-07 -->
```text
14
14
20
7
7
3
```

- Line 1: Python evaluates `3 * 4` first, to 12, then `2 + 12`, to 14.
- Line 2: the parentheses ask for the same order explicitly; the value is the same, 14.
- Line 3: the parentheses force the addition first: `2 + 3` is 5, then `5 * 4` is 20.
- Lines 4 and 5: equal-priority `-` and `+` group from the left. First `8 - 3` is 5, then `5 + 2` is 7.
- Line 6: parentheses group the addition first. `3 + 2` is 5, then `8 - 5` is 3.

By hand, line 3 is two steps: (1) inside the parentheses, `2 + 3 = 5`; (2) `5 * 4 = 4 + 4 + 4 + 4 + 4 = 20` (five groups of four).

**Picture.**

![Three panels. Left: three rows of four dots, each row labelled 4, for three times four equals twelve. Middle: the same twelve dots drawn as three groups with a different marker shape per group, for twelve divided by four equals three. Right: a bar chart with bars of height 2, 4 and 8 labelled 2, 2 times 2, and 2 times 2 times 2, for two to the power three equals eight.](../../figures/001_operations.png)

Look at the left panel first: three rows, four dots in each, twelve dots in all. That is `3 * 4`. The middle panel shows the same twelve dots as an answer to a different question: how many groups of four are there? Each group has its own marker shape (circle, square, triangle), and there are three groups. That is `12 / 4`. Multiplication and division describe one arrangement from two sides, which is why each checks the other. In the right panel the horizontal axis counts how many twos have been multiplied and the height of a bar is the product so far: 2, 4, 8. Each bar is double the one before. Conclude that `2 ** 3` is the height of the third bar, 8, and that a power grows by doubling here, not by adding 2.

**Common mistake.** Three slips that come from writing mathematics-on-paper habits into Python.

<!-- run:001-08 -->
```python
print(2 ^ 3)
print(2 ** 3)

three = 3
try:
    print(three(4))
except TypeError as e:
    print(type(e).__name__ + ":", e)

print(12 / 4)
print(12 / 4 == 3)
```

<!-- out:001-08 -->
```text
1
8
TypeError: 'int' object is not callable
3.0
True
```

- Line 1, `2 ^ 3`: on paper and in many calculators `^` means "to the power". In Python `^` is a different operation on the binary digits of whole numbers, taught much later. It runs without any error and displays 1, which is not 8. This is the dangerous kind of mistake: a wrong number and no message. How to notice: predict first. You expected 8 and saw 1. The repair is line 2: use `**`.
- Lines 4 to 8: on paper `3(4)` means three times four. In Python, parentheses directly after a name or a number mean "call this as a function". (A **function** is a named operation, such as `print`; to call it is to run it.) The number 3 is not a function, so Python stops with `TypeError: 'int' object is not callable`. (`int` is Python's word for a whole number.) Typing `print(3(4))` directly gives the same error, and Python also prints a warning that suggests a missing comma. The repair: write the star, `3 * 4`.
- Lines 10 and 11: `12 / 4` displays `3.0`. The last line asks whether that value equals 3 and displays `True`. The `.0` is part of this float's display; the quantity is the same. Other float displays can use exponent notation instead of a decimal point.

**Why a researcher cares.** Research code is arithmetic on a very large number of values, and it is written with exactly these operators. The operator `/` reappears in every average and every learning-rate formula; `**` appears wherever a square or a square root is taken. Two specific things go wrong when this section is misunderstood. First, a formula copied from a paper with `^` for a power runs without an error and gives wrong numbers. Second, the difference between a quantity and its stored representation, which here is only `3` versus `3.0`, grows into the subject of floating-point error: [Chapter 40, section 40.2](../../../tutorial/40_numerics_and_mixed_precision.md) shows a sum whose value changes when the parentheses move, because stored numbers are rounded. The habit that protects you there starts here: predict the value, run, compare, and explain any difference before you continue.

## Running a file

**For this checkout.** From the shell in `prereq`, run `../.venv/bin/python labs/foundations/01_arithmetic.py`. This uses the repository interpreter from the setup above. The original `uv` command below describes the separate course environment.

A program is a sequence of instructions. A Python program is often saved in a file ending in `.py`. The supplied arithmetic lab prints labeled examples so that you can compare predictions with results. From the shell, run:

```bash
uv run --offline python labs/foundations/01_arithmetic.py
```

The command selects the course environment, starts Python, and gives it the file to execute. The file path is relative to this course folder. If Python says it cannot open the file, check `pwd` and the spelling before changing anything. If the shell cannot find `uv`, or uv cannot find Python 3.14, follow the environment guide; this is an environment problem, not an arithmetic mistake.

### Step by step: from a file of text to a running program

**Your own snippet file.** To run the `try.py` you saved at the start, keep the shell in `prereq` and use `OMP_NUM_THREADS=4 ../.venv/bin/python ../work/scratch/try.py`. The `labs/foundations/01_arithmetic.py` commands run the supplied lab instead. Save your editor changes before each run.

**Version note.** The Python 3.14 requirement above belongs to the course's uv project. This layer runs the repository's Python 3.13.5 directly, as explained in "Where the course folder is on this machine".

The section above gives one command and three possible failures. This part separates what the command contains, what happens when it runs, and how to read each failure.

**Say it aloud.** `uv run --offline python labs/foundations/01_arithmetic.py` — "u v run, dash dash offline, python, labs slash foundations slash zero one underscore arithmetic dot p y". By meaning: "with the course's Python, and without the network, execute the instructions stored in the file 01_arithmetic.py, which is in the folder foundations inside the folder labs". A file name ending in `.py` is said "dot p y"; the ending tells people (and tools) that the file holds Python.

**How to think about it.**

1. *What kind of thing is a program file?* Plain text containing Python instructions. Blank lines can separate them; an instruction such as a loop can span several lines. Nothing in the file runs until an interpreter reads it.
2. *What are the parts of the command?* Three questions are answered in one line. Which interpreter? (`uv run --offline python`, or `../.venv/bin/python` from inside `prereq`.) Which file? (The path at the end.) From where? (The current directory, which is not written in the command at all. It is the hidden input.)
3. *In what order do the instructions run?* In these straight-line examples, from the first instruction to the last. A loop repeats its body. The earlier `try`/`except` examples run a recovery block when an error occurs. The investigation below introduces `if`, which runs its indented instructions only when a test is true. Each `print` in the supplied lab displays one line; a string containing a newline can make one call display several lines, as snippet 001-16 showed.
4. *What is fixed and what varies?* The file is fixed. The current directory varies, and with it the meaning of the relative path.
5. *When something fails, which program is speaking?* In these examples, a message that starts with `bash:` comes from the shell. Read the rest to find the cause: `command not found` means it could not find the named command; `syntax error` means it could not parse the command's structure. A uv message about a missing interpreter or failed environment setup means the lab has not started. A message that names `python` and says `can't open file` means Python started but could not open that path; read the stated reason. A `SyntaxError` in a script can occur before any instruction in that file runs. A traceback from a running program shows where an error arose during execution. Identify the speaker and the stated cause before you change anything.

**By hand, every step.** Before running the lab, predict its first six lines of output on paper. The file is [labs/foundations/01_arithmetic.py](../../labs/foundations/01_arithmetic.py). Its first six `print` lines contain the expressions below. `//` and `%` are taught in the next lesson (complete groups and what is left over); the last three rows are filled in here so that the table is complete, and you will be able to derive them after lesson 002.

| Line | Expression | Steps by hand | Predicted display |
| --- | --- | --- | --- |
| 1 | `3 + 2` | count on two from 3: 4, 5 | 5 |
| 2 | `5 - 2` | count back two from 5: 4, 3 | 3 |
| 3 | `4 * 2 + 3` | multiply first: `2 + 2 + 2 + 2 = 8`; then add: `8 + 3 = 11` | 11 |
| 4 | `134 // 12` | complete groups of 12 in 134: ten groups use 120, one more uses 132, a twelfth would need 144 | 11 |
| 5 | `134 % 12` | what is left: `134 - 132 = 2` | 2 |
| 6 | `12 * (134 // 12) + 134 % 12` | `12 * 11 = 132`; then `132 + 2 = 134` | 134 |

Check by a different route: run the file and compare line by line. This was run for this lesson from the top folder of the repository:

```text
$ .venv/bin/python prereq/labs/foundations/01_arithmetic.py
Three notebooks plus two notebooks: 5
Undo the addition: 3
Four pencils at two each plus a three unit notebook: 11
134 records, boxes of 12: complete boxes: 11
134 records, boxes of 12: remaining records: 2
Check the partition: 134
Signed movement, start 3 and move left 5: -2
A negative times a negative: 6
Without grouping, 2 + 3 * 4: 14
With grouping, (2 + 3) * 4: 20
Signed prediction error, 8 - 11: -3
Absolute prediction error: 3
All included arithmetic checks passed.
```

The six predictions match the first six lines. Notice the path in the command: because the current directory was the top of the repository and not the course folder, the relative path had to begin with `prereq/`. From inside `prereq` the same file is `labs/foundations/01_arithmetic.py`, as in the original text. From inside `prereq`, the full command using the repository interpreter is `../.venv/bin/python labs/foundations/01_arithmetic.py`. Both relative paths depend on the starting point. The file did not move; the starting point did.

**In Python, line by line.** The snippet makes a two-line program file, shows its text, runs it, and then asks for a file that is not there.

<!-- run:001-09 -->
```python
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory(dir=".") as folder:
    with chdir(folder):
        program_text = 'print("line 1 runs first:", 3 + 2)\nprint("line 2 runs second:", 5 - 2)\n'
        Path("tiny_program.py").write_text(program_text)

        print("--- the file as text ---")
        print(Path("tiny_program.py").read_text())
        print("--- the file executed ---")
        exec(Path("tiny_program.py").read_text())

        print("--- a path that does not exist here ---")
        try:
            open("labs/foundations/01_arithmetic.py")
        except FileNotFoundError as e:
            print(type(e).__name__ + ":", e)
```

<!-- out:001-09 -->
```text
--- the file as text ---
print("line 1 runs first:", 3 + 2)
print("line 2 runs second:", 5 - 2)

--- the file executed ---
line 1 runs first: 5
line 2 runs second: 3
--- a path that does not exist here ---
FileNotFoundError: [Errno 2] No such file or directory: 'labs/foundations/01_arithmetic.py'
```

- Lines 1 to 3 fetch `chdir`, `Path` and `TemporaryDirectory`. `Path` works with files on disk.
- Line 5 creates an empty temporary folder inside the current folder. `dir="."` selects that location; `.` means the current folder. `as folder` stores the new folder's name. The `with` block removes this temporary folder and its contents when the block finishes.
- Line 6 temporarily changes the current directory to that folder. This second `with` restores the previous directory before the temporary folder is removed. Keep both levels of indentation.
- Line 7 stores the tiny program's text under `program_text`. The two characters `\n` inside a string mean "start a new line". The outer quotation marks are single (`'`) so that the double ones inside are part of the text.
- Line 8 writes that text into `tiny_program.py` inside the temporary folder.
- Line 11 reads the file and displays it as text. Nothing has been calculated; `3 + 2` is still `3 + 2`.
- Line 13, `exec(...)`, executes the text. The instructions run top to bottom, and the values 5 and 3 appear.
- Lines 16 to 19 try the relative lab path inside the temporary folder, where no `labs` folder exists. The error is reproducible even if you start the snippet inside `prereq`. Opening that same relative path directly from `prereq` would succeed. The error message repeats the requested path: compare it with the intended path and check the current directory.
**Common mistake.** Running the command from the wrong folder. This was run for this lesson from the folder `prereq/lessons` (one level too deep):

```text
$ ../../.venv/bin/python labs/foundations/01_arithmetic.py
../../.venv/bin/python: can't open file '…/prereq/lessons/labs/foundations/01_arithmetic.py': [Errno 2] No such file or directory
```

(The `…` replaces the folders above the repository, which Python printed in full.) How to notice it: the speaker is `python`, so the shell found the interpreter and the interpreter started; the words are `can't open file`, so the file was not found; the path in the message shows the folder that Python combined with your relative path, and it contains `lessons/labs`, which does not exist. The repair is to run `pwd`, compare with where the file is, run `cd ..` from `prereq/lessons` to `prereq`, then run `../.venv/bin/python labs/foundations/01_arithmetic.py`. The interpreter path also loses one `..` because the current directory moved up one level. Do not edit the program: the program was never read.

**Why a researcher cares.** A result in machine learning is reproduced by rerunning a file with a recorded command. [Chapter 4, section 4.1](../../../tutorial/04_coding_from_zero.md) lists "run a Python file" among the handful of terminal commands a beginner needs. A file can be rerun, compared and corrected. Interactive Python can save typed lines in command history for a later session, but that does not make them a complete, ordered program. Save the instructions needed to reproduce your result in a file. Reading the error's speaker is the first step of every debugging session; a researcher who edits model code to fix what was a wrong current directory can lose hours and can introduce a real bug while chasing one that never existed.

## Worked example

You buy four pencils at two units of currency each and a notebook costing three. The pencil subtotal is `4 × 2 = 8`. Adding the notebook gives `8 + 3 = 11`. Write the calculation as `(4 × 2) + 3`.

An independent check is repeated addition: `2 + 2 + 2 + 2 + 3 = 11`. Another check is subtraction: if eleven is the total, removing the notebook leaves eight, which equals the pencil subtotal. Your answer should include its meaning: eleven units of currency.

```python
print(4 * 2 + 3)
print(2 + 2 + 2 + 2 + 3)
print(11 - 3)
```

### Step by step: the pencils and the notebook

**Say it aloud.** `(4 × 2) + 3 = 11` — symbol by symbol: "open paren, four times two, close paren, plus three, equals eleven", or shorter, "the quantity four times two, plus three, equals eleven". By meaning: "four pencils at two units of currency each, and one notebook at three, cost eleven units of currency together". Say the units: "four pencils times two units per pencil is eight units; eight units plus three units is eleven units". How not to say it: "four times two plus three" with no pause is ambiguous to a listener; say "the quantity" or pause after "two" so that the grouping is heard.

**How to think about it.**

1. *What does each number count or measure?* 4 counts pencils. 2 is a price: units of currency for one pencil. 3 is a price: units of currency for the notebook.
2. *Which numbers may be added?* Only numbers with the same unit. 4 (pencils) and 3 (units of currency) may not be added. The pencil subtotal, 8 units of currency, and the notebook price, 3 units of currency, may.
3. *Which operation joins which numbers?* Equal groups call for multiplication: four groups of two. A different, single amount calls for addition.
4. *What order?* The multiplication must be done before the addition, because the addition needs the subtotal.
5. *What is the smallest version of the problem?* One pencil and one notebook: `(1 × 2) + 3 = 5`. Zero pencils: `(0 × 2) + 3 = 3`, only the notebook. Checking these small cases tests that the expression has the right shape.
6. *What is it not saying?* It does not say that 11 is a count of objects. There are five objects (four pencils and one notebook). Eleven is an amount of currency.

**By hand, every step.**

1. Write the pencil cost as equal groups: 4 pencils, 2 units each, so `4 × 2`. (Meaning of multiplication.)
2. Write the product as repeated addition: `2 + 2 + 2 + 2`. (Four groups of two.)
3. Add the first two: `2 + 2 = 4`.
4. Add the third: `4 + 2 = 6`.
5. Add the fourth: `6 + 2 = 8`. The pencil subtotal is 8 units of currency.
6. Add the notebook: `8 + 3`. Count on three from 8: 9, 10, 11. The total is 11.
7. Attach the unit: 11 units of currency.

Check by a different route (the inverse operation): start from the total, 11, and remove the notebook: count back three from 11: 10, 9, 8. The result 8 equals the pencil subtotal from step 5. Check by a third route (one long addition, no multiplication): `2 + 2 + 2 + 2 + 3`: 2, 4, 6, 8, 11.

**In Python, line by line.** The snippet names each quantity, computes the subtotal and the total, and then runs both checks.

<!-- run:001-10 -->
```python
pencils = 4
price_per_pencil = 2
notebook_price = 3

pencil_subtotal = pencils * price_per_pencil
total = pencil_subtotal + notebook_price

print("pencil subtotal:", pencil_subtotal, "units of currency")
print("total:", total, "units of currency")
print("check 1, one long addition:", 2 + 2 + 2 + 2 + 3)
print("check 2, remove the notebook:", total - notebook_price)
print("check 2 agrees with the subtotal:", total - notebook_price == pencil_subtotal)
```

<!-- out:001-10 -->
```text
pencil subtotal: 8 units of currency
total: 11 units of currency
check 1, one long addition: 11
check 2, remove the notebook: 8
check 2 agrees with the subtotal: True
```

- Lines 1 to 3 are assignments. After them, `pencils` holds 4, `price_per_pencil` holds 2 and `notebook_price` holds 3. A name may contain letters and the underscore `_`; the underscore stands in for a space, which a name may not contain. Say line 2: "price per pencil is assigned two".
- Line 5: Python evaluates the right side first, `4 * 2`, to 8, then stores 8 under the name `pencil_subtotal`. Say: "pencil subtotal is assigned pencils times price per pencil".
- Line 6: evaluates `8 + 3` to 11 and stores it under `total`.
- Lines 8 and 9 display the two results with their unit written in the label. The unit is text that you supply; Python does not know it.
- Line 10 is the check that uses no multiplication.
- Line 11 is the inverse check: `11 - 3` is 8.
- Line 12 compares that 8 with the stored subtotal and displays `True`.

The names make the program read like the problem. They also let you change one number and rerun: with `pencils = 6`, rerunning gives a subtotal of 12 and a total of 15. Check 2 uses the names and still agrees. Check 1 contains fixed numbers, so it still prints 11; for six pencils, change it to six copies of 2 plus 3. Editing an input does not update a check written with fixed numbers.

**Picture.**

![A horizontal bar made of four equal blocks of length 2, each labelled pencil, followed by one dotted block of length 3 labelled notebook. An arrow above the first four blocks is labelled pencil subtotal 4 times 2 equals 8. An arrow under the whole bar is labelled total 8 plus 3 equals 11 units of currency. The axis underneath runs from 0 to 11.](../../figures/001_pencils.png)

Look first at the four equal blocks on the left: each is one pencil and each is 2 long. Together they reach 8 on the axis; that is the multiplication. Then look at the dotted block: it is the notebook, 3 long, and it starts where the pencils end. The horizontal axis is units of currency spent so far; the bar ends at 11. Conclude that the expression `(4 × 2) + 3` is a description of this bar: equal blocks first, then one extra block, and the total is the length of the whole bar. The dotted pattern marks the notebook block without relying on colour.

**Common mistake.** Adding before multiplying: taking "two plus three" first because those two numbers are written next to each other.

<!-- run:001-11 -->
```python
print(4 * 2 + 3)
print(4 * (2 + 3))
print(5 + 5 + 5 + 5)
```

<!-- out:001-11 -->
```text
11
20
20
```

- Line 1 is the correct expression; it displays 11.
- Line 2 groups the addition first: `2 + 3` is 5, then four groups of five is 20.
- Line 3 shows what line 2 really describes: four purchases of 5 units each. That is the cost of four pencils and four notebooks, which is a different shopping list.

How to notice it: translate the expression back into the situation. `4 * (2 + 3)` says "four of (a pencil and a notebook)". The problem has one notebook. Also estimate: four pencils at 2 cost less than 10, and one notebook at 3 brings the total a little above 10; 20 is far from that. The repair: compute the equal-group part first and write parentheses around it, `(4 * 2) + 3`, even where Python does not require them.

**Why a researcher cares.** "Some equal groups, plus one extra amount" appears in model parameter counts. Consider a layer with 2 input numbers and 4 output numbers, one separately stored weight for every input–output pair, and one bias per output. Each output needs 2 weights, so there are `2 + 2 + 2 + 2 = 8` weights. Adding the 4 biases gives `(4 × 2) + 4 = 12` stored numbers. With the same weights but no biases, the count would be 8; input and output counts alone do not determine it. The parameter table in [Chapter 7, section 7.9](../../../tutorial/07_transformer_architecture.md) adds up many such products to reach about 63 million for the base Transformer, and notes that the paper reports 65 million. A grouping slip of the kind in this section, at that scale, produces a model-size figure that is wrong by a large factor. Use the habits from this example: units on every number, the product before the sum, and an independent check.

## Mental model

Keep four things separate: the quantity, its representation, the operation, and the claim about the result. Five notebooks is a quantity. `5` represents its count. Addition combines compatible counts. `3 + 2 = 5` claims that the evaluated sum equals five. Python can execute a representation of the operation; you supply and check its meaning.

## Speaking the language

Say “three plus two” for the expression `3 + 2`; say “three plus two equals five” for the equation. **Evaluate** means calculate the value of an expression. **Verify** means check a claim against evidence or another valid method. **Execute** means run a program's instructions. Executing a calculation and verifying its intended meaning are different activities.

## Translation practice

Translate “four equal groups of three items” to `4 × 3` items in mathematics and `4 * 3` in Python. Translate `print(4 * 3)` back into words: “Evaluate four times three, then display the result.” The display does not attach the items unit automatically. Explain why “Python printed twelve” is a statement about execution, while “the four boxes contain twelve items” also uses a contextual assumption.

### Step by step: worked answer to the translation practice

Attempt the explanation above before reading this answer.

**A correction to the text above.** The translation question has no answer in the original worked solutions. Here is its worked answer. "Python printed twelve" reports what the program displayed. The program evaluated the supplied arithmetic; it did not inspect boxes. To conclude that the boxes contain twelve items, establish that there are four boxes, that each holds three items, and that each item is counted once. The total then follows from equal groups.

**By hand, every step.** One box contributes 3 items. Add the second box: `3 + 3 = 6`. Add the third: `6 + 3 = 9`. Add the fourth: `9 + 3 = 12`. Thus `4 × 3 = 12` items. Say: "four boxes times three items per box gives twelve items".

**In Python, line by line.** The first line computes the product; the second checks it by repeated addition. Neither line establishes that real boxes meet the assumptions.

<!-- run:001-17 -->
```python
print("four groups of three:", 4 * 3)
print("repeated addition:", 3 + 3 + 3 + 3)
```

<!-- out:001-17 -->
```text
four groups of three: 12
repeated addition: 12
```

## Exercises

1. Calculate `6 + 7` on paper, then check with Python.
2. Five boxes contain three items each. How many items are there? Write a repeated addition check.
3. You have twenty items and distribute four. How many remain? Check with addition.
4. Explain why adding `5 seconds + 2 records` needs more context.
5. Which program accepts `cd /home/learner/file.oai`? Which accepts `print(2 + 3)`?
6. Explain the difference between an answer and a checked answer using an example of your own.
7. Without copying the translation example, describe three equal groups of seven items in words, mathematical notation, and Python. Repair the sentence “The expression `5 + 4 = 9` evaluates to nine.”

## Worked solutions

1. `6 + 7 = 13`. Subtracting seven gives `13 - 7 = 6`.
2. `5 × 3 = 15` items. `3 + 3 + 3 + 3 + 3 = 15` independently reconstructs the grouping.
3. `20 - 4 = 16` items remain. `16 + 4 = 20` restores the original count.
4. The values measure different things. You need a defined relationship, such as processing time per record, before a meaningful combination can be made.
5. The shell accepts `cd`. Python accepts `print(2 + 3)`. A shell can start Python, but it does not automatically interpret every typed command as Python.
6. For example, `7 × 4 = 28` is an answer. Checking that four groups of seven total twenty eight, or that `28 / 4 = 7`, adds evidence for it.
7. “Three groups with seven items per group contain twenty one items”; `3 × 7 = 21` items; Python expression `3 * 7`. The complete `5 + 4 = 9` is an equation. Its left expression `5 + 4` evaluates to nine, so the equation is true.

### Step by step: the Python check for Exercise 1

**A correction to the text above.** Worked solution 1 gives the arithmetic and the subtraction check, but omits the requested Python check. After your paper calculation, run this program. `print` displays the value of `6 + 7`; compare it with your paper result.

<!-- run:001-19 -->
```python
print(6 + 7)
```

<!-- out:001-19 -->
```text
13
```

## Checkpoint

Without looking up commands, enter the course directory, run the arithmetic lab, and explain why the first result is correct. On paper, calculate the cost of six objects at four units each plus a two unit fee. State the unit and use an inverse operation to check the result. You are ready to advance when you can explain both the command and the arithmetic.

### Step by step: worked answer to the checkpoint

Attempt the checkpoint before reading this answer. Use it to check your work, then close it and explain the steps without looking.

**A correction to the text above.** The checkpoint asks for a fresh calculation but the original solutions do not work it. From the repository's top folder, run these shell commands one at a time. If your shell is already in `prereq`, run only the second command. If you are at `>>>`, type `exit()` first.

```bash
cd prereq
OMP_NUM_THREADS=4 ../.venv/bin/python labs/foundations/01_arithmetic.py
```

`cd prereq` enters the course folder. In the second command, `../.venv/bin/python` selects the repository interpreter, and `labs/foundations/01_arithmetic.py` selects the supplied lab from that folder. Its first result is five notebooks: start with 3, count on once to 4, then once more to 5. These two steps account for the two new notebooks.

**By hand, every step.** For the purchase, the equal groups are six objects at four units of currency per object. The fee is paid once.

1. Write the subtotal as `6 × 4`, or six fours: `4 + 4 + 4 + 4 + 4 + 4`.
2. The first object costs 4 units. Add the second: `4 + 4 = 8`.
3. Add the third: `8 + 4 = 12`.
4. Add the fourth: `12 + 4 = 16`.
5. Add the fifth: `16 + 4 = 20`.
6. Add the sixth: `20 + 4 = 24` units of currency.
7. Add the fee once: `24 + 2 = 26` units of currency. The complete expression is `(6 × 4) + 2`.
8. Undo the fee: `26 - 2 = 24`, which returns the subtotal.
9. Divide the subtotal by the price per object: `24 ÷ 4 = 6`, which recovers the six objects. Both inverse checks agree.

**In Python, line by line.** Line 1 checks the first lab result. Lines 2 and 3 check the object subtotal by multiplication and addition. Line 4 adds the fee. Lines 5 and 6 undo the fee and recover the object count. The last line displays `6.0`, Python's float display for this division; the count is six.

<!-- run:001-18 -->
```python
print("first lab result:", 3 + 2, "notebooks")
print("six objects:", 6 * 4, "units of currency")
print("repeated addition:", 4 + 4 + 4 + 4 + 4 + 4)
print("with the fee:", 6 * 4 + 2, "units of currency")
print("remove the fee:", 26 - 2, "units of currency")
print("recover the object count:", (26 - 2) / 4)
```

<!-- out:001-18 -->
```text
first lab result: 5 notebooks
six objects: 24 units of currency
repeated addition: 24
with the fee: 26 units of currency
remove the fee: 24 units of currency
recover the object count: 6.0
```

[Next lesson](002_numbers_and_place_value.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, for every calculation and every command in the rest of the course.

1. **Which program is listening?** Read the prompt: this lesson uses `$` for the shell and `>>>` for Python; your shell prompt may look different.
2. **Where am I?** If a path is involved, run `pwd` and say the current directory aloud.
3. **What kind of thing am I looking at?** A number, an expression (it has a value), an equation (it is true or false), an assignment (it stores a value under a name), or a command.
4. **What does each number count or measure?** Write the unit beside it.
5. **What do I predict?** Write the predicted value or display before running anything.
6. **What did I get, and does it match?** If it does not match, the difference is the most useful thing on the page. Explain it before moving on.
7. **What second route checks it?** An inverse operation, a repeated addition, a count by another grouping, or an estimate.
8. **What have I not checked?** Agreement of two calculations says nothing about whether the right operation was chosen or the units made sense.

### Where this lives in real systems

- The slower route through the same arithmetic, one unit per idea, is [Math Foundations 1A](../../../tutorial/00_math_foundations_1a_arithmetic.md); its first unit, "A quantity and its name", covers the quantity/representation distinction from this lesson's mental model.
- The terminal commands of this lesson are the first table of [Chapter 4, section 4.1](../../../tutorial/04_coding_from_zero.md), and the [Linux and Bash primer](../../../tutorial/00_primer_linux_bash.md) continues from them.
- The lab this lesson runs is [labs/foundations/01_arithmetic.py](../../labs/foundations/01_arithmetic.py). Its last lines use `assert` to check arithmetic claims. With assertion checks enabled, a false claim raises `AssertionError`, a kind of error. The program stops if that error is not caught by `try`/`except`; this lab does not catch it. Python's optimized mode (`-O`) omits assertions. Run the lab with the commands shown here, without `-O`, so these checks run.
- The same "check by an independent route" habit, applied to derivatives, is the function `finite_difference_check` at line 313 of [code/00_foundations.py](../../../code/00_foundations.py) and section 15.10 of [Chapter 15](../../../tutorial/15_backprop_by_hand.md).

### A small investigation

**Read the letters first.** Here `a` and `b` stand for numbers. They let one sentence describe many choices of inputs. In the addition check, `a` is the starting number and `b` is the number added and then removed. With `a = 3` and `b = 2`, first `3 + 2 = 5`, then `5 - 2 = 3`: the starting number returns. In the division check, `a` is the number divided and `b` is the nonzero divisor. With `a = 12` and `b = 4`, first `12 ÷ 4 = 3`, then `3 × 4 = 12`. Each letter keeps the same value throughout one check; the next check may choose different values. The method below gives the ranges to try.

**Say it aloud.** `(a + b) - b = a`: "the quantity a plus b, minus b, equals a"; by meaning, "add a number and remove that same number to recover the start". `(a ÷ b) × b = a`: "the quantity a divided by nonzero b, times b, equals a"; by meaning, "divide by a nonzero number and multiply by that same number to recover the start".

**Question.** On paper, an inverse operation returns exactly the starting number: `(a + b) - b = a`, and `(a ÷ b) × b = a` when `b` is not zero. Does Python's arithmetic return exactly the starting number too?

**Prediction, written before running.** For addition then subtraction of whole numbers: every pair returns the start. For division then multiplication: the prediction recorded for this lesson was "every pair returns the start, because that is what the mathematics says".

**Method.** Try every pair `a`, `b` of whole numbers from 0 to 20 for the addition arm (441 pairs) and from 1 to 20 for both `a` and `b` in the division arm (400 pairs). `b = 0` must be excluded because division by zero is not defined. `a = 0` is valid but omitted here to keep the two ranges the same; including it would give 420 pairs. Count the pairs where the round trip does not equal the start. Then repeat the division arm with exact fractions.

**Criterion, decided before running.** A count of zero failures in an arm means the inverse check is exact for that arm in this range. Any nonzero count means it is not, and the failing pairs are to be printed and explained.

<!-- run:001-12 -->
```python
from fractions import Fraction

add_failures = 0
for a in range(21):
    for b in range(21):
        if (a + b) - b != a:
            add_failures = add_failures + 1
print("add then subtract: pairs that fail:", add_failures, "of", 21 * 21)

div_failures = []
for a in range(1, 21):
    for b in range(1, 21):
        if (a / b) * b != a:
            div_failures.append((a, b))
print("divide then multiply: pairs that fail:", len(div_failures), "of", 20 * 20)
for a, b in div_failures:
    print("  a =", a, " b =", b, " a / b displays as", a / b, " and (a / b) * b displays as", (a / b) * b)

exact_failures = 0
for a in range(1, 21):
    for b in range(1, 21):
        if Fraction(a, b) * b != a:
            exact_failures = exact_failures + 1
print("exact fractions: pairs that fail:", exact_failures, "of", 20 * 20)
```

<!-- out:001-12 -->
```text
add then subtract: pairs that fail: 0 of 441
divide then multiply: pairs that fail: 2 of 400
  a = 15  b = 11  a / b displays as 1.3636363636363635  and (a / b) * b displays as 14.999999999999998
  a = 15  b = 13  a / b displays as 1.1538461538461537  and (a / b) * b displays as 14.999999999999998
exact fractions: pairs that fail: 0 of 400
```

How to read the program:

- `range(21)` produces the whole numbers 0, 1, …, 20 (it stops before 21). `range(1, 21)` produces 1, …, 20.
- `for a in range(21):` repeats the indented lines once for each of those values of `a`. The second `for`, indented inside the first, runs through every `b` for each `a`. Together they visit every pair.
- `!=` is the test "is not equal to". `if … :` runs the indented line only when the test is true.
- `add_failures = add_failures + 1` evaluates the right side with the old value and stores the result under the same name: the count goes up by one.
- `div_failures = []` creates an empty list. In `.append((a, b))`, the inner `(a, b)` groups two values into one **tuple**, an ordered pair; the comma makes it a tuple. The outer parentheses call `append` with that single pair, adding it to the list. `len(...)` counts the pairs.
- `for a, b in div_failures:` takes each stored pair apart: its first value goes into `a`, its second into `b`. This is called **unpacking**. For the pair `(15, 11)`, the loop body receives `a = 15` and `b = 11`.
- `Fraction(a, b)` is the exact fraction a over b from the standard module `fractions`. It stores the two whole numbers and never rounds. (Lesson 004 teaches fractions.)

**Result.** The addition arm has no failures. The division arm has two: for `a = 15` with `b = 11`, and for `a = 15` with `b = 13`, the round trip displays `14.999999999999998`, which is not 15. The exact-fraction arm has no failures. The prediction for the division arm was wrong.

**What this means.** The mathematics is not at fault: the exact-fraction arm confirms `(a ÷ b) × b = a` for all 400 pairs. With the integer inputs used here, `/` returns a float stored in a fixed amount of space, so a quotient such as fifteen elevenths, whose decimal digits never end, is stored slightly rounded. The output shows a decimal display of that binary approximation, `1.3636363636363635`; it is not an exact decimal expansion of the stored value. Multiplying the rounded value by 11 then misses 15 by a tiny amount. This is the "appropriate conditions" clause of the original text made visible: an inverse check with `/` should ask "is the round trip very close to the start?", not "is it exactly equal?". Lesson 063 treats this rounding in full.

**What would have changed the conclusion.** Zero failures in the division arm would have supported the prediction for this range only; the next step would then have been a wider range before believing it. A failure in the exact-fraction arm would require checking the program, its inputs and its comparison against the stated identity. It would not by itself show that the identity is wrong: a program can fail to implement the mathematics it was meant to test.

### Say it in one minute

"A calculation has four separate parts: a quantity in the world, the symbols that represent it, the operation, and the claim about the result. `3 + 2` is an expression: it has a value. `3 + 2 = 5` is an equation: it is true or false. In Python I test an equation with two equals signs; one equals sign stores a value under a name. Python's five basic operators are plus, minus, star for times, slash for divided by, and star star for a power. The whole-number examples here can be worked by counting; fractions and zero or negative exponents need further rules. Python does not know my units, so I write them beside each number. I type commands such as `pwd`, `ls` and `cd` to the shell, shown here with a dollar-sign prompt, and Python lines to the interpreter, whose prompt is three greater-than signs. A relative path is completed by the current directory, so I check where I am before I run a file. Before I run anything I write a prediction, and afterwards I check the result by a second route, such as the inverse operation. Two agreeing routes make a slip unlikely; they do not prove I chose the right operation."

## More practice, fully worked

Attempt each problem on paper before reading its solution.

### Problem 1 (by hand, routine)

Evaluate `7 + 6` by counting on. Check the result with the inverse operation.

**Solution.**

1. Start at the left number: 7.
2. The right number is 6, so count on six times. Tally: `| | | | | |`.
3. Count on: 8 (five tallies left), 9 (four left), 10 (three left), 11 (two left), 12 (one left), 13 (none left).
4. The last number said is 13. So `7 + 6 = 13`.
5. Inverse check: start at 13 and count back six: 12, 11, 10, 9, 8, 7. The result is 7, the number the addition started from. The check passes.
6. Second check (start from the other number): begin at 6 and count on seven: 7, 8, 9, 10, 11, 12, 13. Again 13.

### Problem 2 (by hand, three operations)

From counting alone, find `5 * 3`, then `15 / 3`, then `3 ** 2`. Say which earlier result checks which.

**Solution.**

1. `5 * 3` means five groups of three: `3 + 3 + 3 + 3 + 3`.
2. Add step by step: 3, 6, 9, 12, 15. So `5 * 3 = 15`.
3. `15 / 3` asks how many threes make fifteen. Add 3 repeatedly from 0 and count the additions: 3 (one), 6 (two), 9 (three), 12 (four), 15 (five). Five additions, so `15 / 3 = 5`.
4. Steps 2 and 3 check each other: the multiplication built 15 from five threes, and the division found five threes in 15.
5. `3 ** 2` means two threes multiplied: `3 * 3`.
6. `3 * 3` is three groups of three: `3 + 3 + 3`: 3, 6, 9. So `3 ** 2 = 9`.
7. Notice that `3 ** 2` is not `3 * 2`. `3 * 2` is `2 + 2 + 2 = 6`. The power multiplies the lower number by itself; it does not multiply the two written numbers together.

In Python, `15 / 3` displays `5.0`; the quantity is five.

### Problem 3 (find and repair the error)

A study note reads: "Three folders at 5 units each and one bag at 2 units. Cost: `3 × (5 + 2) = 21`. Checked: I ran `print(3 * (5 + 2))` and Python displayed 21, so the answer is right." Find every error and repair the note.

**Solution.** There are two errors.

1. *The grouping is wrong.* `3 × (5 + 2)` says "three of (a folder and a bag)", which is three folders and three bags. The problem has one bag. The equal-group part is the folders only: `3 × 5`. The bag is one extra amount.
2. *The check is not a check.* The Python line repeats the same expression. It confirms that `3 × 7` is 21. It cannot detect that the expression describes the wrong situation.

Repair, step by step:

1. Folder subtotal: `3 × 5 = 5 + 5 + 5`. Add: 5, 10, 15. The subtotal is 15 units.
2. Add the bag: `15 + 2`. Count on two: 16, 17. The total is 17 units of currency.
3. Expression: `(3 × 5) + 2 = 17`.
4. Independent check 1 (inverse): `17 - 2 = 15`, the folder subtotal.
5. Independent check 2 (one long addition): `5 + 5 + 5 + 2`: 5, 10, 15, 17.
6. Independent check 3 (translate back): `(3 × 5) + 2` reads "three fives, and then two more". That is three folders and one bag. It matches the situation.

### Problem 4 (explain aloud)

Without notes, explain the difference between these four lines to a colleague: `3 + 2`, `3 + 2 = 5` (on paper), `3 + 2 == 5` (in Python), and `total = 3 + 2` (in Python).

**Model answer.** "The first, three plus two, is a numerical expression. It has the value five and makes no claim. The second, three plus two equals five, is an equation on paper. It is a claim that two expressions have the same value, and this one is true. The third is a Python comparison expression: two equals signs compare the two sides and produce the value True here. Changing the right side to six would produce False. The fourth uses one equals sign, which in Python is assignment: Python evaluates the right side, three plus two, to five, and stores five under the name total. Nothing is tested and nothing is displayed. So the same mark on paper, the equals sign, corresponds to two different things in Python: a test, written with two signs, and a storing action, written with one."

A good answer names the kind of each line (expression, claim, test, assignment) and says what each produces (a number, a truth, a `True`/`False` value, a stored value).

### Problem 5 (coding)

Five tickets cost 7 units of currency each, and there is one booking fee of 4 units. Write a program that stores each quantity under a name, computes the total, and checks it by two independent routes. Predict every displayed line before you run it.

**Solution.** By hand first.

1. Ticket subtotal: `5 × 7 = 7 + 7 + 7 + 7 + 7`. Add: 7, 14, 21, 28, 35.
2. Add the fee: `35 + 4`. Count on four: 36, 37, 38, 39. The total is 39 units of currency.
3. Check by the inverse: `39 - 4 = 35`, the ticket subtotal.
4. Check by one long addition: `7 + 7 + 7 + 7 + 7 + 4 = 39`.

<!-- run:001-13 -->
```python
tickets = 5
price_per_ticket = 7
booking_fee = 4

ticket_subtotal = tickets * price_per_ticket
total = ticket_subtotal + booking_fee

print("ticket subtotal:", ticket_subtotal, "units of currency")
print("total:", total, "units of currency")
print("check 1, one long addition:", 7 + 7 + 7 + 7 + 7 + 4)
print("check 1 agrees:", 7 + 7 + 7 + 7 + 7 + 4 == total)
print("check 2, remove the fee:", total - booking_fee)
print("check 2 agrees:", total - booking_fee == ticket_subtotal)
```

<!-- out:001-13 -->
```text
ticket subtotal: 35 units of currency
total: 39 units of currency
check 1, one long addition: 39
check 1 agrees: True
check 2, remove the fee: 35
check 2 agrees: True
```

Line by line: the first three lines are assignments (5, 7 and 4 are stored). Line 5 evaluates `5 * 7` to 35 and stores it. Line 6 evaluates `35 + 4` to 39 and stores it. The six `print` lines display the subtotal, the total, the long addition, whether the long addition equals the total, the inverse calculation, and whether the inverse calculation equals the subtotal. Both comparisons display `True`.

### Problem 6 (paths, harder)

The current directory is `/data/run1/logs`. Someone types the relative path `../config/train.txt`. Which absolute path does it name? Recall that `..` means "the folder that contains the current one".

**Solution.**

1. Write the current directory: `/data/run1/logs`.
2. The path starts with `.`, not `/`, so it is relative. Put the current directory in front: `/data/run1/logs/../config/train.txt`.
3. Resolve `..`: it cancels the name immediately before it. The name before `..` is `logs`. Remove both: `/data/run1/config/train.txt`.
4. Read it back as a walk: root, into `data`, into `run1`, into `config`, the file `train.txt`.
5. Check by walking from the current directory: you are in `logs`; `..` moves up to `run1`; `config` moves down into `config`; there is `train.txt`. The walk ends in the same place as step 4.

<!-- run:001-14 -->
```python
import posixpath

joined = posixpath.join("/data/run1/logs", "../config/train.txt")
print(joined)
print(posixpath.normpath(joined))
```

<!-- out:001-14 -->
```text
/data/run1/logs/../config/train.txt
/data/run1/config/train.txt
```

Line by line: line 1 fetches the standard module `posixpath`, which handles paths as text. Line 3 performs step 2 (put the current directory in front) and stores the result under `joined`. Line 4 displays it, with the `..` still present. Line 5 calls `normpath`, which performs step 3 (cancel `logs/..`), and displays the result from the hand calculation. One caution for later: this text-only cancelling assumes ordinary folders; on a real disk a folder can be a link to another place, and then the operating system's answer is the one that counts.

### Problem 7 (connection to machine learning)

A layer of a neural network takes 3 input numbers and produces 5 output numbers. It stores one number, called a weight, for every pairing of an output with an input, and one further number, called a bias, for every output. How many numbers does the layer store? Check your count with NumPy.

**Solution.**

1. Weights: each of the 5 outputs is paired with each of the 3 inputs. That is 5 equal groups of 3: `5 × 3`.
2. `5 × 3 = 3 + 3 + 3 + 3 + 3`: 3, 6, 9, 12, 15. There are 15 weights.
3. Biases: one per output, so 5.
4. Total: `15 + 5`. Count on five from 15: 16, 17, 18, 19, 20. The layer stores 20 numbers.
5. Expression: `(5 × 3) + 5 = 20`. The unit is "stored numbers" (researchers say "parameters").
6. Check by the inverse: `20 - 5 = 15`, the number of weights.
7. Check for the grouping slip: `5 × (3 + 5) = 40` would describe 5 outputs that each have 3 weights and 5 biases. The layer has one bias per output, so that grouping is wrong.

<!-- run:001-15 -->
```python
import numpy as np

weights = np.zeros((5, 3))
biases = np.zeros(5)
print("weights table has", weights.shape[0], "rows and", weights.shape[1], "columns")
print("number of weights:", weights.size)
print("number of biases:", biases.size)
print("total stored numbers:", weights.size + biases.size)
print("by plain arithmetic:", 5 * 3 + 5)
```

<!-- out:001-15 -->
```text
weights table has 5 rows and 3 columns
number of weights: 15
number of biases: 5
total stored numbers: 20
by plain arithmetic: 20
```

Line by line: line 1 fetches NumPy, a library for tables of numbers, under the short name `np`. This is the first snippet in the lesson that is not plain Python. Line 3 builds a table of zeros with 5 rows and 3 columns: one entry per weight. In `np.zeros((5, 3))`, the inner `(5, 3)` is one tuple holding both dimension sizes; the outer parentheses call `zeros` with that tuple as its shape input. Say: "zeros with shape five rows, three columns". Line 4, `np.zeros(5)`, needs only one size and builds a one-dimensional array of 5 zeros: one entry per bias. `np.zeros(5, 3)` would pass 3 as a separate data-type input, not a column count, and raises `TypeError`. `weights.shape` is the pair (rows, columns); `[0]` picks its first entry and `[1]` its second (Python counts positions from zero). `.size` is the number of entries in a table. The count by NumPy and the count by arithmetic are two routes; both give 20.

### Problem 8 (reading error messages, hard)

Each line below was displayed after someone typed a command. For each, say which program wrote the message, what went wrong, and what to do.

```text
(a) bash: pwdd: command not found
(b) ../../.venv/bin/python: can't open file '…/lessons/labs/foundations/01_arithmetic.py': [Errno 2] No such file or directory
(c) NameError: name 'ls' is not defined
```

**Solution.**

- (a) The message starts with `bash:`, so the shell wrote it. The shell looked for a command named `pwdd` and found none. Nothing ran. Read the name letter by letter: it has one `d` too many. Type `pwd`.
- (b) The message starts with the name of the Python program as it was typed, `../../.venv/bin/python:`, so the shell found Python and Python started. The words `can't open file` say that Python did not find the program file. The path contains `lessons/labs`. If the file argument was `labs/foundations/01_arithmetic.py`, this indicates a current directory ending in `lessons`. An absolute file argument containing `lessons/labs` could give the same error from another directory. The message alone does not identify the current directory or tell us whether the unread program is correct. Check the typed command and run `pwd`. If you are in `prereq/lessons`, run `cd ..`, then `../.venv/bin/python labs/foundations/01_arithmetic.py`. Update the interpreter path as well as the current directory.
- (c) `NameError` is a Python error, so Python wrote it; the line was typed at the `>>>` prompt or inside a program. Python treated `ls` as a name and found no value stored under it. `ls` is a shell command. If you see `>>>`, type `exit()` to return to the shell. If a script has stopped with this uncaught error and the shell prompt is already back, run `ls` there directly. Do not type `exit()` at the shell prompt.

The method in all three: first identify the speaker, then read the message word by word, and change something only after that.

## Notebook

The companion notebook [pq001_learning_and_running_python.ipynb](../../../notebooks/prereq_steps/pq001_learning_and_running_python.ipynb) is the workbench for this lesson. It follows the same order and asks for a prediction before every cell. It draws all five pictures, with editable inputs for the three numeric ones (the number line, the operations chart and the shopping bar). These drawing cells state their permitted ranges. The folder tree and shell diagram keep their fixed labels. The notebook also plots the inverse-check investigation and ends with five "Try it" exercises whose worked answers run. Its source is the paired script `pq001_learning_and_running_python.py` in the same folder.

## Sources

The original layer's source checks are recorded in `runs/prereq_steps_20261208/001_sources_checked.md`. The first repair's quoted evidence is in `runs/prereq_steps_20261208/neon_review/001_disposition.md`. The second review's checks, including pages opened on 2026-12-08 and their supporting phrases, are in `runs/prereq_steps_20261208/second_pass/001_disposition.md`. The third review's checks and quotations, dated 2026-12-09, are in `runs/prereq_steps_20261208/third_pass/001_disposition.md`. The check after the third repair, with its executed probes and source quotations from 2026-12-09, is recorded in `runs/prereq_steps_20261208/first_ten/001_neon_disposition.md`. The list below retains the layer's sources and adds the repair references.

**Primary sources**

1. *The Python Tutorial*, section 3, "An Informal Introduction to Python" (Python 3.13 documentation, Python Software Foundation). <https://docs.python.org/3.13/tutorial/introduction.html>. Accessed 2026-12-08. States that `+`, `-`, `*`, `/` perform arithmetic and parentheses group; that division `/` of integers returns a float; that `**` calculates powers; how the `>>>` prompt marks input; what `print()` does. Used in "Calculating with Python" and "Shell and Python".
2. *The Python Language Reference*, chapter 6, "Expressions", sections 6.7, 6.9 and 6.17 (Python 3.13 documentation). <https://docs.python.org/3.13/reference/expressions.html>. Accessed 2026-12-08. States that division of integers yields a float; that `^` yields the bitwise exclusive OR; and the precedence table in which `*` and `/` bind more tightly than `+` and `-`. Used in "Calculating with Python" (snippets 001-07 and 001-08) and "Worked example".
3. *The Python Tutorial*, section 2, "Using the Python Interpreter" (Python 3.13 documentation). <https://docs.python.org/3.13/tutorial/interpreter.html>. Accessed 2026-12-08. Defines interactive mode and the primary prompt `>>>`. Used in "Shell and Python".
4. *Built-in Constants* (Python 3.13 documentation, The Python Standard Library). <https://docs.python.org/3.13/library/constants.html>. Accessed 2026-12-08. Documents `quit()` and `exit()` in the interactive interpreter. Used in "Shell and Python".
5. *Built-in Exceptions* (Python 3.13 documentation). <https://docs.python.org/3.13/library/exceptions.html>. Accessed 2026-12-08. Defines `NameError`, `SyntaxError`, `TypeError` and `FileNotFoundError`. Used in the "Common mistake" blocks.
6. *pathlib — Object-oriented filesystem paths* (Python 3.13 documentation). <https://docs.python.org/3.13/library/pathlib.html>. Accessed 2026-12-08. Documents pure paths, `is_absolute()`, `joinpath()` and `parts`. Used in "Shell and Python" (snippet 001-04).
7. *fractions — Rational numbers* (Python 3.13 documentation). <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. Documents `Fraction(numerator, denominator)`. Used in the investigation (snippet 001-12).
8. *Floating-Point Arithmetic: Issues and Limitations*, section 15 of The Python Tutorial (Python 3.13 documentation). <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Accessed 2026-12-08. States that most decimal fractions cannot be represented exactly as binary fractions, so stored values are approximations. Used to explain the result of the investigation.
9. *bash(1)*, the Bash manual page (Linux man-pages project copy of the GNU Bash manual page). <https://man7.org/linux/man-pages/man1/bash.1.html>. Accessed 2026-12-08. States that Bash is a command language interpreter that executes commands read from the standard input, from a string, or from a file. Used in "Shell and Python".
10. *The Open Group Base Specifications Issue 7 (POSIX.1-2017), Shell and Utilities*: `cd` and `pwd` (The Open Group and IEEE). <https://pubs.opengroup.org/onlinepubs/9699919799/utilities/cd.html> and <https://pubs.opengroup.org/onlinepubs/9699919799/utilities/pwd.html>. Accessed 2026-12-08. State that `cd` changes the working directory of the current shell and that `pwd` writes an absolute pathname of the current working directory. Also *ls(1)* (GNU coreutils manual page), <https://man7.org/linux/man-pages/man1/ls.1.html>, accessed 2026-12-08: "list directory contents", the current directory by default. Used in "Shell and Python".
11. *uv documentation*, "Running commands in projects" and the command-line reference (Astral). <https://docs.astral.sh/uv/concepts/projects/run/> and <https://docs.astral.sh/uv/reference/cli/>. Accessed 2026-12-08. State that `uv run` runs a command in the project environment and that `--offline` disables network access. Used in "Shell and Python" and "Running a file".
12. *NumPy reference*, `numpy.zeros` and `numpy.ndarray.size` (NumPy documentation). <https://numpy.org/doc/stable/reference/generated/numpy.zeros.html> and <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.size.html>. Accessed 2026-12-08. Used in Problem 7 (snippet 001-15).


13. *The Python Tutorial*, "Interactive Mode" (Python 3.13, Python Software Foundation). <https://docs.python.org/3.13/tutorial/appendix.html#interactive-mode>. Accessed 2026-12-08. The new interactive shell accepts bare `exit` and `quit`; call parentheses are optional. Used in "The Python prompt". Item 1 also explains the blank line that ends a multi-line command.
14. *Built-in Functions* (Python 3.13). <https://docs.python.org/3.13/library/functions.html>. Accessed 2026-12-08. Documents `compile`'s filename label and mode, and `type`. Used to explain snippet 001-02. Item 2 documents string concatenation and tuple formation; item 6 documents `.parts` as a tuple and differing path case rules.
15. *tempfile — Generate temporary files and directories* and *contextlib — Utilities for with-statement contexts* (Python 3.13). <https://docs.python.org/3.13/library/tempfile.html> and <https://docs.python.org/3.13/library/contextlib.html#contextlib.chdir>. Accessed 2026-12-08. Used for snippet 001-09's temporary folder, cleanup and temporary change of directory.
16. *NumPy 2.5 reference*, `numpy.zeros`. <https://numpy.org/doc/2.5/reference/generated/numpy.zeros.html>. Accessed 2026-12-08. Defines `shape` as an integer or tuple of integers and `dtype` as the second argument. Used in Problem 7.
17. *The Python Language Reference*, "Simple statements", sections 7.1–7.3 (Python 3.13, Python Software Foundation). <https://docs.python.org/3.13/reference/simple_stmts.html>. Accessed 2026-12-08. Documents interactive expression display, suppression of `None`, assignment and assertions. Used in "The Python prompt" and "Where this lives in real systems". Item 2 was also opened for the second review to check comparisons and equal-precedence grouping.
18. *Command line and environment*, `-O` (Python 3.13). <https://docs.python.org/3.13/using/cmdline.html#cmdoption-O>. Accessed 2026-12-08. Documents removal of assertions in optimized mode. *The Python Tutorial*, "Handling Exceptions", <https://docs.python.org/3.13/tutorial/errors.html#handling-exceptions>, accessed 2026-12-08, explains how a handled error lets execution continue. Used in "Where this lives in real systems".

19. *The Python Language Reference*, "Lexical analysis", §2.4.1.1, "Escape sequences" (Python 3.13, Python Software Foundation). <https://docs.python.org/3.13/reference/lexical_analysis.html#escape-sequences>. Accessed 2026-12-09. The escape table gives `\n` the meaning "ASCII Linefeed (LF)". Used for snippet 001-16 and the distinction between source spelling and displayed text.
20. *Command line and environment*, "Interface options" (Python 3.13, Python Software Foundation). <https://docs.python.org/3.13/using/cmdline.html#interface-options>. Accessed 2026-12-09. With a file argument Python "reads and executes a script from that file". Used for the opening `try.py` route.
21. *The Python Tutorial*, "Interactive Input Editing and History Substitution" (Python 3.13). <https://docs.python.org/3.13/tutorial/interactive.html#tab-completion-and-history-editing>. Accessed 2026-12-09. "The history will be available again during the next interactive interpreter session." Used in "Running a file". Item 19 also documents how a blank line ends a multi-line instruction in the standard interactive interpreter; item 20 states that a script is parsed before execution.

22. *OpenMP API Specification 5.2*, §21.1.2, "OMP_NUM_THREADS" (OpenMP Architecture Review Board). <https://openmp.org/spec-html/5.2/openmpsu277.html>. Accessed 2026-12-09. Says the variable "sets the number of threads to use for parallel regions"; other settings also affect the team size. Used for the opening explanation of the shell prefix. The Python 3.13 interactive-mode page in item 13 was reopened on 2026-12-09; it distinguishes the classic basic interpreter from the newer interactive shell.

**Secondary sources to expand with**

- *The Missing Semester of Your CS Education*, lecture "Course overview + the shell" (MIT). <https://missing.csail.mit.edu/2020/course-shell/>. A fuller first hour with the shell: the prompt, paths, `cd`, `ls`, and how programs are found.
- *The Python Tutorial*, complete (Python Software Foundation). <https://docs.python.org/3.13/tutorial/index.html>. The official tutorial. Its first page says it is written for programmers who are new to Python, not for people new to programming, so read it beside this course's Python lessons 031 to 036, not in place of them.
- [Math Foundations 1A](../../../tutorial/00_math_foundations_1a_arithmetic.md) in this repository. The same arithmetic in smaller units, each with its own exercises.

**Unverified**

- The course's own commands `uv run --offline python --version` and `uv run --offline python labs/foundations/01_arithmetic.py` were not run while this layer was written (their first use creates an environment folder inside `prereq`). The transcripts in this layer use the repository's interpreter `.venv/bin/python` (Python 3.13.5), which was run.
- The GNU Bash Reference Manual at gnu.org could not be opened on 2026-12-08 (the server answered "429 Too Many Requests" three times), so it is not cited; items 9 and 10 above replace it.
- The folder `/home/…/file.oai` named in the original text does not exist on the machine where this layer was written. The course folder here is `prereq`.

[Next lesson](002_numbers_and_place_value.md) · [Course map](../../COURSE_MAP.md)
