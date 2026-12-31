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
# # Notebook 0p: Tracing Python programs, with a machine that checks your trace
#
# Companion to [Primer: tracing Python programs by hand](../tutorial/00_primer_python_tracing.md).
# The lesson's code is `code/day0/trace_steps.py`. It holds every example of the lesson in a dictionary `EXAMPLES` (one small program per name), a **line tracer** (`trace_code`, `trace_item`, `format_trace`) that runs a program and records, line by line, which names changed and what was printed, and `compare_prediction`, which scores a written prediction against the real output. This notebook imports that file (nothing is copied).
#
# The pattern of every section is the same:
# 1. a small program sits in a cell as text you can **edit**;
# 2. you write, in the same cell, the output you **predict** (one printed line per line of text);
# 3. the notebook prints the program with line numbers, the **machine-generated trace table**, and your prediction beside the real output, line by line.
#
# **What you can tinker with**
# - the text of every small program (change a number, a condition, a loop bound, a list) and your predicted output for it
# - which of the lesson's own examples is traced (by name)
# - the step limit that stops a loop which would never end
# - the four programs of the lesson's predict-then-check experiment, scored without revealing their output
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
# Prediction strings begin with `'''\` so their opening newline is not part of the prediction. Every line after that counts, including blank lines and spaces.
#
# **Run time:** about two seconds on a laptop CPU. The programs run inside the notebook; nothing is written to disk.
#
# **How to use each step.** Before each code cell there is a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Fill in `my_prediction` *before* you run the cell. After the cell, **What to notice** says what the trace shows. The predictions stored in this notebook are deliberately the *common wrong answer* in several places, so that you can see what a disagreement looks like; replace them with your own.

# %% [markdown]
# ## Step 0: import the lesson's tracer and build the helper `trace`
#
# The helper below does four things with a program given as text: prints it with line numbers; asks the lesson's tracer (`ts.trace_code`) for the rows of the trace table and prints them with `ts.format_trace`; prints what the program printed; and, if you gave a prediction, compares it with the real output line by line.
#
# **Say it aloud:** "trace this program": "run it one line at a time and write down what changed after each line".

# %%
import sys
sys.path.insert(0, "../code/day0")     # the lesson's script lives here

import linecache
import textwrap

import matplotlib.pyplot as plt
from IPython.display import Markdown, display
import trace_steps as ts
# %matplotlib inline

FILE_NAME = "my_program.py"            # the name the traced text pretends to be saved under


def compare(prediction, actual):
    """Print the predicted and the actual output side by side; return (lines that agree, lines in total)."""
    guess, real = prediction.splitlines(), actual.splitlines()
    total = max(len(guess), len(real))
    width = max([len("you predicted")] + [len(g) for g in guess]) + 2
    print(f"{'line':<5} {'you predicted':<{width}} {'the program printed':<28} same?")
    same = 0
    for i in range(total):
        g = guess[i] if i < len(guess) else "(nothing)"
        r = real[i] if i < len(real) else "(nothing)"
        ok = i < len(guess) and i < len(real) and guess[i] == real[i]
        same += ok
        print(f"{i + 1:<5} {g:<{width}} {r:<28} {'yes' if ok else 'NO'}")
    print(f"agreement: {same} of {total} lines")
    return same, total


def trace(program, prediction=None, max_steps=200):
    """Trace a program given as text. Returns (rows of the trace table, everything it printed)."""
    source = textwrap.dedent(program).strip("\n") + "\n"
    print("THE PROGRAM")
    for number, line in enumerate(source.splitlines(), 1):
        print(f"{number:>2} | {line}")
    try:
        code = compile(source, FILE_NAME, "exec")
    except SyntaxError as err:
        print(f"\nPython could not even start: SyntaxError on line {err.lineno}: {err.msg}")
        return [], ""
    linecache.cache[FILE_NAME] = (len(source), None, source.splitlines(True), FILE_NAME)   # lets the tracer show each line's text
    rows, printed = ts.trace_code(code, FILE_NAME, max_steps)
    print("\nTHE MACHINE'S TRACE TABLE")
    print(ts.format_trace(rows), end="")
    print("\nWHAT IT PRINTED")
    print(printed, end="" if printed.endswith("\n") or not printed else "\n")
    if prediction is not None:
        print("\nYOUR PREDICTION BESIDE THE REAL OUTPUT")
        compare(prediction, printed)
    return rows, printed


def trace_lesson(item, prediction=None, max_steps=200):
    """Trace one of the lesson's own examples, chosen by name."""
    return trace(ts.EXAMPLES[item], prediction, max_steps)


print(len(ts.EXAMPLES), "examples in the lesson:", ", ".join(ts.EXAMPLES))

# %% [markdown]
# **What to notice.** Each name on the list is a small program from the lesson. `trace_lesson("while")` traces that program; `trace(my_text)` traces any text you write.

# %% [markdown]
# ## T.1 The interpreter reads one statement, does it, and moves on
#
# Python runs a file from the top: it reads **one statement**, carries it out completely, then goes to the next. Nothing further down has happened yet, and nothing above is done again unless a loop or a call sends Python back.
#
# **Say it aloud:** read each line as an instruction: "print the text first", "bind the name x to two", "print the text second and then the value of x".
#
# **Predict first:** write the lines this program prints, in order, into `my_prediction`.

# %%
program = '''
print("first")
x = 2
print("second", x)
x = x + 5
print("third", x)
'''                                    # <- edit me: change the numbers, reorder the lines

my_prediction = '''\
first
second 2
third 7
'''                                    # <- edit me: one printed line per line

rows, printed = trace(program, my_prediction)

# %% [markdown]
# **How to read the trace table.** Each row is one line being run. `step` counts the rows. `line` is the line number in the program. `code` is the text of that line. `changes after the line` reports a newly bound name, a different object, or changed displayed contents, written `name → value`. Two separate objects can hold equal values; T.12 explains the distinction. `output` shows what that line printed, if anything.
#
# **What to notice.** The steps follow the line numbers in order, one at a time. A line that only prints changes no name; a line that only binds a name prints nothing.

# %% [markdown]
# ## T.2 and T.3 Values, their types, and names bound to values
#
# A **value** is a piece of data: `3`, `2.5`, `"hi"`, `True`. Every value has a **type** (`int`, `float`, `str`, `bool`) that decides what can be done with it. A **name** is a label **bound** to a value by `=`. The statement `a = b` binds `a` to the value `b` has *now*; it does not tie the two names together for the future.
#
# **Say it aloud:** `a = 5` is "a is bound to five" or "a becomes five". Never say "a equals five": `=` is an instruction, not a claim.
#
# **Predict first:** after the program below, what is `b`? Did changing `a` change it?

# %%
program = '''
a = 5
b = a
a = a + 1
print(a, b)
print(type(a), type(2.5), type("5"), type(a == b))
print("5" + "5", 5 + 5)
'''                                    # <- edit me

my_prediction = '''\
6 6
<class 'int'> <class 'float'> <class 'str'> <class 'bool'>
55 10
'''                                    # <- edit me (the stored first line is the common mistake)

rows, printed = trace(program, my_prediction)

# %% [markdown]
# **What to notice.** Look at the `changes` column on the line `a = a + 1`: only `a` changes. `b` was bound to the value 5 earlier and stays bound to it. The right-hand side of `=` is worked out first, using the values the names have at that moment; only then is the name on the left bound to the result.

# %% [markdown]
# ## T.4 The trace table: your own, then the machine's
#
# A **trace table** is the tool of this whole primer. On paper, make one column per name and one row per line run. After each line, write the new value of any name that changed. The last entry in each column is that name's current value.
#
# **Say it aloud:** "after line three, total is twelve; count is still three."
#
# **Predict first:** on paper, trace the program below row by row. Then compare your table with the machine's.

# %%
program = '''
price = 4
count = 3
total = price * count
count = count + 1
total = total + price
print(total, count)
'''                                    # <- edit me: change the numbers, add a line

my_prediction = '''\
16 4
'''                                    # <- edit me

rows, printed = trace(program, my_prediction)

# %% [markdown]
# **What to notice.** `total` is not recomputed when `count` changes on line 4. A name holds the value it was given until a later line binds it again. If your paper table has the same entries as the `changes` column, you traced it correctly.

# %% [markdown]
# ## T.5 Expressions and the order of operations
#
# An **expression** is anything Python can work out to a value. The order: parentheses first; then `**`; then `*`, `/`, `//`, `%` from left to right; then `+` and `-` from left to right; comparisons (`<`, `==`, ...) after arithmetic; then `not`, then `and`, then `or`.
#
# **Say it aloud:** `7 // 2` is "seven floor-divided by two"; `7 % 2` is "seven mod two", the remainder; `2 ** 3` is "two to the power three"; `==` is "is equal to" (a question, not a binding).
#
# **Predict first:** work out each printed value by hand, one operation at a time.

# %%
program = '''
print(2 + 3 * 4, (2 + 3) * 4)
print(7 / 2, 7 // 2, 7 % 2)
print(2 ** 3 ** 2, -3 ** 2)
print(1 + 2 == 3, 3 > 2 and 2 > 5, not 3 > 2 or 1 < 2)
'''                                    # <- edit me

my_prediction = '''\
14 20
3.5 3 1
64 9
True False True
'''                                    # <- edit me (the stored third line is the common mistake)

rows, printed = trace(program, my_prediction)

# %% [markdown]
# **What to notice.** `/` always gives a `float`. `**` groups from the right, and a minus sign in front is applied after the power. When a line in your prediction is marked `NO`, redo that expression one operation at a time, writing each intermediate value.

# %% [markdown]
# ## T.6 Strings, f-strings, and what `print` really does
#
# A **string** is text in quotes. `+` joins two strings; `*` repeats one. An **f-string** (`f"...{name}..."`) builds a string with values filled in. `print` writes text to the screen and **gives back `None`**: it shows a value, it does not hand one on.
# `len(name)` counts the characters in a string. `name[0]` selects its first character; `name[-1]` selects its last character. T.11 develops this indexing rule.
#
# **Say it aloud:** `f"total {x}"` is "the f-string total, then the value of x".
#
# **Predict first:** what does the last line print? (It prints two lines.)

# %%
program = '''
name = "Ada"
n = 3
print("hi " + name, "ab" * n)
print(f"{name} has {n} items, {n * 2} halves")
print(len(name), name[0], name[-1])
result = print("shown")
print(result)
'''                                    # <- edit me

my_prediction = '''\
hi Ada ababab
Ada has 3 items, 6 halves
3 A a
shown
shown
'''                                    # <- edit me (the stored last line is the common mistake)

rows, printed = trace(program, my_prediction)

# %% [markdown]
# **What to notice.** On the line `result = print("shown")` the table shows both an output and the change `result → None`. `print` did its job (text on the screen) and returned `None`, which is what `result` is bound to.

# %% [markdown]
# ## T.7 Choosing a path: `if`, `elif`, `else`, and truthiness
#
# `if` tests a condition. If it is true, the indented block under it runs and every `elif`/`else` of that chain is skipped. Otherwise Python tries the next `elif`, and finally `else`. **At most one** block of a chain runs. Values other than `True`/`False` also count: `0`, `""`, `[]` and `None` count as false; almost everything else counts as true.
#
# **Say it aloud:** "if score is at least ninety ... else if score is at least seventy ... otherwise ...".
#
# **Predict first:** which line numbers will appear in the trace, and which will be missing?

# %%
program = '''
score = 75
if score >= 90:
    grade = "A"
elif score >= 70:
    grade = "B"
elif score >= 50:
    grade = "C"
else:
    grade = "F"
print(grade)
items = []
if items:
    print("has items")
else:
    print("empty list counts as false")
'''                                    # <- edit me: try score = 95, 50, 10; put something in items

my_prediction = '''\
B
empty list counts as false
'''                                    # <- edit me

rows, printed = trace(program, my_prediction)

# %% [markdown]
# **What to notice.** The `line` column jumps: tests that fail appear, the blocks under them do not, and after one block has run the remaining `elif` tests are not even looked at. A score of 75 also satisfies `score >= 50`, but that test is never reached.

# %% [markdown]
# ## T.8 Repeating while a condition holds: `while`
#
# `while condition:` tests the condition. If true, the indented block runs, and then Python **goes back up** to test again. When the test is false, Python continues below the block. Something inside the block must change a name used in the condition, or the loop never ends.
# In the helper code below, `sum(...)` adds the supplied numbers, starting from zero. The expression inside it supplies a `1` for each trace row that meets the condition, so the sum counts those rows.
#
# **Say it aloud:** "while n is greater than zero: add n to total, then take one off n."
#
# **Predict first:** how many times is the condition tested? (It is one more than the number of times the block runs.)

# %%
program = '''
n = 3
total = 0
while n > 0:
    total = total + n
    n = n - 1
print(total)
'''                                    # <- edit me: try n = 5, or n = 0

my_prediction = '''\
6
'''                                    # <- edit me

rows, printed = trace(program, my_prediction)
tests = sum(1 for r in rows if r.kind == "line" and r.code.startswith("while"))
print(f"\nthe while line ran {tests} times; the block ran {tests - 1} times")

# %% [markdown]
# **What to notice.** The line number of the `while` keeps coming back in the `line` column: that is the loop. The final test is the one that fails, and it produces no change, only the jump to the line after the block.
#
# ### Picture: the path the interpreter takes through the lines
#
# The lesson describes "going back up" in words. The plot shows it: step number across, line number down (line 1 at the top, as in the file). Straight-line code is a staircase down; a loop is a sawtooth.

# %%
def plot_path(rows, title):
    """Draw which line ran at each step; lines run inside a call are drawn in a second colour."""
    steps = [(i, r.line, r.depth) for i, r in enumerate(rows, 1) if r.kind == "line"]
    if not steps:
        print("nothing to plot")
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [3, 1]})
    ax[0].plot([s[0] for s in steps], [s[1] for s in steps], "-", color="#bbbbbb", lw=1)
    for depth, colour in ((0, "#1f5fa8"), (1, "#c2541b"), (2, "#2a7f3f")):
        chosen = [s for s in steps if min(s[2], 2) == depth]
        if chosen:
            ax[0].plot([s[0] for s in chosen], [s[1] for s in chosen], "o", color=colour, ms=4,
                       label="the file itself" if depth == 0 else f"inside a call (depth {depth}{'+' if depth == 2 else ''})")
    last_line = max(s[1] for s in steps)
    ax[0].set(xlabel="step", ylabel="line number", title=title, yticks=range(1, last_line + 1))
    ax[0].invert_yaxis(); ax[0].grid(True, lw=0.3); ax[0].legend(fontsize=8)
    counts = {line: sum(1 for s in steps if s[1] == line) for line in range(1, last_line + 1)}
    ax[1].barh(list(counts), list(counts.values()), color="#999999")
    ax[1].set(xlabel="times run", title="how often each line ran", yticks=range(1, last_line + 1))
    ax[1].invert_yaxis()
    plt.tight_layout(); plt.show()


plot_path(rows, "the path through the while loop")

# %% [markdown]
# **What to notice.** Each tooth of the sawtooth is one trip round the loop. The bar chart on the right counts how often each line ran: the loop's lines many times, the lines outside it once.
#
# ### A loop that never ends, stopped by a step limit
#
# The lesson's example `while-forever` subtracts two each time, starting from five. It skips zero, so its `n != 0` condition never becomes false. The tracer stops it after `max_steps` lines.

# %%
max_steps = 12                         # <- edit me: how many lines to allow before stopping

rows, printed = trace_lesson("while-forever", max_steps=max_steps)

# %% [markdown]
# **What to notice.** In the `changes` column, `n` changes but never reaches zero. The last row (`!`) is the tracer giving up, not the program ending. In a terminal you would stop such a program with `Ctrl+C`.

# %% [markdown]
# ## T.9 Counting with `for` and `range`
#
# `range(n)` produces `0, 1, ..., n - 1`: it starts at 0 and **stops before** `n`. `range(a, b)` starts at `a` and stops before `b`. `for i in range(n):` binds `i` to each of those numbers in turn and runs the block once for each.
# With the default positive step, `range(n)` is empty when `n <= 0`, and `range(a, b)` is empty when `b <= a`.
#
# **Say it aloud:** `for i in range(1, 5):` is "for i from one up to but not including five".
#
# **Predict first:** does the sum include 5? What is `i` after the loop has finished?

# %%
program = '''
total = 0
for i in range(1, 5):
    total = total + i
print(total, i)
print(list(range(3)), list(range(2, 10, 3)), list(range(0)))
'''                                    # <- edit me: change range(1, 5) to range(1, 6), or range(5)

my_prediction = '''\
15 5
[0, 1, 2] [2, 5, 8] []
'''                                    # <- edit me (the stored first line is the off-by-one mistake)

rows, printed = trace(program, my_prediction)

# %% [markdown]
# **What to notice.** The `changes` column shows every value `i` takes; the stop value is never one of them. After a nonempty loop `i` keeps its last value. An empty loop makes no assignment to `i`: an old binding stays, or an unbound name stays unbound. Being one step out at the end of a range is called an **off-by-one error**, and the trace table is the quickest way to catch it.

# %% [markdown]
# ## T.10 and T.11 Looping over a list; positions, slices, and changing a list
#
# A **list** holds values in order. `for word in words:` binds `word` to each element in turn. `enumerate(words)` also hands you the position; `zip(a, b)` walks two lists in step. Positions start at 0; `items[-1]` is the last element; `items[1:3]` is a **slice** from position 1 up to but not including 3. `append` adds to the end of the *same* list.
#
# **Say it aloud:** `items[1:3]` is "items from one up to three"; `for i, w in enumerate(words)` is "for position i and element w in words".
#
# **Predict first:** write every printed line.

# %%
program = '''
words = ["to", "be", "or"]
for i, w in enumerate(words):
    print(i, w, len(w))
for w, n in zip(words, [3, 2]):
    print(w * n)
items = [10, 20, 30, 40]
items.append(50)
items[0] = 99
print(items[1:3], items[-1], len(items))
'''                                    # <- edit me

my_prediction = '''\
0 to 2
1 be 2
2 or 2
tototo
bebe
[20, 30] 50 5
'''                                    # <- edit me

rows, printed = trace(program, my_prediction)

# %% [markdown]
# **What to notice.** `zip` stopped after two rounds, because its shorter list ran out, and it said nothing about the unused third word. In the `changes` column the list `items` is shown again each time it is changed in place: same list, new contents.

# %% [markdown]
# ## T.12 Two names, one list: aliasing
#
# `b = a` does **not** copy a list. It binds a second name to the *same* list. A change made through either name is visible through both. To get an independent list, copy it: `a.copy()` or `a[:]`.
#
# **Say it aloud:** "b is another name for the same list as a"; "c is a copy of a".
#
# **Predict first:** after `b.append(4)`, what is `a`? What is `c`?

# %%
program = '''
a = [1, 2, 3]
b = a
c = a.copy()
b.append(4)
print(a, b, c)
print(a is b, a is c, a == c)
a = a + [5]
print(a, b)
'''                                    # <- edit me

my_prediction = '''\
[1, 2, 3] [1, 2, 3, 4] [1, 2, 3]
True False True
[1, 2, 3, 4, 5] [1, 2, 3, 4, 5]
'''                                    # <- edit me (the stored answers are the common mistakes)

rows, printed = trace(program, my_prediction)

# %% [markdown]
# **What to notice.** The tracer writes `(same object as ...)` next to a name whenever another name is bound to the very same list. Watch that note appear at `b = a`, and disappear at `a = a + [5]`: `+` builds a **new** list and binds `a` to it, so from then on `a` and `b` go their separate ways.

# %% [markdown]
# ## T.13 Dictionaries: looking a value up by its key
#
# A **dictionary** stores pairs `key: value`. `d[key]` looks a value up; `d[key] = value` adds or replaces a pair; `key in d` asks whether the key is present; `d.get(key, default)` looks up without failing. Asking for a missing key with `d[key]` stops the program with a `KeyError`.
#
# **Say it aloud:** `counts["a"]` is "counts at a"; `counts.get(ch, 0)` is "counts at ch, or zero if ch is not there".
#
# **Predict first:** what does the dictionary hold after the loop?

# %%
program = '''
counts = {}
for ch in "abca":
    counts[ch] = counts.get(ch, 0) + 1
print(counts)
print("a" in counts, "z" in counts, counts.get("z", 0))
print(counts["z"])
'''                                    # <- edit me: change the text; remove the last line to end without an error

my_prediction = '''\
{'a': 2, 'b': 1, 'c': 1}
True False 0
0
'''                                    # <- edit me (the stored last line is wrong on purpose)

rows, printed = trace(program, my_prediction)

# %% [markdown]
# **What to notice.** The dictionary grows one key at a time, in the order the keys first appear. The last row of the table starts with `!`: the program stopped with an error there, and nothing was printed for that line.

# %% [markdown]
# ## T.14 and T.15 Functions: defining is not calling; `return` is not `print`; the call frame
#
# `def name(parameters):` **defines** a function: Python stores the indented block under the name and runs none of it. **Calling** `name(arguments)` runs the block. Each call gets its own fresh set of names (a **call frame**): the parameters are bound to the arguments, names made inside vanish when the call ends, and `return value` hands `value` back to the place of the call. A function that reaches its end without `return` hands back `None`.
# An `if`, `for` or `while` block uses the surrounding scope; its indentation does not give it separate local names.
#
# **Say it aloud:** `area(3, 4)` is "call area with three and four". `return result` is "hand result back to the caller".
#
# **Predict first:** in which order do the line numbers run? Is the name `result` available on the last line?

# %%
program = '''
def area(width, height):
    result = width * height
    return result

def show(x):
    print("x is", x)

w = 3
total = area(w, 4) + area(2, 5)
print(total)
nothing = show(total)
print(nothing)
'''                                    # <- edit me: add print(result) at the end to see a NameError

my_prediction = '''\
22
x is 22
None
'''                                    # <- edit me

rows, printed = trace(program, my_prediction)
plot_path(rows, "defining, then calling: the path jumps up into the function and back")

# %% [markdown]
# **What to notice.** In the table, a `→` row marks a call starting, with the parameters and the values they were bound to; a `←` row marks the return and the value handed back; the bar `│` marks lines run inside a call. The names `width`, `height` and `result` appear only between `→` and `←`. In the plot, the orange points are the function's lines: the path leaps up to them at each call and comes back to the calling line.

# %% [markdown]
# ## T.16 Changing an argument versus returning a new value; default arguments
#
# A function receives the *same object* the caller passed, not a copy. If it changes a list in place (`items.append(x)`), the caller sees the change. If it builds a new list (`items + [x]`), the caller's list is untouched. A **default argument** is created **once**, when the `def` line runs, and is reused by every call that does not supply that argument: a list used as a default therefore remembers earlier calls.
#
# **Say it aloud:** "append changes the list in place"; "plus builds a new list".
#
# **Predict first:** what does the second call of `remember` print?

# %%
program = '''
def add_in_place(items, x):
    items.append(x)

def add_new(items, x):
    return items + [x]

def remember(item, seen=[]):
    seen.append(item)
    return seen

mine = [1, 2]
add_in_place(mine, 3)
other = add_new(mine, 4)
print(mine, other)
print(remember("a"))
print(remember("b"))
'''                                    # <- edit me

my_prediction = '''\
[1, 2, 3] [1, 2, 3, 4]
['a']
['b']
'''                                    # <- edit me (the stored last line is the common mistake)

rows, printed = trace(program, my_prediction)

# %% [markdown]
# **What to notice.** Inside `add_in_place` the tracer notes that `items` is the same object as `mine in the file`: one list, two names, in two frames. The default list of `remember` is created at the `def` line and is still there, one item longer, at the second call. The lesson's fix is the item `default-fixed`: use `None` as the default and make the list inside the function. Trace it with `trace_lesson("default-fixed")`.

# %% [markdown]
# ## T.17 Reading a traceback from the bottom up
#
# When Python cannot carry out a line, it stops and prints a **traceback**. Read it from the **bottom**: the last line names the kind of error and gives a message; the lines above show where it happened, innermost call last. The lesson has five small failing programs. Here the tracer shows the path up to the failure, and `ts.run_item` returns the traceback Python prints, which the cell displays as a block of text under the trace table.
#
# **Say it aloud:** "IndexError: list index out of range, in last_item, line two, called from line four."
#
# **Predict first:** before running, read the program and say which line fails and why.

# %%
item = "err-index"                     # <- edit me: one of err-name, err-type, err-index, err-key, err-zero

rows, printed = trace_lesson(item)
print("\nBELOW: WHAT PYTHON ITSELF PRINTS FOR THIS PROGRAM (read it from the bottom line upward)")
display(Markdown("```text\n" + ts.run_item(item) + "```"))    # shown as a text block, exactly as a terminal would show it

# %% [markdown]
# **What to notice.** The bottom line of the traceback and the `!` row of the trace table say the same thing. The lines above it in the traceback are the calls that were still running, outermost first; in the trace table those are the `→` rows that never got their `←` value.

# %% [markdown]
# ## T.18 Debugging: `print`, `assert`, and the debugger
#
# Three tools, from lightest to heaviest. A temporary **`print`** shows a value at one moment. An **`assert condition, message`** states something that must be true and stops the program at once, with your message, when it is not. The **debugger** (`pdb`) pauses a running program so that you can look at names and step line by line. A trace table is what the debugger would show you, written out in full.
#
# **Say it aloud:** `assert len(words) > 0, "need at least one word"` is "assert that the length of words is greater than zero; otherwise stop and say: need at least one word".
#
# **Predict first:** the program calls the function twice. Which call trips the assert?

# %%
rows, printed = trace_lesson("debug-assert")     # <- edit me: also try "debug-print"

# %% [markdown]
# **What to notice.** The first call runs to its `←` row. The second stops on the `assert` line itself, before any arithmetic, and the `!` row carries the message written in the program. Without the assert, the same call would fail a few lines later with a less helpful `ZeroDivisionError`.
#
# **About the debugger.** `pdb` needs a keyboard at a terminal, so this notebook does not start it. The lesson records a full session; the commands typed there are printed below so you can repeat them in a terminal.

# %%
print("commands typed at the (Pdb) prompt in the lesson's recorded session:")
print("  " + "   ".join(ts.PDB_COMMANDS))
print("\nthe program that session steps through (the lesson's item 'debug-pdb'):")
print(ts.numbered_source("debug-pdb"), end="")

# %% [markdown]
# ## T.19 A class in its smallest useful form
#
# A **class** describes a kind of object that carries its own data. `Counter()` makes a new object and runs `__init__` on it. Inside a method, `self` is the object the method was called on; `self.count` is that object's own `count`. Two objects of the same class have separate data.
#
# **Say it aloud:** `c.add(2)` is "call c's add method with two"; `self.count` is "self dot count": this object's count.
#
# **Predict first:** read the lesson's example below (it is printed first), then predict its single line of output.

# %%
my_prediction = '''\
'''                                    # <- edit me: write the line you expect the program to print

rows, printed = trace_lesson("class-counter", my_prediction)

# %% [markdown]
# **What to notice.** The tracer writes an object as `ClassName(attribute=value, ...)`, so you can watch each object's data change separately. Each method call is a call frame like any other, with `self` bound to the object in front of the dot.

# %% [markdown]
# ## T.20 Importing a module, and `if __name__ == "__main__":`
#
# `import greet` runs the file `greet.py` from top to bottom **once** and gives you its names as `greet.something`. Every file has a name `__name__`: it is `"__main__"` when the file is run directly and the module's own name when it is imported. Code under `if __name__ == "__main__":` therefore runs only when the file is the program you started.
#
# **Say it aloud:** "if dunder name equals dunder main": "if this file is being run directly".
#
# **Predict first:** the file `greet.py` prints its `__name__`. What does it print when run directly? When imported by another file?

# %%
print("greet.py:")
print(ts.numbered_source("greet"), end="")
print("\nrun directly (python greet.py) it prints:")
print(ts.run_item("greet"), end="")
print("\nuse_greet.py:")
print(ts.numbered_source("use-greet"), end="")
print("\nrun (python use_greet.py) it prints:")
print(ts.run_item("use-greet"), end="")

# %% [markdown]
# **What to notice.** The first line of each output comes from the same `print` in `greet.py`, with a different value of `__name__`. The guarded line ran in the first case only.

# %% [markdown]
# ## T.21 The whole program: counting characters and pairs
#
# The lesson ends with one program that uses everything: a string, two dictionaries, three loops, `range`, `get`, a running best. It counts each character of a word and each neighbouring pair of characters (a **bigram**), the first step toward a language model. Here it is as editable text with a different word, so the output is not the one printed in the lesson.
#
# **Say it aloud:** "for each position i, the pair is the character at i followed by the character at i plus one."
#
# **Predict first:** for the word below, write the two dictionaries and the most common pair. How many pairs does a word of `n` characters have?

# %%
program = '''
text = "mississippi"
char_counts = {}
for ch in text:
    char_counts[ch] = char_counts.get(ch, 0) + 1
bigram_counts = {}
for i in range(len(text) - 1):
    pair = text[i] + text[i + 1]
    bigram_counts[pair] = bigram_counts.get(pair, 0) + 1
best_pair = ""
best_count = 0
for pair, n in bigram_counts.items():
    if n > best_count:
        best_pair = pair
        best_count = n
print(char_counts)
print(bigram_counts)
print("most common pair:", best_pair, best_count)
'''                                    # <- edit me: change the word; change > to >= and see which pair wins a tie

my_prediction = '''\
{'m': 1, 'i': 4, 's': 4, 'p': 2}
'''                                    # <- edit me: add your second and third lines

rows, printed = trace(program, my_prediction, max_steps=400)
plot_path(rows, "three loops, one after another")
print(f"the trace has {len(rows)} rows for a word of {len('mississippi')} characters")

# %% [markdown]
# **What to notice.** The plot shows three sawtooth blocks, one per loop, with the third loop's `if` block visited only when a new best is found. With `>` the *first* pair to reach the top count keeps the title; with `>=` the *last* one would take it. The same counting, done over a large text instead of one word, is the bigram model of the later chapters.

# %% [markdown]
# ## The Do block: predict, then let the machine check you
#
# The lesson's experiment uses four of its programs: `mutable-default`, `aliasing`, `class-counter` and `bigrams`. Read each source (printed below, **not run**), type your predicted output between the triple quotes, and run the cell. The score is computed by the lesson's own `ts.compare_prediction`. With `reveal = False` only the score line is shown, so the real output stays hidden until you choose to see it.
# Each comparison uses the longer line count as its denominator. A position matches only if both lines exist and their complete text agrees. Extra predicted lines are errors. Keep each denominator when adding the scores; before and after totals can differ.
#
# **Predict first:** that is the whole exercise. One printed line per line of text.

# %%
predictions = {
    "mutable-default": '''\
''',                                   # <- edit me
    "aliasing": '''\
''',                                   # <- edit me
    "class-counter": '''\
''',                                   # <- edit me
    "bigrams": '''\
''',                                   # <- edit me
}
reveal = False                         # <- edit me: True shows the line-by-line comparison (and so the real output)

score, possible = 0, 0
for item, text in predictions.items():
    print(f"=== {item}")
    print(ts.numbered_source(item), end="")
    same, total, report = ts.compare_prediction(item, text)
    score, possible = score + same, possible + total
    print(report if reveal else report.splitlines()[-1])
    print()
print(f"your score: {score} matching line positions out of {possible}")

# %% [markdown]
# **What to notice.** The stored predictions are empty, so the stored score is zero: it is yours to raise. Record a "before" score now and an "after" score once you have traced each program on paper, as the lesson's Do block asks. Four programs and one reader describe your skill on these programs today, nothing more general.

# %% [markdown]
# ## Try it
#
# For each exercise, **write your prediction first**, then run the answer cell. Each answer is a trace.
#
# ### Try 1: swap two names
# Does `a = b` followed by `b = a` swap the two values? Predict the output, then find the line where the old value of `a` is lost.

# %%
program = '''
a = 1
b = 2
a = b
b = a
print(a, b)
a, b = 1, 2
a, b = b, a
print(a, b)
'''                                    # <- edit me
rows, printed = trace(program, "2 1\n2 1\n")     # <- edit me: the second argument is the prediction

# %% [markdown]
# ### Try 2: how many times does the inner line run?
# Two loops, one inside the other. Predict the number of printed lines and the last one.

# %%
program = '''
count = 0
for i in range(3):
    for j in range(i):
        count = count + 1
        print(i, j)
print("count", count)
'''                                    # <- edit me: change range(i) to range(i + 1)
rows, printed = trace(program)
inner = sum(1 for r in rows if r.kind == "line" and r.code.startswith("count = count"))
print(f"\nthe inner line ran {inner} times")
plot_path(rows, "a loop inside a loop")

# %% [markdown]
# ### Try 3: a list of lists made with `*`
# `[[0] * 2] * 3` looks like a 3-by-2 table of zeros. Change one cell and predict the result.

# %%
program = '''
table = [[0] * 2] * 3
table[0][0] = 7
print(table)
safe = [[0] * 2 for _ in range(3)]
safe[0][0] = 7
print(safe)
print(table[0] is table[1], safe[0] is safe[1])
'''                                    # <- edit me
rows, printed = trace(program, "[[7, 0], [0, 0], [0, 0]]\n[[7, 0], [0, 0], [0, 0]]\nFalse False\n")

# %% [markdown]
# ### Try 4: a function that changes a global name? No.
# Predict what the last line prints. Where does the `total` inside the function live?

# %%
program = '''
total = 10

def add_five(total):
    total = total + 5
    return total

result = add_five(total)
print(total, result)
'''                                    # <- edit me
rows, printed = trace(program, "15 15\n")

# %% [markdown]
# ### Try 5: find the bug with a trace
# This function should return the largest number in a list. It gives a wrong answer for the list below. Trace it, find the row where the table first disagrees with what *should* happen, and fix one line.

# %%
program = '''
def largest(numbers):
    best = 0
    for x in numbers:
        if x > best:
            best = x
    return best

print(largest([-5, -2, -9]))
'''                                    # <- edit me: the fix is to start from numbers[0] instead of 0
rows, printed = trace(program, "-2\n")

# %% [markdown]
# **Where next.** Return to the lesson's "Act" block and record your before and after scores. From here on, whenever a program surprises you, trace it: on paper first, then with `trace(...)` in this notebook or `python code/day0/trace_steps.py --item NAME --trace` in a terminal.
