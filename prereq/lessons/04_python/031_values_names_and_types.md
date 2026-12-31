# 031 Values, names, and types

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each line of Python, how to think about it, a trace by hand with no step skipped, the same thing run in Python line by line, and a picture. In a Python lesson "by hand" means **tracing**: you write a table that records, after each line, which name refers to which object, and only then do you run the program to check the table. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The outputs in this layer come from Python 3.13.5, the interpreter installed in this repository, and each rule of the language is quoted from the Python 3.13 documentation with its link.

## Prerequisites

You need the arithmetic, signed numbers, fractions, and functions from lessons 001–008. The preceding mathematics chapters provide applications, but no linear algebra is needed to learn this Python sequence. Use the course's Python 3.14 environment. A Python block is program text, not a shell command: put it in a `.py` file and run that file with `uv run --offline python your_file.py` from the course root. Run each block independently. Do not type the Markdown fences or an interpreter's `>>>` prompt into the file.

## Learning goals

Trace assignments without confusing them with equations. Distinguish a name, an object, a value, and a type. Choose numeric and text operations deliberately, interpret comparisons and truth values, and separate a mathematical value from its stored approximation. Explain why successfully executing an expression does not establish its scientific meaning.

## A program evaluates expressions in an order

An **expression** asks Python to produce a value: `2 + 3`, `price * count`, and `count >= 0` are examples. A **statement** performs an instruction, such as assigning a result to a name. A **literal** writes a value directly: `3` is an integer literal and `"three"` is a string literal. A **string** represents text. Either matching single or matching double quotation marks can surround it.

**Before the first assignment.** An **object** is an entity Python uses to represent data. It has a **value** (the information, such as three), a **type** (the kind of behavior, such as integer arithmetic), and an **identity** (which particular object it is). A name refers to an object; it is not the object itself. The next section separates these three properties with examples.

Python normally executes these statements from top to bottom. In `x = 3`, it evaluates the right side and binds the name x to the resulting object. In `x = x + 1`, the right-side x refers to the old value; only after adding one is the name rebound. This is a state change, not an impossible mathematical assertion that a number equals itself plus one.

A **name** identifies an object within a scope, a region in which that name can be used. Names such as `record_count` communicate an intended role. Names are case sensitive: `Count` and `count` differ. Use letters, digits, and underscores, with no digit at the beginning. Avoid replacing built-in names such as `print`, `int`, or `sum` with your own values.

Predict every printed line before executing:

```python
x = 3
y = 2 * x + 1
x = x + 1
print(x)
print(y)
x = 10
print(x, y)
```

The output is `4`, `7`, and `10 7`, on three lines. `print` is a built-in **function**: parentheses call it with the supplied **arguments**. Commas separate arguments, and this use of print separates their displayed values by a space. Assigning a new x does not rerun the earlier statement that calculated y. To recompute y, evaluate its expression again. Explain aloud which value x had when each expression ran, then change the first assignment to zero and predict the new trace.

### Step by step: a program evaluates expressions in an order

This part takes the section above one idea at a time: what an expression, a statement and a literal are; the two actions inside one assignment; how to trace a program in a table; what a name is allowed to look like; and what a call to `print` does.

#### Idea 1: expression, statement, literal

**Say it aloud.** Read `2 + 3` as "two plus three". By meaning: "an expression; Python works it out and produces the value five." Read `price * count` as "price times count". By meaning: "look up the object that the name price refers to, look up the object that the name count refers to, multiply them, produce the product." Read `count >= 0` as "count is greater than or equal to zero". By meaning: "a question with a yes-or-no answer; it produces `True` or `False`." Read `x = 3` as "x gets three" or "bind x to three". Do not read it as "x equals three": in Python the word "equals" belongs to `==`, which asks a question.

**How to think about it.** Ask these questions in order about any piece of Python.

1. *Does it produce a value?* If yes, it is an **expression**. `2 + 3` produces `5`. `"three"` produces a piece of text. A name alone, such as `price`, is also an expression: it produces the object the name refers to.
2. *What instruction does the statement perform?* A **statement** is an instruction. `x = 3` is an assignment statement: it binds a name and is not itself an expression. An expression used alone also forms a statement, called an **expression statement**. For example, the line `print(3)` evaluates a call expression. Producing a value and having an effect are not opposites.
3. *Is the value written out directly, with nothing to work out?* A **literal** does this: `3`, `12.5` and `"three"` are literals. `True`, `False` and `None` are built-in constants written with reserved **keywords**, rather than literals in the reference's lexical grammar. They also name fixed values directly. `2 + 3` is not a literal: it has to be worked out.
4. *What is the smallest example?* The one-character program `3` is an expression statement containing one literal expression. The program `x = 3` is one statement that contains one expression (the literal `3`) on its right side.
5. *What is it not saying?* Producing a value does not mean leaving everything unchanged. An expression may also have an **effect**, such as printing text or changing stored data. A function call is an expression, and its effects depend on the function. The bare arithmetic expression `2 + 3` has no such effect: alone in a file, it produces `5`, which is discarded. To keep that result, bind a name to it; to see it, pass it to `print`.

To **evaluate** an expression means to work it out and produce its value. The word is used in every later section.

**In Python, line by line.** The snippet below contains six calls to `print(...)`, two assignments, and one bare expression on the last line.

<!-- run:031-01 -->
```python
print(2 + 3)
price = 4
count = 3
print(price * count)
print(count >= 0)
print(3)
print("three")
print('three' == "three")
2 + 3
```
<!-- out:031-01 -->
```text
5
12
True
3
three
True
```

Line by line:

- `print(2 + 3)` evaluates the expression `2 + 3` to `5` and then shows `5`. Say: "print two plus three."
- `price = 4` is an assignment statement. After it the name `price` refers to the integer `4`. Nothing is shown. Say: "price gets four."
- `count = 3` binds `count` to the integer `3`. Say: "count gets three."
- `print(price * count)` looks up `price` (4), looks up `count` (3), multiplies, and shows `12`.
- `print(count >= 0)` asks whether 3 is at least 0. The answer is the value `True`, and `print` shows it.
- `print(3)` shows the integer literal three. `print("three")` shows the string literal. Notice that the quotation marks are not shown: they belong to the way you write the text in the program, not to the text.
- `print('three' == "three")` asks whether the two pieces of text are equal. Single quotation marks and double quotation marks write the same string, so the answer is `True`. The Python tutorial says strings "can be enclosed in single quotes (`'...'`) or double quotes (`"..."`) with the same result" ([An informal introduction to Python](https://docs.python.org/3.13/tutorial/introduction.html#text)).
- The last line, `2 + 3`, is an expression used as a statement. Python evaluates it and discards the result. The program has seven lines that could show something and there are six lines of output.

**A call has a result and can have an effect.** `print(3)` displays the number and returns `None`, Python's value for no meaningful result here. Say `result = print(3)` as "call print with three, then bind result to what the call returns". Predict both output lines.

<!-- run:031-31 -->
```python
result = print(3)
print(result)
```
<!-- out:031-31 -->
```text
3
None
```

The first line displays `3` while evaluating the right side, then binds `result` to `None`. The second line displays that returned value. Discarding a call's return value does not undo its effects. Calls that change a list's contents appear in lesson 033.

#### Idea 2: one assignment is two actions, in a fixed order

The rule comes from the language reference: "An assignment statement evaluates the expression list ... and assigns the single resulting object to each of the target lists, from left to right" ([Assignment statements](https://docs.python.org/3.13/reference/simple_stmts.html#assignment-statements)). For one name on the left, the same page says "the name is bound to the object" and "The name is rebound if it was already bound." To **bind** a name is to make it refer to an object. To **rebind** it is to make the same name refer to a different object.

**Say it aloud.** Read `x = x + 1` symbol by symbol as "x gets x plus one". By meaning, say both actions: "first evaluate the right side with the x we have now; then make the name x refer to that result." Do not say "x equals x plus one". As a statement of mathematics that sentence is false for every number, and saying it trains you to read `=` as a claim.

**How to think about it.** For every assignment, ask these questions in order.

1. *What is on the right of the `=`?* An expression. Evaluate it completely before you look at the left side.
2. *Which names does the right side use, and what do they refer to at this moment?* Read the values from the last row of your trace table. A name used on the right must already be bound, or Python stops with a `NameError`: an error that reports an unbound name. Idea 5 below shows the message and explains how Python reports errors.
3. *What single object is the result?*
4. *Which name is on the left?* Make that name refer to the result. If the name already referred to something, the old arrow is removed and a new arrow is drawn.
5. *What stays the same in these numeric examples?* Every other name and object. Binding the name `x` changes its reference. In a more general assignment, also check whether evaluating the right side has effects.
6. *What is it not saying?* It does not record a formula. After `y = 2 * x + 1`, the name `y` refers to a number. Python keeps no memory that the number came from `x`.

**By hand, every step.** Evaluate the single statement `x = x + 1` when `x` refers to `3`.

1. Find the `=`. The right side is `x + 1`. (Rule: the right side is evaluated first.)
2. Look up `x`. It refers to `3`. The right side becomes `3 + 1`. (Rule: a name used in an expression produces the object it refers to.)
3. Add: `3 + 1` is `4`. The right side has produced the object `4`. (Integer addition.)
4. Bind: the name on the left is `x`. Remove the arrow from `x` to `3`. Draw an arrow from `x` to `4`. (Rule: "The name is rebound if it was already bound.")
5. Nothing is printed, because an assignment shows nothing.

Check by a different route: the statement must leave `x` one larger than before. Before, `x` was 3; after, `x` is 4; `4 - 3 = 1`. The check agrees.

#### Idea 3: the trace table

A **trace table** has one row for each line that runs, in the order it runs. Each row records the line number, what is evaluated, what each name refers to after the line, and what the line prints. The **state** of a program at some moment is the full list of its names together with the objects they refer to at that moment. A row of a trace table is a picture of the state.

**By hand, every step.** Trace the seven-line program from the section. Number the lines 1 to 7. Write "unbound" for a name that has not been assigned yet.

| Step | Line | What is evaluated | `x` refers to | `y` refers to | Printed |
| --- | --- | --- | --- | --- | --- |
| 1 | `x = 3` | the literal `3` | 3 | unbound | |
| 2 | `y = 2 * x + 1` | `2 * 3 + 1`, then `6 + 1`, then `7` | 3 | 7 | |
| 3 | `x = x + 1` | `3 + 1`, then `4` | 4 | 7 | |
| 4 | `print(x)` | `x`, which is `4` | 4 | 7 | `4` |
| 5 | `print(y)` | `y`, which is `7` | 4 | 7 | `7` |
| 6 | `x = 10` | the literal `10` | 10 | 7 | |
| 7 | `print(x, y)` | `x` is `10`, `y` is `7` | 10 | 7 | `10 7` |

The steps one at a time, with the rule beside each:

1. Line 1. Right side: the literal `3`. Bind `x` to it. `y` has no arrow yet. (Assignment: evaluate, then bind.)
2. Line 2. Right side: `2 * x + 1`. Look up `x`: 3. Multiplication is done before addition (the grouping rule of lesson 003), so compute `2 * 3 = 6` first, then `6 + 1 = 7`. Bind `y` to 7. The column for `x` does not change: reading a name does not change it.
3. Line 3. Right side: `x + 1`. Look up `x`: 3. Compute `3 + 1 = 4`. Rebind `x` to 4. The column for `y` does not change, because line 2 is not run again. This is the row where the spreadsheet model fails: a spreadsheet would now show 9 for `y`.
4. Line 4. `print(x)` looks up `x` (4) and shows `4`. No name changes.
5. Line 5. `print(y)` looks up `y` (7) and shows `7`.
6. Line 6. Right side: the literal `10`. Rebind `x` to 10.
7. Line 7. `print(x, y)` looks up both names and shows `10 7`, with one space between the two values.

Check by a different route: read the "Printed" column from top to bottom. It gives `4`, `7`, `10 7`, the three lines the section announced.

**In Python, line by line.** The snippet is the same program with an extra `print` after each assignment, so the machine fills in the trace table for you. The words inside quotation marks are labels that `print` shows unchanged.

<!-- run:031-02 -->
```python
x = 3
print("after line 1: x is", x)
y = 2 * x + 1
print("after line 2: x is", x, "and y is", y)
x = x + 1
print("after line 3: x is", x, "and y is", y)
print(x)
print(y)
x = 10
print("after line 6: x is", x, "and y is", y)
print(x, y)
```
<!-- out:031-02 -->
```text
after line 1: x is 3
after line 2: x is 3 and y is 7
after line 3: x is 4 and y is 7
4
7
after line 6: x is 10 and y is 7
10 7
```

Line by line:

- `x = 3` binds `x` to 3. The next line shows the state: `x` is 3. `y` cannot be printed yet; it is unbound.
- `y = 2 * x + 1` evaluates `2 * 3 + 1` to 7 and binds `y`. Say: "y gets two times x plus one, which is seven now."
- `x = x + 1` evaluates `3 + 1` to 4 and rebinds `x`. The line after it shows that `y` is still 7.
- `print(x)` and `print(y)` are the two lines of the original program. They show `4` and `7`.
- `x = 10` rebinds `x`. The label line shows `x` is 10 and `y` is still 7.
- `print(x, y)` shows `10 7`.

Compare the four "after line" rows with the table you wrote by hand. They are the same rows.

Now do what the section asks: change the first assignment to zero, predict, then run. Prediction by the same table: after line 1, `x` is 0; line 2 gives `2 * 0 + 1 = 1` for `y`; line 3 gives `0 + 1 = 1` for `x`; the program prints `1`, then `1`, then `10 1`.

<!-- run:031-03 -->
```python
x = 0
y = 2 * x + 1
x = x + 1
print(x)
print(y)
x = 10
print(x, y)
```
<!-- out:031-03 -->
```text
1
1
10 1
```

The prediction holds. Notice that the first two printed lines are both `1` but for different reasons: the first is `0 + 1` and the second is `2 * 0 + 1`. Equal output from two lines does not mean the two lines computed the same thing.

**Picture.** Look first at the left panel and read the panels from left to right. Each panel is the state after one assignment. On the left of a panel are the names, drawn as rounded labels. On the right are the objects, drawn as rectangles with their type written above the value. An arrow from a name to an object means "this name refers to this object". In the second panel `y` gains an arrow to `7`. In the third panel the arrow from `x` moves from `3` to `4`; the arrow from `y` does not move, and no arrow joins `y` to `x`. The object `3` is drawn dashed and grey once no name refers to it: the program can no longer reach it. In the fourth panel the arrow from `x` moves again, to `10`. Conclude: each assignment shown here moves one name's arrow. These numeric right sides change no existing object, and binding a name creates no link between two names. The picture models assignment to names; assignment to a collection entry is taught in lesson 033.

![Four panels showing the names x and y as labels with arrows to integer objects after each of the four assignments; the arrow from x moves from 3 to 4 to 10 while the arrow from y stays on 7](../../figures/031_names_and_objects.png)

#### Idea 4: two names can refer to one object, and rebinding one does not move the other

The execution model in the reference begins: "Names refer to objects. Names are introduced by name binding operations" ([Naming and binding](https://docs.python.org/3.13/reference/executionmodel.html#naming-and-binding)). An assignment `b = a` evaluates the right side, which produces the object `a` refers to, and binds `b` to that same object. No copy is made.

**Say it aloud.** Read `b = a` as "b gets a". By meaning: "make the name b refer to the object that a refers to now." Do not say "b becomes a" or "b is linked to a": the names are not joined. Each has its own arrow.

**In Python, line by line.** The operator `is` asks "do these two expressions produce the very same object?" Section four of this lesson returns to it. Here it is used as a measuring instrument for arrows.

<!-- run:031-04 -->
```python
a = 1000
b = a
print(a is b)
b = b + 1
print(a, b)
print(a is b)
```
<!-- out:031-04 -->
```text
True
1000 1001
False
```

Line by line:

- `a = 1000` binds `a` to the integer object 1000.
- `b = a` binds `b` to the same object. There is still one object and now two arrows point at it.
- `print(a is b)` shows `True`: both names refer to one object.
- `b = b + 1` evaluates `1000 + 1`, which produces a new object 1001, and rebinds `b` to it. The object 1000 is not changed (an integer cannot be changed), and the arrow from `a` is not touched.
- `print(a, b)` shows `1000 1001`.
- `print(a is b)` shows `False`: the two names now refer to two different objects.

The trace table for this program has a column that the earlier one did not need, "same object?":

| Step | Line | `a` refers to | `b` refers to | Same object? |
| --- | --- | --- | --- | --- |
| 1 | `a = 1000` | 1000 | unbound | |
| 2 | `b = a` | 1000 | 1000 | yes |
| 3 | `b = b + 1` | 1000 | 1001 | no |

#### Idea 5: what a name may look like, and which names to leave alone

The reference states the rule for the characters in a name (the reference calls a name an **identifier**): "the valid characters for identifiers include the uppercase and lowercase letters `A` through `Z`, the underscore `_` and, except for the first character, the digits `0` through `9`", and "Case is significant" ([Identifiers and keywords](https://docs.python.org/3.13/reference/lexical_analysis.html#identifiers)).

**ASCII and Unicode.** ASCII is a character standard that includes the unaccented letters `A`–`Z` and `a`–`z`, digits, punctuation and control characters. Unicode is a wider character standard that includes ASCII and letters from many writing systems, such as the Greek `π`. A name such as `count2` uses only ASCII characters; `π` is a legal Python name outside that set. Python's [Unicode HOWTO](https://docs.python.org/3.13/howto/unicode.html) explains the distinction.

**How to think about it.** Ask three questions about a name before you type it.

1. *Is it legal?* For the ASCII names used here, use letters, digits and underscores; the first character must not be a digit. Also exclude reserved **keywords**, such as `for`, `and`, `True` and `None`. Python uses these words for its grammar or fixed constants; `for = 5` raises `SyntaxError`. `record_count` and `count2` are legal. `2count` and `record-count` are not: Python reads the second as "record minus count". Python also permits many non-ASCII letters; the reference gives the full Unicode rule.
2. *Does it already mean something?* `print`, `int`, `str`, `sum`, `type`, `round`, `min` and `max` are **built-in names**: Python binds them to useful functions before your program starts. They are ordinary names, so you are able to rebind them, and then your program has lost the function.
3. *Does it say what the object is for?* `record_count` tells a reader the role. `n2` does not.

**Common mistake.** Four wrong moves with names, each with the real message Python gives. An error in Python is reported by an **exception**: an object that describes what went wrong. If nothing handles it, the program stops and prints the message. To show the message and keep going, the snippet uses `try` and `except`, which lesson 001's step-by-step layer introduced: Python runs the indented lines under `try:`; if an error of the named kind happens there, Python jumps to the indented lines under `except`, where `e` refers to the exception object. The tutorial describes it: "If an exception occurs during execution of the try clause, the rest of the clause is skipped. Then, if its type matches the exception named after the except keyword, the except clause is executed" ([Handling exceptions](https://docs.python.org/3.13/tutorial/errors.html#handling-exceptions)). The built-in function `compile` checks whether a piece of text is legal Python without running it. In `compile("2count = 5", "typed_line", "exec")`, the first argument is the source text. The second is a label for error reports; it does not open or create a file. The mode `"exec"` says the text contains statements. It does not execute them. In `e.msg`, the dot looks up the **attribute** named `msg` inside the error object `e`; that attribute holds the error message. The built-in `int("12")` converts the string `"12"` to the integer `12`. The next section teaches conversion; the final section returns to attribute lookup.

<!-- run:031-05 -->
```python
try:
    print(total)
except NameError as e:
    print("NameError:", e)

count = 5
try:
    print(Count)
except NameError as e:
    print("NameError:", e)

int = 7
try:
    print(int("12"))
except TypeError as e:
    print("TypeError:", e)
del int
print(int("12"))

try:
    compile("2count = 5", "typed_line", "exec")
except SyntaxError as e:
    print("SyntaxError:", e.msg)

try:
    compile("x + 1 = y", "typed_line", "exec")
except SyntaxError as e:
    print("SyntaxError:", e.msg)
```
<!-- out:031-05 -->
```text
NameError: name 'total' is not defined
NameError: name 'Count' is not defined
TypeError: 'int' object is not callable
12
SyntaxError: invalid decimal literal
SyntaxError: cannot assign to expression here. Maybe you meant '==' instead of '='?
```

What each block shows, how to notice it, and the repair:

- *Using a name before binding it.* `total` was never assigned, so the first message is a `NameError`: "Raised when a local or global name is not found" ([Built-in exceptions](https://docs.python.org/3.13/library/exceptions.html#NameError)). Notice it by the trace table: the column for `total` says "unbound" on that row. Repair: assign the name on an earlier line.
- *Wrong case.* `count` is bound and `Count` is not. They are two different names. Notice it by reading the message: it quotes the exact spelling Python looked for. Repair: use one spelling everywhere.
- *Rebinding a built-in name.* After `int = 7` the name `int` refers to the integer 7, so `int("12")` asks the number 7 to act as a function, and Python answers that an `int` object is "not callable". Notice it when a function that worked ten lines earlier stops working. Repair: pick another name. The statement `del int` removes the name this program bound, and the built-in function becomes visible again; the last line of that block shows `12`.
- *An illegal name, and an assignment written backwards.* `2count` starts with a digit; Python tries to read a number and reports an invalid literal. `x + 1 = y` puts an expression on the left of `=`; only a name (or another place that can hold a reference) is allowed there, and the message itself suggests `==`. Repair: the name goes on the left, the expression on the right: `y = x + 1`.

#### Idea 6: `print` is a function, and a call has arguments

**Say it aloud.** Read `print(x, y)` as "print x comma y" or "call print with x and y". By meaning: "evaluate x, evaluate y, hand both objects to the function print, which shows them on one line with a space between." The names `x` and `y` are not handed over; the objects they refer to are.

**How to think about it.** A **function** is an object that does a job when it is **called**. The parentheses after a name are what call it. The expressions inside the parentheses, separated by commas, are the **arguments**: Python evaluates each one first, then gives the resulting objects to the function. The documentation for `print` says: "Print objects to the text stream file, separated by sep and followed by end" ([`print`](https://docs.python.org/3.13/library/functions.html#print)). With nothing else specified the separator is one space and the end is a new line. Ask: how many argument expressions are there, and what does each evaluate to at this moment? For the explicit arguments used here, empty parentheses mean zero arguments: `print()` prints only a new line. A trailing comma adds no argument: `print(x,)` has one. When the list is nonempty and has no trailing comma, count the commas at the top level and add one.

`print(x, y)` with `x` at 10 and `y` at 7 has two arguments, 10 and 7, and shows `10 7`. `print(x + y)` has one argument, the result 17, and shows `17`. `print("x", x)` has two arguments, the one-letter string and the number, and shows `x 10`.

**Why a researcher cares.** Every training script is a list of statements that change state: a step counter, a running loss, the model's weights. When a result looks wrong, the method that finds the cause is the one in this section: pick a line, write down what every name refers to before it, evaluate the right side with those values, and compare with what the machine holds. The main tutorial teaches the same table in [Day 0 primer: read, trace and debug a Python program](../../../tutorial/00_primer_python_tracing.md) (sections T.3 "Names are bound to values" and T.4 "The trace table"). A common research bug is the spreadsheet model: a learning rate is computed from `step` once, before the loop, and never recomputed, so the schedule is silently constant. In `code/transformer.py` the schedule is a function, `noam_lr(step, ...)` (line 318), so that the expression on line 321 is evaluated again with the current `step` each time it is called.

## An object's type determines supported behavior

An **object** has identity, type, and value. Its **type** supplies its kind of behavior; its **value** is the information represented. Two objects can have equal values while being different objects, a distinction we will inspect with collections. A name does not permanently acquire the type of the first object assigned to it. Python permits `result = 3` followed by `result = "missing"`, but such changing meanings can make a program harder to understand.

| Type | Example | Intended role in these lessons |
| --- | --- | --- |
| `int` | `12` | Exact whole-number arithmetic, within available memory |
| `float` | `12.5` | Finite-precision numerical approximation |
| `str` | `"12"` | Text, even when its characters look numeric |
| `bool` | `True` | A truth value; the other is `False` |
| `NoneType` | `None` | A distinguished value often used for absence |

The function `type(value)` reports a type. A **conversion** explicitly requests a representation, such as `int("12")` or `str(12)`. Conversion is not validation of an entire data contract. Converting a negative count to an integer does not make it a valid nonnegative count. Converting `3.9` with int discards the fractional part toward zero; it does not round to the nearest integer.

```python
text = "12"
number = int(text)
print(type(text))
print(type(number))
print(text + "3")
print(number + 3)
print(int(-3.9))
print(str(number) == text)
```

Expect `<class 'str'>`, `<class 'int'>`, `123`, `15`, `-3`, and `True`. Adding strings concatenates their text; adding integers performs arithmetic. Python does not interpret `"12" + 3` as either operation automatically: it raises a type error. Do not infer the type solely from what print displays: integer twelve and text twelve can look the same. The [official built-in function reference](https://docs.python.org/3.14/library/functions.html#int) specifies int's conversion behavior.

Booleans are a special case: bool is a subtype of int, and `True == 1` is true. Some APIs deliberately accept that numeric behavior. A strict record-count contract may instead require `type(count) is int`, excluding Boolean values. We will teach such contracts explicitly rather than treating every numerically equal value as interchangeable.

### Step by step: an object's type determines supported behavior

This part takes the section above one idea at a time: the three things every object has; how to read a type; why the same `+` does two different jobs; what a conversion does and does not do; and why `True` passes for the number one.

#### Idea 1: every object has an identity, a type and a value

The data model in the language reference says: "Every object has an identity, a type and a value. An object's identity never changes once it has been created; you may think of it as the object's address in memory." It continues: "An object's type determines the operations that the object supports (e.g., 'does it have a length?') and also defines the possible values for objects of that type" ([Objects, values and types](https://docs.python.org/3.13/reference/datamodel.html#objects-values-and-types)).

**Say it aloud.** Read `type(12)` as "type of twelve". By meaning: "ask the object twelve what kind of thing it is." Read the answer `<class 'int'>` as "class int", and say "twelve is an int" or "twelve has type int". In this course **class** and **type** name the same thing. Read `a is b` as "a is b". By meaning: "a and b refer to one and the same object." Read `a == b` as "a equals b" or "a double-equals b". By meaning: "the value of a's object is the same as the value of b's object."

**How to think about it.** For any object, ask three separate questions and expect three separate answers.

1. *Which object is it?* That is its **identity**. Two names either refer to the same object or to two objects. The operator `is` answers this question.
2. *What kind of object is it?* That is its **type**. The type fixes which operations exist: an `int` can be divided; a `str` cannot. The function `type` answers this question.
3. *What information does it hold?* That is its **value**. The operator `==` compares values.
4. *What is fixed and what varies?* For one object, the identity and the type never change. For the types of this lesson (`int`, `float`, `str`, `bool`, `NoneType`) the value never changes either: these objects are **immutable**, which means "cannot be changed after creation". What varies in a program is which object a name refers to.
5. *What is the smallest example?* The literal `12` produces an object whose type is `int` and whose value is twelve.
6. *What is it not saying?* A name has no type. A name is a label; the object it refers to has the type. That is why `result = 3` followed by `result = "missing"` is allowed: the label moved from an `int` object to a `str` object.

**In Python, line by line.**

<!-- run:031-06 -->
```python
print(type(12))
print(type(12.5))
print(type("12"))
print(type(True))
print(type(None))
print(12, "12")
print(type(12) is type("12"))
result = 3
print(type(result))
result = "missing"
print(type(result))
```
<!-- out:031-06 -->
```text
<class 'int'>
<class 'float'>
<class 'str'>
<class 'bool'>
<class 'NoneType'>
12 12
False
<class 'int'>
<class 'str'>
```

Line by line:

- The first five lines ask for the types of five values: three literals and the constants `True` and `None`. The answers match the table in the section, row by row: `int`, `float`, `str`, `bool`, `NoneType`.
- `print(12, "12")` shows `12 12`. The integer twelve and the two-character text look identical when printed. Printing shows a value's written form and hides its type.
- `print(type(12) is type("12"))` shows `False`: the two types are different objects. This is how to tell the two apart when the printed form cannot.
- `result = 3` binds the name to an `int`; `type(result)` reports `int`. `result = "missing"` rebinds the same name to a `str`; `type(result)` now reports `str`. The name did not "change type". It refers to a different object, and that object has a different type.

A semicolon separates simple statements on one line: `a = 1; b = 1` runs `a = 1` and then `b = 1`, just as two separate lines would.

Two objects can hold equal values and still be two objects. For the immutable types of this lesson Python is free to reuse one object wherever an equal value is needed; the reference says that after `a = 1; b = 1`, "a and b may or may not refer to the same object with the value one, depending on the implementation." So an experiment with `is` on two equal integers proves nothing. The same paragraph gives a case that is guaranteed: "after `c = []; d = []`, c and d are guaranteed to refer to two different, unique, newly created empty lists." A **list** is an ordered collection written with square brackets; lesson 033 teaches lists in full, and here one is used only because it gives a result that every Python must reproduce.

<!-- run:031-07 -->
```python
first = [1, 2]
second = [1, 2]
other_name = first
print(first == second)
print(first is second)
print(first is other_name)
print(type(first) is type(second))
```
<!-- out:031-07 -->
```text
True
False
True
True
```

Line by line:

- `first = [1, 2]` creates a list object and binds `first` to it.
- `second = [1, 2]` creates another list object with the same contents and binds `second` to it.
- `other_name = first` creates no object. It binds a second name to the first list.
- `print(first == second)` shows `True`: equal values.
- `print(first is second)` shows `False`: two objects.
- `print(first is other_name)` shows `True`: two names, one object.
- `print(type(first) is type(second))` shows `True`: both are lists, and there is one object that is the type `list`.

**Picture.** Look first at the top row. It shows two objects that print the same way, `12`. Each object is a rectangle with three compartments: identity (drawn as a tag, "object A" and "object B", because the true identity is a memory address that changes from run to run), type, and value. The types differ, `int` against `str`, and the type decides what `+ 3` means or whether it is allowed at all. Then look at the bottom row. On the left, two names with arrows to one list object: `is` is true and `==` is true. On the right, two names with arrows to two list objects that hold equal contents: `is` is false and `==` is true. Conclude: identity, type and value are three separate questions, and the printed form answers only part of the third.

![Top row: an int object 12 and a str object "12" drawn as boxes with identity, type and value compartments. Bottom row: two names pointing at one list, beside two names pointing at two equal lists](../../figures/031_object_three_parts.png)

#### Idea 2: the type of the operands decides what `+` does

The reference describes `+`: "The arguments must either both be numbers or both be sequences of the same type. In the former case, the numbers are converted to a common type and then added together. In the latter case, the sequences are concatenated" ([Binary arithmetic operations](https://docs.python.org/3.13/reference/expressions.html#binary-arithmetic-operations)). A string is a sequence of characters. To **concatenate** two strings is to join them end to end into one new string.

**Say it aloud.** Read `"12" + "3"` as "the string one-two plus the string three" and by meaning "join the text one-two and the text three, giving the text one-two-three". Read `12 + 3` as "twelve plus three" and by meaning "add the numbers, giving fifteen". Do not read `"12"` as "twelve" when it is text: say "the string one-two". The spoken difference keeps the type in your head.

**How to think about it.** Before evaluating any operator, ask: what is the type of the left operand, and what is the type of the right operand? (An **operand** is one of the values an operator acts on.) Then ask what the operator means for that pair of types. For `+`: `int` with `int` adds; `str` with `str` joins; `str` with `int` has no meaning, and Python stops with a `TypeError`, the exception "Raised when an operation or function is applied to an object of inappropriate type" ([Built-in exceptions](https://docs.python.org/3.13/library/exceptions.html#TypeError)). Python does not guess which of the two meanings you intended.

#### Idea 3: a conversion returns an object of the requested type

**Say it aloud.** Read `int("12")` as "int of the string one-two". By meaning: "build an integer from this text." Read `str(12)` as "str of twelve" (say "stir" or "string"). By meaning: "build the text that writes this number." Read `int(-3.9)` as "int of negative three point nine". By meaning: "drop the fractional part", which gives negative three.

**How to think about it.** Ask these questions in order.

1. *What type goes in and what type comes out?* `int("12")`: a `str` goes in, an `int` comes out. `str(12)`: an `int` goes in, a `str` comes out.
2. *Is the input changed?* The immutable inputs used here remain unchanged. A conversion returns an object of the requested type; it need not create a new object or change the type. Python may return the input object or reuse an existing immutable object. After `number = int(text)`, the name `text` still refers to the string. The data model permits reuse; do not rely on a conversion giving a fresh identity.
3. *Which inputs are refused?* `int` accepts text that writes a whole number, with optional spaces around it. It refuses `"12.5"` and `"twelve"` with a `ValueError`, the exception for "an argument that has the right type but an inappropriate value" ([Built-in exceptions](https://docs.python.org/3.13/library/exceptions.html#ValueError)).
4. *What does it do with a float?* The documentation for `int` says: "For floating-point numbers, this truncates towards zero" ([`int`](https://docs.python.org/3.13/library/functions.html#int)). To **truncate** is to cut off the digits after the point. `3.9` becomes `3` and `-3.9` becomes `-3`. Both results are nearer to zero than the input. Neither is the nearest integer.
5. *What is it not saying?* A successful conversion says the text could be read as an integer. It does not say the integer is allowed by your problem. `int("-4")` succeeds, and negative four is not a valid count of records.

**By hand, every step.** Trace the section's eight-line program. Number the lines 1 to 8.

| Step | Line | What is evaluated | `text` refers to | `number` refers to | Printed |
| --- | --- | --- | --- | --- | --- |
| 1 | `text = "12"` | a string literal | `"12"` (str) | unbound | |
| 2 | `number = int(text)` | `int("12")`, which builds `12` | `"12"` (str) | `12` (int) | |
| 3 | `print(type(text))` | the type of a str object | `"12"` | `12` | `<class 'str'>` |
| 4 | `print(type(number))` | the type of an int object | `"12"` | `12` | `<class 'int'>` |
| 5 | `print(text + "3")` | str `+` str: join `"12"` and `"3"` | `"12"` | `12` | `123` |
| 6 | `print(number + 3)` | int `+` int: `12 + 3` | `"12"` | `12` | `15` |
| 7 | `print(int(-3.9))` | truncate `-3.9` toward zero | `"12"` | `12` | `-3` |
| 8 | `print(str(number) == text)` | `str(12)` builds `"12"`; compare `"12" == "12"` | `"12"` | `12` | `True` |

The steps that need a reason:

1. Step 2. The right side is a call. Its argument `text` is evaluated first and produces the string `"12"`. The function `int` reads the characters `1` and `2` as the base-ten number twelve and returns an `int` object. Then `number` is bound to it. `text` is not changed. (Assignment: evaluate, then bind. Conversion: requested type, not necessarily a fresh identity.)
2. Step 5. Both operands are strings, so `+` joins. The result is the three-character string `"123"`. It prints as `123`, which looks like the number one hundred twenty-three and is not. (Rule for `+` on sequences.)
3. Step 6. Both operands are integers, so `+` adds. `12 + 3 = 15`. (Rule for `+` on numbers.)
4. Step 7. `-3.9` lies between `-4` and `-3`. Truncation toward zero picks the one nearer zero, `-3`. (Documentation for `int`.)
5. Step 8. The left side of `==` is evaluated first: `str(number)` builds the string `"12"`. The right side is `text`, the string `"12"`. Two strings with the same characters in the same order are equal, so the comparison produces `True`.

Check by a different route: the printed column, read downward, is `<class 'str'>`, `<class 'int'>`, `123`, `15`, `-3`, `True`, the six outputs the section announced. A second check on step 5 against step 6: the text `"123"` has three characters and the number `15` has two digits, so the two lines cannot have done the same operation.

**In Python, line by line.** The snippet repeats the four key lines of that program and then tries the refused cases.

<!-- run:031-08 -->
```python
text = "12"
number = int(text)
print(text + "3")
print(number + 3)
print(int(3.9), int(-3.9), int(" 12 "))
print(float("2.5"), str(12) + "!", str(number) == text)
try:
    print(text + 3)
except TypeError as e:
    print("TypeError:", e)
try:
    print(number + "3")
except TypeError as e:
    print("TypeError:", e)
try:
    print(int("12.5"))
except ValueError as e:
    print("ValueError:", e)
print(int(float("12.5")))
```
<!-- out:031-08 -->
```text
123
15
3 -3 12
2.5 12! True
TypeError: can only concatenate str (not "int") to str
TypeError: unsupported operand type(s) for +: 'int' and 'str'
ValueError: invalid literal for int() with base 10: '12.5'
12
```

Line by line:

- `text = "12"` and `number = int(text)` are steps 1 and 2 of the table.
- `print(text + "3")` shows `123` (joined text). `print(number + 3)` shows `15` (added numbers).
- `print(int(3.9), int(-3.9), int(" 12 "))` shows `3 -3 12`: truncation toward zero twice, and text with spaces around a whole number is accepted.
- `print(float("2.5"), str(12) + "!", str(number) == text)` shows `2.5 12! True`. `float` builds a float from text. `str(12) + "!"` is str plus str, so it joins.
- The first `try` block attempts str `+` int. The message says Python "can only concatenate str (not "int") to str": the left operand is a string, so Python looked for a string on the right.
- The second `try` block attempts int `+` str. The message is different, "unsupported operand type(s) for +: 'int' and 'str'", because now the left operand is a number. Both messages name the two types. Read them: they tell you which operand has the type you did not expect.
- `int("12.5")` is refused with a `ValueError`: the text does not write a whole number.
- `print(int(float("12.5")))` shows `12`. Two conversions in a row: text to float (12.5), then float to int by truncation. Whether discarding the `.5` is acceptable is a decision about your data, not about Python.

**Common mistake.** Reading numbers from a file or from typed input gives strings. A program that then "adds" them joins text. The snippet shows the wrong move, the output it produces, and the repair.

<!-- run:031-09 -->
```python
first_count = "8"
second_count = "2"
print(first_count + second_count)
print(first_count * 3)
print(int(first_count) + int(second_count))
print(int(first_count) * 3)
```
<!-- out:031-09 -->
```text
82
888
10
24
```

The first line of output is `82`, not ten: str `+` str joined the characters. The second is `888`: for a string and an integer, `*` repeats the text (the reference: "one argument must be an integer and the other must be a sequence ... sequence repetition is performed"). No error is raised in either case, which is what makes this mistake dangerous: the program runs and prints something that looks like a number. How to notice: print `type(first_count)` when a total looks too large or has too many digits. The repair is to convert each piece of text once, at the point where it enters the program, as the last two lines do: they show `10` and `24`.

#### Idea 4: `True` and `False` are integers with special names

The data model says of Booleans: "The Boolean type is a subtype of the integer type, and Boolean values behave like the values 0 and 1, respectively, in almost all contexts, the exception being that when converted to a string, the strings `"False"` or `"True"` are returned" ([The standard type hierarchy](https://docs.python.org/3.13/reference/datamodel.html#the-standard-type-hierarchy)). A **subtype** is a more specific kind: every `bool` is also an `int`, and not every `int` is a `bool`.

**Say it aloud.** Read `True == 1` as "True equals one" and by meaning "the value of True is the same as the value of the integer one", which is true. Read `type(True) is int` as "the type of True is int" and by meaning "the exact type of True is the type int", which is false: the exact type is `bool`. Read `isinstance(True, int)` as "is-instance True comma int" and by meaning "True is an int or a more specific kind of int", which is true.

**How to think about it.** There are three different checks, and they answer three different questions. `count == 1` asks about the value only. `isinstance(count, int)` asks whether the object is an `int` or a subtype; the documentation says it returns `True` "if the object argument is an instance of the classinfo argument, or of a (direct, indirect, or virtual) subclass thereof" ([`isinstance`](https://docs.python.org/3.13/library/functions.html#isinstance)). `type(count) is int` asks whether the exact type is `int`, with no subtypes admitted. For a contract that says "a count of records is a whole number, and a yes-or-no flag is not a count", only the third check refuses `True`.

**In Python, line by line.**

<!-- run:031-10 -->
```python
print(True == 1, False == 0)
print(True + True)
print(isinstance(True, int))
print(type(True) is int)
count = True
print(count == 1, isinstance(count, int), type(count) is int)
count = 1
print(count == 1, isinstance(count, int), type(count) is int)
count = -4
print(type(count) is int, count >= 0)
```
<!-- out:031-10 -->
```text
True True
2
True
False
True True False
True True True
True False
```

Line by line:

- `print(True == 1, False == 0)` shows `True True`: the two Boolean values equal one and zero.
- `print(True + True)` shows `2`. Arithmetic treats `True` as one. This is used deliberately when counting how many answers are correct, and it is a trap when a flag reaches arithmetic by accident.
- `print(isinstance(True, int))` shows `True`; `print(type(True) is int)` shows `False`.
- With `count = True`, the three checks give `True True False`. Only the exact-type check notices that the count is a flag.
- With `count = 1`, the three checks give `True True True`.
- With `count = -4`, the type check passes and the range check fails: `True False`. A contract for a count needs both: the right type and an allowed value. Section four shows how to join two checks with `and`.

**Why a researcher cares.** Types decide what a tensor operation means in the same way they decide what `+` means here. In the main tutorial's multi-head attention, the size of one head is computed as `self.d_k = d_model // n_heads` on line 87 of `code/transformer.py`; the result must be an `int`, because it is used as a dimension of an array, and NumPy and PyTorch both refuse a `float` such as `64.0` as a dimension. The lesson [The Transformer, line by line 3](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md) (section 3.5) reads that line slowly. In experiment code the string-against-number mistake appears whenever a setting arrives from a command line or a file: a learning rate read as the text `"0.001"` and compared with a number, or a batch size `"32"` multiplied by 2 to give `"3232"`. The `bool`-is-an-`int` rule is why summing a list of right-or-wrong flags gives the number correct, the first step of every accuracy computation.

## Arithmetic operators encode different questions

For ordinary ints and floats, `+`, `-`, `*`, and `/` perform addition, subtraction, multiplication, and division. Dividing two ints with `/` returns a float. `//` is floor division and `%` supplies the remainder. With integers a and a nonzero integer b, the reconstruction is `a == b * (a // b) + a % b`. For a positive b, the remainder is nonnegative and less than b. Floor division rounds toward negative infinity, not toward zero.

`**` means exponentiation. Python `^` is an integer bitwise operation, not mathematical powers. Multiplication must be written explicitly: use `3 * x`, not `3x`. Parentheses specify grouping. Powers bind more tightly than a leading minus, so `-3**2` is −9 while `(-3)**2` is nine. Group a whole numerator and denominator when translating a fraction.

```python
print(7 / 2)
print(-7 // 3, -7 % 3)
print(3 * (-7 // 3) + (-7 % 3))
print(-3**2, (-3)**2)
print((3 + 7) / 2)
```

Expect `3.5`, `-3 2`, `-7`, `-9 9`, and `5.0`. The final expression computes the arithmetic mean of three and seven. The expression `3 + 7 / 2` would answer a different question. Zero denominators are invalid for these divisions; adding parentheses cannot remove a domain restriction.

### Step by step: arithmetic operators encode different questions

This part takes the section above one idea at a time: the three division operators and the question each one answers; floor division with a negative number; which operator is applied first when there are no parentheses; and the difference between exact integers and floats.

#### Idea 1: `/`, `//` and `%` answer three different questions

The reference states all three rules in one place ([Binary arithmetic operations](https://docs.python.org/3.13/reference/expressions.html#binary-arithmetic-operations)): "Division of integers yields a float, while floor division of integers results in an integer; the result is that of mathematical division with the 'floor' function applied to the result." And: "The `%` (modulo) operator yields the remainder from the division of the first argument by the second." And the link between them: "The floor division and modulo operators are connected by the following identity: `x == (x//y)*y + (x%y)`."

**Say it aloud.** Read `7 / 2` as "seven divided by two". By meaning: "how many twos, counting parts of a two, make seven?" The answer is three and a half. Read `7 // 2` as "seven floor-divided by two". By meaning: "how many complete twos fit in seven?" Three. Read `7 % 2` as "seven mod two" or "seven modulo two". By meaning: "what is left over after taking out the complete twos?" One. Do not read `%` as "percent": in Python it has nothing to do with percentages.

**How to think about it.** Ask these questions in order.

1. *Which question am I asking?* A share that may be fractional (`/`), a count of complete groups (`//`), or a leftover (`%`).
2. *What type comes out?* With built-in `int` and `float` operands, successful `/` produces a `float`, even when the division is exact: `8 / 2` is `4.0`. Other numeric types can define another result type: dividing two `Fraction` objects produces a `Fraction`, as the exact-arithmetic example in the representation section shows. With two integers, `//` and `%` produce integers.
3. *What are the units?* If 23 records are split into batches of 4 records, `23 // 4` is a number of batches and `23 % 4` is a number of records. The two results have different units, which is a good reason never to add them.
4. *What would break it?* A zero on the right. All three raise `ZeroDivisionError`, the exception "Raised when the second argument of a division or modulo operation is zero" ([Built-in exceptions](https://docs.python.org/3.13/library/exceptions.html#ZeroDivisionError)).
5. *What is the check?* The reconstruction: groups times group size, plus leftover, gives back the starting number.

**By hand, every step.** Compute `23 // 4` and `23 % 4`.

1. List multiples of 4 until one passes 23: `4 × 5 = 20` and `4 × 6 = 24`. (Multiplication table.)
2. `20 ≤ 23 < 24`, so five complete fours fit and six do not. `23 // 4 = 5`. (Definition of floor division: the largest whole number of groups that does not pass the total.)
3. Leftover: `23 - 20 = 3`. `23 % 4 = 3`. (Definition of remainder.)
4. The remainder is at least 0 and less than 4, as it must be for a positive divisor. (Range check.)

Check by a different route, the reconstruction: `4 × 5 + 3 = 20 + 3 = 23`. It returns the starting number.

#### Idea 2: floor division with a negative number rounds down, not toward zero

The **floor** of a number is the largest integer that is less than or equal to it. On a number line, the floor is the nearest integer mark at or to the left of the number. For positive numbers that is the same as cutting off the digits after the point. For negative nonintegers it is not: the floor of `-2.33…` is `-3`, because `-3` is to the left of `-2.33…` and `-2` is to the right.

**Say it aloud.** Read `-7 // 3` as "negative seven floor-divided by three". By meaning: "the floor of negative seven thirds", which is negative three. Read `-7 % 3` as "negative seven mod three". By meaning: "how far is negative seven above the multiple of three at or below it?" Two.

**By hand, every step.** Compute `-7 // 3` and `-7 % 3`.

1. Divide exactly: `-7 / 3 = -2.333…`. (Division of signed numbers, lesson 003: a negative divided by a positive is negative.)
2. Find the integers on each side: `-3 < -2.333… < -2`. (Order of negative numbers, lesson 003: `-3` is further left.)
3. Take the one at or to the left: the floor is `-3`. So `-7 // 3 = -3`. (Definition of floor.)
4. Multiply back: `3 × (-3) = -9`. This is the multiple of 3 at or below `-7`. (Multiplication of signed numbers.)
5. Remainder: `-7 - (-9) = -7 + 9 = 2`. So `-7 % 3 = 2`. (Subtracting a negative is adding its opposite.)
6. Range check: `0 ≤ 2 < 3`. The remainder is nonnegative and less than the divisor.

Check by a different route, the reconstruction identity from the reference: `3 × (-3) + 2 = -9 + 2 = -7`. A second check: try the tempting wrong answer, quotient `-2`. Then `3 × (-2) = -6` and the remainder would be `-7 - (-6) = -1`, which is negative. The reference says the modulo operator "always yields a result with the same sign as its second operand (or zero)". The second operand is `3`, which is positive, so `-1` is ruled out.

Now the same pair with a negative divisor, `7 // -3` and `7 % -3`.

1. Divide exactly: `7 / -3 = -2.333…`.
2. The floor is `-3`. So `7 // -3 = -3`.
3. Multiply back: `-3 × (-3) = 9`.
4. Remainder: `7 - 9 = -2`. So `7 % -3 = -2`. The remainder has the sign of the divisor, which is negative here.

Check: `-3 × (-3) + (-2) = 9 - 2 = 7`.

**Picture.** Look first at the upper number line. The round marks are the multiples of three. The triangle is the number 7. The arrow goes left from 7 to the nearest multiple at or below it, which is 6; the label under 6 says it is `3 × 2`, so the quotient is 2, and the length of the arrow is the remainder, 1. Then look at the lower line. The triangle is `-7`. The arrow again goes left, to `-9`, which is `3 × (-3)`: the quotient is `-3` and the arrow has length 2, the remainder. The dashed arrow shows what truncation toward zero would do: it goes right, to `-6`, and gives quotient `-2`. Conclude: with the positive divisor shown here, the reconstructed multiple `b * (a // b)` lies at or to the left of `a`. The remainder measures that nonnegative distance. With a negative divisor the multiple lies at or to the right: the example above gives `(-3) * (7 // -3) = 9`, to the right of 7, with remainder `-2`. If the division is exact, there is no move. On the quotient number line, floor and truncation agree for nonnegative quotients and for integers of either sign. They differ for negative noninteger quotients: floor goes left and truncation goes toward zero.

![Two number lines with the multiples of three marked. On the upper line an arrow from 7 left to 6 has length 1. On the lower line an arrow from negative 7 left to negative 9 has length 2, and a dashed arrow shows truncation going right to negative 6](../../figures/031_floor_division.png)

**In Python, line by line.**

<!-- run:031-11 -->
```python
print(7 / 2, 7 // 2, 7 % 2)
print(8 / 2, 8 // 2, 8 % 2)
print(23 // 4, 23 % 4, 4 * (23 // 4) + 23 % 4)
print(-7 / 3)
print(-7 // 3, -7 % 3)
print(3 * (-7 // 3) + (-7 % 3))
print(int(-7 / 3))
print(7 // -3, 7 % -3)
print(-3 * (7 // -3) + (7 % -3))
```
<!-- out:031-11 -->
```text
3.5 3 1
4.0 4 0
5 3 23
-2.1234567890053335
-3 2
-7
-2
-3 -2
7
```

Line by line:

- `print(7 / 2, 7 // 2, 7 % 2)` shows `3.5 3 1`: the fractional share, the complete groups, the leftover.
- `print(8 / 2, 8 // 2, 8 % 2)` shows `4.0 4 0`. The first value is a float even though eight divides exactly by two. The `.0` is how `print` tells you the type is `float`.
- `print(23 // 4, 23 % 4, 4 * (23 // 4) + 23 % 4)` shows `5 3 23`: the hand calculation and its reconstruction.
- `print(-7 / 3)` shows `-2.1234567890053335`, a float near negative seven thirds. (The last digit is a matter of representation; the final section explains it.)
- `print(-7 // 3, -7 % 3)` shows `-3 2`, as computed by hand.
- `print(3 * (-7 // 3) + (-7 % 3))` shows `-7`: the reconstruction.
- `print(int(-7 / 3))` shows `-2`. This is truncation toward zero, from the previous section. On the exact quotient, floor and truncation differ when it is negative and not an integer. The program `int(a / b)` has an extra step: `/` first rounds to a float, then `int` truncates that stored result. For these small examples the rounding does not change the truncated answer: both `-6 // 3` and `int(-6 / 3)` give `-2`. The next example shows why this is not a general equivalence.
- The last two lines show `-3 -2` and `7` for the negative divisor.

**Rounding happens before `int` can truncate.** For integers `a` and nonzero `b`, `a // b` finds the floor without passing through a float. By contrast, `int(a / b)` can lose an integer unit before `int` runs. Here `a = 2**53 + 1` is `9007199254740993`. Dividing by one leaves that integer unchanged mathematically. The nearest binary64 floats on either side are `9007199254740992` and `9007199254740994`; the tie rounds to the first. The representation section explains that spacing and tie rule.

<!-- run:031-32 -->
```python
a = 2**53 + 1
print(a // 1)
print(a / 1)
print(int(a / 1))
```
<!-- out:031-32 -->
```text
9007199254740993
9007199254740992.0
9007199254740992
```

Line 1 builds the exact integer. The next line prints the exact integer quotient. The third line prints the rounded float quotient. The last line converts that float to an integer; it cannot restore the lost unit. The difference comes from rounding, even though the exact quotient is already an integer.

**Common mistake.** Three wrong moves around division.

<!-- run:031-12 -->
```python
total_records = 23
batch_size = 4
print(total_records / batch_size)
print(total_records // batch_size)

try:
    print(7 / 0)
except ZeroDivisionError as e:
    print("ZeroDivisionError:", e)
try:
    print(7 // 0)
except ZeroDivisionError as e:
    print("ZeroDivisionError:", e)
try:
    print(7 % 0)
except ZeroDivisionError as e:
    print("ZeroDivisionError:", e)

try:
    compile("y = 3x", "typed_line", "exec")
except SyntaxError as e:
    print("SyntaxError:", e.msg)
x = 5
y = 3 * x
print(y)
```
<!-- out:031-12 -->
```text
5.75
5
ZeroDivisionError: division by zero
ZeroDivisionError: integer division or modulo by zero
ZeroDivisionError: integer modulo by zero
SyntaxError: invalid decimal literal
15
```

- *Using `/` where a count is needed.* `23 / 4` is `5.75`. There is no such thing as 5.75 complete batches. If the number is to be used as a count, the question was "how many complete groups", and the operator for that question is `//`, which gives `5`. How to notice: a `.0` or other decimal part appears where you expected a whole number. Repair: choose the operator by the question.
- *A zero divisor.* All three operators refuse it. The three messages differ slightly and the exception type is the same. The section's sentence applies: "adding parentheses cannot remove a domain restriction." Repair: decide what your program should do when the divisor is zero before it divides. Section four shows how to test first.
- *Writing multiplication the way mathematics does.* `3x` is not Python. Python starts to read a number, meets a letter, and reports an invalid literal. Repair: write the operator, `3 * x`. The last line shows `15`.

#### Idea 3: which operator is applied first

When an expression has several operators and no parentheses, Python follows a fixed order called **operator precedence**. Precedence decides how operators group with their operands; the reference says a higher-precedence operator "binds more tightly". It does not require every multiplication or division anywhere in the expression to run before every addition. The full table is in the reference ([Operator precedence](https://docs.python.org/3.13/reference/expressions.html#operator-precedence)). The part needed here, from tightest to loosest:

| Order | Operators | Meaning |
| --- | --- | --- |
| 1 | `( ... )` | parentheses: whatever is inside is evaluated first |
| 2 | `**` | power |
| 3 | `-x` | a minus sign in front of one value |
| 4 | `*`, `/`, `//`, `%` | multiply and the three divisions; among themselves, left to right |
| 5 | `+`, `-` | add and subtract; among themselves, left to right |

About row 2 and row 3 the reference says: "The power operator binds more tightly than unary operators on its left" ([The power operator](https://docs.python.org/3.13/reference/expressions.html#the-power-operator)). A **unary** operator acts on one value; the minus in `-3` is unary. The minus in `5 - 3` is **binary**: it acts on two values. On the right of `**`, unary minus binds more tightly: `2**-1` groups as `2**(-1)`, giving one half. This is the exception to the table's ordering of power and a leading minus.

After grouping, Python evaluates operands from left to right. For `(first + second) + (third / 3)`, the outer `+` has two operands. Python evaluates its left operand, `first + second`, then its right operand, `third / 3`, then performs the outer addition. [Evaluation order](https://docs.python.org/3.13/reference/expressions.html#evaluation-order) states: "Python evaluates expressions from left to right."

**Say it aloud.** Read `-3**2` as "negative, three to the power two" or "the negative of three squared", with the pause after "negative". By meaning: "square three, then negate", which is negative nine. Read `(-3)**2` as "the quantity negative three, squared". By meaning: "square negative three", which is nine. Do not read `-3**2` as "negative three squared": spoken that way it sounds like the second expression. Read `(3 + 7) / 2` as "the quantity three plus seven, divided by two". Read `3 + 7 / 2` as "three, plus seven over two".

**How to think about it.** Draw the expression as a tree in your head: each operator is a node, and its operands hang below it. The operator applied last is at the top. Ask: which operator is applied last? Put it at the top. Then ask the same question for each side. If you are unsure of the order, or a reader might be, add parentheses. Parentheses that state the default order cost nothing and remove a question.

**By hand, every step.** Evaluate `-3**2`.

1. Operators present: unary minus and `**`. (List them.)
2. `**` binds more tightly than a unary minus on its left, so group as `-(3**2)`. (Precedence rule quoted above.)
3. `3**2 = 3 × 3 = 9`. (Definition of a power, lesson 006.)
4. Negate: `-9`.

Evaluate `(-3)**2`.

1. The parentheses are evaluated first: `-3`. (Parentheses.)
2. `(-3)**2 = (-3) × (-3) = 9`. (A negative times a negative is positive, lesson 003.)

Evaluate `3 + 7 / 2`.

1. Operators present: `+` and `/`. Division binds more tightly. Group as `3 + (7 / 2)`.
2. `7 / 2 = 3.5`.
3. `3 + 3.5 = 6.5`.

Evaluate `(3 + 7) / 2`.

1. Parentheses first: `3 + 7 = 10`.
2. `10 / 2 = 5.0`. The result is a float because these operands are built-in integers.

Check by a different route: the mean of two numbers lies between them. `5.0` lies between 3 and 7. `6.5` also lies between 3 and 7, which shows that this check alone cannot catch the missing parentheses; a sharper check is that the mean of 3 and 7 is the midpoint, the same distance from both: `5 - 3 = 2` and `7 - 5 = 2`. For `6.5` the distances are `3.5` and `0.5`.

**Picture.** Look first at the left pair of trees. Both are built from the same symbols, a minus sign, a 3, a power and a 2. In the left tree the power node is lower: it is applied first, to 3 and 2, and the minus is at the top, applied last, so the value is `-9`. In the right tree the minus is lower, applied first to 3, and the power is at the top, so the value is `9`. The value of each node is written beside it. The right pair of trees does the same for `3 + 7 / 2` and `(3 + 7) / 2`. Conclude: parentheses change the shape of the tree, and the shape decides the value. Evaluate each operand before its parent operator; within a binary operator, evaluate the left subtree before the right subtree.

![Four expression trees: negative of three squared with value negative nine; negative three, squared, with value nine; three plus seven over two with value six and a half; the quantity three plus seven over two with value five](../../figures/031_expression_trees.png)

**In Python, line by line.**

<!-- run:031-13 -->
```python
print(-3**2, (-3)**2)
print(3 + 7 / 2, (3 + 7) / 2)
print(2 + 3 * 4, (2 + 3) * 4)
print(1 / 2 * 4, 1 / (2 * 4))
print(2**3**2, (2**3)**2)
print(2**-1)
print(3**2, 3^2)
```
<!-- out:031-13 -->
```text
-9 9
6.5 5.0
14 20
2.0 0.125
512 64
0.5
9 1
```

Line by line:

- `print(-3**2, (-3)**2)` shows `-9 9`, the two hand results.
- `print(3 + 7 / 2, (3 + 7) / 2)` shows `6.5 5.0`.
- `print(2 + 3 * 4, (2 + 3) * 4)` shows `14 20`: multiplication before addition unless parentheses say otherwise.
- `print(1 / 2 * 4, 1 / (2 * 4))` shows `2.0 0.125`. `/` and `*` have the same precedence and are applied left to right, so `1 / 2 * 4` is `(1 / 2) * 4`. To divide by the whole product, group the denominator. This is the section's instruction "Group a whole numerator and denominator when translating a fraction."
- `print(2**3**2, (2**3)**2)` shows `512 64`. Powers are the exception to left-to-right: `2**3**2` is `2**(3**2)`, which is `2**9`. The reference's precedence table notes that exponentiation groups from right to left.
- `print(2**-1)` shows `0.5`. A negative exponent means a reciprocal (lesson 006), so the result is a float.
- `print(3**2, 3^2)` shows `9 1`. `**` is the power. `^` is a different operator: the reference says "The `^` operator yields the bitwise XOR (exclusive OR) of its arguments." A **bit** is a binary digit, either 0 or 1. Binary `11` represents `3 = 1 × 2 + 1`; binary `10` represents `2 = 1 × 2 + 0`. XOR writes 1 for different corresponding bits and 0 for matching bits. The left pair, 1 and 1, gives 0. The right pair, 1 and 0, gives 1. So the result is binary `01`, whose value is `0 × 2 + 1 = 1`. Thus `3^2` is `1`, and no error warns you. If you have used `^` for powers in another tool, this is the mistake to watch for.

#### Idea 4: integers are exact; floats have limited binary precision

**Say it aloud.** Read `2**100` as "two to the power one hundred". Read `2.0**100` as "two point zero to the power one hundred", and say "as a float" to mark the difference.

**How to think about it.** Ask: are all my operands integers, and is my operator one of `+`, `-`, `*`, `//`, `%`, or `**` with a nonnegative exponent? Then the result is an integer and it is exact, however large. The standard-library documentation says: "Integers have unlimited precision" ([Numeric types](https://docs.python.org/3.13/library/stdtypes.html#numeric-types-int-float-complex)), and the data model says integers are limited "subject to available (virtual) memory only". For the built-in integer and float arithmetic in these examples, introducing a float or using `/` makes the result a float. A binary64 float has at most 53 significant binary digits, roughly sixteen decimal digits. This is not a rule for every numeric type; the later `Fraction` calculations remain exact under `/`. That limits precision, not the number of digits an exact value may have when written out in decimal: powers of two can remain exact.

<!-- run:031-14 -->
```python
print(2**100)
print(2.0**100)
print(10**20 + 1)
print(float(10**20) + 1)
print(10**20 + 1 == float(10**20) + 1)
```
<!-- out:031-14 -->
```text
1267650600228229401496703205376
1.2676506002282294e+30
100000000000000000001
1e+20
False
```

Line by line:

- `print(2**100)` shows all 31 digits of the integer, exactly.
- `print(2.0**100)` shows `1.2676506002282294e+30`. The notation `e+30` means "times ten to the power thirty" (scientific notation, lesson 006). Seventeen significant decimal digits are shown, but the stored value is exactly `2**100`: in binary it is one followed by 100 zeros, within the float exponent range. Python prints a short decimal representation that converts back to that same float. Fewer printed digits do not imply a storage error. The next example, adding one near `10**20`, does lose information.
- `print(10**20 + 1)` shows a one, nineteen zeros and a one: exact integer arithmetic.
- `print(float(10**20) + 1)` shows `1e+20`. The added one is lost: near ten to the twentieth, neighbouring floats are thousands apart, so adding one lands back on the same float.
- The last line compares the two results and shows `False`. The integer result is correct. The float result is an approximation of it.

**Why a researcher cares.** The division operators appear in every model definition. `d_model // n_heads` (line 87 of `code/transformer.py`) asks "how many complete units of width does each head get?", and line 85, `assert d_model % n_heads == 0, "d_model must be divisible by n_heads"`, refuses any pair where a remainder would be thrown away; section 3.5 of [The Transformer, line by line 3](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md) works through both. The number of batches in an epoch is `n // b` or one more, depending on whether the leftover `n % b` examples are kept; reporting "trained on n examples" when the last partial batch was dropped is a real, small, common error. The precedence trap `-x**2` appears whenever a formula with a negated square is typed in, for example the exponent of a Gaussian, `-(x**2) / 2`: the default grouping happens to be the intended one there, while `(-x)**2` would silently give the wrong sign. The learning-rate formula on line 321 of `code/transformer.py`, `d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)`, relies on `**` binding more tightly than `*`; the chapter [The Transformer, line by line 6](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) (section 6.8) reads it one operator at a time.

## Comparison, identity, and truth answer separate questions

`==` compares values; `!=` means unequal; `<`, `<=`, `>`, and `>=` compare order for the numeric values here. A chained comparison `0 <= x < 1` requires both bounds. Assignment `=` does not test equality. The operator `is` tests whether two references identify the same object. Use `is None` for the distinguished absence value; use `==` for ordinary numeric equality. Never depend on Python reusing a particular integer object to justify a numeric `is` comparison.

A **truth value** is how an object behaves in a condition. Numeric zero, empty text, and None are false; nonzero numbers and nonempty text are true. `bool(value)` makes that interpretation explicit. The string `"False"` is true because it contains characters; Python does not parse its English meaning automatically.

`not` negates a truth value. `and` evaluates its second operand only if the first is true; `or` evaluates its second only if the first is false. This is **short-circuit evaluation**. These two operators return an operand, which need not itself have Boolean type. With comparison operands, the results are Booleans. Do not confuse a missing value with a false numeric value.

```python
print(bool(0), bool("0"), bool(""))
print(None == 0, None is None)
print(True == 1, type(True) is int)
count = 0
print(count != 0 and 10 / count > 2)
print("" or "missing")
```

Expect `False True False`, `False True`, `True False`, `False`, and `missing`. No division occurs in the fourth line of output because the first condition is false. Change count to five and predict the result: division becomes allowed, but two is not greater than two, so the condition remains false. Correct output alone does not reveal which path executed.

### Step by step: comparison, identity, and truth answer separate questions

This part takes the section above one idea at a time: a comparison is an expression that produces `True` or `False`; a chained comparison is two comparisons; `is` asks about the object and `==` about the value; how the built-in values here count as true or false in a condition; and `and` and `or` stop early and hand back one of their operands.

#### Idea 1: a comparison is an expression whose value is `True` or `False`

The reference says: "Comparisons yield boolean values: `True` or `False`" ([Comparisons](https://docs.python.org/3.13/reference/expressions.html#comparisons)).

**Say it aloud.** Read `x == 0.5` as "x equals zero point five" or "x double-equals zero point five". By meaning: "is the value of x the same as one half? yes or no." Read `x != 0.5` as "x is not equal to zero point five". Read `x <= 1` as "x is less than or equal to one" or "x is at most one". Read `x >= 0` as "x is at least zero". Never read a single `=` as "equals": `x = 0.5` is "x gets zero point five".

**How to think about it.** Ask these questions in order.

1. *Is this a question or a command?* `==` asks. `=` commands. `x == 3` leaves `x` alone and produces a Boolean. `x = 3` rebinds `x` and produces nothing.
2. *What are the types of the two sides?* Numbers of different numeric types compare by value: `1 == 1.0` is `True`. A string never equals a number: `"1" == 1` is `False`, with no error. Ordering a string against a number (`1 < "2"`) has no meaning and raises `TypeError`.
3. *Is the boundary included?* `<` and `>` exclude the boundary value. `<=` and `>=` include it. Test the boundary value itself whenever you write one of these.
4. *What happens to the result?* It is an ordinary object. You can print it, bind a name to it (`is_valid = 0 <= x < 1`), or combine it with another using `and`, `or`, `not`.

#### Idea 2: a chained comparison is two comparisons joined by `and`

The reference: "Comparisons can be chained arbitrarily, e.g., `x < y <= z` is equivalent to `x < y and y <= z`, except that `y` is evaluated only once" ([Comparisons](https://docs.python.org/3.13/reference/expressions.html#comparisons)).

**Say it aloud.** Read `0 <= x < 1` as "zero is less than or equal to x, and x is less than one". By meaning: "x lies in the interval from zero, included, to one, excluded." In the interval notation of lesson 009 this is `[0, 1)`.

**By hand, every step.** Evaluate `0 <= x < 1` for `x` equal to `0.5`, then `1`, then `-0.1`.

For `x = 0.5`:

1. Rewrite as two comparisons: `0 <= 0.5 and 0.5 < 1`. (Chaining rule.)
2. `0 <= 0.5` is `True`. (Zero is to the left of one half.)
3. `0.5 < 1` is `True`.
4. `True and True` is `True`.

For `x = 1`:

1. Rewrite: `0 <= 1 and 1 < 1`.
2. `0 <= 1` is `True`.
3. `1 < 1` is `False`: a number is not less than itself. This is the excluded boundary.
4. `True and False` is `False`.

For `x = -0.1`:

1. Rewrite: `0 <= -0.1 and -0.1 < 1`.
2. `0 <= -0.1` is `False`: negative one tenth is to the left of zero.
3. The first part is false, so the whole is `False`. The second comparison is not evaluated at all (the reason is Idea 5).

Check by a different route: mark the three values on a number line with the interval `[0, 1)` shaded. `0.5` is inside. `1` is the open end, outside. `-0.1` is left of the closed end, outside. The three answers `True`, `False`, `False` agree.

**In Python, line by line.**

<!-- run:031-15 -->
```python
x = 0.5
print(x == 0.5, x != 0.5)
print(0 <= x < 1, 0 <= x and x < 1)
x = 1
print(0 <= x < 1, x <= 1)
x = -0.1
print(0 <= x < 1)
is_valid = 0 <= x < 1
print(is_valid, type(is_valid))
print(1 == 1.0, "1" == 1)
try:
    print(1 < "2")
except TypeError as e:
    print("TypeError:", e)
```
<!-- out:031-15 -->
```text
True False
True True
False True
False
False <class 'bool'>
True False
TypeError: '<' not supported between instances of 'int' and 'str'
```

Line by line:

- `x = 0.5` binds `x`. `print(x == 0.5, x != 0.5)` shows `True False`: the two operators always give opposite answers.
- `print(0 <= x < 1, 0 <= x and x < 1)` shows `True True`: the chained form and the written-out form agree.
- With `x = 1`, `0 <= x < 1` is `False` and `x <= 1` is `True`: the boundary is excluded by `<` and included by `<=`.
- With `x = -0.1`, the chained comparison is `False`.
- `is_valid = 0 <= x < 1` binds a name to the result of the comparison. Read the line from the first `=`: the single `=` is the assignment; everything to its right is one expression. `print(is_valid, type(is_valid))` shows `False <class 'bool'>`.
- `print(1 == 1.0, "1" == 1)` shows `True False`: an int and a float with the same numeric value are equal; a string and a number are not.
- `1 < "2"` raises `TypeError`; the message names the operator and both types.

#### Idea 3: `is` asks "the same object?"; `==` asks "equal values?"

The reference: "The operators `is` and `is not` test for an object's identity: `x is y` is true if and only if x and y are the same object" ([Identity comparisons](https://docs.python.org/3.13/reference/expressions.html#is-not)). About `None`, the data model says: "This type has a single value. There is a single object with this value. This object is accessed through the built-in name `None`. It is used to signify the absence of a value in many situations" ([The standard type hierarchy](https://docs.python.org/3.13/reference/datamodel.html#the-standard-type-hierarchy)).

**Say it aloud.** Read `answer is None` as "answer is None". By meaning: "the name answer refers to the one object that stands for 'no value'." Read `answer is not None` as "answer is not None": "a value is present." Read `answer == 0` as "answer equals zero": "a value is present and it is the number zero."

**How to think about it.** Ask: am I asking whether something is absent, or what its value is? There is exactly one `None` object, so "is it absent?" is an identity question, and `is None` is the direct way to ask it. For numbers and text, ask about values with `==`. Do not use `is` to compare numbers: the part on types above quoted the reference saying that two equal integers "may or may not" be one object.

**In Python, line by line.**

<!-- run:031-16 -->
```python
answer = None
print(answer is None, answer == 0, answer is not None)
answer = 0
print(answer is None, answer == 0, answer is not None)
print(type(None), None == False, None == "")
```
<!-- out:031-16 -->
```text
True False False
False True True
<class 'NoneType'> False False
```

Line by line:

- `answer = None` binds the name to the absence object. The three tests show `True False False`: it is absent, it is not zero, and "is not None" is false.
- `answer = 0` rebinds to the integer zero. The tests now show `False True True`: a value is present, and the value is zero.
- The last line shows `<class 'NoneType'> False False`. `None` equals neither `False` nor the empty string. It is its own thing.

Here is the two-row table to keep: "no answer was given" and "the answer given was zero" are different facts.

| Meaning | Object | `is None` | `== 0` |
| --- | --- | --- | --- |
| No value was supplied | `None` | `True` | `False` |
| The value supplied is zero | `0` | `False` | `True` |

#### Idea 4: truth testing the built-in values used here

The standard-library documentation describes truth testing and lists common false values ([Truth value testing](https://docs.python.org/3.13/library/stdtypes.html#truth-value-testing)): "Any object can be tested for truth value", and by default an object is considered true; the objects considered false include "constants defined to be false: `None` and `False`", "zero of any numeric type: `0`, `0.0`, ...", and "empty sequences and collections: `''`, `()`, `[]`, ...".

**Say it aloud.** Read `bool("0")` as "bool of the string zero". By meaning: "does this object count as true?" The answer is yes, because the string has one character in it. Say "truthy" for "counts as true" and "falsy" for "counts as false" when you want to keep them apart from the two values `True` and `False`.

**How to think about it.** For the built-in numbers, strings, lists and `None` used here, do not ask "does this look like a false thing in English?" Ask these questions in order. Other types can define their own truth behavior, and a truth test can raise an exception. For example, a NumPy array with several entries has no single truth value; the mask example at the end of this section explains why that matters.

1. *Is it `None` or `False`?* Then falsy.
2. *Is it a number equal to zero?* Then falsy. (`0`, `0.0`.)
3. *Is it empty text (or another empty collection)?* Then falsy. (`""`.)
4. Otherwise, for these built-in types, it is truthy. `"0"`, `"False"`, `" "` (one space) and `-1` are all truthy: none of them is `None`, `False`, a zero number, or empty.

**By hand, every step.** Classify each value with the three questions.

| Value | `None` or `False`? | A zero number? | Empty? | Truth value |
| --- | --- | --- | --- | --- |
| `0` | no | yes | | falsy |
| `0.0` | no | yes | | falsy |
| `""` | no | no (it is text) | yes | falsy |
| `None` | yes | | | falsy |
| `-1` | no | no | no | truthy |
| `0.001` | no | no | no | truthy |
| `"0"` | no | no (it is text) | no, one character | truthy |
| `" "` | no | no | no, one character (a space) | truthy |
| `"False"` | no (it is text, not the value `False`) | no | no, five characters | truthy |

Check by a different route: run `bool` on each.

<!-- run:031-17 -->
```python
print(bool(0), bool(0.0), bool(""), bool(None))
print(bool(-1), bool(0.001), bool("0"), bool(" "), bool("False"))
print(not 0, not "False", not None)
```
<!-- out:031-17 -->
```text
False False False False
True True True True True
True False True
```

Line by line:

- The first line shows `False False False False`: the four falsy values of the table.
- The second line shows `True True True True True`: the five truthy values.
- `not` negates a truth value, and the reference says it "yields `True` if its argument is false, `False` otherwise". So `not 0` is `True`, `not "False"` is `False` (the string is truthy), and `not None` is `True`.

#### Idea 5: `and` and `or` stop early, and they return an operand

The reference states the full behaviour in two sentences ([Boolean operations](https://docs.python.org/3.13/reference/expressions.html#boolean-operations)): "The expression `x and y` first evaluates x; if x is false, its value is returned; otherwise, y is evaluated and the resulting value is returned. The expression `x or y` first evaluates x; if x is true, its value is returned; otherwise, y is evaluated and the resulting value is returned." And it adds: "neither `and` nor `or` restrict the value and type they return to `False` and `True`, but rather return the last evaluated argument."

**Say it aloud.** Read `count != 0 and 10 / count > 2` as "count is not zero, and ten over count is greater than two". By meaning, say the order: "first ask whether count is nonzero; only if it is, divide and compare." Read `"" or "missing"` as "the empty string, or the string missing". By meaning: "use the first one if it counts as true; otherwise use the second."

**How to think about it.** Treat `and` as a gate and `or` as a fallback.

1. *For `a and b`:* evaluate `a`. If `a` is falsy, the answer is `a` itself and `b` is never looked at. If `a` is truthy, the answer is `b`, whatever `b` is.
2. *For `a or b`:* evaluate `a`. If `a` is truthy, the answer is `a` itself and `b` is never looked at. If `a` is falsy, the answer is `b`.
3. *What does "never looked at" buy?* Safety. An expression that would raise an error can sit on the right of `and` behind a test that guards it. This stopping early is **short-circuit evaluation**.
4. *What is the type of the result?* The type of whichever operand was returned. With two Boolean comparison results as operands, the result is a Boolean. With other operands, it may or may not be Boolean. For example, `3 and True` returns the Boolean `True`, and `0 or False` returns the Boolean `False`; each is the selected operand.
5. *Which binds tighter?* Comparisons bind more tightly than `not`, which binds more tightly than `and`, which binds more tightly than `or` (the precedence table in the reference). So `count != 0 and 10 / count > 2` groups as `(count != 0) and ((10 / count) > 2)`.

**By hand, every step.** Evaluate `count != 0 and 10 / count > 2` with `count` bound to `0`.

1. Group by precedence: `(count != 0) and ((10 / count) > 2)`. (Arithmetic binds tighter than comparison, comparison tighter than `and`.)
2. `and` evaluates its left operand first: `count != 0` is `0 != 0`, which is `False`. (Rule for `and`.)
3. The left operand is false, so its value, `False`, is returned. (Rule for `and`.)
4. The right operand `10 / count > 2` is not evaluated. `10 / 0` never happens, so no `ZeroDivisionError` is raised.

Now with `count` bound to `5`.

1. Left operand: `5 != 0` is `True`.
2. The left operand is true, so the right operand is evaluated: `10 / 5` is `2.0`. (Division produces a float.)
3. `2.0 > 2` is `False`: two is not greater than two. (Excluded boundary.)
4. The value of the right operand, `False`, is returned.

Both runs print `False`. The first never divided; the second divided and compared. That is the section's last sentence: "Correct output alone does not reveal which path executed." A trace does.

Check by a different route: swap the operands, `10 / count > 2 and count != 0`, with `count` at 0. Now the division is the left operand and is evaluated first, so the error must appear. The snippet below confirms it.

**Picture.** Look first at the left diagram, for `a and b`. Start at the top box, "evaluate a". The diamond asks whether `a` counts as true. The arrow labelled "no" leaves to the left and ends at "result is a": the shaded box for `b` is never reached on that route. The arrow labelled "yes" goes down to "evaluate b" and ends at "result is b". The right diagram, for `a or b`, has the two labels exchanged: "yes" ends at once with `a`, and "no" goes on to `b`. Under each diagram is one worked case with its route drawn thick. Conclude: each operator has exactly two routes, one of which skips `b` completely, and the result is always one of the two operands, never a freshly made `True` or `False`.

![Two flow diagrams. For a and b: evaluate a; if a is falsy the result is a and b is skipped; otherwise evaluate b and the result is b. For a or b: if a is truthy the result is a and b is skipped; otherwise the result is b](../../figures/031_short_circuit.png)

**In Python, line by line.**

<!-- run:031-18 -->
```python
count = 0
print(count != 0 and 10 / count > 2)
count = 5
print(count != 0, 10 / count, 10 / count > 2)
print(count != 0 and 10 / count > 2)
count = 0
try:
    print(10 / count > 2 and count != 0)
except ZeroDivisionError as e:
    print("ZeroDivisionError:", e)
print(5 and 7, 0 and 7, "" and 7)
print("" or "missing", "id-9" or "missing", 0 or None)
print(3 and True, type(3 and True))
print(0 or False, type(0 or False))
```
<!-- out:031-18 -->
```text
False
True 2.0 False
False
ZeroDivisionError: division by zero
7 0
missing id-9 None
True <class 'bool'>
False <class 'bool'>
```

Line by line:

- With `count = 0`, the guarded expression shows `False` and no error: the division was skipped.
- With `count = 5`, the next line shows the three pieces separately, `True 2.0 False`, and the line after shows the whole expression, `False`.
- With `count = 0` again and the operands swapped, the division runs first and the `except` block shows the error message. The order of the operands of `and` is part of the meaning.
- `print(5 and 7, 0 and 7, "" and 7)` shows `7 0` and then an empty string (which prints as nothing after the space). `5 and 7`: 5 is truthy, so the result is the right operand, 7. `0 and 7`: 0 is falsy, so the result is 0 itself, not `False`. `"" and 7`: the empty string is falsy, so the result is the empty string.
- `print("" or "missing", "id-9" or "missing", 0 or None)` shows `missing id-9 None`. The empty string is falsy, so `or` falls through to `"missing"`. `"id-9"` is truthy, so it is returned and the fallback is not used. `0 or None`: 0 is falsy, so the result is the right operand, `None`, even though it is falsy too.
- The last two lines show `True` and `False`, each with type `bool`. A non-Boolean operand on the left does not prevent the right operand from being Boolean.

**Common mistake.** Two wrong moves that both come from reading Python as English.

<!-- run:031-19 -->
```python
measured = 0
print(measured or "missing")
print(measured is None)

label = "bird"
print(label == "cat" or "dog")
print(bool(label == "cat" or "dog"))
print(label == "cat" or label == "dog")
```
<!-- out:031-19 -->
```text
missing
False
dog
True
False
```

- *Using `or` to supply a default for a number.* `measured or "missing"` shows `missing`, although a measurement of zero was supplied. The value `0` is falsy, so `or` discarded it. This is the section's warning: "Do not confuse a missing value with a false numeric value." How to notice: any time zero is a legal value, a truth test cannot stand for "is it present?". The repair is to ask the identity question: `measured is None` shows `False`, meaning a value is present. Lesson 032 teaches the `if` statement that acts on that answer.
- *Writing "equals cat or dog".* In English "the label is cat or dog" is one test. In Python `label == "cat" or "dog"` groups as `(label == "cat") or "dog"`. The left side is `False`, so `or` returns its right operand, the string `"dog"`, which is truthy. The expression counts as true for every label, including `"bird"`. The fourth printed line (the second line of the label block) confirms it with `bool`, printing `True`. The repair is to write a full comparison on each side of `or`, as the last line does; it shows `False`.

**Why a researcher cares.** The pair "`None` against a real value" is in the core of the model code. The attention function in `code/transformer.py` takes an optional mask and tests it on line 58 with `if mask is not None:`; the lesson [The Transformer, line by line 2](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md) (section L2.5) reads that line. Writing `if mask:` there would be wrong twice over: a mask is an array of many true-or-false entries, and asking an array with more than one entry for a single truth value is an error in NumPy and PyTorch. The `or`-default mistake is common in experiment configuration: `weight_decay = settings_value or 0.01` silently replaces a deliberately chosen `0.0` by `0.01`, and the experiment that was meant to have no weight decay has some. The guard pattern `n != 0 and total / n > threshold` is how evaluation code avoids dividing by an empty batch.

## Representation is part of numerical reasoning

Many decimal fractions have no exact finite binary representation. Thus `0.1 + 0.2 == 0.3` is false in ordinary Python floating-point arithmetic. This is a representation issue, not a failure of real-number addition. `round` returns a rounded value; it does not change the object named by its argument. Display rounding and a scientific error bound are different decisions.

**Before keyword arguments.** A **parameter** is a named input slot in a function's definition. An **argument** is the value supplied by a caller. In `abs_tol=1e-12` below, `abs_tol` names the parameter and `1e-12` supplies its argument value. Python's [glossary](https://docs.python.org/3.13/glossary.html#term-parameter) distinguishes the two.

The statement `import math` makes a standard-library **module**, a collection of definitions, available under the name math. A dot selects one of its operations. `math.isclose` checks approximate agreement using specified tolerances. Here `rel_tol=0.0` disables a scale-dependent allowance and `abs_tol=1e-12` permits an absolute difference of at most 10 to the negative twelfth. These are **keyword arguments**, supplying values to named function parameters; the equal signs inside the call do not assign caller variables.

```python
import math

value = 0.1 + 0.2
print(value == 0.3)
print(round(value, 1))
print(math.isclose(value, 0.3, rel_tol=0.0, abs_tol=1e-12))
print(value == 0.3)
```

Expect `False`, `0.3`, `True`, `False`. Choose tolerances from the numerical task and its scale, not simply to make a failing comparison pass. A tolerance does not repair an incorrect unit, target, or formula.

### Step by step: representation is part of numerical reasoning

This part takes the section above one idea at a time: which numbers a float can hold exactly; what is stored when you type `0.1`; why `0.1 + 0.2` and `0.3` are two different stored numbers; what `round` does and does not do; what `import math` and a keyword argument are; and how `math.isclose` decides.

#### Idea 1: a finite float is a whole number divided by a power of two

The Python tutorial explains the storage rule: floats use "a binary fraction with the numerator using the first 53 bits starting with the most significant bit and with the denominator as a power of two", and "most decimal fractions cannot be represented exactly as binary fractions. A consequence is that, in general, the decimal floating-point numbers you enter are only approximated by the binary floating-point numbers actually stored in the machine" ([Floating-point arithmetic: issues and limitations](https://docs.python.org/3.13/tutorial/floatingpoint.html)). A **bit** is one binary digit, a 0 or a 1. For the binary64 format used here, "53 bits" describes the **significand**: the leading binary digit and the digits that follow it before scaling by a power of two. It does not bound the numerator of every reduced fraction. The exact float `2.0**100`, for example, is the integer `2**100` over denominator 1.

**How far the rule reaches.** For positive **normal** binary64 values, write the number as `(1 + k / 2**52) * 2**e`, where `k` is an integer from 0 through `2**52 - 1` and `e` is an integer from `-1022` through `1023`. The leading 1 and 52 fractional bits give 53 significant bits. The largest value uses the largest `k` and `e`: `(2 - 2**-52) * 2**1023`. Below `2**-1022`, the positive **subnormal** values are whole multiples of `2**-1074`; their spacing stops shrinking. Zero is representable too, and negative values mirror the positive ones. The [float information reference](https://docs.python.org/3.13/library/sys.html#sys.float_info) separates precision, exponent limits and the smallest normal value; [`math.ulp(0.0)`](https://docs.python.org/3.13/library/math.html#math.ulp) gives the smallest positive subnormal. We discuss finite floats here; Python also has special infinity and not-a-number values.

**Say it aloud.** Read `0.1` in a program as "the float nearest to one tenth", not "one tenth". Read `0.5` as "one half, exactly": one half is `1/2`, and 2 is a power of two.

**How to think about it.** Ask these questions about any decimal you type.

1. *Write it as a fraction in lowest terms. What is the denominator?* `0.5 = 1/2`. `0.75 = 3/4`. `0.1 = 1/10`. `0.3 = 3/10`.
2. *Is the denominator a power of two (1, 2, 4, 8, 16, ...)?* Then the number has a finite binary expansion. Exact storage also needs the precision and exponent limits above; in the subnormal range it must lie on the `2**-1074` grid. `1/2` and `3/4` qualify. `1/2**2000` has only one significant binary digit but is below the smallest positive float and rounds to zero.
3. *Does the denominator contain any other prime factor?* `10 = 2 × 5` contains a 5. No power of two is divisible by 5, so no fraction with a power-of-two denominator equals `1/10`. The float can only hold a neighbour.
4. *What is it not saying?* It does not say finite floats are unreliable or random. The stored number is a definite rational number, the same on every run, and the arithmetic on it follows definite rules. When the decimal does not fit, the stored number differs from that decimal; for one tenth, the next idea computes the small error exactly.

The same thing happens in base ten with thirds: `1/3 = 0.333…` never ends (lesson 005), because 3 does not divide any power of ten.

**By hand, every step.** Find the binary digits of `1/10`. The method is long division in base two: double the remainder; if the result is at least 1, the digit is 1 and you subtract 1; otherwise the digit is 0. (Doubling moves the binary point one place, in the way multiplying by ten moves the decimal point.)

1. Start with the remainder `1/10`.
2. Double: `2/10 = 1/5`. Less than 1. Digit `0`. Remainder `1/5`.
3. Double: `2/5`. Less than 1. Digit `0`. Remainder `2/5`.
4. Double: `4/5`. Less than 1. Digit `0`. Remainder `4/5`.
5. Double: `8/5`. At least 1. Digit `1`. Remainder `8/5 - 1 = 3/5`.
6. Double: `6/5`. At least 1. Digit `1`. Remainder `6/5 - 1 = 1/5`.
7. Stop and look. The remainder `1/5` is the remainder after step 2. From here the steps 3, 4, 5, 6 repeat for ever, giving the digits `0 0 1 1` again and again.

So in binary, `1/10 = 0.0 0011 0011 0011 …`: after the first `0`, the block `0011` repeats without end. This is the argument of lesson 005 for `1/3` in base ten: the next step depends only on the remainder, and a remainder has returned. A float keeps 53 significant bits of this endless expansion and must round the rest.

Check by a different route: add up the place values of the first few 1 digits. The digits found are at places 4, 5, 8, 9 (the fourth binary place is worth `1/16`, the fifth `1/32`, the eighth `1/256`, the ninth `1/512`). `1/16 + 1/32 + 1/256 + 1/512 = 32/512 + 16/512 + 2/512 + 1/512 = 51/512`, which is `0.099609375`: a little under one tenth and approaching it, as a truncated expansion should be.

**In Python, line by line.** The snippet does the doubling with exact fractions. `Fraction(1, 10)` is the exact rational one tenth (lesson 004 used `Fraction`). The line `from fractions import Fraction` loads the module `fractions` (a collection of named tools) and binds its `Fraction` tool directly to the name `Fraction` in this program. You can then call `Fraction(...)` without writing a module name and a dot. The `for` line is a **loop**: it runs the indented lines once for each value of `step`. With two integer arguments and no step argument, `range(start, stop)` supplies consecutive integers from `start`, included, to `stop`, excluded. Thus `range(1, 13)` supplies 1 through 12. Lesson 032 teaches loops in full; here the loop saves writing the same five lines twelve times.

<!-- run:031-20 -->
```python
from fractions import Fraction

rest = Fraction(1, 10)
digits = ""
for step in range(1, 13):
    doubled = rest * 2
    digit = doubled // 1
    rest = doubled - digit
    digits = digits + str(digit)
    print(step, doubled, digit, rest)
print("0." + digits)
print(Fraction(51, 512), 51 / 512)
```
<!-- out:031-20 -->
```text
1 1/5 0 1/5
2 2/5 0 2/5
3 4/5 0 4/5
4 8/5 1 3/5
5 6/5 1 1/5
6 2/5 0 2/5
7 4/5 0 4/5
8 8/5 1 3/5
9 6/5 1 1/5
10 2/5 0 2/5
11 4/5 0 4/5
12 8/5 1 3/5
0.000110011001
51/512 0.099609375
```

Line by line:

- `rest = Fraction(1, 10)` binds `rest` to the exact fraction one tenth. It is the remainder still to be expanded.
- `digits = ""` binds `digits` to an empty string. The digits found will be joined onto it.
- `for step in range(1, 13):` repeats the five indented lines with `step` bound to 1, then 2, up to 12.
- `doubled = rest * 2` doubles the remainder, exactly.
- `digit = doubled // 1` floor-divides by one: it gives `1` when `doubled` is at least 1 and `0` otherwise. This is the "is it at least 1?" question from the hand method.
- `rest = doubled - digit` rebinds `rest` to what is left after removing the digit.
- `digits = digits + str(digit)` converts the digit to text and joins it to the end: str `+` str.
- `print(step, doubled, digit, rest)` shows one row of the hand table. Read the output: rows 1 to 5 match hand steps 2 to 6, and from row 6 the remainders `2/5, 4/5, 3/5, 1/5` return in the same order.
- `print("0." + digits)` shows the first twelve binary digits, `0.000110011001`.
- The last line shows the hand check, `51/512` and its decimal value.

#### Idea 2: what `0.1`, `0.2` and `0.3` store, and why the sum misses

**Say it aloud.** Read `0.1 + 0.2 == 0.3` as "zero point one plus zero point two, double-equals zero point three". By meaning, name the four roundings: "the float nearest one tenth, plus the float nearest two tenths, rounded to a float; is that the same float as the one nearest three tenths?" The answer is no.

**How to think about it.** There are four places where a number is rounded, and each is a separate event.

1. Typing `0.1` rounds one tenth to the nearest float. Call it `a`.
2. Typing `0.2` rounds two tenths to the nearest float. Call it `b`.
3. The addition computes the exact sum of `a` and `b`, which usually is not a float, and rounds it to the nearest float.
4. Typing `0.3` rounds three tenths to the nearest float. Call it `c`.

The question `0.1 + 0.2 == 0.3` compares the result of event 3 with `c`. There is no reason these must be the same float: they were produced by different roundings of different numbers. Ask of any float comparison: how many roundings happened on each side?

**By hand, every step.** First derive the spacing. Between `1/4 = 2**-2`, included, and `1/2`, excluded, the leading binary 1 has place value `2**-2`. There are 52 more significant bits. Each place is half the preceding place, so the last place has value `2**(-2 - 52) = 2**-54`. Neighbouring floats are therefore one unit `u = 1/2**54` apart. Measure the following calculation in that unit.

One tenth lies between `2**-4` and `2**-3`, so its local spacing is `2**(-4 - 52) = 2**-56`. In those smaller units, exact one tenth is `2**56 / 10 = 7205759403792793.6`. Round to the nearest integer, `7205759403792794`. The stored fraction is `7205759403792794 / 2**56`; cancelling a factor of two gives `3602879701896397 / 2**55`. This derives the denominator used in step 3 below.

1. The true three tenths, in units of `u`: `3/10 × 2**54 = 5404319552844595.2`. It is not a whole multiple, so it is not a float. (Multiplication.)
2. The float `c` nearest to it: the candidates are `…595` and `…596` units. `…595.2` is nearer to `…595`. So `c = 5404319552844595 u`, which is `0.2 u` below three tenths. (Round to nearest.)
3. The float `a` for one tenth is `3602879701896397 / 2**55` (the tutorial quotes this fraction). In units of `u`: divide the numerator by 2, giving `1801439850948198.5 u`. (`2**55 = 2 × 2**54`.)
4. The float `b` for two tenths is `3602879701896397 / 2**54`, that is `3602879701896397 u`. (It has the same numerator as `a` with half the denominator: here doubling changes only the power of two and stays within the normal exponent range.)
5. The exact sum: `1801439850948198.5 + 3602879701896397 = 5404319552844595.5 u`. (Addition.)
6. This sum is exactly halfway between the floats `…595 u` and `…596 u`. The machine must pick one. The rule in the floating-point standard that Python follows is "round to nearest, ties to even": on a tie, take the neighbour whose last binary digit is 0, which is the even numerator, `…596`.
7. So `0.1 + 0.2` is the float `5404319552844596 u`, and `0.3` is the float `5404319552844595 u`. They differ by exactly one unit, `1/2**54`, about `5.55 × 10**-17`.

Check by a different route: the snippet computes `Fraction(0.1 + 0.2) - Fraction(0.3)` exactly. It must be `1/2**54 = 1/18014398509481984`.

**In Python, line by line.** `Fraction(x)` applied to a float gives the exact rational number the float stores, with nothing rounded.

<!-- run:031-21 -->
```python
from fractions import Fraction

unit = Fraction(1, 2**54)
print(0.1 + 0.2)
print(0.1 + 0.2 == 0.3)
print(Fraction(0.1))
print(Fraction(0.1).denominator == 2**55)
print(Fraction(3, 10) / unit)
print(Fraction(0.3) / unit)
print((Fraction(0.1) + Fraction(0.2)) / unit)
print(Fraction(0.1 + 0.2) / unit)
print(Fraction(0.1 + 0.2) - Fraction(0.3))
print(0.5 + 0.25 == 0.75)
```
<!-- out:031-21 -->
```text
0.30000000000000004
False
3602879701896397/36028797018963968
True
27021597764222976/5
5404319552844595
10808639105689191/2
5404319552844596
1/18014398509481984
True
```

Line by line:

- `unit = Fraction(1, 2**54)` binds `unit` to the spacing of floats between one quarter and one half, as an exact fraction.
- `print(0.1 + 0.2)` shows `0.30000000000000004`. `print` shows enough digits to tell this float from its neighbours.
- `print(0.1 + 0.2 == 0.3)` shows `False`.
- `print(Fraction(0.1))` shows `3602879701896397/36028797018963968`, the exact stored value of the float `0.1`. The next line confirms the denominator is `2**55`.
- `print(Fraction(3, 10) / unit)` shows `27021597764222976/5`, which is `5404319552844595.2`: step 1 of the hand calculation (divide 27021597764222976 by 5 to see it).
- `print(Fraction(0.3) / unit)` shows `5404319552844595`: step 2.
- `print((Fraction(0.1) + Fraction(0.2)) / unit)` shows `10808639105689191/2`, which is `5404319552844595.5`: step 5, the exact tie.
- `print(Fraction(0.1 + 0.2) / unit)` shows `5404319552844596`: step 6, the tie went to the even numerator.
- `print(Fraction(0.1 + 0.2) - Fraction(0.3))` shows `1/18014398509481984`: one unit, as the check predicted.
- `print(0.5 + 0.25 == 0.75)` shows `True`. One half, one quarter and three quarters all have power-of-two denominators. No rounding happens anywhere, so the comparison is exact. Float arithmetic is not always inexact; it is inexact when a value does not fit.

**Picture.** Look first at the row of five tall tick marks. Each is a float; neighbouring ticks are one unit `u = 1/2**54` apart, and no float lies between two ticks. The horizontal axis is the position measured in units of `u` from the float nearest three tenths, which is the tick labelled 0. The diamond at `+0.2` is the true number three tenths: it is not on a tick, and the short arrow shows it being rounded down to tick 0 when you type `0.3`. The square at `+0.5` is the exact sum of the stored `0.1` and the stored `0.2`: it lies exactly halfway between tick 0 and tick 1, and the arrow shows the tie going to tick +1. "Even" refers to its absolute numerator `5404319552844596` in units of `u`, not to the plotted offset `+1`. Tick 0 has numerator `5404319552844595`, which is odd; adding one gives the even numerator. The two circled ticks are the two floats the comparison `0.1 + 0.2 == 0.3` compares. Conclude: both sides were rounded correctly, each to its nearest float, and they landed on neighbouring ticks. The comparison is false because the floats differ, not because Python added wrongly.

![A number line of neighbouring floats near 0.3 drawn as ticks one unit apart; the true value three tenths sits 0.2 units right of the tick for the float 0.3, and the exact sum of the stored 0.1 and 0.2 sits halfway to the next tick, to which it is rounded](../../figures/031_float_grid.png)

#### Idea 3: `round` builds a new value and leaves the old one alone

The documentation: "Return number rounded to ndigits precision after the decimal point", and "if two multiples are equally close, rounding is done toward the even choice (so, for example, both `round(0.5)` and `round(-0.5)` are `0`, and `round(1.5)` is `2`)" ([`round`](https://docs.python.org/3.13/library/functions.html#round)).

**Say it aloud.** Read `round(value, 1)` as "round value to one place". By meaning: "produce the float nearest to value among those written with one digit after the point." It is a function call: it produces a result and changes nothing.

**How to think about it.** Ask: where does the result go? `round(value, 1)` alone on a line computes a number and discards it. `shown = round(value, 1)` keeps the result under a new name; `value` still refers to the old float. Then ask: why am I rounding? If it is to display fewer digits, rounding is harmless. If it is to make a comparison pass, it is the wrong tool: Idea 5 gives the right one. And rounding for display says nothing about how accurate the measurement was.

**In Python, line by line.**

<!-- run:031-22 -->
```python
value = 0.1 + 0.2
shown = round(value, 1)
print(shown, value)
print(shown == 0.3, value == 0.3)
print(round(0.5), round(1.5), round(2.5), round(3.5))
print(round(2.675, 2))
```
<!-- out:031-22 -->
```text
0.3 0.30000000000000004
True False
0 2 2 4
2.67
```

Line by line:

- `value = 0.1 + 0.2` binds `value` to the float one unit above the float `0.3`.
- `shown = round(value, 1)` binds `shown` to a new float. `value` is not changed.
- `print(shown, value)` shows `0.3 0.30000000000000004`: two different objects with two different values.
- `print(shown == 0.3, value == 0.3)` shows `True False`. The section's program prints `value == 0.3` both before and after calling `round`, and gets `False` both times, for this reason.
- `print(round(0.5), round(1.5), round(2.5), round(3.5))` shows `0 2 2 4`: ties go to the even integer, so `2.5` rounds down and `3.5` rounds up. If you learned "a five rounds up", notice that Python's rule is different.
- `print(round(2.675, 2))` shows `2.67`, not `2.68`. The documentation gives this exact example and explains it: "most decimal fractions can't be represented exactly as a float". The stored float is slightly below 2.675, so it is not a tie at all.

#### Idea 4: `import`, a module, the dot, and keyword arguments

**Say it aloud.** Read `import math` as "import math". By meaning: "load the standard module named math and bind the name math to it." Read `math.isclose` as "math dot is-close". By meaning: "the function is-close that lives inside the module math." Read `abs_tol=1e-12` inside a call as "abs tol equals one e minus twelve" or "with absolute tolerance ten to the minus twelve". By meaning: "hand the value to the parameter named abs_tol."

**How to think about it.**

1. *What kind of object is `math`?* A **module**: an object that holds a collection of named functions and values. `import math` is a statement that binds a name, as an assignment does. In a fresh snippet, the name `math` is unbound before that line runs. In contrast, `from fractions import Fraction` binds the selected name `Fraction` directly; it does not bind the name `fractions` in your program.
2. *What does the dot do?* It looks up a name inside an object. `math.isclose` is the function; `math.isclose(...)` calls it.
3. *What is `1e-12`?* A float literal in scientific notation: one times ten to the power negative twelve, `0.000000000001`.
4. *What is a keyword argument?* An argument handed over by the name of the parameter it is for, written `name=value` inside the parentheses of a call. This `=` is not an assignment statement: it creates or changes no name in your program. After `math.isclose(value, 0.3, abs_tol=1e-12)`, there is no name `abs_tol` in your program.
5. *Why use them?* Because `math.isclose(a, b, 0.0, 1e-12)` would leave a reader guessing which tolerance is which, and in fact Python refuses that call: these two parameters accept keywords only.

#### Idea 5: `math.isclose` is one inequality

The documentation states the test: "the result will be: `abs(a-b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)`", with `rel_tol` defaulting to `1e-09` and `abs_tol` defaulting to `0.0` ([`math.isclose`](https://docs.python.org/3.13/library/math.html#math.isclose)). `abs` is the built-in absolute value (lesson 003) and `max` returns the largest of its arguments.

**Say it aloud.** Read the inequality as "the absolute value of a minus b is at most the larger of two allowances: rel tol times the larger of the two sizes, and abs tol." By meaning: "the distance between a and b is within the allowance; the allowance is either a fraction of their size or a fixed amount, whichever is larger."

**How to think about it.** Ask these questions in order.

1. *What is the distance?* `abs(a - b)`. It has the units of `a` and `b`.
2. *What is the relative allowance?* `rel_tol` times the larger magnitude. It grows with the size of the numbers. `rel_tol=1e-9` allows a difference in about the ninth significant digit.
3. *What is the absolute allowance?* `abs_tol`. It is a fixed distance in the units of `a` and `b`, the same for large and small numbers.
4. *Which is larger?* That is the allowance. With `rel_tol=0.0` the relative allowance is zero, so the allowance is `abs_tol` alone, which is what the section's program chose.
5. *What would break it?* With the default relative tolerance and `abs_tol=0.0`, a finite nonzero float is not close to zero. Choose an appropriate positive absolute tolerance when the task permits a small nonzero value near zero. In exact arithmetic, `abs(a) <= rel_tol * abs(a)` would imply `1 <= rel_tol` for nonzero `a`. But the computer rounds the multiplication, so that proof does not cover every relative tolerance below one. The subnormal example below shows the limit.
6. *What is it not saying?* `True` does not say the two numbers are equal, or that the computation is correct. It says the distance is within the allowance you chose.

**By hand, every step.** Decide `math.isclose(value, 0.3, rel_tol=0.0, abs_tol=1e-12)` where `value` is `0.1 + 0.2`.

1. Distance: `abs(value - 0.3)` is one unit, `1/2**54`, about `5.55 × 10**-17`. (Idea 2.)
2. Relative allowance: `0.0 × max(abs(value), abs(0.3)) = 0.0`. (Anything times zero is zero.)
3. Absolute allowance: `1 × 10**-12`.
4. Allowance: the larger of `0.0` and `10**-12`, which is `10**-12`.
5. Compare: is `5.55 × 10**-17 ≤ 1 × 10**-12`? Compare the powers of ten: `-17` is less than `-12`, so the left side is smaller, by a factor of about eighteen thousand. Yes.
6. Result: `True`.

Now decide `math.isclose(1000000.0, 1000000.1)` with the default tolerances.

1. Distance: about `0.1`.
2. Relative allowance: `10**-9 × 1000000.1`, about `10**-3 = 0.001`.
3. Absolute allowance: `0.0`.
4. Allowance: approximately `0.001`, rounded to one significant digit.
5. Compare the estimates: `0.1` is about one hundred times `0.001`, so rounding at this precision cannot reverse the inequality. The distance exceeds the allowance.
6. Result: `False`. The two numbers agree in their first seven significant digits and the default asks for about nine.

Check by a different route: loosen the relative tolerance to `10**-6`. The allowance becomes about `1.0`, and `0.1 ≤ 1.0`, so the result must flip to `True`. The snippet confirms all three.

**In Python, line by line.**

<!-- run:031-23 -->
```python
import math

value = 0.1 + 0.2
distance = abs(value - 0.3)
print(distance)
print(distance <= 1e-12)
print(math.isclose(value, 0.3, rel_tol=0.0, abs_tol=1e-12))

a = 1000000.0
b = 1000000.1
print(abs(a - b))
print(1e-9 * max(abs(a), abs(b)))
print(math.isclose(a, b))
print(math.isclose(a, b, rel_tol=1e-6))
print(math.isclose(1e-15, 0.0), math.isclose(1e-15, 0.0, abs_tol=1e-12))
try:
    print(math.isclose(a, b, 0.0, 1e-12))
except TypeError as e:
    print("TypeError:", e)
```
<!-- out:031-23 -->
```text
5.551115123125783e-17
True
True
0.09999999997671694
0.0010000001
False
True
False True
TypeError: isclose() takes exactly 2 positional arguments (4 given)
```

Line by line:

- `import math` binds the name `math` to the module.
- `distance = abs(value - 0.3)` binds `distance` to the absolute difference. `print(distance)` shows `5.551115123125783e-17`, which is `1/2**54` written in scientific notation.
- `print(distance <= 1e-12)` shows `True`: the inequality done by hand in step 5.
- `math.isclose(value, 0.3, rel_tol=0.0, abs_tol=1e-12)` shows `True`: the function does the same inequality.
- `a` and `b` are a million and a million and one tenth. `print(abs(a - b))` shows `0.09999999997671694`, not `0.1`: the float nearest to 1000000.1 is not exactly 1000000.1, so the stored distance is slightly off. The hand estimate "about 0.1" is good enough for the comparison.
- `print(1e-9 * max(abs(a), abs(b)))` shows the default relative allowance, about `0.001`.
- `math.isclose(a, b)` shows `False`; with `rel_tol=1e-6` it shows `True`.
- The next line shows `False True`: under the default relative tolerance, `1e-15` is not close to zero; with an absolute tolerance of `1e-12` it is.
- The last block passes the tolerances without their names. Python refuses with a `TypeError` that says how many positional arguments the function takes. The tolerances must be given by keyword.

**A boundary of the exact-arithmetic argument.** Let `u = math.ulp(0.0)`, the smallest positive subnormal float, `2**-1074`. The exact allowance with `rel_tol=0.75` is `3u/4`. Its distance from zero is `3u/4`; its distance from `u` is `u/4`. It therefore rounds to `u`, and the computed comparison becomes `u <= u`. The result is `True` despite the zero absolute tolerance. This refines the documentation's zero-comparison remark; the default-tolerance advice above still holds.

<!-- run:031-33 -->
```python
import math
from fractions import Fraction

u = math.ulp(0.0)
exact_allowance = Fraction(3, 4) * Fraction(u)
print(exact_allowance / Fraction(u))
print(0.75 * u == u)
print(math.isclose(u, 0.0, rel_tol=0.75, abs_tol=0.0))
print(math.isclose(u, 0.0))
```
<!-- out:031-33 -->
```text
3/4
True
True
False
```

The imports provide float operations and exact fractions. The next two assignments keep `u` as a float and compute the allowance as an exact fraction. The first print reports the exact allowance in units of `u`. The second confirms that float multiplication rounds it back to `u`. The final two calls compare the loose relative tolerance with the default; they give different answers.

**Common mistake.** Choosing the tolerance to make the test pass. A run time was expected to be 1.5 seconds. A program reports 1500, because it measured in milliseconds.

<!-- run:031-24 -->
```python
import math

expected_seconds = 1.5
reported = 1500
print(math.isclose(reported, expected_seconds, rel_tol=0.0, abs_tol=1e-12))
print(math.isclose(reported, expected_seconds, rel_tol=0.0, abs_tol=2000))
print(math.isclose(reported / 1000, expected_seconds, rel_tol=0.0, abs_tol=1e-12))
```
<!-- out:031-24 -->
```text
False
True
True
```

The first check is `False`, which is the truth: 1500 is not near 1.5. The second check "repairs" the failure by widening `abs_tol` to 2000, and it shows `True`. Nothing was repaired: with that allowance, 0 and 1999 would also "match" 1.5, so the check misses this unit error. It can still fail for a larger discrepancy: 4000 differs from 1.5 by 3998.5, more than the allowance of 2000. How to notice: a tolerance as large as the quantities being compared, or one that was changed immediately after a failure. The repair is to find the cause, a unit mismatch, and fix that: the third line converts milliseconds to seconds and passes with the tight tolerance. This is the section's sentence: "A tolerance does not repair an incorrect unit, target, or formula."

**Why a researcher cares.** Every test of numerical code compares floats, and every one needs a tolerance chosen from the scale of the task. The main tutorial's chapter [Numerics and mixed precision](../../../tutorial/40_numerics_and_mixed_precision.md) (sections 40.1 "How a float is stored" and 40.2 "Rounding and error") takes this lesson's picture of ticks on a line to the 32-bit and 16-bit floats that models are trained in, where the ticks are much further apart: 16-bit floats have about three significant decimal digits. Two things go wrong in real work when representation is ignored. First, an exact `==` on floats makes a test fail on one machine and pass on another, because the order of additions differed; the investigation at the end of this lesson shows a three-term example. Second, a loose tolerance hides a real bug: a gradient check that "passes" with a tolerance of 0.1 on values of size 0.01 has checked nothing.

## Mental model

Draw names as labels pointing to objects. Evaluate a right-hand expression using the current labels, then redirect the assigned label. This model explains rebinding; it does not yet explain changing the contents of a mutable collection, which lesson 033 adds. Avoid the spreadsheet model in which every prior assignment automatically updates.

## Speaking the language

Read `x = x + 1` as “evaluate the old x plus one, then bind x to that result.” Read `x == 1` as “compare x's value with one.” Read `x is None` as “test whether x is the absence object.” Say “type,” “representation,” and “domain” for three different questions about a numeric input.

## Translation practice

Translate “a real score is at least zero and below one” to `0 ≤ x < 1`, then Python `0 <= x < 1`. Repair “the variable contains its formula”: the name refers to the result of evaluating that formula at the time of assignment. Explain why a translation into valid Python still needs the score's meaning and units.

## Exercises

1. Trace `a=2`, `b=a*3`, `a=9`. Give the final values and explain why b does not change.
2. What are the value and type differences between `"8" + "2"`, `8 + 2`, and `8 / 2`?
3. Compute the integer quotient and remainder of −8 divided by three. Verify reconstruction.
4. Translate “the square of the quantity x plus one” and “x squared plus one” into Python. Evaluate both at x=2.
5. Predict `bool("False")`, `bool(0.0)`, and `None == 0`. Explain their meanings.
6. A record count is `True`. Explain why `count == 1` alone cannot validate an integer-count contract.
7. Trace `x=0; result = x != 0 and 4 / x > 1`, treating the semicolon here as a separator between two statements. Is division attempted?
8. Does printing `round(value, 2)` justify changing a measurement's stated uncertainty to 0.01? Explain.

## Worked solutions

1. a is nine and b is six. b was bound to the result of two times three before a changed; no dependency was stored.
2. Text `"82"` has type str; ten has type int; `4.0` has type float. The operators act on the supplied types, not the visual appearance of their values.
3. The quotient is −3 and remainder one: `-8 = 3 * (-3) + 1`. Quotient −2 would leave a negative remainder for positive divisor three.
4. `(x + 1)**2` gives nine; `x**2 + 1` gives five. The grouping changes which expression the power acts on.
5. True, False, False. Nonempty text is true regardless of spelling; numeric zero is false; absence differs from a numeric zero.
6. True compares numerically equal to one. A contract excluding booleans must check the intended type as well as a permitted numeric range.
7. The first comparison is false, so and stops and returns False. No division by zero is attempted.
8. No. Display precision does not establish measurement accuracy. Retain the original value and report uncertainty supported by the measurement procedure.

## Checkpoint

For a nonnegative integer record count n and positive integer batch size b, explain the roles of n, b, `n // b`, and `n % b`. Calculate n=23,b=4 by hand, translate the reconstruction into Python, and identify the invalid boundary b=0. Then explain what would change if n arrived as the string `"23"` or as None. You are ready to continue when you can separate input representation, allowed values, arithmetic, and output meaning.

[Previous lesson](../03_linear_algebra/030_tensors_shapes_and_contractions.md) · [Next lesson](032_control_flow_and_invariants.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Ask these in order whenever you read or write a line that computes a value.

1. *Which statement and which expressions?* What instruction does the line perform, what values do its expressions produce, and what effects do they have? A call can both return a value and change state. If it is an assignment to a name, evaluate its right side, including any effects, then move the name's arrow to the result.
2. *What does each name refer to at this moment?* Read it from the trace, not from memory of an earlier line.
3. *What is the type of each operand?* `int`, `float`, `str`, `bool` or `NoneType`. Does the operator mean what you intend for that pair of types?
4. *Which question does the operator ask?* A fractional share (`/`), complete groups (`//`), a leftover (`%`), a power (`**`). Value equality (`==`), identity (`is`), or a truth value?
5. *How does it group?* Which operator is applied last? Would parentheses remove a doubt?
6. *What is the domain?* Which inputs are refused (a zero divisor, text that is not a number), and which are accepted by Python and still wrong for the problem (a negative count, `True` as a count, zero mistaken for "missing")?
7. *Exact or approximate?* Integer arithmetic is exact. Float arithmetic may round when the exact result does not fit. If floats are compared, how many roundings happened on each side, and what tolerance does the task justify?
8. *What would the output look like if I were wrong?* A program that ran and printed a number has shown that the syntax was legal. It has not shown that the number means what you think.

### Where this lives in real systems

Each pointer below was checked by opening the file on 2026-12-08.

- Rebinding and the trace table: [Day 0 primer: read, trace and debug a Python program](../../../tutorial/00_primer_python_tracing.md), sections T.2 "Values and their types", T.3 "Names are bound to values", T.4 "The trace table" and T.5 "Expressions and the order of operations". The table used in this lesson is the same instrument with one more column.
- The same ideas in compact reference form: [Day 0 primer: Python](../../../tutorial/00_primer_python.md), items 1 "Values and types" and 2 "Variables are names for objects".
- `is not None` for an optional argument: `code/transformer.py`, line 58 (`if mask is not None:`) and line 65 (`if dropout is not None:`), read in [The Transformer, line by line 2](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md), sections L2.5 and L2.7.
- `%` as a contract and `//` as a count: `code/transformer.py`, line 85 (`assert d_model % n_heads == 0, "d_model must be divisible by n_heads"`) and line 87 (`self.d_k = d_model // n_heads`), read in [The Transformer, line by line 3](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md), section 3.5.
- `**` with a negative float exponent, and precedence against `*`: `code/transformer.py`, line 321 (`return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)`), read in [The Transformer, line by line 6](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md), section 6.8.
- Float representation at other widths: [Chapter 40: Numerics and mixed precision](../../../tutorial/40_numerics_and_mixed_precision.md), sections 40.1 and 40.2.

### A small investigation

**Question.** For real numbers, `(a + b) + c` and `a + (b + c)` are always equal: addition is associative (lesson 002). Is that true for the floats `0.1`, `0.2` and `0.3`?

**Prediction, written before running.** A reasonable first prediction is "yes: both groupings add the same three numbers, so both print the same thing." Write your own prediction down before you read on.

**Method.** Compute both groupings as floats. Compare them with `==`. Then find out which one is nearer the truth: compute the exact sum of the three stored floats with `Fraction` (no rounding), and subtract it from each float result, again exactly.

**Criterion, decided before running.** The prediction is confirmed if `left == right` prints `True`. It is refuted if it prints `False`. If it is refuted, the grouping with the smaller exact error is the more accurate one, and the size of each error is to be reported in units of `1/2**55`.

<!-- run:031-25 -->
```python
from fractions import Fraction

left = (0.1 + 0.2) + 0.3
right = 0.1 + (0.2 + 0.3)
print(left, right)
print(left == right)

exact = Fraction(0.1) + Fraction(0.2) + Fraction(0.3)
unit = Fraction(1, 2**55)
print((Fraction(left) - exact) / unit)
print((Fraction(right) - exact) / unit)
print(Fraction(0.2 + 0.3))
print(Fraction(0.2) + Fraction(0.3) == Fraction(0.2 + 0.3))
```
<!-- out:031-25 -->
```text
0.6000000000000001 0.6
False
3
-1
1/2
True
```

**Result.** The two groupings print different numbers, `0.6000000000000001` and `0.6`, and `left == right` is `False`. The prediction is refuted: float addition is not associative. The exact errors are `3` units for the left grouping and `-1` unit for the right grouping (a unit is `1/2**55`, about `2.8 × 10**-17`), so here the right grouping is three times nearer the exact sum of the stored values. The last two lines show why: the stored `0.2` and the stored `0.3` add to exactly one half, with no rounding at all, so the right grouping suffers one rounding where the left suffers two.

**What would have changed my mind.** If `left == right` had printed `True`, this single case would have been consistent with associativity, and it would have proved nothing general: one agreeing example does not establish a rule, and a second triple would have been needed. One disagreeing example does refute the rule, which is why this run settles the question. The result does not say "always group from the right": with other numbers the left grouping wins. It says that the order of float additions is part of the computation.

**Why it matters.** A sum over a million loss values is computed in one order on one machine and in another order on a machine that splits the work across processor cores or a graphics card. The last digits differ. That is the reason a float `==` between two runs is the wrong test and a tolerance is the right one, and it is the subject of the section "A million terms: storage, accumulator and output" in [Chapter 40](../../../tutorial/40_numerics_and_mixed_precision.md).

### Say it in one minute

"A Python program is a list of statements run from top to bottom. An assignment does two things in order: it evaluates the expression on the right using what the names refer to now, then it makes the name on the left refer to the result. It does not store a formula, so changing x later does not update a y that was computed from x. Every object has an identity, a type and a value. The type decides what an operator means: plus adds numbers and joins strings, and it refuses a string with a number. Converting with int or str returns an object of the requested type and can reuse an object; it does not check that the value makes sense for my problem. With built-in integers and floats, successful slash division gives a float; double slash gives the count of complete groups, rounding down; percent gives the leftover; and groups times size plus leftover gives back the original. Double star is the power and binds tighter than a minus in front. Double-equals compares values; is compares identity. I use it for None, exact type objects, or a deliberate test that two names share an object. False, None, numeric zero, empty text and empty collections such as [] count as false. The nonempty string 'False' counts as true. And and or stop as soon as the answer is known and hand back one of their operands. Finite floats are whole numbers over powers of two, so one tenth is stored as a near neighbour; I compare floats with a tolerance chosen from the size of the numbers in the task, never one chosen to make a failing check pass."

## More practice, fully worked

Work each problem on paper before you read its solution. For a trace problem, write the table first.

### Problem 1 (routine, trace by hand)

Trace this program and give its output.

```python
a = 5
b = a
a = a * 2
c = a - b
b = c
print(a, b, c)
```

**Worked solution.** One row per line. "unbound" means the name has not been assigned yet.

| Step | Line | What is evaluated | `a` | `b` | `c` | Printed |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `a = 5` | the literal `5` | 5 | unbound | unbound | |
| 2 | `b = a` | `a`, which is 5 | 5 | 5 | unbound | |
| 3 | `a = a * 2` | `5 * 2 = 10` | 10 | 5 | unbound | |
| 4 | `c = a - b` | `10 - 5 = 5` | 10 | 5 | 5 | |
| 5 | `b = c` | `c`, which is 5 | 10 | 5 | 5 | |
| 6 | `print(a, b, c)` | 10, 5, 5 | 10 | 5 | 5 | `10 5 5` |

1. Step 2 binds `b` to the object `a` refers to. It does not link `b` to `a`.
2. Step 3 rebinds `a` to 10. `b` stays 5: this is the step that tests whether you hold the spreadsheet model.
3. Step 4 uses the current values, 10 and 5.
4. Step 5 rebinds `b` to the object `c` refers to, which is 5. The value of `b` is unchanged, 5, though it arrived by a different route.

Check by running:

<!-- run:031-26 -->
```python
a = 5
b = a
print("after line 2:", a, b)
a = a * 2
print("after line 3:", a, b)
c = a - b
print("after line 4:", a, b, c)
b = c
print(a, b, c)
```
<!-- out:031-26 -->
```text
after line 2: 5 5
after line 3: 10 5
after line 4: 10 5 5
10 5 5
```

### Problem 2 (by hand: floor division and remainder with signs)

Compute `-17 // 5`, `-17 % 5`, `17 // -5` and `17 % -5`. Verify the reconstruction for each pair.

**Worked solution.**

For `-17` and `5`:

1. Exact quotient: `-17 / 5 = -3.4`. (A negative divided by a positive is negative; `17 / 5 = 3.4`.)
2. Integers on each side: `-4 < -3.4 < -3`.
3. Floor: the one at or to the left, `-4`. So `-17 // 5 = -4`.
4. Multiply back: `5 × (-4) = -20`.
5. Remainder: `-17 - (-20) = -17 + 20 = 3`. So `-17 % 5 = 3`.
6. Range check: `0 ≤ 3 < 5`, the sign of the divisor.
7. Reconstruction: `5 × (-4) + 3 = -20 + 3 = -17`.

For `17` and `-5`:

1. Exact quotient: `17 / -5 = -3.4`.
2. Floor: `-4`. So `17 // -5 = -4`.
3. Multiply back: `-5 × (-4) = 20`.
4. Remainder: `17 - 20 = -3`. So `17 % -5 = -3`.
5. Range check: the remainder is negative, the sign of the divisor, and its size 3 is less than 5.
6. Reconstruction: `-5 × (-4) + (-3) = 20 - 3 = 17`.

The two quotients are equal, `-4`, because the exact quotients are equal. The two remainders differ, `3` and `-3`, because the remainder takes the sign of the divisor. The practice snippet at the end of this section confirms these values.

### Problem 3 (find and repair the error)

Three scores arrive as text. This program is meant to print their mean. It has two errors. Find both, in the order Python would reveal them, and repair them.

```python
first = "0.5"
second = "0.75"
third = "1.0"
mean = first + second + third / 3
print(mean)
```

**Worked solution.**

1. Find the last-applied operator on the right side. `/` binds more tightly than `+`, so the expression groups as `(first + second) + (third / 3)`. The outer operator is the second `+`. Its left operand is `(first + second)` and its right operand is `(third / 3)`.
2. Python evaluates the left operand of the outer `+` before its right operand. It therefore evaluates `first + second` first: str `+` str, which joins to `"0.50.75"`. No error yet, and already wrong.
3. Then `third / 3`: a `str` divided by an `int`. Division has no meaning for text, so Python raises `TypeError`. This is the first error Python reveals. Its cause: the scores are strings.
4. First repair: convert each score with `float` where it enters. Now the line computes `0.5 + 0.75 + 1.0 / 3`.
5. Run that by hand: `1.0 / 3` is about `0.3333`; the sum is about `1.5833`. A mean of three scores cannot be larger than the largest score, 1.0. That sanity check reveals the second error: only the third score was divided.
6. Second repair: group the whole numerator, `(0.5 + 0.75 + 1.0) / 3`.
7. By hand: `0.5 + 0.75 = 1.25`; `1.25 + 1.0 = 2.25`; `2.25 / 3 = 0.75`.
8. Check by a different route: the mean must lie between the smallest score (0.5) and the largest (1.0), and here the three scores are evenly spaced, so the mean is the middle one, 0.75.

<!-- run:031-27 -->
```python
first = "0.5"
second = "0.75"
third = "1.0"
print(first + second)
try:
    mean = first + second + third / 3
except TypeError as e:
    print("TypeError:", e)

first = float(first)
second = float(second)
third = float(third)
print(first + second + third / 3)
print((first + second + third) / 3)
```
<!-- out:031-27 -->
```text
0.50.75
TypeError: unsupported operand type(s) for /: 'str' and 'int'
1.5812345678900533
0.75
```

The first line of output shows the silent wrong joining, the second the error message, the third the half-repaired value above 1, and the last the correct mean.

### Problem 4 (explain aloud)

A colleague writes `rate = correct / total` near the top of a script, later changes `correct`, and is surprised that `rate` is stale. Explain aloud, in under a minute, what happened and what to do.

**Model answer.** "The line rate gets correct over total is an assignment, and an assignment runs once, at the moment Python reaches it. Python evaluated the right side with the objects that correct and total referred to then, got one float, and made the name rate refer to that float. It kept no record of how the float was produced. When you later rebound correct to a new number, you moved the arrow for correct. The arrow for rate still points at the old float, because no statement moved it. A spreadsheet cell would update; a Python name does not. To get the new rate you have to evaluate the expression again after the change: either repeat the assignment at that point, or put the expression in a function and call it when you need the value. You can check which case you are in by printing correct, total and rate on the line before you use rate."

What makes this a good answer: it names the kind of statement, says when it ran, says what was stored (an object, not a formula), names the failed mental model, and gives a repair and a check.

### Problem 5 (coding: a contract for a record count)

Write one expression that is `True` exactly when `n` is a valid record count: its exact type is `int` (so `True` is refused) and it is not negative. Evaluate it for `23`, `True`, `-1`, `"23"`, `23.0` and `None`. Then explain why the two halves must be in that order.

**Worked solution.** The expression is `type(n) is int and n >= 0`.

1. For `23`: `type(23) is int` is `True`, so `and` evaluates the right side: `23 >= 0` is `True`. Result `True`.
2. For `True`: `type(True)` is `bool`, and `bool is int` is `False`. `and` returns `False` at once.
3. For `-1`: the type test is `True`; `-1 >= 0` is `False`. Result `False`.
4. For `"23"`: the type is `str`. `False` at once. The comparison `"23" >= 0` is never evaluated; if it were, it would raise `TypeError`.
5. For `23.0`: the type is `float`. `False`.
6. For `None`: the type is `NoneType`. `False`, and again the comparison that would raise is skipped.

The order matters because of short-circuit evaluation: the type test is a guard that makes the comparison safe. With the halves swapped, `n >= 0 and type(n) is int`, the inputs `"23"` and `None` reach the comparison first and the program stops with an error where it should have answered `False`.

<!-- run:031-28 -->
```python
n = 23
print(type(n) is int and n >= 0)
n = True
print(type(n) is int and n >= 0)
n = -1
print(type(n) is int and n >= 0)
n = "23"
print(type(n) is int and n >= 0)
n = 23.0
print(type(n) is int and n >= 0)
n = None
print(type(n) is int and n >= 0)
try:
    print(n >= 0 and type(n) is int)
except TypeError as e:
    print("TypeError:", e)
```
<!-- out:031-28 -->
```text
True
False
False
False
False
False
TypeError: '>=' not supported between instances of 'NoneType' and 'int'
```

### Problem 6 (connects to machine learning)

A Transformer layer has width `d_model = 512` and `n_heads = 8` attention heads. Each head works in a space of `d_k` dimensions, computed in `code/transformer.py` (line 87) as `d_model // n_heads`, after line 85 has asserted `d_model % n_heads == 0`. (a) Compute `d_k` by hand and state its type. (b) What would `d_model / n_heads` give, and why is it unsuitable? (c) Suppose someone tries `n_heads = 6`. Compute the quotient and remainder, and say how many of the 512 dimensions the heads would cover.

**Worked solution.**

(a) `512 // 8`.

1. `8 × 60 = 480`. Left over: `512 - 480 = 32`.
2. `8 × 4 = 32`. Left over: `32 - 32 = 0`.
3. So `8 × 64 = 512`, the quotient is `64` and the remainder is `0`. `d_k = 64`, an `int`.
4. Check: `64 × 8 = 512`.

(b) `512 / 8` gives `64.0`, a `float`, because `/` on these built-in integers produces a float. A dimension of an array is a count of positions and must be an `int`; NumPy and PyTorch refuse `64.0` as a size.

(c) `512 // 6` and `512 % 6`.

1. `6 × 80 = 480`. Left over: `32`.
2. `6 × 5 = 30`. Left over: `32 - 30 = 2`.
3. Quotient `85`, remainder `2`. Reconstruction: `6 × 85 + 2 = 510 + 2 = 512`.
4. Six heads of 85 dimensions cover `6 × 85 = 510` dimensions. Two of the 512 would belong to no head. The assertion on line 85 exists to refuse this configuration when the model is built, with a message, instead of letting a shape error appear later in a less readable place.

<!-- run:031-29 -->
```python
d_model = 512
n_heads = 8
print(d_model // n_heads, d_model % n_heads, d_model / n_heads)
print(type(d_model // n_heads), type(d_model / n_heads))
n_heads = 6
print(d_model // n_heads, d_model % n_heads)
print(n_heads * (d_model // n_heads))
print(d_model % n_heads == 0)
```
<!-- out:031-29 -->
```text
64 0 64.0
<class 'int'> <class 'float'>
85 2
510
False
```

### Problem 7 (hard: predict four lines)

Predict the output of each line by hand, then check.

```python
print(-2**2 + 7 // 2 * 2 % 3)
print(not 0 == 1)
print("" or 0 or "x")
print(3 and "" and 1 / 0)
```

**Worked solution.**

Line 1, `-2**2 + 7 // 2 * 2 % 3`:

1. Power first: `2**2 = 4`. The expression is now `-4 + 7 // 2 * 2 % 3`, where the minus was applied to the result of the power, giving `-4`. (`**` binds more tightly than the unary minus on its left.)
2. `//`, `*` and `%` share one precedence level and go left to right. First `7 // 2 = 3`. The expression is `-4 + 3 * 2 % 3`.
3. Next `3 * 2 = 6`. The expression is `-4 + 6 % 3`.
4. Next `6 % 3 = 0`. The expression is `-4 + 0`.
5. Addition last: `-4`.

Line 2, `not 0 == 1`:

1. `==` binds more tightly than `not`, so this is `not (0 == 1)`.
2. `0 == 1` is `False`.
3. `not False` is `True`. (The other grouping, `(not 0) == 1`, would be `True == 1`, also `True`; the answer agrees by coincidence here, and the grouping rule is the one in step 1.)

Line 3, `"" or 0 or "x"`:

1. `or` goes left to right: `("" or 0) or "x"`.
2. `"" or 0`: the empty string is falsy, so the result is the right operand, `0`.
3. `0 or "x"`: zero is falsy, so the result is the right operand, `"x"`.
4. `print` shows `x`.

Line 4, `3 and "" and 1 / 0`:

1. `and` goes left to right: `(3 and "") and (1 / 0)`.
2. `3 and ""`: 3 is truthy, so the result is the right operand, the empty string.
3. `"" and (1 / 0)`: the empty string is falsy, so it is returned and the right operand is never evaluated. No division happens and no error is raised.
4. `print` shows an empty line.

<!-- run:031-30 -->
```python
print(-2**2 + 7 // 2 * 2 % 3)
print(not 0 == 1)
print("" or 0 or "x")
print(3 and "" and 1 / 0)
print("the line above is empty")
print(-17 // 5, -17 % 5, 17 // -5, 17 % -5)
```
<!-- out:031-30 -->
```text
-4
True
x

the line above is empty
-4 3 -4 -3
```

The last line also confirms Problem 2.

## Notebook

The companion notebook is the workbench for this lesson: [pq031_values_names_and_types.ipynb](../../../notebooks/prereq_steps/pq031_values_names_and_types.ipynb) (its source of truth is the paired file `pq031_values_names_and_types.py`). It follows the order of the lesson. Before each code cell a text cell says what the cell does, gives a "Say it aloud" line and a "Predict first" prompt; after it, "What to notice" says what the output means. Values you are invited to change are marked `# <- edit me`. It draws the lesson's figures from your numbers (the name-and-object panels for a program of your own, the floor-division line for your own dividend and divisor, the ticks around any float) and ends with five "Try it" exercises, each with a worked answer cell that runs.

## Sources

Every page below was opened on 2026-12-08 and the quoted words were read on the page. The documentation is for Python 3.13, the version installed in this repository (3.13.5). The pages under `library/` are served at an address that begins `https://docs.python.org/3.13/builtins/` after a redirect; the links below follow it.

**Primary sources**

1. *The Python Language Reference*, chapter 7, "Simple statements", section 7.2 "Assignment statements" (Python Software Foundation, Python 3.13 documentation). <https://docs.python.org/3.13/reference/simple_stmts.html#assignment-statements>. Accessed 2026-12-08. States that an assignment evaluates the expression list and assigns the resulting object to the target, and that a name "is rebound if it was already bound". Used in "A program evaluates expressions in an order".
2. *The Python Language Reference*, chapter 4, "Execution model", section 4.2 "Naming and binding". <https://docs.python.org/3.13/reference/executionmodel.html#naming-and-binding>. Accessed 2026-12-08. "Names refer to objects." Used in the same section.
3. *The Python Language Reference*, chapter 3, "Data model", sections 3.1 "Objects, values and types" and 3.2 "The standard type hierarchy". <https://docs.python.org/3.13/reference/datamodel.html>. Accessed 2026-12-08. Identity, type and value; immutability; the guarantee about `c = []; d = []` and the non-guarantee about `a = 1; b = 1`; `None`; integers of unlimited range; Booleans as a subtype of integers. Used in "An object's type determines supported behavior" and "Comparison, identity, and truth".
4. *The Python Language Reference*, chapter 6, "Expressions": 6.5 "The power operator", 6.7 "Binary arithmetic operations", 6.9 "Binary bitwise operations", 6.10 "Comparisons" (including identity comparisons), 6.11 "Boolean operations", 6.17 "Operator precedence". <https://docs.python.org/3.13/reference/expressions.html>. Accessed 2026-12-08. The rules for `+`, `*`, `/`, `//`, `%`, `**`, `^`, chained comparisons, `is`, `and`, `or`, `not`, and the precedence table. Used in the sections on arithmetic and on comparison.
5. *The Python Language Reference*, chapter 2, "Lexical analysis", section 2.3 "Identifiers and keywords". <https://docs.python.org/3.13/reference/lexical_analysis.html#identifiers>. Accessed 2026-12-08. Legal characters in a name; "Case is significant." Used in "A program evaluates expressions in an order".
6. *Built-in Functions* (The Python Standard Library, Python 3.13): `int`, `str`, `type`, `isinstance`, `bool`, `round`, `print`. <https://docs.python.org/3.13/library/functions.html>. Accessed 2026-12-08. `int` truncates floats toward zero; `round` sends ties to the even choice and the `round(2.675, 2)` example; `print` separates its arguments by `sep`. Used throughout.
7. *Built-in Types* (The Python Standard Library, Python 3.13), sections "Truth value testing", "Boolean operations", "Numeric types". <https://docs.python.org/3.13/library/stdtypes.html>. Accessed 2026-12-08. The list of objects considered false; "Integers have unlimited precision." Used in "Comparison, identity, and truth" and "Arithmetic operators".
8. *Built-in Exceptions* (Python 3.13). <https://docs.python.org/3.13/library/exceptions.html>. Accessed 2026-12-08. Definitions of `NameError`, `TypeError`, `ValueError`, `ZeroDivisionError`. Used in the "Common mistake" blocks.
9. *The Python Tutorial*, section 15, "Floating-point arithmetic: issues and limitations" (Python 3.13). <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Accessed 2026-12-08. Floats are binary fractions with 53 bits; most decimal fractions are approximated; the stored value of `0.1` is `3602879701896397 / 2 ** 55`; Python floats are IEEE 754 binary64 on almost all platforms. Used in "Representation is part of numerical reasoning".
10. *math — Mathematical functions*, `math.isclose` (Python 3.13). <https://docs.python.org/3.13/library/math.html#math.isclose>. Accessed 2026-12-08. The inequality `abs(a-b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)`, the defaults, and the remark about comparing with zero. Used in the same section.
11. *fractions — Rational numbers* (Python 3.13). <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. `Fraction` built from a float returns "a Fraction instance with exactly the same value". Used in snippets 031-20, 031-21 and 031-25.
12. *The Python Tutorial*, section 3, "An informal introduction to Python", and section 8, "Errors and exceptions" (Python 3.13). <https://docs.python.org/3.13/tutorial/introduction.html>, <https://docs.python.org/3.13/tutorial/errors.html>. Accessed 2026-12-08. Single and double quotation marks write the same string; how `try` and `except` run. Used in "A program evaluates expressions in an order".
13. *Unicode HOWTO*, "Definitions" (Python 3.13). <https://docs.python.org/3.13/howto/unicode.html>. Accessed 2026-12-08. Character standards and the distinction between ASCII and Unicode, used in the naming explanation.
14. *Glossary*, "parameter" and "argument" (Python 3.13). <https://docs.python.org/3.13/glossary.html#term-parameter>. Accessed 2026-12-08. Named input slots and supplied values, used before the keyword-argument example.

**Secondary sources to expand with**

- Allen B. Downey, *Think Python*, second edition, chapter 2, "Variables, expressions and statements" (Green Tea Press). <https://greenteapress.com/thinkpython2/html/thinkpython2003.html>. A slower textbook treatment of assignment, with "state diagrams", the same picture as this lesson's names and arrows.
- Python Tutor (Philip Guo). <https://pythontutor.com/>. A web tool that runs a short program one step at a time and draws the names and objects after each step. Use it to check a trace table you have already written by hand.
- David Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic", *ACM Computing Surveys*, March 1991 (reprint hosted by Oracle). <https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html>. The standard long reference on rounding error; read it after chapter 40 of the main tutorial.
- "IEEE 754", Wikipedia. <https://en.wikipedia.org/wiki/IEEE_754>. States the rounding rule used in Idea 2 of the last section: "Round to nearest, ties to even" is "the default for binary floating point". The standard itself (IEEE Std 754-2019) is the primary source and was not opened; see below.
- *Programming FAQ*, Python 3.13 documentation. <https://docs.python.org/3.13/faq/programming.html>. Short official answers to questions that follow from this lesson, such as why changing one name appears to change another (lesson 033).

**Unverified**

- The text of the IEEE 754 standard was not opened (it is not freely available). The tie rule "round to nearest, ties to even" is cited from the secondary source above, and the lesson's use of it is confirmed independently by the exact computation in snippet 031-21: the exact sum is a tie and the result has the even numerator.
- The original text of this lesson says to use "the course's Python 3.14 environment" and links to the 3.14 documentation. The layer's snippets were run only with Python 3.13.5. Nothing was run under 3.14.

[Previous lesson](../03_linear_algebra/030_tensors_shapes_and_contractions.md) · [Next lesson](032_control_flow_and_invariants.md) · [Course map](../../COURSE_MAP.md)
