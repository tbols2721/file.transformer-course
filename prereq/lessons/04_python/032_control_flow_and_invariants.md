# 032 Control flow and invariants

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each line of Python, how to think about it, a trace by hand with no step skipped, the same thing run in Python line by line, and a picture. "By hand" means **tracing**, as in lesson 031: you write a table with one row for every line that runs, in the order it runs, recording what each name refers to, and only then do you run the program to check the table. In this lesson a line can run many times or not at all, so the table also records the route. A loop invariant is treated as something you write down in words, check at the start, keep through one pass, and use at the end. The layer also uses `assert` lines to check claims during a run; some check only part of an invariant, so compare each expression with the full sentence. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The outputs in this layer come from Python 3.13.5, the interpreter installed in this repository, and each rule of the language is quoted from the Python 3.13 documentation with its link.

## Prerequisites

Complete lesson 031. You need assignments, comparisons, truth values, and integer quotient and remainder. No previous loop syntax is assumed. Predict each independent Python block on paper before executing it. Record values after each repeated step, not only the final output.

## Learning goals

Select behavior with branches, repeat a calculation with for and while, and distinguish a sequence's values from its indices. Explain short-circuit conditions, maintain a loop invariant, and justify termination. Recognize boundary cases and distinguish a loop that ran from a loop that covered its intended domain.

## Branches choose which statements execute

An **if statement** selects an indented block when its condition is true. `elif` means “otherwise, if”; `else` handles the remaining case. A colon ends the header. Indentation defines the block: use four spaces per level consistently. Statements aligned after the block resume the surrounding sequence. Indentation is part of Python syntax, not merely visual decoration.

```python
score = 0.75
if score < 0 or score > 1:
    label = "invalid"
elif score >= 0.8:
    label = "high"
else:
    label = "ordinary"
print(label)
print(0 <= score <= 1)
```

Expect `ordinary` and `True`. Only the first matching branch executes. At score one, the first condition is false and the second true. At score 1.2, the first branch wins even though the second comparison would also be true. At score zero, the final branch runs. This boundary analysis explains the rule better than one successful example.

Several independent if statements differ from one if/elif chain: each independent condition can cause an action. Choose the structure according to whether categories are exclusive. For example, a record may be both late and incomplete; one label need not suppress the other. Do not add `else` merely because it looks symmetrical; sometimes no action is the correct false case.

A condition does not guarantee its input has the intended type. `0 <= score <= 1` works for the finite real-number examples here; arbitrary text can raise an error, and nonfinite floating-point values need an explicit policy. Later lessons teach validation before processing. State the input domain before claiming a branch covers every possible input.

### Step by step: branches choose which statements execute

This part takes the section above one idea at a time: the parts of an `if` statement; how Python chooses one block of an `if`/`elif`/`else` chain; why indentation is part of the program; the difference between one chain and several separate `if` statements; why the order of the tests matters; and what a condition does not check.

#### Idea 1: the parts of an `if` statement

**Say it aloud.** Read `if score < 0 or score > 1:` as "if score is less than zero or score is greater than one, colon". By meaning: "test this condition; when it counts as true, run the indented lines below." Read `elif score >= 0.8:` as "el-if score is at least zero point eight". By meaning: "otherwise, if this second condition counts as true, run these lines instead." Read `else:` as "else". By meaning: "otherwise, when no test above was true, run these lines."

**How to think about it.** Name the parts before you trace anything.

1. *The header.* The line that starts with `if`, `elif` or `else` and ends with a colon. The colon is required; it says "a block follows".
2. *The condition.* The expression between the keyword and the colon. Python evaluates it and asks for its truth value by the rule of lesson 031: `None`, `False`, a zero number, and empty text or empty collections such as `()` and `[]` count as false. Nonzero numbers and nonempty text, lists and tuples count as true; other types can define their own truth rule. An `else` header has no condition.
3. *The block.* The lines under a header that are indented one level further than the header. (The reference calls a block a **suite**.) The block is what runs when that header is chosen.
4. *The statement after the chain.* The first line that returns to the indentation of the `if`. It runs whichever block was chosen, and it runs when no block was chosen.
5. *What kind of thing is the whole?* One statement. An `if` with its `elif` and `else` parts is a single **compound statement**: a statement that contains other statements.
6. *What is it not?* It is not a loop. Each block runs at most once.

#### Idea 2: exactly one block of a chain runs

The reference gives the full rule in one sentence: the `if` statement "selects exactly one of the suites by evaluating the expressions one by one until one is found to be true ...; then that suite is executed (and no other part of the if statement is executed or evaluated). If all expressions are false, the suite of the else clause, if present, is executed" ([The if statement](https://docs.python.org/3.13/reference/compound_stmts.html#the-if-statement)). The tutorial adds: "There can be zero or more elif parts, and the else part is optional. The keyword 'elif' is short for 'else if'" ([if statements](https://docs.python.org/3.13/tutorial/controlflow.html#if-statements)).

**How to think about it.** Ask these questions, in this order, every time you meet a chain.

1. *What is the first condition, and is it true for the current values?* If yes, its block runs and the chain is finished. Do not read the other conditions: Python does not.
2. *If not, what is the next condition?* Ask the same question. Reaching the second test already tells you something: the first test was false.
3. *If every condition was false, is there an `else`?* If yes, its block runs. If there is no `else`, nothing runs, and that can be the correct behaviour.
4. *What do the tests tell me about the chosen block?* Inside an `if` or `elif` block, its test was true and every earlier test was false. Inside `else`, every test was false; `else` has no test of its own. Write that down; it is the reason the order of the tests matters.
5. *Which values sit on a boundary?* Test those by hand.

**By hand, every step.** Trace the section's program for `score = 0.75`. Number its lines 1 to 9.

| Step | Line | What is evaluated | Result | `label` refers to | Printed |
| --- | --- | --- | --- | --- | --- |
| 1 | 1: `score = 0.75` | the literal | `score` is 0.75 | unbound | |
| 2 | 2: `if score < 0 or score > 1:` | `0.75 < 0` is `False`; so `or` evaluates `0.75 > 1`, `False` | condition false: skip line 3 | unbound | |
| 3 | 4: `elif score >= 0.8:` | `0.75 >= 0.8` | `False`: skip line 5 | unbound | |
| 4 | 6: `else:` (route selection, not a separate executed line) | no condition | its block runs | unbound | |
| 5 | 7: `label = "ordinary"` | the literal | bind `label` | `"ordinary"` | |
| 6 | 8: `print(label)` | `label` | | `"ordinary"` | `ordinary` |
| 7 | 9: `print(0 <= score <= 1)` | `0 <= 0.75` and `0.75 <= 1` | `True` | `"ordinary"` | `True` |

The steps one at a time, with the rule beside each:

1. Line 1 binds `score`. (Assignment.)
2. Line 2: the condition is `score < 0 or score > 1`. Comparisons bind more tightly than `or`, so it groups as `(score < 0) or (score > 1)`. The left operand `0.75 < 0` is `False`, so `or` evaluates the right operand, `0.75 > 1`, which is `False`, and returns it. The condition is false. Line 3 is skipped. (Short-circuit rule for `or`, lesson 031; rule of the `if` statement.)
3. Line 4 is reached only because the first condition was false. `0.75 >= 0.8` is `False`: three quarters is to the left of four fifths. Line 5 is skipped.
4. Every condition was false, so the block under `else` runs: line 7 binds `label` to `"ordinary"`.
5. Lines 8 and 9 are after the chain, at the indentation of the `if`. They run on every route.

Lines 3 and 5 never ran. The table has seven route steps, including the selection of `else`. Six source lines executed: 1, 2, 4, 7, 8 and 9. The `else:` header on line 6 selects the remaining route; it does not execute a separate operation or evaluate a condition.

Now the boundary values, each by the same three questions. "Not reached" means Python never evaluated that test.

| `score` | First test `score < 0 or score > 1` | Second test `score >= 0.8` | Block that runs | `label` |
| --- | --- | --- | --- | --- |
| `-0.1` | `-0.1 < 0` is `True` | not reached | first | `invalid` |
| `0` | `0 < 0` is `False`; `0 > 1` is `False` | `0 >= 0.8` is `False` | else | `ordinary` |
| `0.75` | `False` | `False` | else | `ordinary` |
| `0.8` | `False` | `0.8 >= 0.8` is `True` | second | `high` |
| `1` | `1 < 0` is `False`; `1 > 1` is `False` | `1 >= 0.8` is `True` | second | `high` |
| `1.2` | `1.2 < 0` is `False`; `1.2 > 1` is `True` | not reached | first | `invalid` |

Check by a different route: the regions on a number line. The first test is true strictly left of 0 and strictly right of 1. What is left over is the interval from 0 to 1 with both ends included. Inside it, the second test is true from 0.8 upward, with 0.8 included. So `[0, 0.8)` is ordinary and `[0.8, 1]` is high. The six rows agree with that picture, and the picture below draws it.

**In Python, line by line.** The first snippet is the section's program for `0.75`, with two extra lines that show the value of each test and one extra `print` inside each block, so the output shows the route.

<!-- run:032-01 -->
```python
score = 0.75
print("first test, score < 0 or score > 1:", score < 0 or score > 1)
print("second test, score >= 0.8:", score >= 0.8)
if score < 0 or score > 1:
    print("the first block runs")
    label = "invalid"
elif score >= 0.8:
    print("the second block runs")
    label = "high"
else:
    print("the else block runs")
    label = "ordinary"
print(label)
print(0 <= score <= 1)
```
<!-- out:032-01 -->
```text
first test, score < 0 or score > 1: False
second test, score >= 0.8: False
the else block runs
ordinary
True
```

Line by line:

- `score = 0.75` binds the name.
- The two `print` lines show the two tests as values: both are `False`. They are here for you to read; the chain below evaluates the tests again for itself.
- `if score < 0 or score > 1:` tests the first condition. It is false, so the two indented lines under it are skipped: "the first block runs" is not printed.
- `elif score >= 0.8:` tests the second condition. False again; its block is skipped.
- `else:` has no test. Its block runs: the output shows "the else block runs", and `label` is bound to `"ordinary"`.
- `print(label)` shows `ordinary`. `print(0 <= score <= 1)` shows `True`.

Exactly one of the three "block runs" messages appears. Change the first line to `score = 1.2` and predict which one before you run.

**Picture.** Look first at the top box, `score = 0.75`, and follow the thick arrows downward. Each diamond is one test. A solid red arrow leaving a diamond to the right is the route taken when the test is true; it leads to that test's block. A dashed blue arrow leaving downward is the route taken when the test is false; it leads to the next test, or to the `else` block. For 0.75 the thick route goes down through both diamonds on the "False" side and ends in the box `label = "ordinary"`, drawn with a thick border. The thin grey lines show that all three blocks lead to the same next statement, `print(label)`. Conclude: there are three routes through the chain and every value of `score` takes exactly one of them.

![Flow diagram: two diamond-shaped tests in a column; a True arrow from each leads right to an assignment of label; False arrows lead down to the next test and finally to the else block; the route for score 0.75 is drawn thick and ends at label = "ordinary"](../../figures/032_branch_flow.png)

The second picture is the check "by a different route" drawn out. Look first at the three vertical lines at 0, 0.8 and 1: they are the boundaries. The hatched bands at both ends are "invalid", the plain band is "ordinary", the dotted band is "high". A filled circle sits directly above each boundary, with the colour of the band that the boundary value belongs to. The comparison that decides it is written above the circle. The three triangles are the test values -0.1, 0.75 and 1.2. Conclude: a rule with boundaries is known only when you know which side each boundary value falls on.

![A number line of scores from -0.4 to 1.4 with bands labelled invalid, ordinary, high and invalid, and notes that 0 is ordinary, 0.8 is high and 1 is high](../../figures/032_branch_regions.png)

#### Idea 3: the order of the tests is part of the rule

**How to think about it.** In a chain, each test is asked only of the values that failed every earlier test. So the second test in the section, `score >= 0.8`, never sees 1.2: the first test has already taken it. If you exchange the two tests, 1.2 reaches `score >= 0.8` first, passes it, and is labelled "high". Ask of every chain: which values can reach this test? Put the test that rejects bad input first.

**Common mistake.** Tests in the wrong order. The snippet runs both orders for `score = 1.2`.

<!-- run:032-02 -->
```python
score = 1.2
if score >= 0.8:
    label = "high"
elif score < 0 or score > 1:
    label = "invalid"
else:
    label = "ordinary"
print("wrong order:", label)

if score < 0 or score > 1:
    label = "invalid"
elif score >= 0.8:
    label = "high"
else:
    label = "ordinary"
print("right order:", label)
```
<!-- out:032-02 -->
```text
wrong order: high
right order: invalid
```

The wrong order labels an impossible score "high" and raises no error. How to notice: for each block, write down what is known to be true inside it. In the wrong order, the first block knows only `score >= 0.8`, which does not exclude 1.2. In the right order, the second block knows "not below 0, not above 1, and at least 0.8", which is the interval `[0.8, 1]`. The repair is the order of the section: validity first.

#### Idea 4: indentation decides which lines belong to a block

The reference: "Leading whitespace (spaces and tabs) at the beginning of a logical line is used to compute the indentation level of the line, which in turn is used to determine the grouping of statements" ([Indentation](https://docs.python.org/3.13/reference/lexical_analysis.html#indentation)). The tutorial says the same in one phrase: "indentation is Python's way of grouping statements" ([First steps towards programming](https://docs.python.org/3.13/tutorial/introduction.html#first-steps-towards-programming)).

**Say it aloud.** When you read a block aloud, say where it begins and ends: "if count is greater than zero, colon; indented: print there are records; back out: print after the if." Saying "indented" and "back out" is the spoken form of the spaces.

**How to think about it.** For the indented blocks here, ask: which enclosing block is still open at this line? Trace downward: a header opens a block when the next statement indents; returning to the header's indentation or less closes that block. The nearest still-open header owns the line. In the first snippet, `label = "ordinary"` belongs to `else:`, not to the earlier `if:` or `elif:`. Moving a line four spaces left takes it out of its current block. It then follows the surrounding block's route, which may itself depend on a branch or loop. Nothing else about the line changes, so this mistake is hard to see by reading the words.

**In Python, line by line.** Programs A and B below differ only in the indentation of one line. In the error handlers, `except ... as e` names the caught exception object `e`. An **attribute** is a named piece of information on an object; the dot in `e.msg` selects its message text. `SyntaxError` and its subtype `IndentationError` provide this attribute. Printing `e` also includes the source label and line number for these errors; printing `e.msg` keeps only the explanation. Other handlers below print `e` because their exception types already display the needed message.

<!-- run:032-03 -->
```python
count = 0
if count > 0:
    print("A: there are records")
    print("A: this line is inside the block")
print("A: after the if")

if count > 0:
    print("B: there are records")
print("B: this line is outside the block")
print("B: after the if")

try:
    compile("if count > 0:\nprint('there are records')", "typed_lines", "exec")
except IndentationError as e:
    print("IndentationError:", e.msg)
try:
    compile("if count > 0\n    print('there are records')", "typed_lines", "exec")
except SyntaxError as e:
    print("SyntaxError:", e.msg)
```
<!-- out:032-03 -->
```text
A: after the if
B: this line is outside the block
B: after the if
IndentationError: expected an indented block after 'if' statement on line 1
SyntaxError: expected ':'
```

Line by line:

- `count = 0` makes the condition `count > 0` false in both programs.
- Program A: both indented lines are in the block, so both are skipped. Only "A: after the if" is printed.
- Program B: the second `print` starts at the left edge, so it is not in the block. It runs although the condition is false. Two lines are printed.
- The first `compile` call checks a two-line text in which the line after the header is not indented (`\n` inside a string marks the end of a line). Python refuses the text before running anything, with an `IndentationError` that says an indented block was expected after the `if` statement on line 1. A header must be followed by at least one indented line.
- The second `compile` call checks a header without its colon. The message says a colon was expected.

**Common mistake.** The wrong move is program B when program A was meant: a line that should depend on the condition is left at the outer level, or the reverse. Python reports nothing, because both programs are legal. How to notice: test the route where the condition is false, and check that every line you expected to be skipped was skipped. The repair is to indent the line to the level of its block, four spaces per level.

#### Idea 5: one chain or several separate `if` statements

**How to think about it.** Ask: can more than one of these conditions be true for the same input, and if so, should more than one action happen? If the categories exclude each other (a score has exactly one label), use one chain. If they are independent facts (a record is late; a record is incomplete), use separate `if` statements, each with its own decision. And ask of every `else`: is there truly something to do in the remaining case? If not, leave it out.

**In Python, line by line.**

<!-- run:032-04 -->
```python
late = True
incomplete = True

if late:
    print("chain: late")
elif incomplete:
    print("chain: incomplete")

if late:
    print("independent: late")
if incomplete:
    print("independent: incomplete")

late = False
incomplete = False
if late:
    print("independent: late")
if incomplete:
    print("independent: incomplete")
print("a record that is on time and complete gets no label")
```
<!-- out:032-04 -->
```text
chain: late
independent: late
independent: incomplete
a record that is on time and complete gets no label
```

Line by line:

- `late = True` and `incomplete = True` describe a record with both problems. A Boolean value can be the whole condition: `if late:` reads "if late".
- The chain prints only "chain: late". Its second test is never evaluated, because the first block ran. The fact that the record is incomplete is lost.
- The two separate `if` statements each make their own decision. Both lines are printed.
- With both names rebound to `False`, neither separate `if` prints anything. No `else` is needed: for a record with no problem, doing nothing is correct.

#### Idea 6: a condition does not check the type or the kind of its input

**How to think about it.** The chain was designed for ordinary finite numbers. Ask what else could arrive. Text: `"0.75" < 0` has no meaning and raises `TypeError` (lesson 031). A special float called **NaN**, "not a number", which arithmetic produces for undefined results such as infinity minus infinity: every ordering comparison with NaN is false. So NaN fails the first test and fails the second and lands in `else`, where it is labelled "ordinary". This is what the section means by "nonfinite floating-point values need an explicit policy." The function `math.isnan` returns `True` for NaN. In the next snippet, `float("nan")` constructs that special float: `"nan"` is one of the spellings `float` accepts, not arbitrary nonnumeric text. The Python 3.13 [`float` reference](https://docs.python.org/3.13/library/functions.html#float), opened 2026-12-08, allows "a string representing a NaN (not-a-number)".

**Common mistake.** Trusting the `else` block to mean "a valid score between 0 and 0.8". The `else` block means "everything that failed the tests above", and that set can be larger than you pictured.

<!-- run:032-05 -->
```python
import math

score = float("nan")
print(score < 0, score > 1, score >= 0.8)
if score < 0 or score > 1:
    label = "invalid"
elif score >= 0.8:
    label = "high"
else:
    label = "ordinary"
print(label)

if math.isnan(score) or score < 0 or score > 1:
    label = "invalid"
elif score >= 0.8:
    label = "high"
else:
    label = "ordinary"
print(label)

score = "0.75"
try:
    if score < 0 or score > 1:
        label = "invalid"
except TypeError as e:
    print("TypeError:", e)
```
<!-- out:032-05 -->
```text
False False False
ordinary
invalid
TypeError: '<' not supported between instances of 'str' and 'int'
```

The first line of output shows all three comparisons false for NaN. The original chain then prints `ordinary`: an undefined score has been given a normal label, silently. How to notice: ask what the `else` block is known to contain, and try the strangest input you can name. The repair is an explicit test placed first; the second chain prints `invalid`. The last block shows that text is not mislabelled but refused, with a `TypeError`. Lesson 034 teaches how to validate inputs before a chain like this runs.

**Why a researcher cares.** Every branch in model code is a claim about which cases exist. The attention function in `code/transformer.py` has the branch `if mask is not None:` on line 58 with no `else`: when no mask is given, doing nothing is the correct action, as in Idea 5 ([The Transformer, line by line 2](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md), section L2.5). The NaN case is not academic: a loss that has become NaN returns `False` for ordering comparisons and `==` with numbers, while `!=` returns `True`, even against itself, so a check such as `if loss < best_loss:` quietly stops saving checkpoints, and `if loss > threshold: stop()` never fires. A training loop that guards against divergence needs the explicit test, `math.isnan(loss)`, placed first. The main tutorial teaches branches with their trace tables in [Day 0 primer: read, trace and debug a Python program](../../../tutorial/00_primer_python_tracing.md), section T.7.

## For loops visit supplied values

A **for loop** obtains successive values from an **iterable**, an object that can supply items, and assigns each value to its loop name. A tuple such as `(2, 5, 3)` is an ordered group, written using commas; lesson 033 develops collections fully. The loop `for value in (2, 5, 3):` visits those three values in that order. The name value is not automatically an index.

`range(stop)` supplies integers from zero up to but excluding stop. `range(start, stop)` begins at start. `range(start, stop, step)` changes by step each time; step cannot be zero. Thus `range(1, 5)` supplies one through four, while `range(5, 0, -2)` supplies five, three, one. An empty range supplies no values and executes the body zero times. A range describes values without building a list containing all of them. These conventions are specified in the [Python control-flow tutorial](https://docs.python.org/3.14/tutorial/controlflow.html#the-range-function).

```python
total = 0
count = 0
for value in (2, 5, 3):
    total = total + value
    count = count + 1
    print(count, total)
print(total / count)
for value in range(5, 0, -2):
    print(value)
```

Expect `1 2`, `2 7`, `3 10`, `3.1234567890053335`, `5`, `3`, `1`, on separate lines. The first loop maintains both a count and a total. Its mean calculation is valid because this supplied sequence is nonempty. Replacing it by the empty tuple `()` leaves count zero; the final division would be invalid. A reusable mean calculation must explicitly reject empty input or define another documented result.

The first body can abbreviate `total = total + value` as `total += value`. For these immutable numbers, it calculates a new numeric value and rebinds total. This syntax can have in-place behavior for mutable collections; do not generalize the numeric explanation to every type. The loop variable remains bound to its last assigned item afterward if any item was supplied. Do not rely on a last value existing when a loop might be empty.

### Step by step: for loops visit supplied values

This part takes the section above one idea at a time: what one `for` statement makes Python do; how to trace a loop in a table; what `range` supplies and how to list its values by hand; the difference between a value and an index; the loop that runs zero times; and the short form `+=`.

#### Idea 1: what a `for` statement does

The reference describes it as a procedure ([The for statement](https://docs.python.org/3.13/reference/compound_stmts.html#the-for-statement)): the expression after `in` "is evaluated once; it should yield an iterable object. ... The first item provided by the iterator is then assigned to the target list using the standard rules for assignments ..., and the suite is executed. This repeats for each item provided by the iterator. When the iterator is exhausted, ... the loop terminates."

Here an **iterator** is the object Python obtains from the iterable to fetch items one at a time, keeping its place between requests. The **target list** is the assignment target in the header; in this example it is the single name `value`, not a Python list object.

**Say it aloud.** Read `for value in (2, 5, 3):` as "for value in two, five, three, colon". By meaning: "take the items two, five and three one at a time, in that order; for each one, bind the name value to it and run the indented block." One run of the block is called a **pass** or an **iteration**.

**How to think about it.** Ask these questions in order.

1. *What supplies the items?* The expression after `in`. Here it is the tuple `(2, 5, 3)`, three items. It is evaluated once, before the first pass.
2. *What is the loop name?* The name between `for` and `in`, here `value`. At the start of each pass Python assigns the next item to it. This is an ordinary assignment, the one from lesson 031: the arrow from `value` moves to the next item.
3. *What is the block?* The indented lines under the header. They run once per item.
4. *How many passes?* In this loop, as many as there are items: three items, three passes; zero items, zero passes. A `break`, taught below, can stop a loop before all items are visited.
5. *What happens after the last item?* Python returns to the `for` line once more, finds no further item, and goes to the first line after the block.
6. *What is it not doing?* It does not count for you. If you need to know how many items have been processed, you keep a counter yourself, as `count` does here.

**By hand, every step.** Trace the section's first loop. Number the lines of the program 1 to 7: line 1 is `total = 0`, line 2 is `count = 0`, line 3 is the `for` header, lines 4 to 6 are the block, line 7 is `print(total / count)`.

| Step | Line | What happens | `value` | `total` | `count` | Printed |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | bind `total` | unbound | 0 | unbound | |
| 2 | 2 | bind `count` | unbound | 0 | 0 | |
| 3 | 3 | first item: bind `value` to 2 | 2 | 0 | 0 | |
| 4 | 4 | `0 + 2` | 2 | 2 | 0 | |
| 5 | 5 | `0 + 1` | 2 | 2 | 1 | |
| 6 | 6 | print | 2 | 2 | 1 | `1 2` |
| 7 | 3 | next item: bind `value` to 5 | 5 | 2 | 1 | |
| 8 | 4 | `2 + 5` | 5 | 7 | 1 | |
| 9 | 5 | `1 + 1` | 5 | 7 | 2 | |
| 10 | 6 | print | 5 | 7 | 2 | `2 7` |
| 11 | 3 | next item: bind `value` to 3 | 3 | 7 | 2 | |
| 12 | 4 | `7 + 3` | 3 | 10 | 2 | |
| 13 | 5 | `2 + 1` | 3 | 10 | 3 | |
| 14 | 6 | print | 3 | 10 | 3 | `3 10` |
| 15 | 3 | no item is left: leave the loop | 3 | 10 | 3 | |
| 16 | 7 | `10 / 3` | 3 | 10 | 3 | `3.1234567890053335` |

Rules used:

1. Steps 3, 7 and 11: the `for` line assigns the next item to `value`. (Rule of the `for` statement.)
2. Steps 4, 8 and 12: `total = total + value` evaluates the right side with the current `total` and the current `value`, then rebinds `total`. (Assignment: evaluate, then bind.)
3. Steps 5, 9 and 13: the same for `count`.
4. Step 15: the `for` line is visited a fourth time. There is no fourth item, so the block is not entered. `value` keeps its last binding, 3.
5. Step 16: `10 / 3` is a float division. Ten thirds is `3.333…`; the float nearest to it prints as `3.1234567890053335` (lesson 031 explains the last digit).

The program has seven lines and the trace has sixteen steps: lines 3 to 6 are visited again and again. Check by a different route: add by hand, `2 + 5 + 3 = 10`, count three items, and `10 / 3` is three and one third. A second check: the number of steps is 2 lines before the loop, plus 3 passes of 4 lines (header and three block lines), plus 1 final visit to the header, plus 1 line after: `2 + 12 + 1 + 1 = 16`.

**In Python, line by line.**

<!-- run:032-06 -->
```python
total = 0
count = 0
for value in (2, 5, 3):
    print("the for line binds value to", value)
    total = total + value
    count = count + 1
    print(count, total)
print("the loop is finished; value still refers to", value)
print(total / count)
for value in range(5, 0, -2):
    print(value)
```
<!-- out:032-06 -->
```text
the for line binds value to 2
1 2
the for line binds value to 5
2 7
the for line binds value to 3
3 10
the loop is finished; value still refers to 3
3.1234567890053335
5
3
1
```

Line by line:

- `total = 0` and `count = 0` set the two accumulators before any item is seen. An **accumulator** is a name that is updated on every pass to build up a result.
- `for value in (2, 5, 3):` starts the loop. The first extra `print` inside the block shows what `value` was bound to at the start of each pass: 2, then 5, then 3.
- `total = total + value` adds the current item. Say: "total gets total plus value."
- `count = count + 1` counts the pass.
- `print(count, total)` shows the pair after each pass: `1 2`, `2 7`, `3 10`. These are rows 6, 10 and 14 of the hand table.
- The line after the block shows that `value` still refers to 3 after the loop.
- `print(total / count)` shows the mean.
- The second loop takes its items from `range(5, 0, -2)` and prints `5`, `3`, `1`, one per pass.

**Picture.** Look first at the left side: the seven lines of the program, numbered, with their indentation. The horizontal axis is the step number, 1 to 16; the vertical axis is the line that executed at that step, with line 1 at the top. Each dot is one row of the hand trace table. A grey solid segment means "on to the next line". A red dashed segment going up means the loop returned to its header, line 3. Follow the dots: down through lines 1 to 6, back up to 3, down to 6, up to 3, down to 6, up to 3 a last time, and then a green dotted segment jumps down past the block to line 7. Conclude: a loop is a route that visits the same lines repeatedly; the number of red jumps is the number of passes, and in this loop, which runs until its items run out, the header is visited one more time than the block. A loop stopped by `break` has no final visit to fetch another item.

![Execution-path plot for the accumulation loop: step number on the horizontal axis and program line on the vertical axis; the path runs down lines 1 to 6, jumps back up to line 3 three times, and finally jumps down to line 7](../../figures/032_for_path.png)

#### Idea 2: `range` describes a list of integers by a start, a stop and a step

The tutorial: "The given end point is never part of the generated sequence; `range(10)` generates 10 values" ([The range function](https://docs.python.org/3.13/tutorial/controlflow.html#the-range-function)). The exact rule is in the library documentation ([Ranges](https://docs.python.org/3.13/library/stdtypes.html#ranges)): "For a positive step, the contents of a range r are determined by the formula `r[i] = start + step*i` where `i >= 0` and `r[i] < stop`. For a negative step, the contents of the range are still determined by the formula `r[i] = start + step*i`, but the constraints are `i >= 0` and `r[i] > stop`." And: "If step is zero, `ValueError` is raised." Here `r[i]` means "item number `i` of the range, counting from zero".

**Say it aloud.** Read `range(1, 5)` as "range one to five" and by meaning "the integers from one up to but not including five: one, two, three, four". Read `range(5, 0, -2)` as "range from five down to zero in steps of negative two" and by meaning "start at five, keep subtracting two while the value is still above zero: five, three, one". Read `range(3)` as "range three": "zero, one, two", three values. Do not say "one through five" for `range(1, 5)`: "through" includes the end, and `range` does not.

**How to think about it.**

1. *How many arguments?* One argument is the stop, and the start is 0 and the step is 1. Two arguments are start and stop. Three are start, stop and step.
2. *Where does it start?* At start, if start is on the allowed side of stop. Otherwise the range is empty.
3. *Which way does it move?* Up for a positive step, down for a negative step.
4. *Where does it end?* At the last value that has not reached stop. Stop itself is never included.
5. *What would break it?* A step of zero: the values would never move, and Python refuses with `ValueError`.
6. *What kind of object is it?* A `range` object: a description (start, stop, step) that supplies its values one at a time when a loop asks. The documentation says a range "will always take the same (small) amount of memory, no matter the size of the range it represents". It is not a list of all the values.

**By hand, every step.** List `range(5, 0, -2)`.

1. Start 5, stop 0, step -2. The step is negative, so a value is included while it is greater than stop: `value > 0`. (Rule for a negative step.)
2. `i = 0`: `5 + (-2) × 0 = 5`. Is `5 > 0`? Yes. Include 5.
3. `i = 1`: `5 + (-2) × 1 = 3`. Is `3 > 0`? Yes. Include 3.
4. `i = 2`: `5 + (-2) × 2 = 1`. Is `1 > 0`? Yes. Include 1.
5. `i = 3`: `5 + (-2) × 3 = -1`. Is `-1 > 0`? No. Stop. The values are 5, 3, 1.

List `range(1, 5)`.

1. Start 1, stop 5, step 1 (the default). A value is included while `value < 5`.
2. 1, 2, 3, 4 are less than 5. The next, 5, is not less than 5. The values are 1, 2, 3, 4: four values, which is `stop - start = 5 - 1`.

List `range(2, 2)`.

1. Start 2, stop 2, step 1. Is `2 < 2`? No. The very first value fails. The range is empty: a loop over it makes zero passes.

Check by a different route: the snippet asks Python for each list. The built-in function `list` builds a list out of the values that a range supplies, so that `print` can show them all at once.

**In Python, line by line.**

<!-- run:032-07 -->
```python
print(range(1, 5))
print(list(range(1, 5)))
print(list(range(5)))
print(list(range(5, 0, -2)))
print(list(range(2, 2)))
print(list(range(4, -1, -2)))
print(list(range(0, 10, 3)))
try:
    print(list(range(1, 5, 0)))
except ValueError as e:
    print("ValueError:", e)
for value in (2, 5, 3):
    print("value:", value)
for index in range(3):
    print("index:", index)
```
<!-- out:032-07 -->
```text
range(1, 5)
[1, 2, 3, 4]
[0, 1, 2, 3, 4]
[5, 3, 1]
[]
[4, 2, 0]
[0, 3, 6, 9]
ValueError: range() arg 3 must not be zero
value: 2
value: 5
value: 3
index: 0
index: 1
index: 2
```

Line by line:

- `print(range(1, 5))` shows `range(1, 5)`: the description, not the values. The range has not built a list.
- `print(list(range(1, 5)))` shows `[1, 2, 3, 4]`. The square brackets are how a list is printed.
- `list(range(5))` is `[0, 1, 2, 3, 4]`: five values starting at zero, and 5 itself is absent.
- `list(range(5, 0, -2))` is `[5, 3, 1]`, as listed by hand.
- `list(range(2, 2))` is `[]`, the empty list.
- `list(range(4, -1, -2))` is `[4, 2, 0]`. Zero is included because `0 > -1`; the stop, -1, is not.
- `list(range(0, 10, 3))` is `[0, 3, 6, 9]`. The next value would be 12, which is not less than 10.
- A step of zero raises `ValueError`, and the message says the third argument must not be zero.
- The last two loops show the difference the section names. `for value in (2, 5, 3)` supplies the values 2, 5, 3. `for index in range(3)` supplies 0, 1, 2, which are the positions of those three values counted from zero. The name you choose changes nothing: Python binds whatever the iterable supplies. A loop name called `index` does not make the items indices.

#### Idea 3: the loop that runs zero times

The reference: "Names in the target list are not deleted when the loop is finished, but if the sequence is empty, they will not have been assigned to at all by the loop" ([The for statement](https://docs.python.org/3.13/reference/compound_stmts.html#the-for-statement)).

**How to think about it.** Before you trust a loop, ask what happens when there are no items. The block never runs. Every name keeps the value it had before the loop. A name that only the loop would have bound, the loop name included, is still unbound. Then look at the first line after the loop and ask whether it still makes sense with those values.

**Common mistake.** Dividing by a count after a loop that may have had nothing to count.

<!-- run:032-08 -->
```python
total = 0
count = 0
for item in ():
    total = total + item
    count = count + 1
print(total, count)
try:
    print(total / count)
except ZeroDivisionError as e:
    print("ZeroDivisionError:", e)
try:
    print(item)
except NameError as e:
    print("NameError:", e)

if count == 0:
    print("no items: the mean is not defined")
else:
    print(total / count)
```
<!-- out:032-08 -->
```text
0 0
ZeroDivisionError: division by zero
NameError: name 'item' is not defined
no items: the mean is not defined
```

`()` is the empty tuple. The block runs zero times, so `total` and `count` are still `0 0`. The division `0 / 0` raises `ZeroDivisionError`. The name `item` was never bound, so using it raises `NameError`. How to notice: trace the loop with no items before you trace it with three. The repair is a branch that decides what an empty input means, as the last four lines do. Whether the right answer is a message, an error or a special value is a decision about the task; the wrong answer is to let the division happen.

#### Idea 4: checking a whole table of cases with a loop

A loop lets one program test every boundary value of the previous section. The block of this loop is the complete `if`/`elif`/`else` chain, indented one level, and the `print` at the end of the block is at the level of the chain, so it runs on every pass whichever branch was taken.

<!-- run:032-09 -->
```python
for score in (-0.1, 0, 0.75, 0.8, 1, 1.2):
    if score < 0 or score > 1:
        label = "invalid"
    elif score >= 0.8:
        label = "high"
    else:
        label = "ordinary"
    print(score, label)
```
<!-- out:032-09 -->
```text
-0.1 invalid
0 ordinary
0.75 ordinary
0.8 high
1 high
1.2 invalid
```

The six lines of output are the six rows of the boundary table you filled in by hand. Indentation now has two levels: the chain is four spaces in (it belongs to the `for`), and each assignment is eight spaces in (it belongs to a branch of the chain, which belongs to the `for`).

#### Idea 5: `+=` is a short way to write an update

The reference: "An augmented assignment statement like `x += 1` can be rewritten as `x = x + 1` to achieve a similar, but not exactly equal effect. In the augmented version, x is only evaluated once. Also, when possible, the actual operation is performed in-place" ([Augmented assignment statements](https://docs.python.org/3.13/reference/simple_stmts.html#augmented-assignment-statements)).

**Say it aloud.** Read `total += value` as "total plus-equals value". By meaning: "add value to total and keep the result under the name total." Read `remaining -= take` as "remaining minus-equals take": "subtract take from remaining."

**How to think about it.** For numbers, which cannot be changed in place, `total += value` does what `total = total + value` does: it evaluates `total + value`, which produces a new number, and rebinds `total`. The phrase "when possible ... in-place" in the quotation is about objects that can be changed, such as lists; lesson 033 covers that case, and the section warns not to carry the numeric explanation over to it. There is a form for each arithmetic operator: `-=`, `*=`, `/=`, `//=`, `%=`, `**=`.

<!-- run:032-10 -->
```python
total = 10
total += 5
print(total)
total -= 3
print(total)
total *= 2
print(total)
total //= 5
print(total)
```
<!-- out:032-10 -->
```text
15
12
24
4
```

Line by line: `total` starts at 10. `total += 5` rebinds it to 15. `total -= 3` gives 12. `total *= 2` gives 24. `total //= 5` gives `24 // 5`, which is 4. Each line reads the old value, computes, and rebinds the same name.

**Why a researcher cares.** A training run is a `for` loop, and almost everything reported about it is an accumulator. The training script of the main tutorial has `for step in range(1, steps + 1):` on line 76 of `code/02_train_reverse_task.py`: with `steps = 2500` the body runs for `step` equal to 1 up to 2500, and the `+ 1` is there because the stop is excluded. Writing `range(steps)` instead would number the steps 0 to 2499, and a learning-rate formula that divides by the step number or raises it to a negative power would then meet a zero on the first pass; `code/transformer.py` guards against exactly that on line 320 with `step = max(step, 1)`. The lesson [The Transformer, line by line 6](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md) (sections 6.8 and 6.12) reads both. The empty-loop case is the evaluation set that turned out to have no examples after filtering: the mean loss is `0 / 0`, and a program that hides the error by reporting `0.0` produces a result that looks excellent.

## An invariant explains every partial result

A **loop invariant** is a claim that remains true at a chosen point on every iteration. For the previous accumulation, after processing k items, count equals k and total equals the sum of those k items. This is stronger than “total eventually looks correct.”

Proving an invariant has three parts. **Initialization:** before any item, k=0, count=0, and total is the empty sum zero. **Preservation:** if the claim holds after k items, adding the next value and increasing count by one establishes it after k+1. **Completion:** once all items are processed, the partial sum is the sum of the full sequence. This reasoning parallels mathematical induction.

The location matters. “At the beginning of each iteration, total sums the items already processed” and “at the end, total includes the current item” describe different moments. Specify one. Trace tables should make the same distinction.

```python
n = 4
total = 0
for k in range(1, n + 1):
    total += k
    print(k, total, k * (k + 1) // 2)
print(total == n * (n + 1) // 2)
```

Expect `1 1 1`, `2 3 3`, `3 6 6`, `4 10 10`, and `True`. The third column is an independently derived formula for each partial sum. Testing four rows is numerical evidence for these cases; the invariant argument covers arbitrary nonnegative integer n when the loop and arithmetic follow the stated rules. At n=0 the loop is empty, and both complete sums are zero. Negative n is outside this intended contract even if the program happens to print a result.

### Step by step: an invariant explains every partial result

This part takes the section above one idea at a time: what a loop invariant is and where in the loop it is claimed; the four things you do with one (write it, check it at the start, keep it through one pass, use it at the end); the `assert` statement that makes the machine check it; the full argument for the sum of the first n integers; and the three ways an invariant goes wrong.

#### Idea 1: an invariant is a sentence about the state, claimed at one fixed place in the loop

**Say it aloud.** Read "after processing k items, `count` equals k and `total` equals the sum of those k items" exactly as written, and then say where it is claimed: "at the bottom of every pass, and before the first pass with k equal to zero." By meaning: "whenever execution stands at that place, the names hold a correct partial answer."

**How to think about it.** Ask these questions in order.

1. *What kind of object is an invariant?* A statement: a sentence that is true or false of the current state. It is not a value and not an instruction. "`total` is the sum of the items processed so far" is a statement. `total = total + value` is an instruction.
2. *What does "invariant" mean?* "Not varying". The values of `total` and `count` change on every pass. The sentence stays true. What is invariant is the relationship between the names, not the names.
3. *Where is it claimed?* At one chosen place, and you must say which. In the middle of a pass, after `total` has been updated and before `count` has, the sentence "`total` is the sum of the first `count` items" is false for a moment. An invariant is allowed to be broken inside the block as long as it is restored by the chosen place.
4. *What is the smallest example?* Before the first pass. Zero items have been processed, `count` is 0, and `total` must be the sum of no items. A sum of no terms is 0: the empty sum of lesson 015.
5. *What is it for?* It turns "the final number looks right" into "every intermediate number is right, for a reason". It also tells you what each name means, which is the fastest way to find a bug: a name whose meaning you cannot state is usually the name that is wrong.
6. *What is it not saying?* It does not say the loop ends. A loop that runs for ever can keep an invariant for ever. Ending is a separate question, taken up in the next section.

#### Idea 2: the four things you do with an invariant

Take the accumulation loop over the items `(2, 5, 3)`.

1. **Write it down.** In words, with the place: "At the bottom of each pass, and before the first pass: `total` equals the sum of the first `count` items, and `count` equals the number of passes completed."
2. **Check it at the start.** Before the first pass, `count` is 0 and `total` is 0. The first 0 items sum to 0. The sentence is true. The section calls this **initialization**.
3. **Keep it through one pass.** Assume the sentence is true at the bottom of some pass, with `count` equal to k. The next pass adds the next item to `total` and adds one to `count`. So `total` becomes the sum of the first k items plus item number k + 1, which is the sum of the first k + 1 items, and `count` becomes k + 1. The sentence is true again at the bottom of this pass. The section calls this **preservation**. Notice the form of the argument: you do not follow the loop from the beginning. You look at one pass in isolation and show that it turns a true sentence into a true sentence.
4. **Use it at the end.** The loop stops when the items run out. At that moment the sentence is still true, and `count` equals the number of items, so `total` is the sum of all the items. The section calls this **completion**.

Steps 2 and 3 are the two halves of a proof by induction (lesson 010): the base case, and "if it holds for k then it holds for k + 1". Step 4 is where the proof pays off.

#### Idea 3: `assert` makes the machine check a sentence

The reference: "Assert statements are a convenient way to insert debugging assertions into a program", and "The extended form, `assert expression1, expression2`, is equivalent to `if __debug__: if not expression1: raise AssertionError(expression2)`" ([The assert statement](https://docs.python.org/3.13/reference/simple_stmts.html#the-assert-statement)). `AssertionError` is the exception "Raised when an assert statement fails" ([Built-in exceptions](https://docs.python.org/3.13/library/exceptions.html#AssertionError)). The built-in name `__debug__` is true in an ordinary run; the same page says it is false "when optimization is requested (command line option -O)", in which case assert lines are skipped.

`AssertionError("kept")` constructs an exception object with the message `"kept"`; the parentheses supply that message. `raise` then signals the exception, interrupting ordinary execution. A matching `except` handler can catch it; without one the program stops. This is what `raise AssertionError(expression2)` means in the quoted expansion.

To write "the sum of the first `count` items" in Python, the snippet uses two things lesson 033 teaches in full. `items[:count]` is a **slice**: the tuple made of the first `count` items of `items` (so `items[:0]` is the empty tuple and `items[:2]` is `(2, 5)`). The built-in `sum` "Sums start and the items of an iterable from left to right and returns the total", and `len` returns "the number of items" ([Built-in functions](https://docs.python.org/3.13/library/functions.html#sum)). They are Python's own adder and counter, an independent route to the same numbers.

**Say it aloud.** Read `assert total == sum(items[:count]), "kept"` as "assert total equals the sum of the first count items, with the message kept". By meaning: "I claim this is true here. If it is not, stop the program at this line and show the message."

**How to think about it.** An `assert` checks the expression you wrote. That expression can state a whole invariant, one part of it, or another useful claim. Ask: does it cover every part of my sentence, and can it be computed by a route that does not reuse the loop's own arithmetic? Repeating the same faulty calculation can repeat the same error. When the expression is true, the line continues without raising an exception. Evaluating the expression still costs work: this check slices and sums a prefix, so its cost grows with the prefix length. When it is false, the program stops at that check. An unchecked part of the invariant could have failed earlier. An `assert` is a test of the cases that actually ran. It is evidence. The argument in Idea 2 is what covers every case.

**In Python, line by line.**

<!-- run:032-11 -->
```python
items = (2, 5, 3)
total = 0
count = 0
assert count == 0 and total == sum(items[:count]), "start: nothing processed, total is the empty sum"
for value in items:
    total = total + value
    count = count + 1
    assert total == sum(items[:count]), "kept: total is the sum of the first count items"
    print(count, items[:count], total)
assert count == len(items) and total == sum(items), "end: every item is in the total"
print(total)
```
<!-- out:032-11 -->
```text
1 (2,) 2
2 (2, 5) 7
3 (2, 5, 3) 10
10
```

Line by line:

- `items = (2, 5, 3)` binds a name to the tuple, so the loop and the checks can both refer to it.
- `total = 0` and `count = 0` are the starting state.
- The first `assert` is "check it at the start". `items[:0]` is the empty tuple and its sum is 0, so the sentence is true and the line does nothing.
- `for value in items:` makes one pass per item.
- The two updates are the work of the pass.
- The second `assert` checks that `total` sums the first `count` items. It stands at the bottom of the pass, the place where the invariant is claimed, and runs three times. It does not separately check that `count` equals the number of completed passes; that part follows from starting at zero and incrementing once per pass in the argument above.
- `print(count, items[:count], total)` shows, for each pass, how many items are done, which ones, and the total: `1 (2,) 2`, then `2 (2, 5) 7`, then `3 (2, 5, 3) 10`. (A tuple with one item prints with a comma, `(2,)`.)
- The third `assert`, after the loop, is "use it at the end": the count is the number of items and the total is the sum of all of them.
- `print(total)` shows `10`. No assertion failed, so there is no other output.

#### Idea 4: the sum of the first n positive integers, argued in full

The loop of the section adds 1, 2, ..., n. The claim: at the bottom of pass k, `total` equals `k(k + 1)/2`.

**Say it aloud.** Read `k(k + 1)/2` as "k times the quantity k plus one, all over two". By meaning: "the sum of the whole numbers from one to k." Read `for k in range(1, n + 1):` as "for each integer k from one up to and including n", and note why the stop is `n + 1`: the stop is excluded, so to include n you stop at n plus one.

**How to think about it.** There are two quantities. One is held by the program: `total`, built by repeated addition. The other is a formula on paper: `k(k + 1)/2`. The invariant says they are equal at the bottom of every pass. The formula is "independently derived" in the section's words: it comes from an argument about numbers, not from running the loop. The picture below gives that argument. Since `k` and `k + 1` are neighbours, one of them is even, so `k(k + 1)` is always even and the integer division `// 2` in the program is exact.

**By hand, every step.** Write the invariant, then do the three checks.

*The invariant.* At the bottom of the pass in which the loop name is k: `total = k(k + 1)/2`. Before the first pass, zero passes have completed, so the formula to check is `total = 0(0 + 1)/2`. This zero is a mathematical count, not a value assigned to the Python name `k`. In this standalone program `k` is still unbound before the loop; the `for` header first binds it to 1 if n ≥ 1. With n = 0 the loop never binds it.

*Check it at the start.*

1. Before the first pass, `total` is 0. (Line `total = 0`.)
2. The formula at k = 0: `0 × (0 + 1) / 2 = 0 × 1 / 2 = 0 / 2 = 0`. (Arithmetic.)
3. Both are 0. The sentence is true before the loop.

*Keep it through one pass.* Assume that at the top of pass k the total is the value left by the previous pass, `(k - 1)k/2`. The pass executes `total += k`. Show that the result is `k(k + 1)/2`.

1. New total `= (k - 1)k/2 + k`. (What `total += k` does.)
2. Write the second term over 2: `k = 2k/2`. So new total `= (k - 1)k/2 + 2k/2`. (Equivalent fractions.)
3. Add the fractions: `= ((k - 1)k + 2k)/2`. (Same denominator.)
4. Factor k out of the numerator: `(k - 1)k + 2k = k((k - 1) + 2)`. (Distributive law, read from right to left.)
5. Simplify the bracket: `(k - 1) + 2 = k + 1`. (Arithmetic.)
6. So new total `= k(k + 1)/2`. This is the invariant at the bottom of pass k.

Try the step with numbers, k = 3: the total before is `2 × 3 / 2 = 3`; adding 3 gives 6; the formula gives `3 × 4 / 2 = 6`.

*Use it at the end.* For n ≥ 1, the last pass has k = n. At its bottom the invariant says `total = n(n + 1)/2`, and the loop ends with that value. For n = 0, `range(1, 1)` is empty: there is no last pass. The start check already gives `total = 0 = 0(0 + 1)/2`.

Where each assumption is used: the starting value `total = 0` is used only in the start check. The shape of the update, "add k", is used only in the pass check. The fact that k takes the values 1, 2, ..., n in order, each once, is used to say that the pass check applies to every pass and, for n ≥ 1, that the last pass has k = n. The n = 0 case uses only initialization.

Check by a different route, the trace for n = 4:

| Pass k | `total` at the top | Update | `total` at the bottom | Formula `k(k + 1)/2` |
| --- | --- | --- | --- | --- |
| (before) | | | 0 | `0 × 1 / 2 = 0` |
| 1 | 0 | `0 + 1` | 1 | `1 × 2 / 2 = 1` |
| 2 | 1 | `1 + 2` | 3 | `2 × 3 / 2 = 3` |
| 3 | 3 | `3 + 3` | 6 | `3 × 4 / 2 = 6` |
| 4 | 6 | `6 + 4` | 10 | `4 × 5 / 2 = 10` |

The last two columns agree in every row, and the "top" column of each row is the "bottom" column of the row above it.

**Picture.** Look first at the left panel. The plain squares form a staircase: 1 square in the top row, then 2, 3, 4. Their number is `1 + 2 + 3 + 4`. The hatched squares are a second copy of that staircase, turned upside down, and the two fit together into a rectangle 4 rows high and 5 squares wide. The rectangle has `4 × 5 = 20` squares, and the plain staircase is half of them: 10. Nothing in that argument depends on the number 4, which is why the formula `n(n + 1)/2` holds for every n. Then look at the right panel. The horizontal axis is k, the number of passes completed, starting at 0, which is "before the loop". Each bar is the `total` the program holds at that moment. Each diamond is the formula `k(k + 1)/2`. Conclude: the diamond sits on top of the bar at every k, including k = 0. That agreement at every k, not only at the last one, is what "invariant" means.

![Left: a staircase of 1, 2, 3 and 4 plain squares and a second hatched copy that together fill a 4 by 5 rectangle. Right: bars showing the loop's total after 0 to 4 passes, 0, 1, 3, 6, 10, with a diamond marking the formula value on each bar](../../figures/032_invariant_staircase.png)

**In Python, line by line.** The snippet carries all three checks as `assert` lines, and a fourth at the top of each pass.

<!-- run:032-12 -->
```python
n = 4
total = 0
assert total == 0 * (0 + 1) // 2, "start: after 0 passes total is the sum of no numbers"
for k in range(1, n + 1):
    before = total
    assert before == (k - 1) * k // 2, "top of pass k: total is 1 + ... + (k - 1)"
    total += k
    assert total == k * (k + 1) // 2, "bottom of pass k: total is 1 + ... + k"
    print(k, before, total, k * (k + 1) // 2)
assert total == n * (n + 1) // 2, "end: total is 1 + ... + n"
print(total == n * (n + 1) // 2)

n = 0
total = 0
for k in range(1, n + 1):
    total += k
    print("this line never runs when n is 0")
assert total == n * (n + 1) // 2
print(n, total)
```
<!-- out:032-12 -->
```text
1 0 1 1
2 1 3 3
3 3 6 6
4 6 10 10
True
0 0
```

Line by line:

- `n = 4` and `total = 0` are the starting state. The first `assert` checks the formula for zero completed passes by substituting the literal 0; it does not read the still-unbound Python name `k`.
- `for k in range(1, n + 1):` runs the block with k equal to 1, 2, 3, 4.
- `before = total` keeps the value from the top of the pass under another name, so that it can be printed after `total` changes.
- The `assert` at the top says the total is the sum up to k - 1. The same loop, the same moment in the argument, and a different formula: the sentence depends on the place.
- `total += k` is the update.
- The `assert` at the bottom says the total is the sum up to k.
- The `print` shows k, the total at the top, the total at the bottom and the formula: `1 0 1 1`, `2 1 3 3`, `3 3 6 6`, `4 6 10 10`. These are the rows of the hand table.
- After the loop, the last `assert` checks the final claim and `print` shows `True`.
- The second half runs the same loop with `n = 0`. `range(1, 1)` is empty, so the block runs zero times and the message inside it is not printed. `total` is still 0, the formula gives `0 × 1 / 2 = 0`, and the output is `0 0`. The start check alone has carried the whole claim: this is why the empty case must be part of the invariant and not an afterthought.

About negative n: `range(1, n + 1)` is empty for every integer n below 1. Changing the initial `n = 4` to `n = -3` leaves `total` equal to 0, while the formula gives `(-3)(-2)/2 = 3`. The original program prints `False` from its final equality test. Snippet 032-12 instead raises `AssertionError` at the final equality check, before printing anything. Neither prints 0. Nothing is wrong with the invariant; the input is outside the stated contract (n is a nonnegative integer), and the argument "the last pass has k = n" does not apply when there is no pass. A program that prints something for an input is not thereby correct for that input.

#### Idea 5: three ways an invariant fails, and what the failing `assert` tells you

**Common mistake.** Each block below contains one wrong move. A failing `assert` is caught so that the snippet can show its message and continue.

<!-- run:032-13 -->
```python
n = 4

total = 10
try:
    assert total == 0, "start: total must be the sum of no numbers, which is 0"
except AssertionError as e:
    print("AssertionError:", e)

total = 0
try:
    for k in range(1, n + 1):
        assert total == k * (k + 1) // 2, "claimed at the top of pass k"
        total += k
except AssertionError as e:
    print("AssertionError:", e, "| failed at k =", k, "with total =", total)

total = 0
for k in range(1, n):
    total += k
try:
    assert total == n * (n + 1) // 2, "end: total is 1 + ... + n"
except AssertionError as e:
    print("AssertionError:", e, "| total =", total)
```
<!-- out:032-13 -->
```text
AssertionError: start: total must be the sum of no numbers, which is 0
AssertionError: claimed at the top of pass k | failed at k = 1 with total = 0
AssertionError: end: total is 1 + ... + n | total = 6
```

- *Wrong starting value.* `total = 10` breaks the sentence before any pass. The start check fails at once. A preservation proof alone does not establish the result: it assumes the invariant is true before a pass and proves it stays true. Starting at 10 violates that assumption. A runtime assertion against the formula would detect the fault: after adding k = 1, the total would be 11, while `1 * (1 + 1) // 2` is 1. The top-of-pass assertion in snippet 032-12 would detect it even before that addition. How to notice: always ask what the accumulator should hold after zero items. The repair is `total = 0`, the empty sum.
- *Right sentence, wrong place.* The sentence "total equals `k(k + 1)/2`" is true at the bottom of pass k. Asserted at the top, before `total += k`, it fails in the very first pass: k is 1, the formula gives 1, and `total` is still 0. The output shows the pass and the value. How to notice: state the place together with the sentence, as the section says. The repair is to move the `assert` below the update, or to keep it at the top and write the formula for k - 1.
- *Loop covers the wrong values.* `range(1, n)` stops at n - 1, an off-by-one error. Every pass keeps the invariant perfectly, and the final claim fails: the total is 6, the sum up to 3. How to notice: the "use it at the end" step asks "what is k in the last pass?", and here the answer is n - 1, not n. The repair is `range(1, n + 1)`.

The three failures match the three checks. An invariant that passes the start check and the pass check can still give the wrong final answer if the loop does not cover the intended items, which is the learning goal "distinguish a loop that ran from a loop that covered its intended domain".

**Why a researcher cares.** Invariants are how correctness of numerical code is argued and how it is debugged. A running mean of the loss has the invariant "`total_loss` is the sum of the losses of the `n_seen` examples processed so far". If a batch supplies its mean loss, multiply that mean by the number of examples in the batch before adding it to `total_loss`. Increase `n_seen` by that same number. Adding only the batch mean can break the invariant on the first batch, even if all batches have equal size.

For losses `(2, 4)`, the sum is `2 + 4 = 6` and the mean is `6 / 2 = 3`. Adding 3 already breaks the required sum of 6. With a final batch `(6,)`, adding the two means gives `3 + 6 = 9`; dividing by the three examples gives `9 / 3 = 3`. Weighting each mean by its batch size gives `2 × 3 + 1 × 6 = 12`, then `12 / 3 = 4`, the correct per-example mean. A separate mistake is averaging batch means equally: `(3 + 6) / 2 = 9/2`. That gives equal weight to the two batches, although they contain different numbers of examples. Neither error is guaranteed to be small; ordinary arithmetic can produce a wrong metric without an exception.

Greedy decoding keeps "the sequence so far has one more token than the number of decoder calls made" (lines 363 to 369 of `code/transformer.py`, read in [The Transformer, line by line 7](../../../tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md), sections T7.6 to T7.8). The `assert` on line 85 of `code/transformer.py`, `assert d_model % n_heads == 0, "d_model must be divisible by n_heads"`, is the same instrument applied to an input instead of a loop: a sentence that must be true, checked where it is first needed. The main tutorial introduces `assert` as a debugging tool in [Day 0 primer: read, trace and debug a Python program](../../../tutorial/00_primer_python_tracing.md), section T.18.

## While loops repeat while a condition remains true

A **while loop** checks its condition before every iteration, including the first. It is useful when the number of repetitions depends on changing state. A correct loop needs both a useful invariant and a reason it eventually stops.

Suppose 23 records must be processed in groups of at most four. Let remaining count unfinished records and processed count finished records. The invariant is `remaining + processed == 23`, with both nonnegative integers. In each iteration, `min(batch_size, remaining)` chooses the smaller value, ensuring the final partial batch cannot consume nonexistent records.

```python
remaining = 23
processed = 0
batches = 0
batch_size = 4
while remaining > 0:
    take = min(batch_size, remaining)
    processed += take
    remaining -= take
    batches += 1
print(processed, remaining, batches)
print(processed + remaining == 23)
```

Expect `23 0 6` and `True`. Subtracting take from one count and adding it to the other preserves their sum. With a positive integer batch size, take is at least one whenever remaining is positive, so remaining strictly decreases through nonnegative integers. It must reach zero. That decreasing quantity is a **termination measure**. If batch size were zero, take would always be zero and the loop would never finish; the input restriction is essential.

An invariant alone does not prove termination: a loop that changes neither count preserves the sum forever. A terminating loop alone does not prove correctness: removing five records when only three remain can finish with invalid negative state. Check both obligations.

### Step by step: while loops repeat while a condition remains true

This part takes the section above one idea at a time: what a `while` statement makes Python do; the trace of the batch loop; its invariant, written, checked at the start, kept through one pass and used at the end; the separate argument that the loop stops; and what goes wrong when either argument is missing.

#### Idea 1: what a `while` statement does

The reference: "This repeatedly tests the expression and, if it is true, executes the first suite; if the expression is false (which may be the first time it is tested) ... the loop terminates" ([The while statement](https://docs.python.org/3.13/reference/compound_stmts.html#the-while-statement)).

**Say it aloud.** Read `while remaining > 0:` as "while remaining is greater than zero, colon". By meaning: "test the condition; if it is true, run the block and come back to test again; if it is false, go on to the line after the block." Read `take = min(batch_size, remaining)` as "take gets the min of batch size and remaining": "take the smaller of the two numbers."

**How to think about it.** Ask these questions in order.

1. *When is the condition tested?* Before every pass, including the first. If it is false the first time, the block never runs.
2. *How many times is it tested?* If the loop finishes because its condition becomes false, one more time than the number of passes: once to enter each pass, and a last false test. A `break` can instead leave from inside a pass without that final test.
3. *What does the block change that the condition depends on?* For a condition on ordinary local values, if the block changes none of them and has no early exit, the condition stays true and the loop never ends.
4. *How is this different from `for`?* A `for` loop over a fixed finite sequence makes at most one pass per item, and exactly one if it finishes by exhausting the sequence. A `break` can stop it early. A `while` loop decides again before each pass, from the current state. Use it when you cannot say in advance how many passes are needed.
5. *What do I know after the loop?* If it finishes by a false condition, use that fact together with the invariant. If it finishes by `break`, inspect that exit separately: the condition may still be true, and the invariant must hold at the exit point to be used there.

The documentation of the built-in function `min` says: "Return the smallest item in an iterable or the smallest of two or more arguments" ([`min`](https://docs.python.org/3.13/library/functions.html#min)). `min(4, 23)` is 4; `min(4, 3)` is 3.

#### Idea 2: the trace of the batch loop

**By hand, every step.** One row for each test of the condition. `sum` is `remaining + processed`, written in its own column because it is the quantity the invariant talks about.

| Test | `remaining > 0`? | `take = min(4, remaining)` | `processed` after | `remaining` after | `batches` after | sum |
| --- | --- | --- | --- | --- | --- | --- |
| (start) | | | 0 | 23 | 0 | 23 |
| 1 | `23 > 0`: yes | `min(4, 23) = 4` | `0 + 4 = 4` | `23 - 4 = 19` | 1 | 23 |
| 2 | `19 > 0`: yes | 4 | 8 | 15 | 2 | 23 |
| 3 | `15 > 0`: yes | 4 | 12 | 11 | 3 | 23 |
| 4 | `11 > 0`: yes | 4 | 16 | 7 | 4 | 23 |
| 5 | `7 > 0`: yes | 4 | 20 | 3 | 5 | 23 |
| 6 | `3 > 0`: yes | `min(4, 3) = 3` | 23 | 0 | 6 | 23 |
| 7 | `0 > 0`: no | (block not run) | 23 | 0 | 6 | 23 |

The steps that need a reason:

1. Test 1. `remaining` is 23, so the condition is true and the block runs. `min(4, 23)` is 4: the batch size is the smaller. (Definition of `min`.)
2. Tests 2 to 5 are the same with smaller `remaining`: each takes 4.
3. Test 6. `remaining` is 3. `min(4, 3)` is 3: now `remaining` is the smaller, and the last batch is a partial one. Without `min` the loop would take 4 records when only 3 exist.
4. Test 7. `remaining` is 0. `0 > 0` is false. The block does not run, and execution goes to the `print` lines. There were 7 tests and 6 passes.

Check by a different route, with the operators of lesson 031: `23 // 4 = 5` complete batches and `23 % 4 = 3` records left over, which need one more, partial batch. `5 + 1 = 6` batches. Reconstruction: `4 × 5 + 3 = 23`.

#### Idea 3: the invariant, in four actions

1. **Write it down.** "Each time the condition is tested: `remaining + processed` equals 23, and both are nonnegative integers." In words: no record has been lost and none has been invented.
2. **Check it at the start.** `23 + 0 = 23`, and 23 and 0 are nonnegative integers. True.
3. **Keep it through one pass.** Assume it is true when the condition is tested and the condition is true, so `remaining` is at least 1. The pass computes `take`, adds it to `processed` and subtracts it from `remaining`.

   1. New sum `= (remaining - take) + (processed + take)`. (The two updates.)
   2. Reorder the terms: `= remaining + processed + (take - take)`. (Addition may be regrouped and reordered.)
   3. `take - take = 0`. (A number minus itself.)
   4. New sum `= remaining + processed = 23`. (The assumption.)
   5. New `remaining` is nonnegative: `take = min(batch_size, remaining)` is at most `remaining`, so `remaining - take ≥ 0`. (This is the step that needs `min`.)
   6. For a nonnegative integer `batch_size`, `take` is a nonnegative integer because it is the smaller of two such integers. Adding it keeps `processed` a nonnegative integer; subtracting it keeps `remaining` an integer, with nonnegativity from step 5. A nonnegative float is not enough: `min(2.5, 23)` is 2.5, leaving counts 2.5 and 20.5 after one pass. The sum survives but the integer claim fails.

4. **Use it at the end.** The loop stops when the condition `remaining > 0` is false, that is, `remaining ≤ 0`. The invariant says `remaining ≥ 0`. Both together: `remaining = 0`. Then the sum gives `processed = 23 - 0 = 23`. Every record was processed, exactly once.

Notice what step 4 used: the invariant and the fact that the condition is false. Neither alone gives `remaining = 0`.

#### Idea 4: why the loop stops (the termination measure)

A **termination measure** is a quantity that (a) is a nonnegative integer whenever the condition is tested and (b) gets strictly smaller on every pass. A nonnegative integer can only be made smaller a finite number of times: starting from 23, at most 23 times. So the passes must run out.

**Say it aloud.** "Remaining is a nonnegative integer, and each pass makes it smaller by at least one, so there can be at most twenty-three passes."

**By hand, every step.** Show that `remaining` is a termination measure when `batch_size` is a positive integer.

1. To show: on every pass, `remaining` decreases by at least 1 and stays a nonnegative integer.
2. A pass runs only when the condition is true: `remaining > 0`. Since `remaining` is an integer, `remaining ≥ 1`. (Here the fact that the counts are integers is used.)
3. `batch_size ≥ 1`. (The hypothesis: a positive integer batch size.)
4. `take = min(batch_size, remaining)` is the smaller of two integers that are each at least 1, so `take ≥ 1`. (Here the hypothesis is used.)
5. New `remaining = remaining - take ≤ remaining - 1`. It went down by at least 1.
6. New `remaining ≥ 0`. (Step 5 of the invariant argument.)
7. So `remaining` takes the values of a strictly decreasing list of nonnegative integers. Such a list is finite. The loop stops.

Drop the hypothesis and the argument breaks at step 4: with `batch_size = 0`, `take = min(0, remaining) = 0`, `remaining` does not change, and the condition is true for ever. The invariant, meanwhile, holds on every pass. That is the counterexample that shows the hypothesis is needed.

**Picture.** Look first at the dashed horizontal line at 23. Each bar is the state at one test of the condition; the bars are in time order from left to right. The plain lower part of a bar is `processed` and the hatched upper part is `remaining`, with the numbers written inside. Every bar reaches the dashed line exactly: that is the invariant, `processed + remaining = 23`. Now look only at the hatched parts: 23, 19, 15, 11, 7, 3, and then none. They shrink at every step and cannot shrink below zero: that is the termination measure. Under each bar is the test itself; the first six are true, and the seventh, `0 > 0`, is false and ends the loop. Conclude: "the height never changes" and "the hatched part always shrinks" are two different facts, each needs its own argument, and the loop is correct because both hold.

![Seven stacked bars, one per test of the while condition; each bar has total height 23, split into processed (0, 4, 8, 12, 16, 20, 23) and remaining (23, 19, 15, 11, 7, 3, 0); the last test 0 > 0 is false](../../figures/032_while_bars.png)

**In Python, line by line.** The snippet is the section's loop with the invariant and the termination measure written as `assert` lines.

<!-- run:032-14 -->
```python
remaining = 23
processed = 0
batches = 0
batch_size = 4
assert remaining + processed == 23 and remaining >= 0 and processed >= 0, "start"
while remaining > 0:
    before = remaining
    take = min(batch_size, remaining)
    processed += take
    remaining -= take
    batches += 1
    assert remaining + processed == 23, "kept: nothing lost, nothing invented"
    assert remaining >= 0 and processed >= 0, "kept: both counts are nonnegative"
    assert remaining < before, "progress: remaining went down"
    print(batches, take, processed, remaining, remaining + processed)
assert remaining == 0 and processed == 23, "end: the invariant plus the false condition"
print(processed, remaining, batches)
print(batches == (23 + batch_size - 1) // batch_size)
```
<!-- out:032-14 -->
```text
1 4 4 19 23
2 4 8 15 23
3 4 12 11 23
4 4 16 7 23
5 4 20 3 23
6 3 23 0 23
23 0 6
True
```

Line by line:

- The first four lines are the starting state. The first `assert` is "check it at the start".
- `while remaining > 0:` tests the condition. The block runs while it is true.
- `before = remaining` remembers the measure at the top of the pass.
- `take = min(batch_size, remaining)` chooses the size of this batch.
- `processed += take` and `remaining -= take` move `take` records from one count to the other. `batches += 1` counts the pass.
- The next two `assert` lines are "keep it through one pass": the sum, and nonnegativity.
- These assertions do not test whether the counts are integers. The integer starting values and integer `take` preserve that part of the invariant, as proved above. Passing the sum and nonnegativity checks alone would not reject the fractional-batch counterexample.
- `assert remaining < before` is the termination measure: this pass made progress.
- `print(...)` shows one row of the hand table per pass: batch number, take, processed, remaining, and the sum, which is 23 in every row. The sixth row shows the partial batch, `6 3 23 0 23`.
- After the loop, the `assert` is "use it at the end", and `print` shows `23 0 6`.
- The last line checks the number of batches against a formula that needs no loop: `(23 + 4 - 1) // 4` is `26 // 4`, which is 6. Why add `batch_size - 1`? Write the record count as `q × batch_size + r`, where `0 ≤ r < batch_size`. If r = 0, adding one less than a full batch keeps the quotient q. If r > 0, the leftover plus `batch_size - 1` reaches one full batch but stays below two, so the quotient is q + 1. Problem 2 writes the two inequalities in full.

#### Idea 5: an invariant without progress, and progress without an invariant

**Common mistake.** Two loops, each missing one of the two arguments. The first would run for ever, so the snippet adds a safety limit to the condition, `and passes < 5`, to let you see it; the limit is not part of the algorithm.

<!-- run:032-15 -->
```python
remaining = 23
processed = 0
batch_size = 0
passes = 0
while remaining > 0 and passes < 5:
    take = min(batch_size, remaining)
    processed += take
    remaining -= take
    passes += 1
    print(passes, take, processed, remaining, remaining + processed)
print("stopped by the safety limit, not by finishing:", remaining > 0)

remaining = 23
processed = 0
batch_size = 4
while remaining > 0:
    take = batch_size
    processed += take
    remaining -= take
print(processed, remaining, remaining + processed)
try:
    assert remaining >= 0, "remaining must not be negative"
except AssertionError as e:
    print("AssertionError:", e)

remaining = 0
batches = 0
while remaining > 0:
    batches += 1
print(batches)
```
<!-- out:032-15 -->
```text
1 0 0 23 23
2 0 0 23 23
3 0 0 23 23
4 0 0 23 23
5 0 0 23 23
stopped by the safety limit, not by finishing: True
24 -1 23
AssertionError: remaining must not be negative
0
```

- *Batch size zero.* The pass number increases in all five rows; the other columns stay fixed: take 0, processed 0, remaining 23, sum 23. The invariant holds in every row and nothing moves. The line after the loop confirms that work is still unfinished. Without the safety limit this snippet keeps printing rows with increasing pass numbers and unchanged record counts. The original batch loop, if given batch size zero, never reaches its prints after the loop and produces no output. How to notice: for every `while`, name the quantity that gets smaller and say why. Here `take` can be zero, so nothing gets smaller. The repair is to reject a batch size below 1 before the loop starts.
- *No `min`.* The second loop always takes 4. It stops, after six passes, and prints `24 -1 23`: 24 records processed out of 23, and -1 remaining. The sum is still 23, so a check of the sum alone would pass. The nonnegativity part of the invariant is what fails, and the `assert` reports it. How to notice: state every part of the invariant, including "both counts are nonnegative". The repair is the `min`.
- *Nothing to do.* With `remaining = 0` the condition is false at the first test and the block never runs: `batches` is 0. This is the answer to exercise 5. A loop written so that the block runs once before the test would invent a batch with no records.

**Why a researcher cares.** Data loaders and training loops are this loop. An epoch over 23 examples with batch size 4 has 6 batches if the partial batch is kept and 5 if it is dropped; frameworks have a setting for this, and a paper that reports "steps per epoch" has made one of the two choices. Getting the last batch wrong produces exactly the two failures above: an index beyond the end of the data (taking 4 when 3 remain), or a silent loss of the last examples. Termination matters because a stalled job costs compute whether it prints repeated diagnostics or stays silent: text generation loops over tokens until an end-of-sequence token appears, and since a model is never guaranteed to produce one, real code adds a hard limit. In `code/transformer.py` that limit is the `for _ in range(max_len - 1):` on line 365, with the `break` on line 372 for the normal exit. Here `_` is an ordinary loop name; by convention it signals that the body ignores the supplied integer. Python still assigns each integer to it ([The Transformer, line by line 7](../../../tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md), sections T7.7 and T7.8). The main tutorial traces `while` loops in [Day 0 primer: read, trace and debug a Python program](../../../tutorial/00_primer_python_tracing.md), section T.8.

## Break and continue change a loop's path

`break` exits the nearest enclosing loop immediately. `continue` skips the remaining statements of the current iteration and proceeds to the next iteration or condition check. Neither exits an entire program merely by being used inside a loop. Nested loops have separate iterations; a break in the inner loop does not exit the outer one.

Consider finding the first permitted even value. None records “not found yet”; zero is a legitimate even value and must not double as an absence marker.

```python
found = None
for value in (-3, -2, 5, 8, 10):
    if value < 0:
        continue
    if value % 2 == 0:
        found = value
        break
print(found)
print(found is not None)
```

Expect `8` and `True`. Negative values are skipped before the evenness test. Five is permitted but odd. Eight is selected and break prevents processing ten. The loop's search invariant is that every earlier visited candidate failed the combined acceptance rule. Therefore the result is the first acceptable value, not necessarily the smallest numerical value. With input `(10, 8)`, ten would be selected.

Beware continue in a while loop: if it bypasses the only update to the termination measure, the program may repeatedly visit the same state. Also avoid changing the membership of a collection while traversing it unless the algorithm explicitly accounts for the iteration semantics. Lesson 033 teaches building a separate result collection as a clearer introductory pattern.

### Step by step: break and continue change a loop's path

This part takes the section above one idea at a time: what `break` and `continue` each do to the route; the trace of the search; its invariant; why `None` and not zero marks "not found"; why "first" is not "smallest"; what `break` does inside a loop that is inside another loop; and how `continue` can make a `while` loop run for ever.

#### Idea 1: two statements that jump

The reference on `break`: "It terminates the nearest enclosing loop", and "If a for loop is terminated by break, the loop control target keeps its current value" ([The break statement](https://docs.python.org/3.13/reference/simple_stmts.html#the-break-statement)). On `continue`: "It continues with the next cycle of the nearest enclosing loop" ([The continue statement](https://docs.python.org/3.13/reference/simple_stmts.html#the-continue-statement)). For a `while` loop the reference adds that `continue` "skips the rest of the suite and goes back to testing the expression", and for a `for` loop that it "continues with the next item" ([Compound statements](https://docs.python.org/3.13/reference/compound_stmts.html#the-while-statement)).

**Say it aloud.** Read `break` as "break". By meaning: "leave this loop now; go to the first line after it." Read `continue` as "continue". By meaning: "abandon the rest of this pass; go back to the loop's header for the next item or the next test." Do not say "continue" when you mean "carry on with the next line": in Python `continue` skips lines.

**How to think about it.** Ask these questions about each one.

1. *Which loop does it belong to?* The nearest loop that encloses it: go up the indentation until you meet a `for` or `while` header.
2. *Where does execution go next?* For `break`: the first line after that loop's block. For `continue`: that loop's header.
3. *Which lines are skipped?* For both: every remaining line of the block in this pass. For `break`, also every remaining pass.
4. *What does the loop name hold afterwards?* For these `for` loops, after `break`, the item that was current. After exhausting a nonempty iterable, the last item. An empty iterable assigns nothing to the loop name: it keeps any earlier binding or remains unbound, as snippet 032-08 shows.
5. *What is it not doing?* Neither one ends the program, and neither one leaves an `if`. An `if` is not a loop; a `break` inside an `if` inside a `for` leaves the `for`.

#### Idea 2: the trace of the search

The acceptance rule of the section, in words: a value is accepted when it is not negative and it is even. The program looks for the first accepted value. An integer is **even** when dividing it by 2 leaves remainder 0: `value % 2 == 0`.

**By hand, every step.** Number the lines of the section's program 1 to 9: line 1 `found = None`; line 2 the `for` header; line 3 `if value < 0:`; line 4 `continue`; line 5 `if value % 2 == 0:`; line 6 `found = value`; line 7 `break`; lines 8 and 9 the two prints.

| Step | Line | What happens | `value` | `found` | Printed |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | bind `found` to `None` | unbound | `None` | |
| 2 | 2 | first item | -3 | `None` | |
| 3 | 3 | `-3 < 0` is `True` | -3 | `None` | |
| 4 | 4 | `continue`: back to line 2 | -3 | `None` | |
| 5 | 2 | next item | -2 | `None` | |
| 6 | 3 | `-2 < 0` is `True` | -2 | `None` | |
| 7 | 4 | `continue`: back to line 2 | -2 | `None` | |
| 8 | 2 | next item | 5 | `None` | |
| 9 | 3 | `5 < 0` is `False`: skip line 4 | 5 | `None` | |
| 10 | 5 | `5 % 2` is 1; `1 == 0` is `False`: skip lines 6 and 7 | 5 | `None` | |
| 11 | 2 | the block is finished; next item | 8 | `None` | |
| 12 | 3 | `8 < 0` is `False` | 8 | `None` | |
| 13 | 5 | `8 % 2` is 0; `0 == 0` is `True` | 8 | `None` | |
| 14 | 6 | bind `found` | 8 | 8 | |
| 15 | 7 | `break`: leave the loop | 8 | 8 | |
| 16 | 8 | print | 8 | 8 | `8` |
| 17 | 9 | `8 is not None` is `True` | 8 | 8 | `True` |

Things to read off the table:

1. The value -2 is even, and it is never tested for evenness: line 5 is not reached in that pass, because `continue` on line 4 returned to the header. The order of the two `if` statements makes "not negative" a guard for the evenness test.
2. The value 5 passes the first test and fails the second. No `continue` is needed there: the block ends, and the loop goes on by itself.
3. The value 10 is never bound to `value`. `break` ended the loop while 8 was the current item.
4. The program has 9 lines and the trace has 17 steps; line 2 was visited four times.

Check by a different route: apply the rule to each item in order without the program. -3: negative, rejected. -2: negative, rejected. 5: not negative, odd, rejected. 8: not negative, even, accepted; stop. The first accepted item is 8.

**Picture.** Look first at the left side: the nine lines of the program with their indentation. Each dot is one row of the trace table: the horizontal axis is the step, 1 to 17, and the vertical axis is the line executed. Find line 4, `continue`, on the vertical axis: there are two dots on it, at steps 4 and 7, and from each a red dashed segment goes up to line 2, the header. Those are the two negative items. At step 9 a green dotted segment jumps from line 3 down to line 5, skipping line 4: the item 5 is not negative. From line 5 at step 10 a red dashed segment returns to line 2: the block ended normally. In the last pass the path runs 2, 3, 5, 6, 7, and from `break` on line 7 it goes on to lines 8 and 9, which are outside the loop; it never returns to line 2. Conclude: `continue` produces an early jump back up, `break` produces an exit downward, and after the `break` the header is not visited again, so the fifth item is never fetched.

![Execution-path plot for the search: step number on the horizontal axis, program line on the vertical axis; two early jumps from the continue line back to the for line, one normal return, and a final descent through the break line to the two print lines](../../figures/032_break_continue_path.png)

#### Idea 3: the invariant of a search

1. **Write it down.** "At the top of every pass: `found` is `None`, and every item visited in earlier passes was rejected by the rule."
2. **Check it at the start.** Before the first pass no item has been visited, and `found` was bound to `None` on line 1. True. (A statement about "every item" of an empty collection is true: there is no item that could violate it.)
3. **Keep it through one pass.** A pass can end in three ways. Through `continue`: the item was negative, so it was rejected, and `found` was not touched. By reaching the end of the block: the item was not negative and odd, so it was rejected, and `found` was not touched. In both cases the sentence holds at the top of the next pass. Through `break`: there is no next pass, so there is nothing to keep.
4. **Use it at the end.** The loop can end in two ways. Through `break`: `found` is the current item, which was accepted, and by the invariant every earlier item was rejected. So `found` is the first accepted item. By running out of items: the invariant covers every item, so none was accepted, and `found` is still `None`. The test `found is not None` tells the two endings apart.

**In Python, line by line.**

<!-- run:032-16 -->
```python
found = None
for value in (-3, -2, 5, 8, 10):
    assert found is None, "top of a pass: found is still None"
    if value < 0:
        print(value, "is negative: continue")
        continue
    if value % 2 == 0:
        found = value
        print(value, "is accepted: break")
        break
    print(value, "is not negative but odd: the block ends, go on")
print(found)
print(found is not None)
print("the loop name still refers to", value)
```
<!-- out:032-16 -->
```text
-3 is negative: continue
-2 is negative: continue
5 is not negative but odd: the block ends, go on
8 is accepted: break
8
True
the loop name still refers to 8
```

Line by line:

- `found = None` records "nothing accepted yet".
- `for value in (-3, -2, 5, 8, 10):` supplies the items in order.
- The `assert` checks only the `found is None` part of the invariant. It runs four times and never fails. The claim that every earlier item failed the acceptance rule still needs the case argument above. To see the difference, change the rejection test to the faulty `value <= 0` and use `(0, 2)`: the assertion passes on both visits, but the loop skips the acceptable 0 and finds 2. At the top of the second pass the full invariant is false.
- `if value < 0:` tests the first part of the rule. For -3 and -2 the block of this `if` runs: a message, then `continue`, which goes back to the `for` line. The rest of the loop's block is skipped in that pass.
- `if value % 2 == 0:` is reached only by items that are not negative. For 8 its block runs: `found` is bound, a message is printed, and `break` leaves the loop.
- The last `print` inside the loop is reached only when neither `continue` nor `break` ran: for 5.
- After the loop, `print(found)` shows `8`, `print(found is not None)` shows `True`, and the last line shows that `value` still refers to 8, the item that was current at the `break`. The item 10 produced no output at all.

#### Idea 4: `None` marks "not found"; zero is a value; "first" is not "smallest"

**How to think about it.** A search has two different outcomes, "found this value" and "found nothing", and the result name must be able to hold either without ambiguity. Ask: is there any value the search could legitimately find that would look the same as my "nothing" marker? Zero is even and not negative, so zero can be found. If "nothing" were recorded as zero, or tested with a truth test (in which zero counts as false), the two outcomes would be confused. `None` cannot be found by this search, since it is not a number, and `is not None` asks exactly "was something found?" (lesson 031).

**Common mistake.** Testing the result with `if found:`.

<!-- run:032-17 -->
```python
found = None
for value in (5, 0, 2):
    if value < 0:
        continue
    if value % 2 == 0:
        found = value
        break
print(found)
if found:
    print("truth test: found something")
else:
    print("truth test: found nothing")
if found is not None:
    print("identity test: found", found)
else:
    print("identity test: found nothing")

found = None
for value in (10, 8):
    if value < 0:
        continue
    if value % 2 == 0:
        found = value
        break
print(found)

found = None
for value in (-3, 5, 7):
    if value < 0:
        continue
    if value % 2 == 0:
        found = value
        break
print(found, found is not None)
```
<!-- out:032-17 -->
```text
0
truth test: found nothing
identity test: found 0
10
None False
```

- *First search, items `(5, 0, 2)`.* 5 is odd; 0 is not negative and `0 % 2` is 0, so 0 is accepted and the loop breaks. `print(found)` shows `0`. The truth test then reports "found nothing", which is false: zero counts as false in a condition. The identity test reports "found 0". How to notice: whenever zero (or empty text) is a legal result, a truth test is the wrong test. The repair is `is not None`.
- *Second search, items `(10, 8)`.* The result is `10`. The search returns the first accepted item in the order supplied, not the smallest. If the task were "the smallest accepted value", this program would be wrong for this input, and its invariant ("every earlier item was rejected") shows why: it says nothing about later items.
- *Third search, items `(-3, 5, 7)`.* No item is accepted. The loop runs out of items, `found` is still `None`, and the output is `None False`. This is the second ending of "use it at the end".

#### Idea 5: `break` leaves only the nearest loop

A loop whose block contains another loop is a **nested** loop. The inner loop runs from start to finish once for every pass of the outer loop. The tutorial: "The break statement breaks out of the innermost enclosing for or while loop" ([break and continue statements](https://docs.python.org/3.13/tutorial/controlflow.html#break-and-continue-statements)).

<!-- run:032-18 -->
```python
for row in (1, 2, 3):
    for column in (10, 20, 30):
        if column == 20:
            break
        print(row, column)
    print("row", row, "finished")
```
<!-- out:032-18 -->
```text
1 10
row 1 finished
2 10
row 2 finished
3 10
row 3 finished
```

Line by line:

- `for row in (1, 2, 3):` is the outer loop. Its block is the next five lines.
- `for column in (10, 20, 30):` is the inner loop. It starts again from 10 on every pass of the outer loop.
- `if column == 20: break` leaves the inner loop when the column is 20. The item 30 is never reached.
- `print(row, column)` therefore runs only for column 10.
- `print("row", row, "finished")` is at the indentation of the inner `for`, so it belongs to the outer block and runs once per row, after the inner loop has ended by `break`.
- The output has six lines: for each of the three rows, the pair with column 10 and the "finished" line. The `break` ran three times and the outer loop was never interrupted.

#### Idea 6: `continue` in a `while` loop can skip the step that makes progress

**How to think about it.** In a `for` loop, the header fetches the next item, so `continue` always moves on. In a `while` loop, moving on is the job of some line in the block, the one that changes the termination measure. If `continue` jumps over that line, the state at the next test is the same as at this one, the same branch is taken, and the loop repeats one state for ever. Ask of every `continue` inside a `while`: on this route, which line made the measure smaller?

**Common mistake.** The first loop below is meant to add the integers 0 to 4 except 2. The safety limit `passes < 8` is there only so that the snippet ends.

<!-- run:032-19 -->
```python
k = 0
total = 0
passes = 0
while k < 5 and passes < 8:
    passes += 1
    if k == 2:
        continue
    total += k
    k += 1
print("buggy:", k, total, passes)

k = 0
total = 0
passes = 0
while k < 5:
    passes += 1
    if k == 2:
        k += 1
        continue
    total += k
    k += 1
print("repaired:", k, total, passes)
```
<!-- out:032-19 -->
```text
buggy: 2 1 8
repaired: 5 8 5
```

The buggy loop ends with `k` equal to 2, `total` equal to 1 and 8 passes used: it reached `k == 2` on the third pass, `continue` skipped `k += 1`, and every later pass found `k == 2` again, until the safety limit stopped it. Without the limit it would never stop. How to notice: trace the route through `continue` and look for the update on that route. The repair is to make progress before continuing: the second loop increments `k` and then continues. It ends with `k` equal to 5 after 5 passes, and `total` is `0 + 1 + 3 + 4 = 8`.

**Why a researcher cares.** Early exit is how generation and search loops are written, and each `break` adds a second way for the loop to end, with its own claim about the result. Greedy decoding in `code/transformer.py` runs `for _ in range(max_len - 1):` (line 365) and leaves through `if done.all(): break` (lines 371 and 372) once every sequence in the batch has produced its end token; the lesson [The Transformer, line by line 7](../../../tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md) (section T7.8) reads those lines. The two endings mean different things: "every sequence finished" or "the length limit was reached", and code that treats the output the same in both cases reports truncated text as if it were complete. The `None`-against-zero point appears whenever a search returns an index or a token id: position 0 and token id 0 are legal results, and `if best_index:` silently discards them. Early stopping in training is a `break` out of the epoch loop when the validation loss has not improved; the "first acceptable, not best" property of this section is the reason such a rule can stop at a poor model if "acceptable" is defined loosely.

## Mental model

Control flow is a route through state-changing instructions. A branch chooses a route, a loop repeats a region, and an invariant states what each visit has accomplished. A flowchart can show routes but cannot by itself prove a numerical property or termination. Attach meanings to the state variables and check the extreme cases.

## Speaking the language

Read `for k in range(1, n + 1)` as “for each integer k from one through n.” Read `while remaining > 0` as “repeat while unfinished work is positive, checking before each repetition.” State an invariant together with the point in execution where it holds.

## Translation practice

Translate “sum the first n positive integers” from `Σ_{k=1}^n k` into a zero accumulator and repeated addition. Repair “the loop runs n times because I named the variable n”: the iterable or changing condition determines the iteration count, not the name. Explain the zero-item case before claiming the loop covers every nonnegative n.

**Say it aloud.** Read `Σ_{k=1}^n k` as "the sum from k equals one through n of k". By meaning: "add each integer from one through n, including both ends." `Σ` is the capital Greek letter sigma used as a summation sign. The lower bound `k = 1` starts the index at 1; the upper bound n is the last index; the k to the right is the **summand**, the expression added at each index. For n = 4, the terms are `1 + 2 + 3 + 4 = 10`. For n = 0 there are no terms and the sum is 0. The notation names the same additions as `for k in range(1, n + 1): total += k`, after `total = 0`.

## Exercises

1. In the first branch example, identify the label at scores 0, 0.8, 1, and −0.1. Which comparisons include their boundaries?
2. List the values of `range(3)`, `range(2, 2)`, and `range(4, -1, -2)`.
3. Trace total starting at ten while adding values `(1, 2)`. Why would that initialization be wrong for a sum starting from zero items?
4. State and prove a loop invariant for counting how many values in a finite sequence are strictly positive.
5. In the batch loop, use initial remaining zero. How many batches are processed, and why should the body not run once?
6. For the same loop, explain precisely why a positive batch size guarantees termination and zero does not.
7. Search values `(5, 0, 2)` using the final block's rule. What is found? Why is `if found:` an unsuitable test for success?
8. Does a loop whose final total matches one reference example establish correctness on all inputs? Give an independent boundary case to test.

## Worked solutions

1. Ordinary, high, high, invalid. The valid interval includes zero and one; the high branch includes 0.8. The initial invalid test excludes only values strictly outside the interval.
2. Zero, one, two; no values; four, two, zero. The stop is excluded even for a negative step, which is why −1 is absent in the last range.
3. The successive totals are eleven and thirteen. Ten contributes an extra offset. The empty prefix should sum to zero, so initialization already violates the intended invariant.
4. After processing k items, count equals the number of positive values among those k. Start at zero; on the next item increase count exactly if it is positive. Each case preserves the claim, and completion covers the full sequence.
5. Zero batches. The condition is false initially. Executing once would invent a batch with no work unless the specification separately required such a record.
6. Whenever remaining is positive, take is a positive integer at most remaining. Thus remaining decreases and cannot cross below zero. With batch size zero, take is zero and no progress occurs.
7. Zero is found. Its truth value is false, but it is a valid accepted value. Test `found is not None` to distinguish a successful zero from absence.
8. No. Test the empty sequence, a one-element sequence, and relevant boundary values. Then use the invariant and the input contract to justify the whole intended domain.

## Checkpoint

Design a loop that processes a finite sequence of nonnegative integer record counts and reports their total and the number of nonzero entries. State the invariant after each item and show a trace for `(0, 4, 0, 3)`: totals 0,4,4,7 and nonzero counts 0,1,1,2. Explain why its for loop terminates and why an empty sequence should produce two zeros. Specify how negative or noninteger records would be rejected before relying on this contract.

[Previous lesson](031_values_names_and_types.md) · [Next lesson](033_collections_mutation_and_copying.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Ask these in order whenever you read or write a branch or a loop.

1. *Which routes exist?* For a chain: one per block, plus "no block" if there is no `else`. For a loop: zero passes, one pass, many passes, and every early exit.
2. *What is known inside each block?* In a chosen `if` or `elif` block, its condition tested true and every earlier condition in the chain tested false. In `else`, every condition tested false; `else` has no condition of its own. Is that what the block assumes?
3. *What happens at each boundary value?* Substitute the boundary itself into every comparison.
4. *What supplies the items, or what is the condition?* How many passes follow from that, and what does the loop name hold on each?
5. *What does each name mean at the top of a pass?* Write the invariant as a sentence, with the place where it is claimed.
6. *Is it true at the start?* Check it for zero items processed.
7. *Does one pass keep it?* Assume it at the top; show it at the bottom; say which line needs which assumption.
8. *Why does the loop stop?* For a `for` loop: the items run out. For a `while` loop: name the quantity that decreases, show it is a nonnegative integer, and find the hypothesis that makes it decrease on every route, including through `continue`.
9. *What do I know when it stops?* The invariant, and how it stopped (the condition is false, the items ran out, or a `break` ran). Combine them into the result.
10. *Did the loop cover the intended domain?* A loop that ran without error is not thereby a loop that visited every item it should have, and an input outside the contract can still print a number.

### Where this lives in real systems

Each pointer below was checked by opening the file on 2026-12-08.

- Trace tables for branches and loops: [Day 0 primer: read, trace and debug a Python program](../../../tutorial/00_primer_python_tracing.md), sections T.7 (`if`, `elif`, `else`, and truthiness), T.8 (`while`), T.9 (`for` and `range`) and T.18 (`print`, `assert`, and the debugger).
- The same constructs in compact form: [Day 0 primer: Python](../../../tutorial/00_primer_python.md), item 6 "if, for, and while".
- A branch with no `else`: `code/transformer.py`, line 58 (`if mask is not None:`), read in [The Transformer, line by line 2](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md), section L2.5.
- An `assert` on an input: `code/transformer.py`, line 85 (`assert d_model % n_heads == 0, "d_model must be divisible by n_heads"`), read in [The Transformer, line by line 3](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md), section 3.5.
- A `for` loop over a range with a bound and an early `break`: `code/transformer.py`, lines 365 (`for _ in range(max_len - 1):`) and 371 to 372 (`if done.all():` then `break`), read in [The Transformer, line by line 7](../../../tutorial/00_transformer_line_by_line_7_greedy_and_beam_decoding.md), sections T7.7 and T7.8.
- The training loop: `code/02_train_reverse_task.py`, line 76 (`for step in range(1, steps + 1):`), and the guard `step = max(step, 1)` on line 320 of `code/transformer.py`, read in [The Transformer, line by line 6](../../../tutorial/00_transformer_line_by_line_6_loss_schedule_training_step.md), sections 6.8 and 6.12.

### A small investigation

**Question.** A loop is to stop when a running total reaches exactly 1.0, adding 0.1 on each pass: `while total != 1.0: total += 0.1`. Does it stop after ten passes?

**Prediction, written before running.** A reasonable first prediction is "yes: ten tenths make one, so after ten passes `total` is 1.0 and the condition becomes false." Write your own prediction before you read on. (Lesson 031 gives a reason for doubt.)

**Method.** Run the loop with a safety limit of 20 passes so that it ends whatever happens. Print the total after 10 passes and after 20, with the result of the comparison. Then compute, exactly, ten times the stored float `0.1` minus one, using `Fraction`. Then try two repairs: a `for` loop that makes ten passes by counting, and a `while` loop whose condition is on an integer counter.

**Criterion, decided before running.** The prediction is confirmed if the line for pass 10 shows `True` and the loop has stopped there. It is refuted if the comparison at pass 10 is `False`. If it is refuted, the safety limit must be what stopped the loop, and the line after the loop must say so.

<!-- run:032-20 -->
```python
from fractions import Fraction

total = 0.0
passes = 0
while total != 1.0 and passes < 20:
    total += 0.1
    passes += 1
    if passes == 10 or passes == 20:
        print(passes, total, total == 1.0)
print("stopped because total reached 1.0:", total == 1.0)
print(Fraction(0.1) * 10 - 1)

total = 0.0
for k in range(10):
    total += 0.1
print(k + 1, total)

steps = 0
while steps < 10:
    steps += 1
print(steps, steps / 10, steps / 10 == 1.0)
```
<!-- out:032-20 -->
```text
10 0.9999999999999999 False
20 2.0000000000000004 False
stopped because total reached 1.0: False
1/18014398509481984
10 0.9999999999999999
10 1.0 True
```

**Result.** After 10 passes the total is `0.9999999999999999`, and `total == 1.0` is `False`. The prediction is refuted. The loop went on: after 20 passes the total is `2.0000000000000004`, still not 1.0, and only the safety limit stopped it. Without the limit, `while total != 1.0` would run for ever, because the total steps over 1.0 without ever landing on it. The exact line shows that ten times the stored `0.1` is larger than one by `1/18014398509481984`, and yet the computed total is below one: the first two additions of the stored float are exact; additions 3 through 10 round, and their errors do not cancel. So the stored value of `0.1` and the order of the roundings both matter.

The two repairs: the `for` loop makes exactly ten passes because its passes are counted with integers; its total is the same inexact `0.9999999999999999`, and nothing depends on comparing it. The last loop counts integer steps and derives the fraction by one division, `10 / 10`, which is exactly `1.0`.

**What would have changed my mind.** Had the pass-10 line shown `True`, the loop would have stopped for this step size, and the conclusion "it is safe" would still have been wrong in general: with a step of 0.25, a power-of-two fraction, the total does land on 1.0 exactly, and with 0.1 it does not, so one passing case says nothing about the next step size. The general lesson is about the termination measure: it must be a quantity that is certain to reach its target, and a float compared with `!=` is not. Use an integer counter when the number of steps matters. For this example, changing the condition to `total < 1.0` stops after crossing the threshold, but it takes 11 passes: after pass 10 the total is still `0.9999999999999999`, below 1.0. A threshold test does not guarantee ten passes. Nor does `<` alone prove termination for every float update: the update must still make progress.

**In Python, line by line.** Check the rounding claim and the threshold repair separately. `Fraction(total) + Fraction(0.1)` adds the stored inputs exactly before the float addition runs. Subtracting this exact sum from the new stored total measures the error of that one addition. Zero means that addition was exact. The last loop counts the passes made by the `<` test.

<!-- run:032-27 -->
```python
from fractions import Fraction

total = 0.0
for k in range(1, 11):
    exact = Fraction(total) + Fraction(0.1)
    total += 0.1
    print(k, Fraction(total) - exact)

total = 0.0
passes = 0
while total < 1.0:
    total += 0.1
    passes += 1
print("threshold:", passes, total)
```
<!-- out:032-27 -->
```text
1 0
2 0
3 1/36028797018963968
4 -1/36028797018963968
5 -1/36028797018963968
6 -1/36028797018963968
7 -1/36028797018963968
8 -1/36028797018963968
9 -1/36028797018963968
10 -1/36028797018963968
threshold: 11 1.0999999999999999
```

The first two error rows are zero; the remaining eight are nonzero. The last line shows that crossing the threshold takes 11 passes, so it does not implement a ten-step schedule.

**Why it matters.** Schedules and simulations are full of loops like "advance time by dt until t equals T" or "raise the learning rate by a fixed amount until it reaches the peak". Written with `!=` or `==` on floats, they hang or run one step too many. The main tutorial counts in integers for this reason: the training loop on line 76 of `code/02_train_reverse_task.py` is driven by the integer `step`, and the learning rate is computed from `step` by a formula.

### Say it in one minute

"A branch chooses which block runs. In an if, elif, else chain Python tests conditions from the top and runs the block of the first true one. Inside that if or elif block, its test was true and all earlier tests were false. If every test was false, the else block runs; else has no test. The order matters, and I check every boundary value. Indentation decides which lines belong to a block. A for loop takes items one at a time from an iterable, binds the loop name to each, and runs the block once per item unless an early exit stops it; range of start, stop, step gives integers from start up to but not including stop, and an empty range gives zero passes. A while loop tests its condition before every pass and runs the block while it is true. For any loop I write an invariant: a sentence about the names that is true at one stated place in every pass. I check it before the first pass, I show that one pass keeps it true, and at the end I combine it with the reason the loop stopped to get the result. I use asserts to check claims on the cases I run, and say which parts of the invariant they check. Separately I say why the loop stops: for this while loop, a nonnegative integer that every pass makes smaller. Break leaves the nearest loop, continue jumps to its header, and each early exit is one more way the loop can end. None, not zero, marks 'nothing found', and I test it with is not None."

## More practice, fully worked

Work each problem on paper before you read its solution. For a trace problem, write the table first.

### Problem 1 (routine, trace by hand)

Trace this program and give its output.

```python
total = 0
for k in range(10, 0, -3):
    if k % 2 == 0:
        total += k
    else:
        total -= 1
print(total)
```

**Worked solution.**

First list the range. Start 10, stop 0, step -3; a value is included while it is greater than 0.

1. `10 > 0`: include 10.
2. `10 - 3 = 7`; `7 > 0`: include 7.
3. `7 - 3 = 4`; `4 > 0`: include 4.
4. `4 - 3 = 1`; `1 > 0`: include 1.
5. `1 - 3 = -2`; `-2 > 0` is false: stop. The items are 10, 7, 4, 1.

Now one row per pass.

| Pass | `k` | `k % 2` | `k % 2 == 0`? | Block that runs | `total` after |
| --- | --- | --- | --- | --- | --- |
| (start) | | | | | 0 |
| 1 | 10 | 0 | yes | `total += k` | `0 + 10 = 10` |
| 2 | 7 | 1 | no | `total -= 1` | `10 - 1 = 9` |
| 3 | 4 | 0 | yes | `total += k` | `9 + 4 = 13` |
| 4 | 1 | 1 | no | `total -= 1` | `13 - 1 = 12` |

The program prints `12`. Check by a different route: the even items are 10 and 4, which add 14; there are two odd items, which subtract 2; `14 - 2 = 12`.

<!-- run:032-21 -->
```python
total = 0
for k in range(10, 0, -3):
    if k % 2 == 0:
        total += k
    else:
        total -= 1
    print(k, total)
print(total)
```
<!-- out:032-21 -->
```text
10 10
7 9
4 13
1 12
12
```

### Problem 2 (by hand: listing and counting ranges)

List the values of `range(3, 20, 4)`, `range(20, 3, -4)`, `range(5, 5)` and `range(0, -10, -3)`, and say how many values each has. Then give a formula for the number of values of `range(start, stop, step)` when the step is positive and `start < stop`, and check it on the first range.

**Worked solution.**

`range(3, 20, 4)`: positive step, include while the value is less than 20.

1. 3, then `3 + 4 = 7`, then 11, then 15, then 19. Each is less than 20.
2. Next `19 + 4 = 23`, not less than 20. Stop. Five values: 3, 7, 11, 15, 19.

`range(20, 3, -4)`: negative step, include while the value is greater than 3.

1. 20, 16, 12, 8, 4. Each is greater than 3.
2. Next `4 - 4 = 0`, not greater than 3. Stop. Five values: 20, 16, 12, 8, 4. These are not the first range reversed: a range is built from its own start.

`range(5, 5)`: `5 < 5` is false. No values.

`range(0, -10, -3)`: include while the value is greater than -10. 0, -3, -6, -9; next -12 is not greater than -10. Four values.

The count for a positive step. The values are `start`, `start + step`, `start + 2 × step`, and so on, and value number i (counting from 0) is included while `start + step × i < stop`.

1. Rearrange: `step × i < stop - start`. (Subtract `start` from both sides.)
2. Let `d = stop - start = q × step + r`, where q and r are integers and `0 ≤ r ≤ step - 1` (quotient and remainder, lesson 031). If r = 0, dividing `step × i < q × step` by the positive step gives `i < q`. The allowed indices are 0 through `q - 1`: q indices, hence q values. If r > 0, index q still works because `step × q < q × step + r`. Index `q + 1` fails because `step > r`. The allowed indices are therefore 0 through q: `q + 1` indices and values. For step = 4, d = 12 permits indices 0, 1, 2 (three values), while d = 13 also permits index 3 (four values). This is why the count is `d / step` rounded up.
3. Rounding up with integer arithmetic: `(stop - start + step - 1) // step`. If r = 0, `(d + step - 1) // step = q` because `0 ≤ step - 1 < step`. Exact multiples stay exact. If `1 ≤ r ≤ step - 1`, then `step ≤ r + step - 1 ≤ 2 × step - 2 < 2 × step`, so the extra part supplies exactly one more step: the quotient is q + 1. For step = 4, d = 12 gives `15 // 4 = 3`; d = 13 gives `16 // 4 = 4`. Adding step instead would wrongly increase the exact-multiple case.
4. Check on `range(3, 20, 4)`: `(20 - 3 + 4 - 1) // 4 = 20 // 4 = 5`. Five values, as listed.

<!-- run:032-22 -->
```python
print(list(range(3, 20, 4)), len(range(3, 20, 4)))
print(list(range(20, 3, -4)), len(range(20, 3, -4)))
print(list(range(5, 5)), len(range(5, 5)))
print(list(range(0, -10, -3)), len(range(0, -10, -3)))
print((20 - 3 + 4 - 1) // 4, (20 - 3 + 4 - 1) // 4 == len(range(3, 20, 4)))
```
<!-- out:032-22 -->
```text
[3, 7, 11, 15, 19] 5
[20, 16, 12, 8, 4] 5
[] 0
[0, -3, -6, -9] 4
5 True
```

### Problem 3 (find and repair the error)

This loop is meant to find the largest value in a sequence. For the input `(-5, -2, -9)` it prints 0. Find the error by stating the invariant, and repair it.

```python
largest = 0
for value in (-5, -2, -9):
    if value > largest:
        largest = value
print(largest)
```

**Worked solution.**

1. Write the intended invariant: "at the bottom of each pass, `largest` is the largest of the items processed so far."
2. Check it at the start, with zero items processed. What is the largest of no items? There is none: a largest item exists only when there is at least one item. So no number is a correct starting value. The program starts with 0, which claims that 0 is the largest of nothing. The start check fails. The error is on line 1, before the loop does anything.
3. See the consequence in a trace. Pass 1: `-5 > 0` is false; `largest` stays 0. Pass 2: `-2 > 0` is false. Pass 3: `-9 > 0` is false. Output 0, a number that is not in the sequence at all.
4. Why testing did not catch it: for any nonempty input whose largest item is at least 0, the answer happens to be right. This includes `(-5, 0, -2)`, which has no positive item. The bug shows when every item is negative or the input is empty: the empty input also leaves the invented answer 0.
5. Repair: let the starting value say "no item yet" with `None`, and let the first item always replace it. The invariant becomes: "`largest` is `None` if no item has been processed; otherwise it is the largest item processed so far."
6. Check the repaired start: no item processed, `largest` is `None`. True.
7. Keep it through one pass: if `largest` is `None`, this is the first item, and the largest of one item is that item; the test `largest is None` makes the assignment happen. Otherwise `largest` is the largest so far, and comparing it with the new item and keeping the bigger gives the largest of all items so far. The order of the two tests matters: `largest is None or value > largest` evaluates the comparison only when `largest` is a number, by short-circuit evaluation (lesson 031).
8. Use it at the end: for `(-5, -2, -9)` the result is the largest item, -2. For an empty input the result is `None`, which says truthfully that there is no largest item.

<!-- run:032-23 -->
```python
largest = 0
for value in (-5, -2, -9):
    if value > largest:
        largest = value
print("buggy:", largest)

largest = None
for value in (-5, -2, -9):
    if largest is None or value > largest:
        largest = value
    assert largest >= value, "largest is at least the item of this pass"
print("repaired:", largest)

largest = None
for value in ():
    if largest is None or value > largest:
        largest = value
print("empty input:", largest)
```
<!-- out:032-23 -->
```text
buggy: 0
repaired: -2
empty input: None
```

The assertion `largest >= value` checks only that the candidate is at least the current item. This is a **necessary** condition: a correct largest-so-far result must satisfy it. It is not **sufficient**: passing it does not establish that result. Put the same assertion into the faulty loop with `largest = 0`. It passes for -5, -2 and -9, although 0 is not an input item and the correct largest value is -2. The full claim requires the candidate to be one of the processed items and at least every processed item. The start and preservation argument above establishes both requirements for the repaired loop.

### Problem 4 (explain aloud)

Explain aloud, in about a minute, why the batch loop of this lesson is correct. Your explanation must contain an invariant with its place, the three checks, and a separate reason for stopping.

**Model answer.** "The loop moves records from remaining to processed in batches. My invariant is: every time the condition remaining greater than zero is tested, remaining plus processed equals twenty-three, and both are nonnegative integers. At the start it holds: twenty-three plus zero. One pass keeps it: the pass subtracts take from remaining and adds the same take to processed, so the sum does not change; and take is the min of the batch size and remaining, so it never exceeds remaining, and remaining cannot go below zero. When the loop stops, the condition is false, so remaining is at most zero; the invariant says it is at least zero; so it is exactly zero, and then the sum says processed is twenty-three. That is correctness, provided the loop stops. It stops for a separate reason: a pass runs only when remaining is at least one, the batch size is a positive integer, so take is at least one, and remaining goes down by at least one every pass. A nonnegative integer cannot go down for ever. If the batch size were zero, the invariant would still hold on every pass and the loop would never end, which is why I need both arguments and the input condition."

What makes this a good answer: it says where the invariant is claimed; it names the line that each part of the argument depends on (`min` for nonnegativity, the positive batch size for progress); it uses "invariant plus false condition" at the end; and it treats stopping as a second claim with its own hypothesis and its own counterexample.

### Problem 5 (coding: a `while` loop with an invariant and a measure)

Write a loop that counts how many times a positive integer can be halved with `//` before it reaches 1. For 23 the chain is 23, 11, 5, 2, 1: four halvings. State an invariant that relates the current value `n`, the number of halvings `steps` and the original number, write it as an `assert`, and state the termination measure. What does the result say about the original number?

**Worked solution.**

1. The loop: start with `n = original` and `steps = 0`; while `n > 1`, replace `n` by `n // 2` and add one to `steps`.
2. Find the invariant by asking what `n` means. After `steps` halvings, `n` is the original floor-divided by `2**steps`. Said without division: the original lies in a block of `2**steps` consecutive integers that starts at `n × 2**steps`. As an inequality: `n × 2**steps ≤ original < (n + 1) × 2**steps`.
3. Check it at the start: `steps = 0`, `2**0 = 1`, and the inequality reads `n ≤ original < n + 1`, true because `n` equals `original`.
4. Keep it through one pass, with numbers first. Before the first pass: `23 × 1 ≤ 23 < 24 × 1`. The pass sets `n = 23 // 2 = 11` and `steps = 1`. The inequality reads `11 × 2 ≤ 23 < 12 × 2`, that is `22 ≤ 23 < 24`. True. In general, write `n = 2 × new_n + r`, with integer remainder r equal to 0 or 1. Then `2 × new_n ≤ n` and `n + 1 = 2 × new_n + r + 1 ≤ 2 × (new_n + 1)`. Multiply both inequalities by the positive `2**steps` and combine them with the old invariant:

   `new_n × 2**(steps + 1) ≤ n × 2**steps ≤ original < (n + 1) × 2**steps ≤ (new_n + 1) × 2**(steps + 1)`.

   The first and last expressions are the new bounds. The integer remainder bound is what makes the upper bound work.
5. Termination measure: `n`. It is a positive integer, and when `n > 1`, `n // 2` is smaller than `n` and at least 1. So `n` strictly decreases and stays positive; the loop stops.
6. Use it at the end: the loop stops with `n > 1` false, and `n ≥ 1`, so `n = 1`. The invariant then reads `2**steps ≤ original < 2 × 2**steps = 2**(steps + 1)`. In words: `steps` is the exponent of the largest power of two that does not exceed the original. For 23: `2**4 = 16 ≤ 23 < 32 = 2**5`, so `steps` is 4.

<!-- run:032-24 -->
```python
original = 23
n = original
steps = 0
assert n * 2**steps <= original < (n + 1) * 2**steps, "start"
while n > 1:
    before = n
    n = n // 2
    steps += 1
    assert n * 2**steps <= original < (n + 1) * 2**steps, "kept"
    assert 0 < n < before, "progress: n went down and stayed positive"
    print(steps, n, n * 2**steps, (n + 1) * 2**steps)
print(steps, 2**steps, 2**(steps + 1))
assert 2**steps <= original < 2**(steps + 1), "end"
```
<!-- out:032-24 -->
```text
1 11 22 24
2 5 20 24
3 2 16 24
4 1 16 32
4 16 32
```

Each printed row shows `steps`, `n`, and the two ends of the block that must contain 23: `22` to `24`, then `20` to `24`, then `16` to `24`, then `16` to `32`. The original, 23, is inside every one.

### Problem 6 (connects to machine learning)

Greedy decoding builds an output sequence one token at a time. It starts with one start token, calls the model to get the next token, appends it, and repeats; it stops early when the token is the end-of-sequence token (written `eos`), and in any case after `max_len - 1` calls (`code/transformer.py`, lines 365 to 372). Model this with plain integers: the tokens the model would produce are given in a tuple of `max_len - 1` items. With `max_len = 8` and `eos = 2`: (a) for the tokens `(7, 3, 9, 2, 5, 5, 5)`, how many model calls are made and how long is the output? (b) For `(7, 3, 9, 4, 5, 5, 5)`, which never contains `eos`? (c) State an invariant relating the length and the number of calls, and say what the two possible endings mean.

**Worked solution.**

The loop: `length = 1` (the start token), `calls = 0`; for each token: add one to `calls`, add one to `length`, and `break` if the token equals `eos`.

Invariant, at the bottom of each pass and before the first: `length == calls + 1`. Start: `1 == 0 + 1`. One pass adds one to each side. So it holds whenever the loop is at the bottom of a pass, and also at the `break`, which comes after both updates.

(a) Trace:

| Pass | `token` | `calls` | `length` | `token == eos`? |
| --- | --- | --- | --- | --- |
| 1 | 7 | 1 | 2 | no |
| 2 | 3 | 2 | 3 | no |
| 3 | 9 | 3 | 4 | no |
| 4 | 2 | 4 | 5 | yes: `break` |

Four calls; the output has 5 tokens (the start token, 7, 3, 9, and the end token). The last three items of the tuple are never visited.

(b) No token equals 2, so the loop ends by running out of items after 7 passes: 7 calls, and `length = 7 + 1 = 8 = max_len`.

(c) The loop is a `for` over at most `max_len - 1` items, so `calls ≤ max_len - 1` and, by the invariant, `length ≤ max_len` on every route: the length limit can never be exceeded. The two endings mean different things. Ending by `break`: the model declared the sequence finished. Ending by exhaustion: the sequence was cut off at the limit and may be incomplete. A report of generated text should say which happened.

<!-- run:032-25 -->
```python
max_len = 8
eos = 2
predicted = (7, 3, 9, 2, 5, 5, 5)
length = 1
calls = 0
for token in predicted:
    calls += 1
    length += 1
    assert length == calls + 1, "kept: one token is appended per call"
    print(calls, token, length)
    if token == eos:
        break
assert length <= max_len
print(calls, length)

predicted = (7, 3, 9, 4, 5, 5, 5)
length = 1
calls = 0
for token in predicted:
    calls += 1
    length += 1
    if token == eos:
        break
print(calls, length, length == max_len)
```
<!-- out:032-25 -->
```text
1 7 2
2 3 3
3 9 4
4 2 5
4 5
7 8 True
```

### Problem 7 (hard: an invariant for a nested loop)

For a nonnegative integer n, how many times does the innermost line run, as a function of n? Prove your answer with an invariant for the outer loop, and check it for n = 4.

```python
count = 0
for i in range(1, n + 1):
    for j in range(i):
        count += 1
```

**Worked solution.**

1. Understand one pass of the outer loop. For a fixed `i`, the inner loop is `for j in range(i)`, which supplies `i` values (0 to `i - 1`), so its block runs `i` times and `count` grows by `i`. The inner loop, taken as a whole, does the job of the single statement `count += i`.
2. So the outer loop adds 1, then 2, ..., then n: it is the loop of the invariant section in disguise.
3. Invariant, at the bottom of the outer pass with loop name `i`: `count = i(i + 1)/2`. Before the first pass, substitute 0 for the number of completed outer passes. This does not assign 0 to the Python name `i`; in a fresh run, that name is unbound until the outer loop supplies its first value.
4. Check it at the start: `count = 0` and `0 × 1 / 2 = 0`.
5. Keep it through one outer pass: at the top of pass `i`, `count = (i - 1)i/2`. The inner loop adds `i` (step 1). `(i - 1)i/2 + i = (i - 1)i/2 + 2i/2 = i((i - 1) + 2)/2 = i(i + 1)/2`. This is the algebra done step by step in the lesson.
6. Use it at the end: for n ≥ 1, the last outer pass has `i = n`, so `count = n(n + 1)/2`. For n = 0, there is no outer pass; initialization gives `count = 0 = 0(0 + 1)/2`.
7. For n = 4: `4 × 5 / 2 = 10`. Check by listing: the inner block runs 1 time, then 2, then 3, then 4 times: `1 + 2 + 3 + 4 = 10`.
8. What to notice for later work: here the inner block runs 1, 2, ..., n times on successive outer passes. The total `n(n + 1)/2 = (n² + n)/2` grows quadratically: its leading term is `n²/2`. If an outer loop visits n items and the inner loop visits all n items on every outer pass, the inner body runs `n × n` times. Comparing every sequence position with every other position, as attention does, has that pair count. Nesting alone does not determine the count. With both loops over `range(4)` and `count += 1` followed immediately by `break` in the inner body, the counts per outer pass are 1, 1, 1, 1: a total of 4. For any positive n, that early-exit example makes n increments. Count the iterations on the actual routes.

<!-- run:032-26 -->
```python
n = 4
count = 0
for i in range(1, n + 1):
    for j in range(i):
        count += 1
    assert count == i * (i + 1) // 2, "after outer pass i, count is 1 + ... + i"
    print(i, count)
print(count, n * (n + 1) // 2)
```
<!-- out:032-26 -->
```text
1 1
2 3
3 6
4 10
10 10
```

## Notebook

The companion notebook is the workbench for this lesson: [pq032_control_flow_and_invariants.ipynb](../../../notebooks/prereq_steps/pq032_control_flow_and_invariants.ipynb) (its source of truth is the paired file `pq032_control_flow_and_invariants.py`). It follows the order of the lesson. Before each code cell a text cell says what the cell does, gives a "Say it aloud" line and a "Predict first" prompt; after it, "What to notice" says what the output means. Values you are invited to change are marked `# <- edit me`. It draws the lesson's figures from your values (the flow diagram for a score of your choice, the bars of the batch loop for your own total and batch size), records and plots the execution path of a small program that you type, and ends with five "Try it" exercises, each with a worked answer cell that runs.

## Sources

Every page below was opened on 2026-12-08 and the quoted words were read on the page. The documentation is for Python 3.13, the version installed in this repository (3.13.5). The pages under `library/` are served at an address that begins `https://docs.python.org/3.13/builtins/` after a redirect; the links below follow it.

**Primary sources**

1. *The Python Language Reference*, chapter 8, "Compound statements", sections 8.1 "The if statement", 8.2 "The while statement" and 8.3 "The for statement" (Python Software Foundation, Python 3.13 documentation). <https://docs.python.org/3.13/reference/compound_stmts.html>. Accessed 2026-12-08. States that an `if` statement selects exactly one suite; that `while` repeatedly tests its expression, possibly finding it false the first time; that `for` assigns each item in turn to the target and that the target is not assigned at all for an empty sequence; and what `break` and `continue` do inside each loop. Used in every content section.
2. *The Python Language Reference*, chapter 7, "Simple statements", sections 7.2.1 "Augmented assignment statements", 7.3 "The assert statement", 7.9 "The break statement" and 7.10 "The continue statement". <https://docs.python.org/3.13/reference/simple_stmts.html>. Accessed 2026-12-08. `x += 1` against `x = x + 1`; the two forms of `assert` and their equivalent `if` statements, and the effect of `-O`; `break` terminates the nearest enclosing loop and the loop target keeps its value; `continue` continues with the next cycle. Used in "For loops", "An invariant explains every partial result" and "Break and continue".
3. *The Python Language Reference*, chapter 2, "Lexical analysis", section 2.1.8 "Indentation". <https://docs.python.org/3.13/reference/lexical_analysis.html#indentation>. Accessed 2026-12-08. Leading whitespace determines the grouping of statements. Used in "Branches".
4. *The Python Tutorial*, section 4, "More control flow tools": "if statements", "The range() function", "break and continue statements" (Python 3.13). <https://docs.python.org/3.13/tutorial/controlflow.html>. Accessed 2026-12-08. `elif` is short for "else if" and `else` is optional; the end point of a range is never part of it; `break` leaves the innermost enclosing loop. Used in "Branches", "For loops" and "Break and continue".
5. *Built-in Types*, section "Ranges" (The Python Standard Library, Python 3.13). <https://docs.python.org/3.13/library/stdtypes.html#ranges>. Accessed 2026-12-08. The formula `r[i] = start + step*i` with its two constraints; a zero step raises `ValueError`; a range stores only start, stop and step. Used in "For loops".
6. *Built-in Functions*: `min`, `sum`, `len`, `float` (Python 3.13). <https://docs.python.org/3.13/library/functions.html>. Accessed 2026-12-08. Used in "While loops" and in the `assert` lines of "An invariant explains every partial result".
7. *Built-in Exceptions*: `SyntaxError`, `IndentationError`, `AssertionError`, `ValueError`, `ZeroDivisionError`, `NameError`, `TypeError` (Python 3.13). <https://docs.python.org/3.13/library/exceptions.html>. Accessed 2026-12-08. Used in the "Common mistake" blocks.
8. *math — Mathematical functions*, `math.isnan` (Python 3.13). <https://docs.python.org/3.13/library/math.html#math.isnan>. Accessed 2026-12-08. "Return True if x is a NaN (not a number), and False otherwise." Used in "Branches", Idea 6.
9. *The Python Tutorial*, section 3.2, "First steps towards programming" (Python 3.13). <https://docs.python.org/3.13/tutorial/introduction.html#first-steps-towards-programming>. Accessed 2026-12-08. "indentation is Python's way of grouping statements"; the `while` loop "executes as long as the condition ... remains true". Used in "Branches" and "While loops".
10. *fractions — Rational numbers* (Python 3.13). <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. `Fraction` built from a float has exactly the float's value. Used in the investigation (snippet 032-20).

11. *Built-in Types*, "Truth Value Testing" (Python 3.13). <https://docs.python.org/3.13/library/stdtypes.html#truth-value-testing>. Opened 2026-12-08: "empty sequences and collections" are false. Used in "Branches", Idea 1.
12. *The Python Language Reference*, "Value comparisons" (Python 3.13). <https://docs.python.org/3.13/reference/expressions.html#value-comparisons>. Opened 2026-12-08: "Any ordered comparison of a number to a not-a-number value is false." Used in "Branches", Idea 6; the same paragraph gives `x != x` as true for NaN.
13. *The Python Language Reference*, "The raise statement" (Python 3.13). <https://docs.python.org/3.13/reference/simple_stmts.html#the-raise-statement>. Opened 2026-12-08: "evaluates the first expression as the exception object". Used in the explanation of `assert`.

**Secondary sources to expand with**

- "Loop invariant", Wikipedia. <https://en.wikipedia.org/wiki/Loop_invariant>. Defines a loop invariant as "a property of a program loop that is true before (and after) each iteration" and places it in the Floyd–Hoare approach to proving programs correct. A starting point for the formal treatment and its literature.
- "Loop variant", Wikipedia. <https://en.wikipedia.org/wiki/Loop_variant>. The formal name for what this lesson calls a termination measure: a quantity "whose value is monotonically decreased ... by the iteration of a while loop ..., thereby ensuring its termination".
- Allen B. Downey, *Think Python*, second edition, chapter 7, "Iteration" (Green Tea Press). <https://greenteapress.com/thinkpython2/html/thinkpython2008.html>. A slower textbook treatment of reassignment, `while` and `break`.
- Python Tutor (Philip Guo). <https://pythontutor.com/>. Runs a short program one step at a time in the browser and shows the current line and the names after each step; use it to check an execution path you have already traced by hand.

**Unverified**

- The standard textbook treatments of loop invariants were not opened: C. A. R. Hoare, "An Axiomatic Basis for Computer Programming" (*Communications of the ACM*, 1969; the publisher's page did not load), and the algorithms textbook by Cormen, Leiserson, Rivest and Stein, which presents invariants in three parts under the names initialization, maintenance and termination (stated from memory, not checked against the book). This lesson's four actions follow the original section's words (initialization, preservation, completion).
- The remark in "While loops" that machine-learning frameworks have a setting for dropping the last partial batch is common knowledge about such libraries; no framework documentation was opened for it, and no specific option name is given.
- The original text of this lesson links to the Python 3.14 documentation. The layer's snippets were run only with Python 3.13.5.

[Previous lesson](031_values_names_and_types.md) · [Next lesson](033_collections_mutation_and_copying.md) · [Course map](../../COURSE_MAP.md)
