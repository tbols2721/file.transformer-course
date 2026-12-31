# 035 Errors, modules, and meaningful tests

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each statement aloud, how to think about it, a trace by hand of what the interpreter does with no step skipped, the same thing in Python line by line, and a picture. In a Python lesson "by hand" means this: you play the interpreter, on paper, one line at a time, and write down which line runs next and what each name holds. Run every snippet yourself. Each snippet is a complete program: paste it into a new file in an empty folder, run it, and compare your output with the output printed under it. Some snippets write small files; they write them only into the folder they run in.

## Prerequisites

Complete lessons 031–034. You need function contracts, local names, collections, and loops. This lesson introduces controlled error handling and the small amount of class syntax needed to read a standard-library test case. Full class design, command-line interfaces, iterators, and profiling remain later topics.

## Learning goals

Distinguish syntax errors, runtime exceptions, and incorrect results. Handle expected failures without hiding defects, preserve state during cleanup, and organize reusable definitions in modules. Write tests whose expected results come from a contract or independent calculation, covering boundaries and rejection behavior as well as ordinary success.

## An error can occur at different levels

A **syntax error** means the program text does not have an allowed structure, such as an if header missing its colon. Python cannot execute that malformed code normally. A **runtime exception** interrupts execution when an operation fails, such as converting `"bad"` to an integer or accessing a nonexistent list index. A **logic error** can run without an exception while computing the wrong quantity, such as adding group percentages instead of forming a pooled rate.

A **traceback** identifies the calls through which an uncaught exception propagated and the location where it arose. Read the final exception type and message, then follow the relevant calls. The place that noticed invalid state is not always the place that created it. A failed division can originate in an earlier count calculation or missing validation.

Common exceptions include TypeError for an unsupported kind of operand, ValueError for an unacceptable value or conversion, IndexError for an invalid sequence index, and KeyError for a missing dictionary key. An exception's type is part of an API's behavior: callers should not need to parse incidental message wording to distinguish all failures.

### Step by step: the three levels of error, the call stack, and reading a traceback

**A correction to the text above.** The acronym API was not defined. An **API**, or application programming interface, is the contract through which callers use a function or module: its names, inputs, outputs, effects and exceptions. Here the exception type is part of that contract.

This part takes the section above one idea at a time: the three levels at which a program can be wrong, what an exception is and how it travels, how to read a traceback from the bottom up, the common exception types, and why the line that fails is often not the line that is wrong.

#### Idea 1: three levels, detected at three different times

**Say it aloud.** Read `SyntaxError: expected ':'` as "syntax error: expected a colon". By meaning: "Python could not read this text as a program, so it ran none of it." Read `ValueError: invalid literal for int() with base 10: 'bad'` as "value error: invalid literal for int with base ten, the text bad". By meaning: "the program was running, the call `int("bad")` received text that is not a whole number written in base ten, and execution stopped at that call." There is no line to read aloud for a logic error. That is the point: Python prints nothing, because Python does not know what you meant to compute. Do not say "the code has an error, so Python will tell me". Python reports the first two levels only.

**How to think about it.** Ask these questions in order whenever a program is wrong.

1. *When was the problem detected?* Before the program started (syntax), while it was running (exception), or never by Python (logic).
2. *Who detected it?* The parser, which is the part of Python that reads program text and checks its structure; or one operation at run time; or only you, by comparing the result with an independent expectation.
3. *How much of the program ran?* For a syntax error in a file: none of that file. For a runtime exception: every line up to the failing operation. For a logic error: all of it.
4. *What evidence do I have?* A `SyntaxError` with a line number; a traceback; or only a number that looks plausible.
5. *What is it not saying?* "No error message" does not say "correct result". The third level is silent, and it is the level where research results go wrong.

The Python tutorial names the first two levels: "There are (at least) two distinguishable kinds of errors: *syntax errors* and *exceptions*", and "Errors detected during execution are called *exceptions* and are not unconditionally fatal" ([Python tutorial, chapter 8, Errors and Exceptions](https://docs.python.org/3.13/tutorial/errors.html)). The third level, the logic error, is not a Python term. It is the name programmers give to a program that runs and answers the wrong question.

**In Python, line by line.** The snippet shows all three levels. It writes two small program files into its own folder and runs each of them. `runpy.run_path(name)` runs the file `name` inside the current process with its `__name__` set to `"<run_path>"`. A **main guard** is the condition `if __name__ == "__main__":` around a program's starting action. Say: "if this code's name is the string double-underscore main double-underscore, run the indented action." With `"<run_path>"` the condition is false, so that action is skipped. Passing `run_name="__main__"` makes the condition true, as it would under `python name`, but still uses the current process ([runpy documentation](https://docs.python.org/3.13/library/runpy.html#runpy.run_path)). The modules section traces this guard in full. `Path(name).write_text(text)` creates the file `name` holding `text`; lesson 036 teaches paths and files in full.

**A small syntax preview.** `import runpy` makes the module available under the name `runpy`; `from pathlib import Path` selects the name `Path` from that module. A `try` block attempts its indented statements. `except SyntaxError as error` handles a `SyntaxError` and binds the exception object to `error`; an unmatched exception keeps travelling. `type(error).__name__` gives the name of its class. The attributes `error.msg`, `error.lineno` and `error.text` hold the syntax-error message, line number and source line. `.rstrip("\n")` returns text with trailing newline characters removed. Say: "try the run; if it raises a syntax error, name that error and print its details." The later sections trace imports and handlers in full.

<!-- run:035-01 -->
```python
import runpy
from pathlib import Path

# Level 1: a syntax error. The second line of this small program has no colon.
Path("broken_example.py").write_text('print("line 1 ran")\nif 5 > 3\n    print("yes")\n')
try:
    runpy.run_path("broken_example.py")
except SyntaxError as error:
    print("level 1:", type(error).__name__)
    print("  message:", error.msg)
    print("  line number:", error.lineno)
    print("  the line:", error.text.rstrip("\n"))

# Level 2: a runtime exception. The text is legal; one operation fails while running.
Path("runtime_example.py").write_text('print("line 1 ran")\nvalue = int("bad")\nprint("line 3 ran")\n')
try:
    runpy.run_path("runtime_example.py")
except ValueError as error:
    print("level 2:", type(error).__name__)
    print("  message:", error)

# Level 3: a logic error. Nothing fails. The number answers the wrong question.
correct_a, total_a = 1, 10      # group A: 1 correct of 10
correct_b, total_b = 45, 90     # group B: 45 correct of 90
percent_a = 100 * correct_a / total_a
percent_b = 100 * correct_b / total_b
mean_of_percentages = (percent_a + percent_b) / 2
pooled = 100 * (correct_a + correct_b) / (total_a + total_b)
print("level 3: no exception was raised")
print("  group percentages:", percent_a, percent_b)
print("  mean of the two percentages:", mean_of_percentages)
print("  pooled rate, 46 correct of 100:", pooled)
```
<!-- out:035-01 -->
```text
level 1: SyntaxError
  message: expected ':'
  line number: 2
  the line: if 5 > 3
line 1 ran
level 2: ValueError
  message: invalid literal for int() with base 10: 'bad'
level 3: no exception was raised
  group percentages: 10.0 50.0
  mean of the two percentages: 30.0
  pooled rate, 46 correct of 100: 46.0
```

1. Lines 1 and 2 import the two tools. After them the names `runpy` and `Path` exist.
2. Line 5 writes a three-line program into the file `broken_example.py`. Inside the string, `\n` marks the end of each line of that program. Its first line prints `line 1 ran`. Its second line, `if 5 > 3`, has no colon at the end.
3. Line 6 starts a `try` statement. Say: "try the indented lines; be ready for the failure named below."
4. Line 7 asks Python to run that file. Python reads the whole file first and checks its structure. The check fails at line 2 of the file, so Python raises `SyntaxError` and runs nothing. Look at the output: the text `line 1 ran` does not appear before `level 1: SyntaxError`. Its single appearance later comes from the second file, just before `level 2: ValueError`. The first line of the broken file was legal, and it still did not run.
5. Line 8, `except SyntaxError as error:`, catches the exception and binds the name `error` to the exception object. Say: "except syntax error, as error."
6. Lines 9 to 12 print four facts stored on that object: the name of its type, its message `expected ':'`, the line number 2, and the text of the line.
7. Line 15 writes a second program. All three of its lines are legal Python.
8. Line 17 runs it. This time the output shows `line 1 ran`: the first line executed. The second line calls `int("bad")`, which raises `ValueError`. The third line of that file never runs, so `line 3 ran` is not printed.
9. Lines 18 to 20 catch the `ValueError` and print its type and message.
10. Lines 23 and 24 store two groups: 1 correct of 10, and 45 correct of 90. Line 25 computes `100 * 1 / 10 = 10.0`. Line 26 computes `100 * 45 / 90 = 50.0`.
11. Line 27 averages the two percentages: `(10.0 + 50.0) / 2 = 30.0`. This is the logic error from lesson 005: the two groups have different sizes, so their percentages must not be averaged with equal weight when the question is "what fraction of all items is correct?".
12. Line 28 computes the pooled rate: `100 * (1 + 45) / (10 + 90) = 100 * 46 / 100 = 46.0`.
13. Lines 29 to 32 print both numbers. Python raised nothing for line 27. The values 30.0 and 46.0 differ by 16 percentage points, and only a person who knows the intended question can say which one is wrong.

**By hand, every step.** Classify three faults without running anything. For each, ask the questions above.

1. Fault: `if x > 3` with the colon missing. Structure of an `if` header: the word `if`, a condition, a colon. The colon is absent. The text is not a legal program. (Rule: Python checks the structure of the whole file before it executes the file.) Level: syntax error. Amount of the file that runs: none.
2. Fault: `1 / 0` on line 3 of a legal program. The structure `number / number` is legal. (Rule: the parser checks structure, not values.) The division is attempted when line 3 executes. Division by zero has no defined result, so Python raises `ZeroDivisionError` at that moment. Level: runtime exception. Amount that runs: lines 1 and 2, then the failing operation on line 3.
3. Fault: `(10.0 + 50.0) / 2` used for groups of 10 and 90 items. Structure legal. Every operation has a defined result: `60.0 / 2 = 30.0`. Python has no reason to stop. Level: logic error. Amount that runs: everything.
4. Check by a different route: the snippet's output. Level 1 shows no `line 1 ran`. Level 2 shows `line 1 ran` and no `line 3 ran`. Level 3 prints both numbers. The three outcomes agree with the three classifications.

#### Idea 2: an exception is an object that travels up the call stack

Two words are needed first. When a function is called, Python creates a **frame**: a record that holds that call's local names and the line it has reached. Lesson 034 described this as each call having its own local names. The **call stack** is the pile of frames for the calls that have started and not yet finished. The first frame is the top level of the file, shown in tracebacks as `<module>`. Each call adds a new frame after the last one. Each `return` removes the last one. This lesson writes and draws the stack in the order in which a traceback prints it: the top level first, at the top of the page, and the most recent call last, at the bottom. In that drawing calls go down the page, and an exception travels up the page, toward the callers. That is why people say an exception "travels up the call stack".

**Say it aloud.** "The function `parse_seconds` raised a ValueError. `total_seconds` did not handle it, so the exception propagated to `report`. `report` did not handle it, so it propagated to the top level, where an `except ValueError` clause caught it." The verb for an exception starting is **raise**. The verb for it moving to the caller is **propagate**. The verb for a handler stopping it is **catch** or **handle**. Do not say "the function returned an error". A function that raises does not return: no return value is produced, and the line that called it does not finish.

**How to think about it.** Ask these questions in order.

1. *What kind of object is an exception?* An ordinary Python object. Its type (for example `ValueError`) says what kind of failure happened. It carries a message and a record of where it was raised.
2. *What happens to the line that raised it?* It stops in the middle. The rest of that line is not carried out. In `total = total + parse_seconds(field)`, when `parse_seconds` raises, the addition never happens and `total` is not rebound.
3. *Where does Python look for a handler?* First in the function where the exception was raised: is the failing line inside a `try` block whose `except` clause names a matching type? If not, that frame is discarded and the exception appears at the line in the caller that made the call. The same question is asked there. This repeats frame by frame.
4. *What if no frame has a handler?* The exception leaves the top level. Python prints the traceback and the program stops.
5. *What would break my mental picture?* Thinking that the lines after the failing call "still run a bit". They do not. Every frame between the raise and the handler is abandoned at the line it had reached.

The language reference states this rule: "An exception is raised at the point where the error is detected; it may be handled by the surrounding code block or by any code block that directly or indirectly invoked the code block where the error occurred" ([Python language reference, section 4.3, Exceptions](https://docs.python.org/3.13/reference/executionmodel.html#exceptions)). It also states what a handler can and cannot do: "an exception handler can find out what happened and continue execution at an outer level, but it cannot repair the cause of the error and retry the failing operation".

**In Python, line by line.** Three functions call each other. Each prints a line when it starts and a line when it finishes normally. Watch which "finished normally" lines are missing from the output. `repr(text)` returns the text with its quotation marks, so that you can see it is a string.

<!-- run:035-03 -->
```python
import traceback

def parse_seconds(text):
    print("    3. parse_seconds starts with", repr(text))
    value = float(text)
    print("    parse_seconds finished normally")
    return value

def total_seconds(fields):
    print("  2. total_seconds starts")
    total = 0.0
    for field in fields:
        total = total + parse_seconds(field)
    print("  total_seconds finished normally")
    return total

def report(fields):
    print("1. report starts")
    result = total_seconds(fields)
    print("report finished normally")
    return result

try:
    report(["1.5", "fast"])
except ValueError as error:
    print("4. the handler at the top level caught:", type(error).__name__)
    print("   message:", error)
    print("frames the exception passed through, outermost first:")
    for frame in traceback.extract_tb(error.__traceback__):
        print("   line", frame.lineno, "in", frame.name)
print("5. the program continues after the try statement")
```
<!-- out:035-03 -->
```text
1. report starts
  2. total_seconds starts
    3. parse_seconds starts with '1.5'
    parse_seconds finished normally
    3. parse_seconds starts with 'fast'
4. the handler at the top level caught: ValueError
   message: could not convert string to float: 'fast'
frames the exception passed through, outermost first:
   line 24 in <module>
   line 19 in report
   line 13 in total_seconds
   line 5 in parse_seconds
5. the program continues after the try statement
```

1. Lines 3 to 7 define `parse_seconds`. Lines 9 to 15 define `total_seconds`. Lines 17 to 21 define `report`. A definition runs no body line (lesson 034), so nothing is printed yet.
2. Line 23 enters the `try` statement at the top level. The call stack holds one frame: `<module>`.
3. Line 24 calls `report(["1.5", "fast"])`. A frame for `report` is put on the stack. Line 18 prints `1. report starts`.
4. Line 19 calls `total_seconds(fields)`. A third frame is put on the stack. Line 10 prints `2. total_seconds starts`. Line 11 binds `total` to `0.0`.
5. Line 12 starts the loop. First pass: `field` is `"1.5"`. Line 13 calls `parse_seconds("1.5")`. A fourth frame is put on the stack. Line 4 prints the start line. Line 5 evaluates `float("1.5")`, which is `1.5`. Line 6 prints `parse_seconds finished normally`. Line 7 returns `1.5` and the fourth frame is removed. Back on line 13, `total` becomes `0.0 + 1.5 = 1.5`.
6. Second pass: `field` is `"fast"`. Line 13 calls `parse_seconds("fast")`. A fourth frame is put on the stack again. Line 4 prints the start line.
7. Line 5 evaluates `float("fast")`. The text is not a number. `float` raises `ValueError`. Line 5 stops: `value` is never bound. Lines 6 and 7 do not run. That is why the second `parse_seconds finished normally` is missing.
8. Python asks: is line 5 inside a `try` block in `parse_seconds`? No. The frame of `parse_seconds` is discarded. The exception now appears at line 13 in `total_seconds`.
9. Is line 13 inside a `try` block in `total_seconds`? No. The addition on line 13 does not happen. Line 14 does not run, so `total_seconds finished normally` is missing. The frame is discarded. The exception appears at line 19 in `report`.
10. Is line 19 inside a `try` block in `report`? No. `result` is never bound. Line 20 does not run. The frame is discarded. The exception appears at line 24 at the top level.
11. Is line 24 inside a `try` block? Yes: the `try` on line 23. Does its `except` clause on line 25 name a matching type? It names `ValueError`, and the exception is a `ValueError`. The handler runs. The name `error` is bound to the exception object.
12. Lines 26 and 27 print the type and the message.
13. Lines 29 and 30 walk the record that the exception carries. `error.__traceback__` is that record, and `traceback.extract_tb` turns it into a list with one entry per frame. The four entries are the four frames of step 6, with the line each frame had reached: line 24 in `<module>`, line 19 in `report`, line 13 in `total_seconds`, line 5 in `parse_seconds`.
14. Line 31 runs after the `try` statement is complete. The program did not stop, because the exception was handled.

**By hand, every step.** Draw the stack at the moment of the raise, then remove frames. Write each frame as "function : line reached".

1. Before line 24: stack is `[<module> : 24]`. (One frame: the top level.)
2. After the call on line 24: `[<module> : 24, report : 19]`. (A call adds a frame.)
3. After the call on line 19: `[<module> : 24, report : 19, total_seconds : 13]`.
4. After the second call on line 13: `[<module> : 24, report : 19, total_seconds : 13, parse_seconds : 5]`. Four frames. Line 5 raises.
5. No handler in `parse_seconds`. Remove its frame: `[<module> : 24, report : 19, total_seconds : 13]`. (Rule: a frame with no matching handler around its current line is discarded.)
6. No handler in `total_seconds`. Remove: `[<module> : 24, report : 19]`.
7. No handler in `report`. Remove: `[<module> : 24]`.
8. Line 24 is inside the `try` of line 23, and `except ValueError` matches. Stop removing. The handler body runs in the `<module>` frame.
9. Check by a different route: compare with the output. The list printed under "frames the exception passed through" has the same four entries as the stack in step 4, in the same order. The three missing "finished normally" lines are the three frames removed in steps 5, 6 and 7.

**Picture.** Look first at the four boxes in a column. Each box is one frame, with the top level of the file at the top and the most recent call at the bottom, the same order as a traceback. Each box is labelled with the line it had reached in the snippet above. The solid arrows on the left side, pointing down and marked "call", show the order in which the frames were created. The dashed arrows on the right side, pointing up and marked "exception", show the path of the `ValueError`: it starts at the bottom box, where `float("fast")` failed, and passes through each box that has no handler. Those boxes are marked "no handler: frame discarded". The path ends at the top box, which is marked "handler found". Solid against dashed carries the same information as the two colours. Conclude: an exception moves in the opposite direction to the calls, one frame at a time, and it stops at the first frame whose current line is inside a matching `try`.

![Four frames in a column, module at the top and parse_seconds at the bottom; solid arrows show the calls going down and dashed arrows show the ValueError travelling up to the handler in the module frame](../../figures/035_call_stack.png)

#### Idea 3: reading a traceback from the bottom up

For the simple exceptions here, a traceback records the frames through which the exception propagated, printed with the outermost recorded frame first and the failing line last. It is not necessarily the whole call stack. In a call chain `<module> → outer → handling → failing`, if `handling` catches the exception from `failing`, the exception's traceback contains only `handling` and `failing`: the exception never reached their callers. The earlier example catches at the top level, so its traceback includes that level. The header `Traceback (most recent call last)` states the printing order. The [Python data model](https://docs.python.org/3.13/reference/datamodel.html#traceback-objects) describes how entries are added as the exception travels toward a handler.

**Say it aloud.** Read the header as "traceback, most recent call last". Read one entry, `File "snippet.py", line 10, in total_seconds`, as "file snippet dot py, line ten, in total seconds". Read the final line as "value error: could not convert string to float, the text fast". When you describe a traceback to a colleague, say three things in this order: "It is a ValueError, could not convert string to float, for the text 'fast'. It was raised on line 5, inside `parse_seconds`. It got there from `report` through `total_seconds`." Do not start reading at the top. The top entry is the place furthest from the failure.

**How to think about it.** The Python tutorial gives the reading order: "The last line of the error message indicates what happened", and "The preceding part of the error message shows the context where the exception occurred, in the form of a stack traceback" ([Python tutorial, section 8.2](https://docs.python.org/3.13/tutorial/errors.html#exceptions)). Ask three questions, in this order.

1. *What happened?* Read the last line: the exception type, a colon, the message.
2. *Where?* Read the entry directly above the last line: file, line number, function name, then the source line.
3. *How did the program get there, and where did the bad value come from?* Read upward, one entry at a time. Each entry is the caller of the entry below it.

**In Python, line by line.** The snippet raises an exception three calls deep, takes the traceback as text, shortens the file path, and prints the traceback with a number in front of each line so that the walk below can refer to the lines. `traceback.format_exc()` returns, as one string, the traceback that Python would print for the exception being handled ([traceback documentation](https://docs.python.org/3.13/library/traceback.html#traceback.format_exc)). A real traceback shows the full path of your file. The path differs from machine to machine, so the snippet removes the folder part and leaves the file name.

<!-- run:035-02 -->
```python
import os
import traceback

def parse_seconds(text):
    return float(text)

def total_seconds(fields):
    total = 0.0
    for field in fields:
        total = total + parse_seconds(field)
    return total

def report(fields):
    print("total:", total_seconds(fields))

try:
    report(["1.5", "2.0", "fast"])
except ValueError:
    text = traceback.format_exc()

folder = os.path.dirname(os.path.abspath(__file__)) + os.sep
text = text.replace(folder, "")
number = 0
for line in text.rstrip("\n").split("\n"):
    number = number + 1
    print(str(number).rjust(2), "|", line)
```
<!-- out:035-02 -->
```text
 1 | Traceback (most recent call last):
 2 |   File "snippet.py", line 17, in <module>
 3 |     report(["1.5", "2.0", "fast"])
 4 |     ~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^
 5 |   File "snippet.py", line 14, in report
 6 |     print("total:", total_seconds(fields))
 7 |                     ~~~~~~~~~~~~~^^^^^^^^
 8 |   File "snippet.py", line 10, in total_seconds
 9 |     total = total + parse_seconds(field)
10 |                     ~~~~~~~~~~~~~^^^^^^^
11 |   File "snippet.py", line 5, in parse_seconds
12 |     return float(text)
13 | ValueError: could not convert string to float: 'fast'
```

1. Lines 1 and 2 import `os` (used to find this file's folder) and `traceback`.
2. Lines 4 and 5 define `parse_seconds`: it converts text to a float.
3. Lines 7 to 11 define `total_seconds`: it starts a total at `0.0`, adds the parsed value of each field, and returns the total.
4. Lines 13 and 14 define `report`: it prints the total.
5. Lines 16 and 17 call `report` with three fields inside a `try` block. The third field, `"fast"`, is not a number.
6. Line 18 catches the `ValueError`. Line 19 binds `text` to the traceback as one string.
7. Line 21 builds the folder of this file followed by the path separator. `__file__` is the path of the running file. `os.path.abspath` makes it a full path. `os.path.dirname` keeps the folder part. `os.sep` is the separator character, `/` on Linux and macOS.
8. Line 22 replaces that folder text with the empty string wherever it appears. After it, each `File` line shows only `snippet.py`.
9. Lines 23 to 26 print each line of the traceback with a counter. `text.rstrip("\n")` removes the final newline. `.split("\n")` cuts the string into a list of lines. `str(number).rjust(2)` writes the counter as text, padded on the left to width two.

**By hand, every step.** Read the thirteen printed lines from the bottom up. The numbers are the counters on the left of the output.

1. Line 13, the last line: `ValueError: could not convert string to float: 'fast'`. The type is `ValueError`: an operation received a value of the right type (a string) and an unacceptable content. The message names the operation (conversion of a string to a float) and shows the offending value `'fast'`. *What happened* is answered.
2. Lines 11 and 12, the entry directly above: `File "snippet.py", line 5, in parse_seconds`, and the source line `return float(text)`. The raise happened on line 5 of the file, inside the function `parse_seconds`. *Where* is answered. This entry has no line of `~` and `^` marks under it. In this run Python printed no marks for it, and it printed marks for the other three entries.
3. Lines 8, 9 and 10, one entry up: line 10 of the file, in `total_seconds`, source line `total = total + parse_seconds(field)`. The marks on line 10 of the printout sit under `parse_seconds(field)`: the `~` characters run under the function name and the `^` characters under the parenthesised argument. They show which part of the source line was being evaluated. Here they tell you that the call was in progress, not the addition.
4. Lines 5, 6 and 7, one more entry up: line 14 of the file, in `report`, source line `print("total:", total_seconds(fields))`. The marks sit under `total_seconds(fields)`, not under `print`. So `print` had not yet been called: Python was still computing its second argument.
5. Lines 2, 3 and 4, the outermost entry: line 17 of the file, in `<module>`, which means the top level of the file. Source line `report(["1.5", "2.0", "fast"])`. Here the bad value is visible in the program text: the third item of the list.
6. Line 1: the header. It reminds you of the order: the most recent call is last.
7. Summary of the route, read downward now that each entry is understood: top level, line 17, called `report`; `report`, line 14, called `total_seconds`; `total_seconds`, line 10, called `parse_seconds`; `parse_seconds`, line 5, called `float`, which raised.
8. Check by a different route: count. The stack had four frames (`<module>`, `report`, `total_seconds`, `parse_seconds`), and the traceback has four `File` lines. The loop reached its third pass before failing, and the traceback does not show that; a traceback shows where each frame was, not how many times a loop had run. To learn which field failed you read the message, which quotes `'fast'`.

**Common mistake.** Reading a traceback from the top and stopping at the first entry. The first entry of the traceback above is `report(["1.5", "2.0", "fast"])` on line 17. A reader who stops there concludes "the problem is in the call to report" and starts to change `report`. The failing operation is in the last traceback entry, `return float(text)` on output line 12; the first call is on output line 3. That is nine output lines and three call entries further down. How to notice: you have not yet read a line that begins with the name of an exception type. The repair: put your finger on the last line first, every time.

#### Idea 4: the common exception types, and why the type is part of the contract

**Say it aloud.** Read `TypeError` as "type error": the operation does not accept this kind of object. Read `ValueError` as "value error": right kind of object, unacceptable content. Read `IndexError` as "index error": a position that the sequence does not have. Read `KeyError` as "key error": a key that the dictionary does not have. Read `ZeroDivisionError` as "zero division error".

**How to think about it.** Ask: is the *kind* of object wrong, or is the kind right and the *content* wrong? `"3" + 4` has the wrong kind on the right of `+`: text cannot be added to a number. That is a `TypeError`. `int("3.5")` has the right kind (text) and content that `int` does not accept. That is a `ValueError`. The documentation draws the same line: `TypeError` is "Raised when an operation or function is applied to an object of inappropriate type", and `ValueError` is "Raised when an operation or function receives an argument that has the right type but an inappropriate value" ([Built-in Exceptions](https://docs.python.org/3.13/library/exceptions.html#ValueError)).

Exception types are arranged as a family tree. `IndexError` and `KeyError` are both kinds of `LookupError`. Every ordinary exception is a kind of `Exception`. An `except` clause that names a type catches that type and all the kinds below it. The tutorial states the rule: "A class in an `except` clause matches exceptions which are instances of the class itself or one of its derived classes" ([Python tutorial, section 8.3](https://docs.python.org/3.13/tutorial/errors.html#handling-exceptions)). A caller decides what to do by the type, not by the wording of the message. Message wording can change between Python versions. The type is the stable part.

**In Python, line by line.** Five small functions each perform one failing operation. A loop calls each one and prints the name of the function, the type of the exception and the message. `issubclass(A, B)` is true when type `A` is `B` itself or a kind of `B`.

<!-- run:035-04 -->
```python
def wrong_kind():
    return "3" + 4

def wrong_value():
    return int("3.5")

def wrong_index():
    return [10, 20, 30][3]

def wrong_key():
    return {"a": 1}["b"]

def wrong_division():
    return 1 / 0

for operation in (wrong_kind, wrong_value, wrong_index, wrong_key, wrong_division):
    try:
        operation()
    except Exception as error:
        print(operation.__name__, "->", type(error).__name__, "|", error)

print(issubclass(IndexError, LookupError), issubclass(KeyError, LookupError))
print(issubclass(ZeroDivisionError, ArithmeticError))
print(issubclass(ValueError, Exception), issubclass(KeyboardInterrupt, Exception))
```
<!-- out:035-04 -->
```text
wrong_kind -> TypeError | can only concatenate str (not "int") to str
wrong_value -> ValueError | invalid literal for int() with base 10: '3.5'
wrong_index -> IndexError | list index out of range
wrong_key -> KeyError | 'b'
wrong_division -> ZeroDivisionError | division by zero
True True
True
True False
```

1. Lines 1 to 14 define the five functions. Each body is one `return` of a failing expression.
2. Line 16 loops over a tuple of the five function objects. The names are written without parentheses, so the functions are not called on this line; `operation` is bound to each function in turn (lesson 034: a function name refers to a function object).
3. Line 18 calls the current function. Each call raises.
4. Line 19, `except Exception as error:`, catches any ordinary exception. A broad clause is acceptable here for one reason: the handler's whole job is to display what was raised. A handler that decides what the program does next should name the specific type.
5. Line 20 prints `operation.__name__` (the function's name as text), the type name and the message.
6. Read the five output lines. `wrong_kind` gives `TypeError`. `wrong_value` gives `ValueError`: the text `'3.5'` is a string, the right kind, and it is not a whole number. `wrong_index` gives `IndexError`: a list of three items has positions 0, 1 and 2, and no position 3. `wrong_key` gives `KeyError`, and its message is only the missing key `'b'`. `wrong_division` gives `ZeroDivisionError`.
7. Line 22 prints `True True`: both `IndexError` and `KeyError` are kinds of `LookupError`.
8. Line 23 prints `True`: `ZeroDivisionError` is a kind of `ArithmeticError`.
9. Line 24 prints `True False`: `ValueError` is a kind of `Exception`, and `KeyboardInterrupt` is not. `KeyboardInterrupt` is what Python raises when you press Control-C. It sits outside `Exception` on purpose, "so as to not be accidentally caught by code that catches `Exception` and thus prevent the interpreter from exiting" ([Built-in Exceptions, KeyboardInterrupt](https://docs.python.org/3.13/library/exceptions.html#KeyboardInterrupt)).

#### Idea 5: the line that fails is often not the line that is wrong

**How to think about it.** The traceback shows where Python *noticed* an impossible operation. The value that made it impossible was created earlier, sometimes in a different function. So the last entry of a traceback answers "where did it fail?", and a second question remains: "where did this value come from?" Follow the value backward: which name held it, which line bound that name, what did that line compute.

**Common mistake.** Repairing the line that the traceback points at, when the cause is upstream. The snippet below counts how many durations exceed a threshold and then divides by that count. The threshold has a typing error: `25` where a value strictly less than `2.5`, such as `2.0`, was meant. The test is `seconds > threshold`: at `2.5` none of these durations qualifies, while at `2.0` the duration `2.5` qualifies.

<!-- run:035-05 -->
```python
import os
import traceback

def count_long(durations, threshold):
    count = 0
    for seconds in durations:
        if seconds > threshold:
            count = count + 1
    return count

def fraction_correct(correct, attempted):
    return correct / attempted

durations = [1.5, 2.0, 2.5]
attempted = count_long(durations, 25)      # the typo is here: the threshold must be below 2.5, for example 2.0
try:
    print(fraction_correct(0, attempted))
except ZeroDivisionError:
    text = traceback.format_exc()
    folder = os.path.dirname(os.path.abspath(__file__)) + os.sep
    print(text.replace(folder, "").rstrip("\n"))

print("attempted =", attempted)

def fraction_correct_checked(correct, attempted):
    if attempted == 0:
        raise ValueError("no attempts were counted: check the filter that produced the count")
    return correct / attempted

try:
    fraction_correct_checked(0, attempted)
except ValueError as error:
    print("ValueError:", error)
```
<!-- out:035-05 -->
```text
Traceback (most recent call last):
  File "snippet.py", line 17, in <module>
    print(fraction_correct(0, attempted))
          ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^
  File "snippet.py", line 12, in fraction_correct
    return correct / attempted
           ~~~~~~~~^~~~~~~~~~~
ZeroDivisionError: division by zero
attempted = 0
ValueError: no attempts were counted: check the filter that produced the count
```

Read the traceback bottom up. Last line: `ZeroDivisionError: division by zero`. Entry above: line 12, in `fraction_correct`, and the marks point at the `/` between `correct` and `attempted`. A hasty repair is to edit line 12, for example to return `0` when `attempted` is zero. That repair makes the exception disappear and the program print `0`, which is a logic error in place of an exception: zero attempts is not the same fact as zero percent correct. Now ask where `attempted` came from. The entry above shows line 17 passing the name `attempted`, and line 15 bound it: `count_long(durations, 25)`. No duration in `[1.5, 2.0, 2.5]` exceeds 25, so the count is 0. The output line `attempted = 0` confirms it. The wrong line is line 15. The traceback never mentions line 15, because that line finished without an exception.

The repair has two parts. Correct the threshold. Then make the failure appear closer to its cause: the last part of the snippet defines `fraction_correct_checked`, which rejects a zero count with a message that names the likely source. Its output is the last line: `ValueError: no attempts were counted: check the filter that produced the count`.

**Why a researcher cares.** In machine-learning code the three levels have very different costs. A syntax error costs seconds. A runtime exception costs minutes: a shape mismatch stops the run and the traceback says where. A logic error can cost months, because the run finishes and prints a loss. A learning-rate schedule with the wrong exponent, a mask that hides the wrong positions, or an average over padding tokens all produce a number. The repository's own code turns silent states into loud ones where it can: `rnn_step` in [`code/sequence_memory.py`](../../../code/sequence_memory.py) checks shapes (lines 20 and 21) and finiteness (lines 22 and 23) and raises `ValueError` before it computes anything. The skill of reading a traceback from the bottom up is drilled on five more exception types in [section T.17 of the Python tracing primer](../../../tutorial/00_primer_python_tracing.md). When this is misunderstood in real research, the usual form is a person who "fixes" the last line of a traceback (adds a `+ 1e-8`, wraps the line in a `try`) and so converts a visible exception into an invisible wrong number.

## Catch the failure you can actually interpret

`try` marks statements whose exceptions may be handled. An `except ValueError:` block runs if a matching exception arises during that try block. If no exception arises, an optional `else` block runs. An exception that does not match a handler continues to propagate. Catching an exception is not automatically repairing the underlying state.

```python
def parse_count(text):
    value = int(text)
    if value < 0:
        raise ValueError("count must be nonnegative")
    return value

for text in ("3", "-2", "bad"):
    try:
        count = parse_count(text)
    except ValueError:
        print("rejected", text)
    else:
        print("accepted", count)
```

Expect `accepted 3`, `rejected -2`, and `rejected bad`. Conversion rejects the last input; the explicit domain check rejects the second. This function's input contract is text suitable for integer conversion, not arbitrary objects. If a caller passes a list, a TypeError can appropriately expose that different failure. Decide what the caller should handle instead of surrounding all code with a broad catch.

Keep the try region narrow enough that a handler cannot accidentally disguise an unrelated bug. Replacing a failed conversion with zero would silently turn bad data into a valid count. If missing data is allowed, represent it explicitly and record why it is missing. `except Exception:` followed by doing nothing usually removes the evidence needed to diagnose a problem. A bare except also catches interruptions such as KeyboardInterrupt, which an ordinary data parser should not silently consume.

### Step by step: try, except and else, traced one line at a time

This part slows down four things from the section above: the route that execution takes through `try`, `except` and `else` for each of the three inputs; what "does not match a handler" means; what the name after `as` holds; and what a broad handler costs.

#### Idea 1: the three clauses and the order in which they run

A **clause** is one header line ending in a colon together with the indented block under it. The `try` statement in the lesson has three clauses: `try:`, `except ValueError:` and `else:`.

**Say it aloud.** Read

```text
try:
    count = parse_count(text)
except ValueError:
    print("rejected", text)
else:
    print("accepted", count)
```

as "try: count gets parse count of text. Except value error: print rejected and the text. Else: print accepted and the count." By meaning: "attempt the conversion; if it raises a ValueError, report a rejection; if it raises nothing, report the accepted count." Read `raise ValueError("count must be nonnegative")` as "raise a value error with the message count must be nonnegative". Do not read `except` as "unless" and do not read `else` as "otherwise, if the except did not match". The `else` of a `try` statement means one thing: "the try block finished and raised nothing."

**How to think about it.** Ask these questions in order.

1. *Which lines are inside the try block?* Only the lines indented under `try:`. An exception raised anywhere else is not this statement's business.
2. *Did a line in the try block raise?* If no line raised: the `except` clause is skipped and the `else` clause runs. If a line raised: the rest of the try block is skipped at once.
3. *Does the raised type match the type named after `except`?* A match means the exception is that type or a kind of that type. On a match the handler block runs and the exception is finished. With no match the exception propagates to the caller, as in the previous section.
4. *What is the handler entitled to assume?* Only what the type tells it. Here: "some `ValueError` was raised somewhere inside `parse_count(text)`". The handler does not know which of the two possible sources raised it unless it reads the message.
5. *What is it not saying?* A handler that runs has not repaired anything. The input is still bad. The handler has only chosen what the program does next.

The Python tutorial describes the same order: "First, the *try clause* (the statement(s) between the `try` and `except` keywords) is executed. If no exception occurs, the *except clause* is skipped and execution of the `try` statement is finished. If an exception occurs during execution of the `try` clause, the rest of the clause is skipped. Then, if its type matches the exception named after the `except` keyword, the *except clause* is executed" ([Python tutorial, section 8.3](https://docs.python.org/3.13/tutorial/errors.html#handling-exceptions)). The language reference defines `else`: "The optional `else` clause is executed if the control flow leaves the `try` suite, no exception was raised, and no `return`, `continue`, or `break` statement was executed" ([language reference, section 8.4.3](https://docs.python.org/3.13/reference/compound_stmts.html#else-clause)). "Suite" is the reference's word for the indented block.

**In Python, line by line.** This is the lesson's own example with a print added at each decision point. The letters A to F label the points, so that the output shows the route for each input.

<!-- run:035-06 -->
```python
def parse_count(text):
    print("  A. int(text) is attempted for", repr(text))
    value = int(text)
    print("  B. int(text) returned", value)
    if value < 0:
        print("  C. value is negative, so raise ValueError")
        raise ValueError("count must be nonnegative")
    print("  D. return", value)
    return value

for text in ("3", "-2", "bad"):
    print("input", repr(text))
    try:
        count = parse_count(text)
    except ValueError as error:
        print("  E. except clause runs; message:", error)
        print("rejected", text)
    else:
        print("  F. else clause runs")
        print("accepted", count)
```
<!-- out:035-06 -->
```text
input '3'
  A. int(text) is attempted for '3'
  B. int(text) returned 3
  D. return 3
  F. else clause runs
accepted 3
input '-2'
  A. int(text) is attempted for '-2'
  B. int(text) returned -2
  C. value is negative, so raise ValueError
  E. except clause runs; message: count must be nonnegative
rejected -2
input 'bad'
  A. int(text) is attempted for 'bad'
  E. except clause runs; message: invalid literal for int() with base 10: 'bad'
rejected bad
```

1. Lines 1 to 9 define `parse_count`. Nothing runs yet.
2. Line 11 starts the loop. `text` is bound to `"3"`, then `"-2"`, then `"bad"`.
3. Line 13 enters the try block. Line 14 calls `parse_count(text)`.
4. Inside the function, line 2 prints point A. Line 3 evaluates `int(text)`. This is the first place that can raise.
5. Line 4 prints point B, which is reached only when `int` returned.
6. Line 5 tests `value < 0`. When it is true, line 6 prints point C and line 7 raises. This is the second place that can raise.
7. Lines 8 and 9 print point D and return the value. They are reached only for a nonnegative value.
8. Back at the top level, line 15 is the handler. It runs when either raise happened. Line 16 prints point E with the message; line 17 prints the lesson's `rejected` line.
9. Line 18 is the `else` clause. It runs when line 14 completed. Line 19 prints point F; line 20 prints the lesson's `accepted` line.

**By hand, every step.** Trace the route for each input as a list of the lettered points. Write the route before you look at the output.

Input `"3"`:

1. A: `int("3")` is attempted. The text is a base-ten whole number. No exception. (`int` accepts optional sign and digits.)
2. B: `value` is bound to `3`.
3. Test `3 < 0`: false. Skip lines 6 and 7. (Lesson 032: a false condition skips the block.)
4. D: return `3`. Back on line 14, `count` is bound to `3`. The try block has finished with no exception.
5. The `except` clause is skipped. (Rule: no exception, no handler.)
6. F: the `else` clause runs and prints `accepted 3`.
7. Route: A, B, D, F.

Input `"-2"`:

1. A: `int("-2")` is attempted. A leading minus sign is accepted. No exception.
2. B: `value` is bound to `-2`.
3. Test `-2 < 0`: true.
4. C: line 7 raises `ValueError("count must be nonnegative")`. The function stops. Point D is not reached. Nothing is returned.
5. Back on line 14, the assignment does not happen: `count` is not rebound. It still holds `3` from the previous pass. (Rule: a raise abandons the rest of the line.)
6. The raised type is `ValueError`; the clause names `ValueError`. Match.
7. E: the handler prints `rejected -2`. The `else` clause is skipped. (Rule: `else` runs only when nothing was raised.)
8. Route: A, B, C, E.

Input `"bad"`:

1. A: `int("bad")` is attempted. The text is not a number. `int` itself raises `ValueError`.
2. Line 3 stops. Point B is not reached; `value` is not bound. Lines 4 to 9 do not run.
3. The exception leaves `parse_count` and appears on line 14. `count` is not rebound.
4. Match with `except ValueError`.
5. E: the handler prints `rejected bad`.
6. Route: A, E.

Check by a different route: read the letters in the output. They are A B D F, then A B C E, then A E. They agree with the three traces. Notice what the trace shows and the lesson's three-line output hides: the two rejections come from different lines. `-2` was rejected by the explicit domain check on line 7. `bad` was rejected by `int` on line 3. One handler serves both because both raise the same type.

**Picture.** Read one row from left to right. Each row is one case; each column is one part of a `try` statement that has all four clauses. A striped cell means that part runs. A dotted cell means it starts and is cut short at the failing line. A white cell means it does not run. The first row is the route of `"3"`: try, else, finally, onward. The second row is the route of `"-2"` and `"bad"`: try cut short, except, finally, onward. The third row is the case of the next idea: an exception of a type the clause does not name. Look at its last cell: the line after the statement does not run, because the exception is still travelling. The `finally` column is striped in every row; the next section explains why. Conclude: `except` and `else` never both run, and "skipped" in the third row does not mean "safe".

![A grid of three rows (no exception, ValueError, TypeError) and five columns (try block, except ValueError, else, finally, line after the statement) showing which parts run in each case](../../figures/035_try_paths.png)

#### Idea 2: an exception that matches no handler keeps travelling, and what `as` gives you

**Say it aloud.** Read `except ValueError as error:` as "except value error, as error". By meaning: "if a ValueError arrives, bind the name `error` to the exception object and run this block." Read `str(error)` as "the message of the exception, as text".

**How to think about it.** The function's contract is "text suitable for integer conversion". Two kinds of bad call exist. A call that keeps the contract's kind and has bad content, such as `"seven"`, is an *expected* failure: the handler knows what it means. A call that breaks the kind, such as a list, is a *defect in the caller*: this handler has no sensible response, so it should not intercept it. Naming `ValueError` and not `Exception` expresses that decision in code. The language reference: "If no `except` clause matches the exception, the search for an exception handler continues in the surrounding code and on the invocation stack" ([language reference, section 8.4.1](https://docs.python.org/3.13/reference/compound_stmts.html#except-clause)).

The name after `as` exists only inside the handler block. The same section of the reference says: "When an exception has been assigned using `as target`, it is cleared at the end of the `except` clause." To keep the message, copy it to another name inside the block.

**In Python, line by line.** The function `try_one` contains the lesson's `try` statement and returns a description of what happened. The loop calls it with a good text, a bad text and a list. `str(count)` converts a number to text so that `+` can join two strings.

<!-- run:035-07 -->
```python
def parse_count(text):
    value = int(text)
    if value < 0:
        raise ValueError("count must be nonnegative")
    return value

def try_one(candidate):
    try:
        count = parse_count(candidate)
    except ValueError as error:
        return "handled here: ValueError: " + str(error)
    else:
        return "accepted " + str(count)

for candidate in ("7", "seven", [7]):
    try:
        print(repr(candidate), "->", try_one(candidate))
    except TypeError as error:
        print(repr(candidate), "-> not handled inside try_one; it propagated out")
        print("   type:", type(error).__name__)
        print("   message:", error)
```
<!-- out:035-07 -->
```text
'7' -> accepted 7
'seven' -> handled here: ValueError: invalid literal for int() with base 10: 'seven'
[7] -> not handled inside try_one; it propagated out
   type: TypeError
   message: int() argument must be a string, a bytes-like object or a real number, not 'list'
```

1. Lines 1 to 5 define `parse_count` as in the lesson.
2. Lines 7 to 13 define `try_one`. Line 9 is the only line inside its try block.
3. Line 15 loops over three candidates: the text `"7"`, the text `"seven"`, and the list `[7]`.
4. Line 16 opens an outer `try` at the top level; line 17 calls `try_one` and prints the result.
5. Candidate `"7"`: `parse_count` returns `7`. No exception. Line 12, the `else` clause, runs; line 13 returns `"accepted 7"`.
6. Candidate `"seven"`: `int("seven")` raises `ValueError`. Line 10 matches. `error` is bound to the exception. Line 11 builds the text from `str(error)` and returns it. The output line begins `handled here`.
7. Candidate `[7]`: `int([7])` raises `TypeError`, because `int` does not accept a list. Line 10 names `ValueError`. `TypeError` is not a kind of `ValueError`. No match. The `else` clause does not run either, because an exception was raised. `try_one` has no other handler, so its frame is discarded and the exception appears on line 17.
8. Line 17 is inside the outer `try` of line 16, and line 18 names `TypeError`. Match. Lines 19 to 21 report that the exception arrived from inside `try_one`, with its type and message.

The last three output lines are the evidence: the handler inside `try_one` let the `TypeError` pass. That is the desired behaviour. A list reaching `parse_count` means some earlier code is wrong, and the person who runs the program should see that.

#### Idea 3: what a broad handler and a wide try region cost

**How to think about it.** Two separate settings control how much a handler can hide. The *width of the try region* is how many lines are indented under `try:`. The *breadth of the handler* is how many exception types the `except` clause matches. Wide and broad together mean "whatever goes wrong anywhere in here, continue". Ask of every handler: which line do I expect to fail, with which type, and what will the program do with the data afterwards?

**Common mistake.** Turning a failed conversion into zero, and wrapping a whole block in `except Exception:`. The snippet below shows both, with their real output, and then the repair. `pass` is a statement that does nothing; it exists because a block must contain at least one statement. `enumerate(fields)` supplies pairs of a position counter, starting at 0, and the item at that position; the two names after `for` receive the two parts of each pair.

<!-- run:035-08 -->
```python
fields = ["3", "bad", "4", ""]

# Version 1: every failure becomes zero, silently.
total = 0
for text in fields:
    try:
        total = total + int(text)
    except Exception:
        total = total + 0
print("version 1 total:", total, "from", len(fields), "fields, no warning")

# Version 2: a wide try region and a broad handler hide a misspelled name.
total = 0
for text in ["3", "5", "4"]:
    try:
        value = int(text)
        total = totl + value        # the name totl does not exist
    except Exception:
        pass
print("version 2 total:", total, "for three valid fields")

# Version 3: narrow region, specific type, and an explicit record of each rejection.
total = 0
rejected = []
for position, text in enumerate(fields):
    try:
        value = int(text)
    except ValueError as error:
        rejected.append((position, text, str(error)))
    else:
        total = total + value
print("version 3 total:", total, "accepted:", len(fields) - len(rejected), "rejected:", len(rejected))
for item in rejected:
    print("  rejected field", item)
```
<!-- out:035-08 -->
```text
version 1 total: 7 from 4 fields, no warning
version 2 total: 0 for three valid fields
version 3 total: 7 accepted: 2 rejected: 2
  rejected field (1, 'bad', "invalid literal for int() with base 10: 'bad'")
  rejected field (3, '', "invalid literal for int() with base 10: ''")
```

Version 1 (lines 4 to 10) adds `0` when a conversion fails. The total is 7 and the program reports four fields. Nothing tells the reader that two of the four fields were not numbers. If a mean were computed, it would be `7 / 4 = 1.75`, while the mean of the two valid numbers is `7 / 2 = 3.5`. The substitution changed the answer and left no trace.

Version 2 (lines 13 to 20) has three valid fields, `"3"`, `"5"` and `"4"`, whose sum is 12. It prints a total of 0. Line 17 misspells `total` as `totl`. That raises `NameError` on every pass. `NameError` is a kind of `Exception`, so line 18 catches it, and line 19 does nothing. A typing error that Python would have reported with a traceback on the first pass has become a silent wrong result. How to notice this class of fault: the result is implausible (zero for nonempty valid input), and there is an `except Exception:` near by. Temporarily remove the handler and run again; the traceback appears.

Version 3 (lines 23 to 34) is the repair. The try block holds one line, the conversion (line 27). The handler names `ValueError`, the one type that line is expected to raise for bad text. The handler records the position, the text and the message of every rejected field. The addition is in the `else` clause, outside the protected region, so a misspelled name there would raise `NameError` and stop the program. The report states the total together with the count accepted and the count rejected, and lists the rejections. The tutorial gives the same reason for using `else`: "The use of the `else` clause is better than adding additional code to the `try` clause because it avoids accidentally catching an exception that wasn't raised by the code being protected by the `try` … `except` statement" ([Python tutorial, section 8.3](https://docs.python.org/3.13/tutorial/errors.html#handling-exceptions)).

**Why a researcher cares.** Data loaders are where this decides results. A loader that wraps "read one example" in `except Exception: continue` will train without complaint on whatever subset happens to parse. If the examples that fail are not a random sample (the long ones, the ones with unusual characters, one whole class), the model is trained and evaluated on a different distribution from the one the paper describes, and no log line says so. The rule from this section, applied to research code: catch the narrowest type on the narrowest region, count every exclusion, and print the counts beside the metric. Lesson 036 builds a file reader on that rule.

## Cleanup must happen on success and failure

An optional `finally` block executes when control leaves the associated try, whether by normal completion or an exception. It is useful for restoring temporary state. It does not mean the computation succeeded or that the exception is automatically suppressed. Avoid returning from finally: such a return can replace a pending result or hide an exception.

```python
parameters = [2.0]
original = parameters[0]
try:
    try:
        parameters[0] = original + 0.1
        raise ValueError("simulated evaluation failure")
    finally:
        parameters[0] = original
except ValueError:
    print("evaluation failed")
print(parameters[0])
```

Expect `evaluation failed` and `2.0`. The inner finally restores the perturbed parameter before the outer handler reports the failure. This is the pattern needed when a numerical derivative check temporarily changes model state. Without restoration, a later training run might start from an unintended parameter value. The [exception tutorial](https://docs.python.org/3.14/tutorial/errors.html#defining-clean-up-actions) specifies how cleanup participates in control flow.

Cleanup guarantees have limits. For example, normal Python cleanup cannot recover a process after every possible operating-system termination or hardware failure. A finally block is a language control-flow guarantee during ordinary execution and exception propagation, not durable storage or a transaction across arbitrary external systems.

### Step by step: what finally guarantees, and the order in which nested clauses run

This part slows down three things from the section above: the exact moment at which a `finally` block runs for each way of leaving a `try`; the lesson's nested example traced one line at a time; and the perturb-and-restore pattern that numerical checks use.

#### Idea 1: finally runs on every way out

There are three ways for control to leave a `try` block: the block reaches its last line (normal completion); a line raises an exception; or a `return` statement runs inside it. (`break` and `continue` inside a loop are two more; they behave like `return` for this purpose.)

**Say it aloud.** Read

```text
try:
    parameters[0] = original + 0.1
    raise ValueError("simulated evaluation failure")
finally:
    parameters[0] = original
```

as "try: item zero of parameters gets original plus zero point one; raise a value error. Finally: item zero of parameters gets original." By meaning: "whatever happens in the first block, put the original value back before control leaves this statement." Do not say "finally catches the error". It does not catch anything. After the `finally` block ends, an exception that was travelling continues to travel.

**How to think about it.** Ask these questions in order.

1. *What state does the try block change that must be changed back?* Here: `parameters[0]`.
2. *By which routes can control leave the block?* Normal end, exception, `return`. The restore line must run on all of them.
3. *What does `finally` do with an exception?* It pauses it. The language reference: "If an exception occurs in any of the clauses and is not handled, the exception is temporarily saved. The `finally` clause is executed. If there is a saved exception it is re-raised at the end of the `finally` clause" ([language reference, section 8.4.4](https://docs.python.org/3.13/reference/compound_stmts.html#finally-clause)).
4. *What does `finally` do with a `return` in the try block?* The return value is computed, then the `finally` block runs, then the function returns that value. The reference: "the `finally` clause is also executed 'on the way out.'"
5. *What would break the guarantee?* A `return` inside the `finally` block itself. The reference: "If the `finally` clause executes a `return`, `break` or `continue` statement, the saved exception is discarded". Also outside the guarantee: the process being killed by the operating system, or the machine losing power. No Python statement runs after those.
6. *What is it not saying?* `finally` running does not mean the work succeeded, and it does not undo anything by itself. It runs the lines you wrote. If those lines restore the state, the state is restored.

**In Python, line by line.** One function, three ways out, chosen by the argument. Then a second function that shows the `return`-in-`finally` hazard.

<!-- run:035-09 -->
```python
def run(case):
    print("case:", case)
    try:
        print("  try starts")
        if case == "exception":
            raise ValueError("simulated failure")
        if case == "return":
            return "value from try"
        print("  try ends normally")
    finally:
        print("  finally runs")
    print("  line after the try statement runs")
    return "value from the end"

print("  result:", run("normal"))
print("  result:", run("return"))
try:
    run("exception")
except ValueError as error:
    print("  the exception still reached the caller:", error)

def swallow():
    try:
        raise ValueError("this exception is lost")
    finally:
        return "value from finally"

print("swallow() returned:", swallow())
```
<!-- out:035-09 -->
```text
case: normal
  try starts
  try ends normally
  finally runs
  line after the try statement runs
  result: value from the end
case: return
  try starts
  finally runs
  result: value from try
case: exception
  try starts
  finally runs
  the exception still reached the caller: simulated failure
swallow() returned: value from finally
```

1. Lines 1 to 13 define `run`. Its try block is lines 4 to 9; its `finally` block is line 11; lines 12 and 13 come after the whole `try` statement.
2. Line 15 calls `run("normal")`. Line 2 prints the case. Line 4 prints `try starts`. The tests on lines 5 and 7 are false. Line 9 prints `try ends normally`. The try block is complete, so the `finally` block runs: line 11 prints `finally runs`. Control continues after the statement: line 12 prints, line 13 returns `"value from the end"`.
3. Line 16 calls `run("return")`. Lines 2 and 4 print. The test on line 7 is true, so line 8 executes `return "value from try"`. The value is ready; the function has not yet returned. The `finally` block runs first: line 11 prints `finally runs`. Then the function returns `"value from try"`. Lines 9, 12 and 13 never run. In the output, `finally runs` appears before `result: value from try`.
4. Line 18 calls `run("exception")` inside a `try` at the top level. Lines 2 and 4 print. The test on line 5 is true, so line 6 raises. The exception is saved. Line 11 prints `finally runs`. The exception is raised again at the end of the `finally` block. `run` has no `except` clause, so its frame is discarded. Lines 9, 12 and 13 never run.
5. Line 19 at the top level catches the `ValueError`, and line 20 prints its message. This line of output proves that `finally` did not suppress the exception.
6. Lines 22 to 26 define `swallow`. Line 24 raises. The exception is saved. The `finally` block runs line 26, which is a `return`. The saved exception is discarded and the function returns normally.
7. Line 28 prints `swallow() returned: value from finally`. No handler was needed, and no traceback appeared. The `ValueError` vanished. This is why the lesson says to avoid returning from `finally`.

**By hand, every step.** Predict the printed lines of `run("return")` in order, before reading the output.

1. Line 2 prints `case: return`. (First line of the body.)
2. Line 4 prints `  try starts`. (First line of the try block.)
3. Line 5: is `"return" == "exception"`? No. Skip line 6.
4. Line 7: is `"return" == "return"`? Yes. Line 8 evaluates the string `"value from try"` and begins to return it.
5. The try block is being left, so the `finally` block must run first. Line 11 prints `  finally runs`. (Rule: `finally` runs on the way out of a `return`.)
6. The function returns `"value from try"` to line 16, which prints `  result: value from try`.
7. Lines 9, 12 and 13 printed nothing. Total: four lines.
8. Check by a different route: the output block for `case: return` has four lines, in the order of steps 1, 2, 5 and 6.

#### Idea 2: the lesson's nested example, one line at a time

The lesson's example has a `try` statement inside the try block of another `try` statement. The inner statement has a `finally` clause and no `except`. The outer statement has an `except` clause and no `finally`. Two rules decide the order: an exception is offered to the innermost enclosing statement first; and a `finally` block runs before the exception leaves its statement.

**By hand, every step.** Number the lines of the lesson's block from 1 (`parameters = [2.0]`) to 11 (`print(parameters[0])`). Keep a column for `parameters[0]`.

1. Line 1: `parameters` is bound to the list `[2.0]`. `parameters[0]` is `2.0`.
2. Line 2: `original` is bound to `2.0`. (Indexing reads item zero.)
3. Line 3: the outer `try` is entered. Nothing changes.
4. Line 4: the inner `try` is entered. Nothing changes.
5. Line 5: the right side is `original + 0.1`, which is `2.0 + 0.1 = 2.1`. Item zero of the list is replaced. `parameters[0]` is `2.1`. (Lesson 033: assignment to an index mutates the list.)
6. Line 6: `raise ValueError(...)`. An exception now exists. The inner try block is left at once.
7. Which statement is innermost around line 6? The inner `try`. Does it have an `except` clause that matches? It has no `except` clause at all. Does it have a `finally` clause? Yes. The exception is saved and the `finally` block runs.
8. Line 8: `parameters[0] = original`. Item zero is replaced by `2.0`. `parameters[0]` is `2.0` again.
9. The `finally` block has ended. The saved exception is raised again. It leaves the inner statement.
10. The next enclosing statement is the outer `try`. Its `except ValueError` clause on line 9 matches.
11. Line 10: prints `evaluation failed`.
12. The outer statement is complete and the exception is finished. Line 11 prints `parameters[0]`, which is `2.0`.
13. Check by a different route, the order of events: the restore (step 8) happened *before* the handler printed (step 11). If the handler had inspected `parameters[0]`, it would already have seen `2.0`. The next snippet's second case prints the parameter from inside the handler and shows `2.0`.

**Common mistake.** Putting the restore line at the end of the try block, after the evaluation, with no `finally`. On the success route that line runs, so every test that only exercises success passes. On the failure route the line is skipped. The first case in the snippet below is that mistake; the second is the repair; the third is the pattern in a slope check that succeeds.

**In Python, line by line.** The function `loss` stands for an expensive evaluation that can fail: here it raises when its parameter is above 2.05. `Fraction` is exact arithmetic (lesson 004); the last part uses it to confirm the by-hand slope below.

<!-- run:035-10 -->
```python
from fractions import Fraction

def loss(parameters):
    if parameters[0] > 2.05:
        raise ValueError("simulated evaluation failure")
    return parameters[0] ** 2

# Without finally: the perturbation survives the failure.
parameters = [2.0]
original = parameters[0]
try:
    parameters[0] = original + 0.1
    value = loss(parameters)
    parameters[0] = original          # never reached when loss raises
except ValueError:
    print("without finally: evaluation failed, parameter is now", parameters[0])

# With finally: the restore line runs on every exit.
parameters = [2.0]
original = parameters[0]
try:
    try:
        parameters[0] = original + 0.1
        value = loss(parameters)
    finally:
        parameters[0] = original
except ValueError:
    print("with finally:    evaluation failed, parameter is now", parameters[0])

# The same pattern in a derivative check that succeeds.
def slope_by_differences(function, parameters, step):
    original = parameters[0]
    try:
        parameters[0] = original + step
        up = function(parameters)
        parameters[0] = original - step
        down = function(parameters)
    finally:
        parameters[0] = original
    return (up - down) / (2 * step)

def square(parameters):
    return parameters[0] ** 2

exact = [Fraction(2)]
print("exact slope:", slope_by_differences(square, exact, Fraction(1, 10)), "parameter after:", exact[0])
floats = [2.0]
print("float slope:", slope_by_differences(square, floats, 0.1), "parameter after:", floats[0])
```
<!-- out:035-10 -->
```text
without finally: evaluation failed, parameter is now 2.1
with finally:    evaluation failed, parameter is now 2.0
exact slope: 4 parameter after: 2
float slope: 4.000000000000001 parameter after: 2.0
```

1. Lines 3 to 6 define `loss`: it raises for a parameter above 2.05 and otherwise returns the square.
2. Lines 9 and 10 set the parameter list to `[2.0]` and remember the original value.
3. Line 12 perturbs: `parameters[0]` becomes `2.1`.
4. Line 13 calls `loss`. `2.1 > 2.05`, so it raises `ValueError`. Line 13 does not finish.
5. Line 14, the restore, is the next line of the try block, and the rest of the try block is skipped. It does not run.
6. Lines 15 and 16: the handler prints the parameter. Output: `2.1`. The list is still perturbed, and every later use of `parameters` starts from the wrong value.
7. Lines 19 to 28 repeat the experiment with the restore moved into a `finally` clause of an inner `try`. Line 24 raises. Line 26 runs before the exception reaches line 27. The handler prints `2.0`.
8. Lines 31 to 40 define `slope_by_differences`. It evaluates the function a small step above and a small step below the original parameter, restores the parameter in `finally`, and returns the difference of the two outputs divided by the distance between the two inputs.
9. Line 40 is after the `try` statement. It runs only when no exception was raised, which is the only case in which `up` and `down` both exist.
10. Lines 45 and 46 run it with exact fractions: slope `4`, parameter afterwards `2`.
11. Lines 47 and 48 run it with floats: slope `4.000000000000001`, parameter afterwards `2.0`. The slope differs from 4 in the sixteenth significant digit because `0.1` is not exactly representable as a float (lesson 031). The parameter is restored exactly, because the `finally` block assigns the saved original and does not subtract the step back.

**By hand, every step.** Compute the slope that line 46 prints. The function is "square the parameter", the parameter is 2, the step is 1/10.

1. Input above: `2 + 1/10 = 20/10 + 1/10 = 21/10`. (Common denominator.)
2. Output above: `(21/10)² = 441/100`. (`21 × 21 = 441`; `10 × 10 = 100`.)
3. Input below: `2 − 1/10 = 19/10`.
4. Output below: `(19/10)² = 361/100`. (`19 × 19 = 361`.)
5. Difference of outputs: `441/100 − 361/100 = 80/100 = 4/5`. (Same denominator: subtract numerators; then divide both by 20.)
6. Distance between inputs: `21/10 − 19/10 = 2/10 = 1/5`. This is `2 * step`.
7. Slope: `(4/5) ÷ (1/5) = (4/5) × 5 = 4`. (Dividing by a fraction multiplies by its reciprocal.)
8. Check by a different route, with symbols. For any parameter `p` and step `h`: `(p + h)² − (p − h)² = (p² + 2ph + h²) − (p² − 2ph + h²) = 4ph`. Divide by `2h`, which is not zero: `4ph / (2h) = 2p`. At `p = 2` that is `4`. The printed exact slope is `4`. Lesson 039 names this quantity the derivative; here it is a slope between two nearby points.

Restoring by assignment of the saved value, and not by "subtract what I added", matters for floats: `(2.0 + 0.1) - 0.1` is not guaranteed to equal `2.0` exactly, and a saved copy is.

**Picture.** Look first at the right-hand end of the two lines. The horizontal axis is four moments of the program, in order. The vertical axis is the value of `parameters[0]`. Both lines start at 2.0 and rise to 2.1 at the perturbation. At the moment of failure they are together at 2.1. They separate at the last moment: the solid line with round markers (the version with `finally`) returns to 2.0, and the dashed line with square markers (the version without) stays at 2.1. Conclude: the two versions differ only in what they leave behind after a failure, which is why a test of the success route cannot tell them apart.

![A line plot of the value of parameters[0] at four moments; with finally the value returns to 2.0 after the failure, without finally it stays at 2.1](../../figures/035_finally_restore.png)

**Why a researcher cares.** Gradient checks, ablations and interpretability experiments all change a model temporarily: perturb one weight, zero one attention head, attach a hook that records activations. A change that outlives a failed evaluation contaminates every later number, and the contaminated run still finishes. The repository shows both forms of the discipline. The gradient check in [`code/00_foundations.py`](../../../code/00_foundations.py) saves the entry (line 322), evaluates above and below (lines 323 and 324) and assigns the saved value back (line 325). It has no `finally`; that is acceptable there because nothing catches a failure of the loss, so a failure ends the script. Where a failure could be caught and work could continue, the code uses `finally`: [`code/04_model_calls.py`](../../../code/04_model_calls.py) attaches hooks to a model, runs it inside `try` (line 56), and removes every hook in `finally` (lines 59 to 61). The method itself is the subject of [section 15.10 of the backpropagation chapter, "Gradient checking as a discipline"](../../../tutorial/15_backprop_by_hand.md).

## Modules give definitions an explicit home

A **module** is a unit of Python definitions and statements, often a `.py` file. `import math` binds the module under a name; `math.sqrt` selects one definition through that name. `from fractions import Fraction` instead binds the selected definition directly in the current scope. `import math as m` supplies a local alias. These are name-binding operations; they do not copy and paste the module's source into your function.

```python
import math as m
from fractions import Fraction

print(m.sqrt(9))
print(Fraction(1, 3) + Fraction(1, 6))
print(m.isfinite(float("inf")))
```

Expect `3.0`, `1/2`, and `False`. `float("inf")` creates the floating-point infinity value; `math.isfinite` returns false for infinities and NaN, the “not a number” value. Parsing a value successfully does not establish that it is finite or scientifically meaningful. The upcoming data lesson will include finiteness in its numeric schema.

Importing a module normally executes its top-level statements on first loading in that process. Therefore a reusable module should avoid launching a training run merely because another module imports a helper. A common script pattern uses `if __name__ == "__main__":` around the call that starts interactive or command-line work. Python gives directly executed code the name `"__main__"`; imported modules ordinarily receive their module name. Function definitions can then be imported without automatically calling the script's main operation.

For a file named `metrics.py` beside a script, `import metrics` can make its functions available. Be deliberate about the interpreter and working directory rather than assuming every invocation finds the same module. Do not name a lesson file `math.py`, `json.py`, or `unittest.py`: a local file can shadow the intended standard-library module. This chapter's examples use only the standard library and create no external module files.

### Step by step: what an import statement does, in order

**A correction to the text above.** The original inline examples create no module files. The added step-by-step snippets do: they write small `.py` files into the current folder to demonstrate imports, shadowing and tests. Run each snippet in its own empty folder, as the opening instructions say.

This part slows down four things from the section above: the steps Python performs for `import metrics`; which names each of the three import forms creates; what `__name__` holds and how the main guard uses it; and how a local file can replace a standard-library module without any error at import time.

#### Idea 1: import loads a module and binds a name

**Say it aloud.** Read `import math` as "import math". By meaning: "make sure the module math has been loaded, then bind the name `math` in this file to the module object." Read `math.sqrt(9)` as "math dot square root of nine": "look up the name `sqrt` inside the module `math`, then call it with 9". Read `from fractions import Fraction` as "from fractions, import Fraction": "load the module fractions, then bind the name `Fraction` in this file to the object that the module calls Fraction". Read `import math as m` as "import math as m": "load math, and bind the name `m` to the module". Do not say "import pastes the file here". Nothing is pasted. The module keeps its own names in its own place, and your file gets one new name that refers to it.

**How to think about it.** For every import statement, ask these questions in order.

1. *Has this module already been loaded in this process?* Python keeps a dictionary, `sys.modules`, from module names to loaded module objects. The import system documentation: "The first place checked during import search is `sys.modules`. This mapping serves as a cache of all modules that have been previously imported" ([language reference, section 5.3.1, The module cache](https://docs.python.org/3.13/reference/import.html#the-module-cache)).
2. *If it has not, where will Python look?* The default finders check built-in modules, then frozen modules, then the locations in `sys.path`. Built-in and frozen modules come with the interpreter without needing a `.py` file in these folders. For a script run normally as `python script.py`, the script's folder starts `sys.path`. Interactive Python and `python -c` start with the current working folder instead. `-P`, `-I` or `PYTHONSAFEPATH` can omit that initial folder. Custom import finders can change this search. See the [import reference](https://docs.python.org/3.13/reference/import.html#the-meta-path) and [command-line reference](https://docs.python.org/3.13/using/cmdline.html#cmdoption-P).
3. *What happens when the file is found?* Python creates the module object, sets its import attributes, and puts it in `sys.modules` before running the file's top-level statements from the first line to the last, with the module object as the place where names are stored. A `def` statement stores a function. An assignment stores a value. A `print` prints. The tutorial: "A module can contain executable statements as well as function definitions. These statements are intended to initialize the module. They are executed only the *first* time the module name is encountered in an import statement" ([Python tutorial, section 6.1, More on Modules](https://docs.python.org/3.13/tutorial/modules.html#more-on-modules)).
4. *Which name appears in my file?* That depends on the form of the statement; Idea 2 lists the three cases.
5. *What would break it?* No finder can locate the module (`ModuleNotFoundError`); a file of the same name earlier in `sys.path` than the one you meant (Idea 4); or a top-level statement of the module that raises, in which case the exception propagates out of your `import` line and the failing module is removed from `sys.modules`. Other modules loaded successfully remain cached.
6. *What is it not saying?* A successful import does not say that the module's functions are correct, or that the module is the one you intended. It says the import found or loaded a module and bound the requested name. A cached module need not run again.

**In Python, line by line.** The snippet writes a module file `metrics.py` into its working folder. The file has three top-level statements: a `print`, a function definition, and an assignment. Then the snippet imports it in each of the three forms and inspects what happened.

<!-- run:035-11 -->
```python
import sys
from pathlib import Path

Path("metrics.py").write_text(
    'print("    [metrics.py: top-level line runs]")\n'
    "\n"
    "def pooled_rate(correct, total):\n"
    "    return correct / total\n"
    "\n"
    'UNIT = "fraction"\n'
)

print("1. before any import:", "metrics" in sys.modules)
import metrics
print("2. after import metrics:", "metrics" in sys.modules)
print("3. metrics.pooled_rate(46, 100) =", metrics.pooled_rate(46, 100))
print("4. metrics.__name__ =", metrics.__name__)

import metrics
print("5. the second import statement has finished")

from metrics import pooled_rate
import metrics as m
print("6. pooled_rate is metrics.pooled_rate:", pooled_rate is metrics.pooled_rate)
print("7. m is metrics:", m is metrics)
print("8. names in this file:", sorted(name for name in globals() if not name.startswith("__")))

try:
    print(UNIT)
except NameError as error:
    print("9. NameError:", error)
print("10. metrics.UNIT =", metrics.UNIT)
```
<!-- out:035-11 -->
```text
1. before any import: False
    [metrics.py: top-level line runs]
2. after import metrics: True
3. metrics.pooled_rate(46, 100) = 0.46
4. metrics.__name__ = metrics
5. the second import statement has finished
6. pooled_rate is metrics.pooled_rate: True
7. m is metrics: True
8. names in this file: ['Path', 'm', 'metrics', 'pooled_rate', 'sys']
9. NameError: name 'UNIT' is not defined
10. metrics.UNIT = fraction
```

1. Lines 1 and 2 import `sys` and `Path`.
2. Lines 4 to 11 write the file `metrics.py`. The text is given as six short strings placed one after another inside the parentheses; Python joins adjacent string literals into one string. The file's first line is a `print`, so that you can see the moment its top level runs.
3. Line 13 asks whether the key `"metrics"` is in `sys.modules`. Output 1 is `False`: the module has not been loaded.
4. Line 14, `import metrics`, finds `metrics.py` in the script's folder, creates the module object and caches it in `sys.modules`. Then it runs the file's top level: the bracketed line appears in the output, the function `pooled_rate` is created, and the name `UNIT` is bound to `"fraction"`, all inside the module object. It binds the name `metrics` in this file to that module object.
5. Line 15: the key is now in `sys.modules`. Output 2 is `True`.
6. Line 16 calls the function through the module name: `46 / 100 = 0.46`.
7. Line 17 prints the module's own `__name__`. For an imported module it is the module's name, `metrics`.
8. Line 19 is a second `import metrics`. Look at the output between items 4 and 5: the bracketed line does not appear again. Python found `"metrics"` in `sys.modules` and reused the loaded module. The file did not run a second time.
9. Line 22, `from metrics import pooled_rate`, binds the name `pooled_rate` in this file to the function object inside the module.
10. Line 23, `import metrics as m`, binds the name `m` to the module object.
11. Line 24 tests identity with `is` (lesson 031): `pooled_rate` and `metrics.pooled_rate` are one object under two names. Output 6 is `True`. Nothing was copied.
12. Line 25: `m` and `metrics` are one module object. Output 7 is `True`.
13. Line 26 lists the names that this file now has. `globals()` returns the dictionary of this file's top-level names. The expression inside `sorted(...)` supplies each name that does not start with two underscores. The list is `['Path', 'm', 'metrics', 'pooled_rate', 'sys']`. The name `UNIT` is not in it.
14. Lines 28 to 31 confirm that: `print(UNIT)` raises `NameError`. Importing a module does not put the module's names into your file.
15. Line 32 reaches the value through the module: `metrics.UNIT` is `fraction`.

**By hand, every step.** Trace the names of the running file and the contents of `sys.modules` through lines 13 to 23. Write two columns: "names in this file" and "is metrics loaded?".

1. Before line 14. Names: `sys`, `Path`. Loaded: no.
2. Line 14, step a: look in `sys.modules` for `"metrics"`. Absent. (Rule: check the cache first.)
3. Line 14, step b: the default built-in and frozen finders have no `metrics`. Search `sys.path`. In this normal script run, `metrics.py` is in the first folder, the script's folder.
4. Line 14, step c: create the module object, set its import attributes and store it in `sys.modules["metrics"]`. Then run the file's top level. Its `print` executes once; its definitions add `pooled_rate` and `UNIT`. If execution raises, remove this failing module from the cache. (Rule: cache before execution.)
5. Line 14, step d: execution succeeded, so bind the name `metrics` here to the cached module object. Names: `sys`, `Path`, `metrics`. Loaded: yes.
6. Line 19: look in `sys.modules`. Present. Bind `metrics` to the same object. Nothing runs. Names unchanged.
7. Line 22: the module is loaded. Look up `pooled_rate` inside it. Bind that name here. Names: `sys`, `Path`, `metrics`, `pooled_rate`.
8. Line 23: the module is loaded. Bind `m` to it. Names: `sys`, `Path`, `metrics`, `pooled_rate`, `m`.
9. Check by a different route: sort the five names alphabetically, capitals first as Python's `sorted` does: `Path`, `m`, `metrics`, `pooled_rate`, `sys`. That is output 8.

#### Idea 2: three forms, three different sets of names

**How to think about it.** After each form, ask "which new name can I now write in this file, and what object does it refer to?" The diagram writes each name on the left and the object it refers to on the right.

```text
statement                          new name in your file      refers to
---------------------------------  -------------------------  ----------------------------------
import metrics                     metrics                    the module object
import metrics as m                m                          the same module object
from metrics import pooled_rate    pooled_rate                the function inside the module

after "import metrics":                  metrics.pooled_rate(46, 100)   works
                                         pooled_rate(46, 100)           NameError
after "from metrics import pooled_rate": pooled_rate(46, 100)           works
                                         metrics.pooled_rate(46, 100)   NameError (unless also imported)
```

The tutorial states the last row: the `from` form "does not introduce the module name from which the imports are taken in the local namespace" ([Python tutorial, section 6.1](https://docs.python.org/3.13/tutorial/modules.html#more-on-modules)). And for `as`: "the name following `as` is bound directly to the imported module."

**Say it aloud.** When you read code, say where a name comes from: "`m.sqrt`: m is the math module under an alias, so this is math's square root." When a bare name such as `sqrt(9)` appears, look at the top of the file for a `from ... import sqrt` line to learn which module supplied it.

#### Idea 3: `__name__` and the main guard

**Say it aloud.** Read `if __name__ == "__main__":` as "if dunder name equals the string dunder main". "Dunder" is the usual spoken short form of "double underscore". By meaning: "if this file is the program that was started, and is not being imported by another file, then do the following."

**How to think about it.** Every module has a name `__name__` that Python sets before the file's first line runs. Its value depends on how the file was started, and on nothing else. The documentation: "When a Python module or package is imported, `__name__` is set to the module's name", and "if the module is executed in the top-level code environment, its `__name__` is set to the string `'__main__'`" ([`__main__` documentation](https://docs.python.org/3.13/library/__main__.html)). Ask two questions of any file: what are its definitions (safe to import), and what is its action (must run only on purpose)? The guard separates them.

**In Python, line by line.** The snippet writes a file that has a helper function, a `main` function that stands for a long training run, a line that prints the value of `__name__`, and a guarded call. It then uses the file in both ways. `runpy.run_path(name, run_name="__main__")` sets the file's `__name__` to `"__main__"`, so its guard runs as under `python name`. It still runs inside this process, with this process's imports, rather than starting a new interpreter.

<!-- run:035-12 -->
```python
import runpy
from pathlib import Path

Path("train_tool.py").write_text(
    "def steps_needed(records, size):\n"
    "    return (records + size - 1) // size\n"
    "\n"
    "def main():\n"
    '    print("    main() started: this would launch a long run")\n'
    "\n"
    'print("    train_tool.py sees __name__ =", repr(__name__))\n'
    'if __name__ == "__main__":\n'
    "    main()\n"
)

print("A. import the file as a module:")
import train_tool
print("   helper is usable:", train_tool.steps_needed(9, 4))

print("B. run the same file as a program:")
runpy.run_path("train_tool.py", run_name="__main__")

Path("no_guard.py").write_text(
    "def helper():\n"
    "    return 1\n"
    "\n"
    'print("    no_guard.py: a long run starts, although only helper was wanted")\n'
)
print("C. import a file that has no guard:")
import no_guard
```
<!-- out:035-12 -->
```text
A. import the file as a module:
    train_tool.py sees __name__ = 'train_tool'
   helper is usable: 3
B. run the same file as a program:
    train_tool.py sees __name__ = '__main__'
    main() started: this would launch a long run
C. import a file that has no guard:
    no_guard.py: a long run starts, although only helper was wanted
```

1. Lines 4 to 14 write `train_tool.py`.
2. Line 17 imports it. The file's top level runs: the two `def` statements create functions; the `print` shows that `__name__` is `'train_tool'`; the `if` compares `'train_tool'` with `'__main__'`, which is false, so `main()` is not called. Under A, the output has no "main() started" line.
3. Line 18 uses the helper: `(9 + 4 - 1) // 4 = 12 // 4 = 3`.
4. Line 21 runs the same file as a program. Its top level runs again, this time with `__name__` equal to `'__main__'`. The comparison is true, and `main()` runs. Under B, the output shows both lines.
5. Lines 23 to 28 write `no_guard.py`, which performs its action at the top level with no guard.
6. Line 30 imports it. The action runs. A person who wanted only `helper` has started the long run.

**By hand, every step.** Evaluate the guard for the two cases.

1. Case A, imported. `__name__` is `"train_tool"`. Compare `"train_tool" == "__main__"`. The strings differ at the first character. False. The indented call is skipped.
2. Case B, run as the program. `__name__` is `"__main__"`. Compare `"__main__" == "__main__"`. Equal. True. The indented call runs.
3. Check by a different route: the line the file prints about itself. Under A it shows `'train_tool'`; under B it shows `'__main__'`.

#### Idea 4: a local file can replace a standard module without any error

**Common mistake.** Saving your own work as `statistics.py`, `math.py`, `json.py`, `random.py` or `unittest.py` in the folder you run from. In a normal script run, if `statistics` is not already cached and no earlier finder supplies it, the script's folder comes first in `sys.path`, so `import statistics` finds your file. The tutorial warns: "The directory containing the script being run is placed at the beginning of the search path, ahead of the standard library path. This means that scripts in that directory will be loaded instead of modules of the same name in the library directory. This is an error unless the replacement is intended" ([Python tutorial, section 6.1.2, The Module Search Path](https://docs.python.org/3.13/tutorial/modules.html#the-module-search-path)). The import itself succeeds. The damage appears later. The snippet shows it with its real output. `Path(name).unlink()` deletes a file. `del sys.modules["statistics"]` removes the loaded module from the cache, so that the next import searches again.

<!-- run:035-13 -->
```python
import os
import sys
from pathlib import Path

# A file in the working folder with the name of a standard-library module.
Path("statistics.py").write_text("def mean(values):\n    return 'from the local file'\n")

import statistics
folder = os.path.dirname(statistics.__file__) + os.sep
print("1. statistics.mean([1, 2, 3]) =", statistics.mean([1, 2, 3]))
print("2. loaded from:", statistics.__file__.replace(folder, ""))
try:
    statistics.median([1, 2, 3])
except AttributeError as error:
    print("3. AttributeError:", str(error).replace(folder, ""))

# The repair: remove (in practice: rename) the local file and import again.
Path("statistics.py").unlink()
del sys.modules["statistics"]
import statistics
print("4. statistics.mean([1, 2, 3]) =", statistics.mean([1, 2, 3]))
print("5. statistics.median([1, 2, 3]) =", statistics.median([1, 2, 3]))
print("6. loaded from a file named:", os.path.basename(statistics.__file__))

try:
    import metrics_that_does_not_exist
except ModuleNotFoundError as error:
    print("7. ModuleNotFoundError:", error)
```
<!-- out:035-13 -->
```text
1. statistics.mean([1, 2, 3]) = from the local file
2. loaded from: statistics.py
3. AttributeError: module 'statistics' has no attribute 'median' (consider renaming 'statistics.py' since it has the same name as the standard library module named 'statistics' and prevents importing that standard library module)
4. statistics.mean([1, 2, 3]) = 2
5. statistics.median([1, 2, 3]) = 2
6. loaded from a file named: statistics.py
7. ModuleNotFoundError: No module named 'metrics_that_does_not_exist'
```

1. Line 6 writes a local `statistics.py` that defines only `mean`, and a wrong one.
2. Line 8 imports `statistics`. No error. Python found the local file first.
3. Line 10 calls `statistics.mean([1, 2, 3])`. Output 1 is the text `from the local file`, not the number 2. A wrong value, and no exception: a logic error created by a file name.
4. Line 11 prints which file the module came from, with the folder removed. Output 2 shows only `statistics.py`, the same basename as output 6; it cannot distinguish the folders. Outputs 1 and 3 show the local module's behaviour. On your machine, print `statistics.__file__` without removing the folder to see the actual location.
5. Lines 12 to 15 call `statistics.median`. The local file has no `median`, so Python raises `AttributeError`. Output 3 is the message, with the folder removed. In the Python 3.13 used here the message carries a hint: it names the local file and says that it has the same name as a standard-library module.
6. Lines 18 and 19 are the repair as a program can perform it: delete the local file and clear the cache entry. On your own machine the repair is to rename your file and start Python again.
7. Lines 20 to 23 import again. Outputs 4 and 5 are the standard library's answers, `2` and `2`. Output 6 shows that the standard module's file is also named `statistics.py`; it lives in Python's own library folder.
8. Lines 25 to 28 show the other import failure: a name that no folder has. The exception is `ModuleNotFoundError`, a kind of `ImportError`.

How to notice shadowing: a standard function "returns nonsense" or "does not exist"; the traceback shows a path inside your own project where you expected a path inside Python's library; `print(module.__file__)` settles it.

**Why a researcher cares.** Research code is imported far more often than it is run. A test file imports the model file to check it: [`code/test_transformer.py`](../../../code/test_transformer.py) begins with `from transformer import (...)` on line 15. That import runs every top-level statement of [`code/transformer.py`](../../../code/transformer.py). The file's demonstration, which builds a full-size model and prints its parameter count, sits under `if __name__ == "__main__":` on line 417, so the tests do not pay for it. The training script [`code/train_gpu.py`](../../../code/train_gpu.py) ends the same way (lines 226 and 227). A training script without a guard starts a GPU job whenever a notebook imports one helper from it. Shadowing has a research form too: a file named `tokenizers.py` or `datasets.py` in the project folder replaces the installed library of that name, and the failure appears as a confusing `AttributeError` far from the cause. The tracing primer walks the same guard with a trace table in [section T.20](../../../tutorial/00_primer_python_tracing.md).

## Tests need an independent reason to expect their answer

A **test case** supplies inputs, performs an operation, and checks a specified relationship. A **fixture** is the controlled state or data used by that case. An **oracle** is the source of the expected result: a hand calculation, an independently implemented method, a conservation property, or a documented rejection rule. Copying the implementation's formula into a test often repeats the same mistake.

For a required-batches function, useful examples include no records, one record, an exact multiple, and one beyond a multiple. A domain test expects rejection for zero batch size or a negative count. A property test can check that the returned capacity covers the records and that one fewer batch does not. These checks ask different questions. Do not add numerous versions of the same easy input and mistake volume for coverage.

Python's `assert condition` raises AssertionError when enabled and the condition is false, but assert statements may be removed when Python runs with optimization enabled. They are inappropriate as the only validation of external data. Use explicit checks and raised exceptions for required validation. The unittest framework provides dedicated assertion methods to record test outcomes.

### Step by step: where the expected answer comes from

This part slows down four things from the section above: what an oracle is and why it must be independent; the hand calculations that serve as oracles for the batching function; the proof that the formula `(records + size - 1) // size` is correct for every allowed input; and what happens to `assert` statements under optimization.

#### Idea 1: a test is a comparison, and the comparison needs two independent sides

**Say it aloud.** Say a test as one sentence with four parts: "Given 9 records and batch size 4 (the fixture), when I call `batches` (the operation), I expect 3 (the expected result), because two batches hold only 8 records and a third is needed for the ninth (the oracle)." The last clause is the part people leave out. If you cannot finish the sentence "I expect this *because* …" without quoting the code under test, the test has no oracle.

**How to think about it.** Ask these questions in order for every test you write or read.

1. *What is being compared with what?* An actual value, produced by the code under test, with an expected value.
2. *Where did the expected value come from?* Acceptable sources: a calculation by hand; a different method that reaches the same quantity by another route; a property that the contract promises for every input; a documented rejection rule. Not acceptable: the same formula typed a second time.
3. *What wrong implementation would this test fail?* Name one. If you cannot name any, the test checks nothing.
4. *Which inputs are boundaries?* A **boundary** is an input at which the behaviour changes. For batching: zero records; an exact multiple of the batch size; one more than a multiple; the first invalid size (zero).
5. *What is it not saying?* A passing test says that these inputs gave these outputs. It does not say that other inputs do.

**By hand, every step.** Produce the oracle values for batch size 4. The contract from lesson 034: the result is the smallest nonnegative whole number `b` such that `b * 4 >= records`. Use the contract, not the formula.

1. `records = 0`. Try `b = 0`: `0 * 4 = 0`, and `0 >= 0` is true. No smaller nonnegative whole number exists. Expected: 0.
2. `records = 1`. Try `b = 0`: `0 >= 1` is false. Try `b = 1`: `4 >= 1` is true. Expected: 1.
3. `records = 4`. Try `b = 0`: `0 >= 4` is false. Try `b = 1`: `4 >= 4` is true. Expected: 1.
4. `records = 8`. Try `b = 1`: `4 >= 8` is false. Try `b = 2`: `8 >= 8` is true. Expected: 2.
5. `records = 9`. Try `b = 2`: `8 >= 9` is false. Try `b = 3`: `12 >= 9` is true. Expected: 3.
6. Check by a different route: count by filling. Nine records into boxes of four: box one takes records 1 to 4, box two takes 5 to 8, box three takes record 9. Three boxes. Agrees with step 5.

These five expected values were found without the expression `(records + size - 1) // size`. That is what makes them an oracle for it.

**In Python, line by line.** The snippet tests two implementations against the hand-made table: the lesson's `batches`, and a wrong one that uses floor division alone. Then it shows a test with no independent oracle passing on the wrong implementation, and a property test catching it. Two pieces of syntax are new. `A if condition else B` is one expression whose value is `A` when the condition is true and `B` otherwise. `[r for r in range(1, 20) if not ...]` builds a list of the values of `r` for which the condition after `if` holds (a list comprehension, lesson 032).

<!-- run:035-14 -->
```python
def batches(records, size):
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return (records + size - 1) // size

def batches_floor(records, size):          # a wrong implementation: floor division alone
    return records // size

# Oracle 1: expected answers worked out by hand, before running any code.
by_hand = [(0, 4, 0), (1, 4, 1), (4, 4, 1), (8, 4, 2), (9, 4, 3)]

print("records size expected | correct  floor")
for records, size, expected in by_hand:
    got = batches(records, size)
    got_floor = batches_floor(records, size)
    print(str(records).rjust(7), str(size).rjust(4), str(expected).rjust(8), "|",
          ("pass" if got == expected else "FAIL").rjust(7),
          ("pass" if got_floor == expected else "FAIL").rjust(6))

# A test that copies the implementation's own formula as its "expected" value.
copied_passes = 0
for records in range(0, 20):
    if batches_floor(records, 4) == records // 4:
        copied_passes = copied_passes + 1
print("copied-formula test on the floor version:", copied_passes, "of 20 cases pass")

# Oracle 2: a property that comes from the contract, not from any formula.
def covers_minimally(count, records, size):
    return count * size >= records and (count - 1) * size < records

failures = [r for r in range(1, 20) if not covers_minimally(batches_floor(r, 4), r, 4)]
print("property test on the floor version fails for records =", failures)
failures = [r for r in range(1, 20) if not covers_minimally(batches(r, 4), r, 4)]
print("property test on the correct version fails for records =", failures)
```
<!-- out:035-14 -->
```text
records size expected | correct  floor
      0    4        0 |    pass   pass
      1    4        1 |    pass   FAIL
      4    4        1 |    pass   pass
      8    4        2 |    pass   pass
      9    4        3 |    pass   FAIL
copied-formula test on the floor version: 20 of 20 cases pass
property test on the floor version fails for records = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
property test on the correct version fails for records = []
```

1. Lines 1 to 6 define the lesson's `batches`.
2. Lines 8 and 9 define `batches_floor`, the wrong implementation. `9 // 4` is 2: floor division counts complete batches and drops the remainder.
3. Line 12 stores the oracle table as tuples `(records, size, expected)`. These are the five values of the hand calculation above.
4. Lines 15 to 20 loop over the table. The three names after `for` receive the three parts of each tuple. Lines 16 and 17 call both implementations. Lines 18 to 20 print one row: the inputs, the expected value, then `pass` or `FAIL` for each implementation.
5. Read the table in the output. The correct version passes all five rows. The floor version passes rows 0, 4 and 8, which are exact multiples of 4, and fails rows 1 and 9. A suite that contained only exact multiples would pass the wrong implementation.
6. Lines 23 to 27 are the test without an oracle. Its "expected" value is `records // 4`: the implementation's own formula, typed again. Twenty of twenty cases pass. The count is large and the information is zero, because both sides of the comparison make the same mistake.
7. Lines 30 and 31 define the contract as a property: `count` batches cover the records (`count * size >= records`), and one batch fewer does not (`(count - 1) * size < records`).
8. Line 33 collects every record count from 1 to 19 for which the floor version violates the property. Line 34 prints them: fifteen values, every count that is not a multiple of 4.
9. Lines 35 and 36 do the same for the correct version. The list is empty.

**Common mistake.** Writing the expected value by running the code and pasting what it printed, or by retyping its formula. The middle of the snippet above is that mistake with its real output: "20 of 20 cases pass" for an implementation that is wrong for fifteen of the nineteen positive inputs below 20. How to notice: ask the question from the list, "what wrong implementation would this test fail?" For the copied-formula test the answer is "none that makes the same error". The repair is an oracle with a different origin: the hand table (lines 12 to 20) or the contract property (lines 30 to 36).

**Picture.** Look first at the dashed vertical line at 9 records. The horizontal axis is the number of records; the vertical axis is a number of batches. The round markers are the values of the correct formula. The crosses are the values of floor division. At 9 the round marker is at 3 and the cross is at 2: floor division leaves the ninth record without a batch. Now look along the whole axis. Circle and cross sit on the same point only at 0, 4, 8 and 12, the exact multiples of 4. Everywhere else the circle is one above the cross. The dotted line is `records / 4`, which is usually not a whole number; the circles are the whole numbers at or above it and the crosses are the whole numbers at or below it. Conclude: a test at an exact multiple cannot tell the two formulas apart, and a test at "one beyond a multiple" can.

![Batches against records for batch size 4: round markers for the ceiling formula and crosses for floor division coincide only at multiples of 4; at 9 records they give 3 and 2](../../figures/035_ceiling_staircase.png)

#### Idea 2: why the formula is right for every allowed input (the proof, slowed down)

A table of five cases supports five cases. The claim in lesson 034 is about every nonnegative whole number of records and every positive whole batch size. That needs an argument.

**Say it aloud.** Read `(records + size - 1) // size` as "records plus size minus one, floor-divided by size". By meaning: "add almost one whole batch, then count complete batches."

**How to think about it.** What is to be shown: for whole numbers `r >= 0` and `s >= 1`, the value `(r + s - 1) // s` equals the smallest whole number `b` with `b * s >= r`. What may be assumed: division with remainder (lesson 002), which says that `r` can be written in exactly one way as `r = q * s + t` with whole numbers `q >= 0` and `0 <= t <= s - 1`; and the meaning of `//` for nonnegative whole numbers: `n // s` is the `q` in that way of writing `n`.

**By hand, every step.** First with numbers, then with symbols.

With `r = 9`, `s = 4`:

1. Write 9 with remainder: `9 = 2 * 4 + 1`. So `q = 2`, `t = 1`. (Division with remainder.)
2. The smallest `b`: two batches hold `2 * 4 = 8 < 9`; three hold `12 >= 9`. So `b = 3 = q + 1`.
3. The formula: `9 + 4 - 1 = 12`. Write 12 with remainder: `12 = 3 * 4 + 0`. So `12 // 4 = 3`. Equal to `b`.

With `r = 8`, `s = 4`:

1. `8 = 2 * 4 + 0`. So `q = 2`, `t = 0`.
2. The smallest `b`: one batch holds `4 < 8`; two hold `8 >= 8`. So `b = 2 = q`.
3. The formula: `8 + 4 - 1 = 11`. `11 = 2 * 4 + 3`. So `11 // 4 = 2`. Equal to `b`.

With symbols:

1. Write `r = q * s + t` with `0 <= t <= s - 1`. (Division with remainder; uses `s >= 1`.)
2. Case `t = 0`. Then `r = q * s`. `q` batches hold exactly `r`. With `q - 1` batches the capacity is `q * s - s`, which is less than `r` because `s >= 1`. So the smallest `b` is `q`.
3. Case `t = 0`, the formula. `r + s - 1 = q * s + (s - 1)`. The number `s - 1` is between 0 and `s - 1`, so this is already the with-remainder form, with quotient `q`. So `(r + s - 1) // s = q`. Equal to `b`.
4. Case `1 <= t <= s - 1`. `q` batches hold `q * s`, which is less than `r = q * s + t` because `t >= 1`. `q + 1` batches hold `q * s + s`, which is at least `q * s + t` because `t <= s - 1 < s`. So the smallest `b` is `q + 1`.
5. Case `1 <= t <= s - 1`, the formula. `r + s - 1 = q * s + t + s - 1 = (q + 1) * s + (t - 1)`. (Group one `s` with `q * s`.) Since `1 <= t <= s - 1`, the number `t - 1` is between 0 and `s - 2`, which is a legal remainder. So the quotient is `q + 1`, and `(r + s - 1) // s = q + 1`. Equal to `b`.
6. The two cases cover every possible `t`. The claim holds for every allowed `r` and `s`.
7. Where each hypothesis was used: `s >= 1` in step 1 (division by `s` needs `s` nonzero and the remainder range needs it positive) and in step 2; whole numbers throughout (the remainder form does not exist for fractions); `r >= 0` so that `q >= 0`.
8. What fails without a hypothesis: `s = 0` gives `ZeroDivisionError`; and a float input gives a float result, for example `(9.5 + 4 - 1) // 4` is `3.0`, a float, where a count must be a whole number. The function's `type(...) is not int` checks exist to keep the inputs inside the region where the proof applies.
9. Check by a different route: the property test in the snippet above confirmed `b * 4 >= r` and `(b - 1) * 4 < r` for `r` from 1 to 19. The proof covers all inputs; the run is a check that the proof and the code agree where they can be compared.

#### Idea 3: `assert` is a debugging aid, not validation

**Say it aloud.** Read `assert len(values) > 0, "no measurements"` as "assert that the length of values is greater than zero, with the message no measurements". By meaning: "while debugging, stop here if this is false." Do not say "this guarantees values is nonempty". It guarantees that only when assertions are switched on.

**How to think about it.** The language reference defines `assert expression1, expression2` as equivalent to `if __debug__: if not expression1: raise AssertionError(expression2)`, and adds: "The current code generator emits no code for an `assert` statement when optimization is requested at compile time" ([language reference, section 7.3, The assert statement](https://docs.python.org/3.13/reference/simple_stmts.html#the-assert-statement)). The command-line option `-O` requests that: "Remove assert statements and any code conditional on the value of `__debug__`" ([command line documentation, option -O](https://docs.python.org/3.13/using/cmdline.html#cmdoption-O)). So ask of each check: must it hold for the program to be correct on data from outside? Then it is validation, and it must be an `if` with a `raise`. Is it a statement about my own code that I believe always holds? Then `assert` is suitable.

**In Python, line by line.** The snippet compiles one small function twice: once at optimization level 0 and once at level 1. `compile(text, name, "exec", optimize=level)` turns program text into code at the stated level; the documentation of `compile` lists the levels as "0 (no optimization; `__debug__` is true), 1 (asserts are removed, `__debug__` is false)" ([built-in functions, compile](https://docs.python.org/3.13/library/functions.html#compile)). `exec(code, namespace)` runs that code and stores the names it defines in the dictionary `namespace`. This reproduces inside one process what `python` and `python -O` do to a file.

<!-- run:035-15 -->
```python
source = (
    "def mean_seconds(values):\n"
    "    assert len(values) > 0, 'no measurements'\n"
    "    return sum(values) / len(values)\n"
)

for level in (0, 1):
    namespace = {}
    exec(compile(source, "checks.py", "exec", optimize=level), namespace)
    mean_seconds = namespace["mean_seconds"]
    try:
        result = mean_seconds([])
    except AssertionError as error:
        print("optimize =", level, "-> AssertionError:", error)
    except ZeroDivisionError as error:
        print("optimize =", level, "-> the assert was removed; ZeroDivisionError:", error)

def mean_seconds_checked(values):
    if len(values) == 0:
        raise ValueError("no measurements")
    return sum(values) / len(values)

try:
    mean_seconds_checked([])
except ValueError as error:
    print("explicit check -> ValueError:", error)
print(mean_seconds_checked([1.5, 2.5]))
```
<!-- out:035-15 -->
```text
optimize = 0 -> AssertionError: no measurements
optimize = 1 -> the assert was removed; ZeroDivisionError: division by zero
explicit check -> ValueError: no measurements
2.0
```

1. Lines 1 to 5 hold the source text of a function `mean_seconds` whose only protection against an empty list is an `assert`.
2. Line 7 loops over the two optimization levels.
3. Lines 8 and 9 compile the text at that level and run it, which defines the function inside `namespace`. Line 10 takes the function out of the dictionary.
4. Line 12 calls it with an empty list.
5. At level 0 the `assert` is present. `len([]) > 0` is false, so `AssertionError` is raised with the message. Lines 13 and 14 print the first output line.
6. At level 1 the `assert` line produces no code. Execution goes straight to `sum(values) / len(values)`, which is `0 / 0`. Lines 15 and 16 print the second output line: `ZeroDivisionError`. The check that the author relied on was not there.
7. Lines 18 to 21 define the repair: an explicit `if` and `raise ValueError`. These are ordinary statements, and no optimization level removes them.
8. Lines 23 to 26 show the rejection. Line 27 shows an ordinary call: `(1.5 + 2.5) / 2 = 2.0`.

With an empty list the failure was at least visible as a different exception. Consider a check such as `assert 0 <= rate <= 1`. With the assert removed, an out-of-range rate would raise nothing and flow into the results.

**Why a researcher cares.** A reported number is trusted because of the tests behind it, so the origin of each expected value matters. The repository's tests use independent oracles in the sense of this section. `test_mlp_backward_matches_finite_differences` in [`code/test_00_foundations.py`](../../../code/test_00_foundations.py) (lines 65 to 68) compares the hand-derived gradient with a finite-difference slope: two routes to one quantity. `test_two_linear_layers_equal_one` in the same file (line 59) tests a property that linear algebra promises for every input. When this idea is misunderstood, the usual result is a "regression test" whose expected values were pasted from the first run of the code. It protects against change, and it certifies whatever bug was present on the day it was written.

## A small unittest suite

`unittest` is Python's standard test framework. A **class** defines a kind of object with methods. The particular pattern `class BatchTests(unittest.TestCase):` creates a test class using TestCase's testing behavior. Each method beginning `test_` describes one test. Its first parameter, self, refers to the test instance, allowing calls such as `self.assertEqual(actual, expected)`. Full object-oriented design is outside this lesson; these conventions are sufficient for this suite.

`assertRaises` can be used as a **context manager** with `with`: it monitors the indented operation, succeeds only when the specified exception is raised, and reports a test failure if no such exception occurs. Other context managers will open and close files in lesson 036. The [unittest reference](https://docs.python.org/3.14/library/unittest.html#unittest.TestCase.assertRaises) documents this exception-checking interface.

```python
import unittest

def batches(records, size):
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return (records + size - 1) // size

class BatchTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(batches(0, 4), 0)
        self.assertEqual(batches(8, 4), 2)
        self.assertEqual(batches(9, 4), 3)

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            batches(3, 0)

    def test_minimal_cover(self):
        for records in range(1, 20):
            count = batches(records, 4)
            self.assertGreaterEqual(count * 4, records)
            self.assertLess((count - 1) * 4, records)

suite = unittest.defaultTestLoader.loadTestsFromTestCase(BatchTests)
result = unittest.TestResult()
suite.run(result)
print(result.testsRun)
print(len(result.failures), len(result.errors))
print(result.wasSuccessful())
```

Expect `3`, `0 0`, and `True`. The loader collects the test methods into a **suite**. TestResult records execution without printing variable timing information. A **failure** is an unmet test assertion; an **error** is another unexpected exception during the test. `testsRun` counts methods, not the number of individual assertions or loop iterations. The zero-error result must be interpreted together with the expected count: an empty suite can report success while checking nothing.

For a normal standalone test file, `unittest.main()` under the main guard provides a command-line runner and an exit status indicating failure. The explicit result object above is chosen to make this lesson's output deterministic; merely printing False from a custom harness would not automatically make its process exit unsuccessfully. Build verification must inspect the result or fail explicitly.

### Step by step: the unittest suite, read one line at a time, and how to read a failing run

**A correction to the text above.** "The specified exception" includes subclasses: `assertRaises(ValueError)` accepts `ValueError` and kinds of it, such as `UnicodeError`. Also, a failure need not originate in a test assertion method. With the default `TestCase`, an escaping `AssertionError` or subclass is a failure even if the code under test raised it directly. Other unexpected exceptions such as `TypeError` are errors. The classification uses the exception type; the [unittest reference](https://docs.python.org/3.13/library/unittest.html#unittest.TestCase.failureException) names `AssertionError` as the default `failureException`.

This part slows down five things from the section above: the class syntax that a test case uses; what each assertion method compares; what `with self.assertRaises(...)` does at its start and at its end; what the loader, the suite and the result object each hold; and how to read the report of a run in which one test fails and one test raises an unexpected exception.

#### Idea 1: the class syntax, as far as a test needs it

**Say it aloud.** Read `class BatchTests(unittest.TestCase):` as "class BatchTests, which is a kind of unittest dot TestCase". By meaning: "define a new kind of object called BatchTests that has everything a TestCase has, plus the methods written below." Read `def test_boundaries(self):` as "define the method test boundaries, taking self". Read `self.assertEqual(batches(8, 4), 2)` as "self dot assert equal: batches of eight and four, and two". By meaning: "this test fails unless `batches(8, 4)` equals 2."

**How to think about it.** Ask these questions in order.

1. *What kind of object is `BatchTests`?* A class: a description of a kind of object. Writing the class creates no test object and runs no test.
2. *What is a method?* A function defined inside a class. It is called through an object of that class.
3. *What is `self`?* The object on which the method was called. When the framework runs one test, it creates one `BatchTests` object and calls one method on it. Inside the method, `self` is that object. `self.assertEqual` means "the `assertEqual` method that this object received from `TestCase`".
4. *Who calls the test methods?* Not your code. The framework finds them by name and calls them. The documentation: "The three individual tests are defined with methods whose names start with the letters `test`. This naming convention informs the test runner about which methods represent tests" ([unittest documentation, Basic example](https://docs.python.org/3.13/library/unittest.html#basic-example)).
5. *What would break it?* A method name that does not start with `test`: the framework never calls it (Idea 4 shows the consequence). A class that does not name `unittest.TestCase` in the parentheses: it has no assertion methods.
6. *What is it not saying?* The class says nothing about the order of the tests, and one test must not depend on another having run first.

The documentation defines the four words of the lesson. A test case "is the individual unit of testing. It checks for a specific response to a particular set of inputs." A test fixture "represents the preparation needed to perform one or more tests, and any associated cleanup actions." A test suite "is a collection of test cases, test suites, or both." A test runner "is a component which orchestrates the execution of tests and provides the outcome to the user" ([unittest documentation, introduction](https://docs.python.org/3.13/library/unittest.html)).

**In Python, line by line.** This is the lesson's suite, with four added lines that show what the loader found and what the suite contains.

<!-- run:035-16 -->
```python
import unittest

def batches(records, size):
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return (records + size - 1) // size

class BatchTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(batches(0, 4), 0)
        self.assertEqual(batches(8, 4), 2)
        self.assertEqual(batches(9, 4), 3)

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            batches(3, 0)

    def test_minimal_cover(self):
        for records in range(1, 20):
            count = batches(records, 4)
            self.assertGreaterEqual(count * 4, records)
            self.assertLess((count - 1) * 4, records)

loader = unittest.defaultTestLoader
print("methods the loader found:", loader.getTestCaseNames(BatchTests))
suite = loader.loadTestsFromTestCase(BatchTests)
print("tests in the suite:", suite.countTestCases())
for test in suite:
    print("  one test object per method:", test.id().split(".")[-1], "| is a BatchTests:", type(test) is BatchTests)

result = unittest.TestResult()
suite.run(result)
print("testsRun:", result.testsRun)
print("failures:", len(result.failures), "errors:", len(result.errors))
print("wasSuccessful:", result.wasSuccessful())
```
<!-- out:035-16 -->
```text
methods the loader found: ['test_boundaries', 'test_invalid_size', 'test_minimal_cover']
tests in the suite: 3
  one test object per method: test_boundaries | is a BatchTests: True
  one test object per method: test_invalid_size | is a BatchTests: True
  one test object per method: test_minimal_cover | is a BatchTests: True
testsRun: 3
failures: 0 errors: 0
wasSuccessful: True
```

1. Line 1 imports the framework. Lines 3 to 8 define the function under test.
2. Line 10 opens the class. Lines 11 to 24, indented under it, define three methods.
3. Line 26 binds `loader` to the framework's ready-made loader object.
4. Line 27 asks the loader which method names in `BatchTests` it treats as tests. It prints the three names that start with `test`, in alphabetical order.
5. Line 28 builds the suite. For each of the three names the loader creates one `BatchTests` object that is set up to run that one method.
6. Line 29 prints the number of tests in the suite: 3.
7. Lines 30 and 31 loop over the suite. Each item is a `BatchTests` object. `test.id()` is its full name, such as `__main__.BatchTests.test_boundaries`; `.split(".")[-1]` keeps the part after the last dot. The output shows three objects, one per method.
8. Line 33 creates an empty result object. It will record what happens.
9. Line 34 runs the suite. For each test object the framework calls its test method. An assertion method that finds a mismatch raises `AssertionError`. With the default `TestCase`, that type and its subclasses are recorded as a **failure**, even when raised directly by the code under test. Other unexpected exceptions such as `TypeError` are recorded as an **error**; an explicit test skip has its own outcome. Nothing is printed by this line.
10. Lines 35 to 37 print the record: 3 tests run, 0 failures, 0 errors, successful.

**By hand, every step.** Run the three test methods on paper and count the comparisons.

`test_boundaries`:

1. `batches(0, 4)`: both checks pass (0 is an `int` and not negative; 4 is an `int` and positive). `(0 + 4 - 1) // 4 = 3 // 4 = 0`. Compare with 0: equal. Assertion 1 holds.
2. `batches(8, 4)`: `(8 + 3) // 4 = 11 // 4 = 2`. Compare with 2: equal. Assertion 2 holds.
3. `batches(9, 4)`: `(9 + 3) // 4 = 12 // 4 = 3`. Compare with 3: equal. Assertion 3 holds.

`test_invalid_size`:

4. Enter the `with` block. Call `batches(3, 0)`. First check: `3` is an `int` and `3 < 0` is false, so no raise. Second check: `0` is an `int`, and `0 <= 0` is true, so `raise ValueError("invalid batch size")`.
5. The exception leaves the `with` block. `assertRaises(ValueError)` accepts `ValueError` or any subclass of it. This exception matches, so it is absorbed and the test continues. Assertion 4 holds.

`test_minimal_cover`, for one value, `records = 5`:

6. `count = batches(5, 4) = (5 + 3) // 4 = 8 // 4 = 2`.
7. `assertGreaterEqual(count * 4, records)`: is `8 >= 5`? Yes. Holds.
8. `assertLess((count - 1) * 4, records)`: is `4 < 5`? Yes. Holds.
9. The loop does steps 6 to 8 for each of the 19 values from 1 to 19. That is `19 * 2 = 38` assertions.
10. Total assertions executed: `3 + 1 + 38 = 42`. Total tests: 3. Check by a different route: the output says `testsRun: 3`. The counter counts test methods, as the lesson says, and not the 42 comparisons.

#### Idea 2: what `with self.assertRaises(ValueError):` does at its two ends

A **context manager** is an object that does something when a `with` block is entered and something when the block is left, by any route. Lesson 036 uses one to close files.

**Say it aloud.** Read `with self.assertRaises(ValueError):` as "with self dot assert raises value error". By meaning: "the enclosed operation must raise ValueError or a subclass of ValueError for this check to pass." This also qualifies the shorter reading in "Speaking the language" below.

**How to think about it.** Separate two decisions: does the raised exception match `assertRaises`, and how does the framework classify anything that escapes? For the ordinary exceptions in these examples, there are three routes:

1. The block raises the named type or a subclass: the context manager absorbs the exception. This check passes, and the test continues after the block. A later check can still fail.
2. The block raises a type that does not match: the context manager lets it through. If it leaves the test method, the default `TestCase` classifies it by type. An escaping `AssertionError` is a **failure**; an escaping `TypeError` is an **error**.
3. The block finishes without raising: the context manager itself reports a failed assertion. The framework records a **failure**.

For example, `UnicodeError` is a subclass of `ValueError`, so raising it inside `assertRaises(ValueError)` passes this check. If the contract requires the exact class, use `with self.assertRaises(ValueError) as caught:` and, after its block, `self.assertIs(type(caught.exception), ValueError)`. The name `caught` holds the context manager; `caught.exception` holds the matched exception. The extra check rejects `UnicodeError`. See the [assertRaises reference](https://docs.python.org/3.13/library/unittest.html#unittest.TestCase.assertRaises) for capturing the exception.

Ask of each rejection test: which line inside the block do I expect to raise? Keep the block to that one line. If the block holds five lines and the first one raises `ValueError` for an unrelated reason, the test passes without ever reaching the line you meant to test.

#### Idea 3: reading a run that has a failure and an error

**In Python, line by line.** The snippet writes two files into its folder, as a real project would have them: `batching.py`, with a wrong implementation, and `test_batching.py`, with three tests. It finds the tests with the loader's `discover` method, runs them with the text runner, and prints the runner's report. Two details keep the output the same on every machine: the folder part of each path is removed, and the elapsed time is replaced by `<time>`. `io.StringIO()` is an in-memory text stream; the runner writes its report there so that the snippet can edit it before printing. `os.getcwd()` returns the current working folder as text; the snippet removes that folder prefix from the report. `re.sub(pattern, replacement, text)` replaces every non-overlapping match of the pattern. In `r"in \d+\.\d+s"`, the `r` prefix preserves backslashes for the pattern reader. `\d` matches a decimal digit, `+` repeats the preceding item one or more times, and `\.` matches a literal point. Say the whole pattern as "in, a space, one or more digits, a point, one or more digits, s".

<!-- run:035-17 -->
```python
import io
import os
import re
import unittest
from pathlib import Path

Path("batching.py").write_text(
    "def batches(records, size):\n"
    "    if size <= 0:\n"
    "        raise ValueError('invalid batch size')\n"
    "    return records // size\n"
)
Path("test_batching.py").write_text(
    "import unittest\n"
    "from batching import batches\n"
    "\n"
    "class BatchTests(unittest.TestCase):\n"
    "    def test_exact_multiple(self):\n"
    "        self.assertEqual(batches(8, 4), 2)\n"
    "\n"
    "    def test_one_beyond_multiple(self):\n"
    "        self.assertEqual(batches(9, 4), 3)\n"
    "\n"
    "    def test_text_size_rejected(self):\n"
    "        with self.assertRaises(ValueError):\n"
    "            batches(8, 'four')\n"
)

suite = unittest.defaultTestLoader.discover(".", pattern="test_*.py")
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)

report = stream.getvalue()
report = report.replace(os.getcwd() + os.sep, "")
report = re.sub(r"in \d+\.\d+s", "in <time>s", report)
print(report.rstrip("\n"))
print("=" * 30)
print("testsRun:", result.testsRun, "failures:", len(result.failures), "errors:", len(result.errors))
print("wasSuccessful:", result.wasSuccessful())
print("exit status a runner should give:", 0 if result.wasSuccessful() and result.testsRun > 0 else 1)
```
<!-- out:035-17 -->
```text
test_exact_multiple (test_batching.BatchTests.test_exact_multiple) ... ok
test_one_beyond_multiple (test_batching.BatchTests.test_one_beyond_multiple) ... FAIL
test_text_size_rejected (test_batching.BatchTests.test_text_size_rejected) ... ERROR

======================================================================
ERROR: test_text_size_rejected (test_batching.BatchTests.test_text_size_rejected)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "test_batching.py", line 13, in test_text_size_rejected
    batches(8, 'four')
    ~~~~~~~^^^^^^^^^^^
  File "batching.py", line 2, in batches
    if size <= 0:
       ^^^^^^^^^
TypeError: '<=' not supported between instances of 'str' and 'int'

======================================================================
FAIL: test_one_beyond_multiple (test_batching.BatchTests.test_one_beyond_multiple)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "test_batching.py", line 9, in test_one_beyond_multiple
    self.assertEqual(batches(9, 4), 3)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^
AssertionError: 2 != 3

----------------------------------------------------------------------
Ran 3 tests in <time>s

FAILED (failures=1, errors=1)
==============================
testsRun: 3 failures: 1 errors: 1
wasSuccessful: False
exit status a runner should give: 1
```

1. Lines 7 to 12 write `batching.py`. Its `batches` rejects a size that is zero or negative and then returns `records // size`: floor division, the wrong formula. It has no type check.
2. Lines 13 to 27 write `test_batching.py`. It imports `batches` from the module and defines three tests: an exact multiple, one beyond a multiple, and a rejection test that passes the text `'four'` as the size.
3. Line 29 asks the loader to search the current folder for files whose names fit `test_*.py`, import them, and collect their tests into a suite.
4. Lines 30 and 31 run the suite with the text runner at verbosity 2, which prints one line per test. The report goes into `stream`.
5. Lines 33 to 36 take the report text, remove the folder, replace the time, and print it.
6. Lines 37 to 40 print a separator, the counts from the result object, and the exit status that a command-line runner should return: 0 only if the run was successful and at least one test ran.

**By hand, every step.** Read the printed report from the top, block by block.

1. The first three lines are one line per test: its name, its full location in parentheses, and a verdict. `test_exact_multiple ... ok`. `test_one_beyond_multiple ... FAIL`. `test_text_size_rejected ... ERROR`. Three tests, three different verdicts.
2. Each problem then has a block that starts with a line of `=` signs. Read the first block's header: `ERROR: test_text_size_rejected`. The block contains a traceback. Read it bottom up, as in the first section.
3. Last line of that traceback: `TypeError: '<=' not supported between instances of 'str' and 'int'`. What happened: the comparison `<=` was given text on its left and a whole number on its right.
4. Entry above: `File "batching.py", line 2, in batches`, source line `if size <= 0:`, with marks under `size <= 0`. Where: in the code under test, at the size check.
5. Entry above that: `File "test_batching.py", line 13, in test_text_size_rejected`, source line `batches(8, 'four')`. How it got there: the test called `batches` with `'four'`.
6. Why the verdict is ERROR and not FAIL: the test expected `ValueError`. The block raised `TypeError`. That type does not match `ValueError` or its subclasses, so it passes through `assertRaises` and leaves the test method. It is not an `AssertionError` either, so the default `TestCase` records an error. The meaning for you: the function does reject text, by accident and with the wrong type, because it lacks the `type(size) is not int` check that the lesson's version has.
7. Second block header: `FAIL: test_one_beyond_multiple`. Its traceback has one entry, in the test file, line 9: `self.assertEqual(batches(9, 4), 3)`.
8. Its last line: `AssertionError: 2 != 3`. Read it as "two is not equal to three". `assertEqual(first, second)` prints `first != second`. The first argument was `batches(9, 4)`, so the function returned 2. The second argument was the expected value 3. In this case, the failure means that the returned value differs from the expected value. Other failed assertions can report changed state or a missing expected exception. The failure category also includes an `AssertionError` raised directly by the code under test.
9. The summary: `Ran 3 tests in <time>s`, then `FAILED (failures=1, errors=1)`.
10. The lines under the separator come from the result object: `testsRun: 3 failures: 1 errors: 1`, `wasSuccessful: False`, and exit status 1.
11. Check by a different route: add the verdicts. One `ok`, one `FAIL`, one `ERROR` is three tests, and `Ran 3 tests` agrees. Recompute the failing value by hand: `9 // 4 = 2`, and the report says `2 != 3`.

In one sentence each, for a colleague: "`test_one_beyond_multiple` fails: `batches(9, 4)` returned 2 and the hand-computed answer is 3, so the function uses floor division. `test_text_size_rejected` errors: a text size raises TypeError at the comparison on line 2 of batching.py, and the contract says ValueError, so the type check is missing."

#### Idea 4: zero failures can mean zero tests

**Common mistake.** Reporting "no failures, no errors" without looking at how many tests ran. In the snippet below the function is wrong, and the first test class reports success. Its only method is named `check_one_beyond_multiple`. The loader collects methods whose names start with `test`, finds none, and builds an empty suite.

<!-- run:035-18 -->
```python
import unittest

def batches(records, size):
    return records // size                  # wrong: floor division

class BatchChecks(unittest.TestCase):
    def check_one_beyond_multiple(self):    # the name does not start with "test"
        self.assertEqual(batches(9, 4), 3)

class BatchTests(unittest.TestCase):
    def test_one_beyond_multiple(self):
        self.assertEqual(batches(9, 4), 3)

for case in (BatchChecks, BatchTests):
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(case)
    result = unittest.TestResult()
    suite.run(result)
    print(case.__name__, "| testsRun:", result.testsRun, "| failures:", len(result.failures),
          "| wasSuccessful:", result.wasSuccessful())

expected_tests = 1
suite = unittest.defaultTestLoader.loadTestsFromTestCase(BatchChecks)
result = unittest.TestResult()
suite.run(result)
verified = result.wasSuccessful() and result.testsRun == expected_tests
print("BatchChecks verified with the count checked:", verified)
```
<!-- out:035-18 -->
```text
BatchChecks | testsRun: 0 | failures: 0 | wasSuccessful: True
BatchTests | testsRun: 1 | failures: 1 | wasSuccessful: False
BatchChecks verified with the count checked: False
```

1. Lines 3 and 4 define the wrong, floor-division `batches`.
2. Lines 6 to 8 define a class whose one method does not start with `test`.
3. Lines 10 to 12 define a class with the same body under a name that does start with `test`.
4. Lines 14 to 19 load and run each class and print the record.
5. Output line 1: `BatchChecks | testsRun: 0 | failures: 0 | wasSuccessful: True`. An empty run is "successful". The wrong function was never called.
6. Output line 2: `BatchTests | testsRun: 1 | failures: 1 | wasSuccessful: False`. The same assertion, discovered this time, exposes the bug.
7. Lines 21 to 26 show the repair for a build script: require the expected number of tests as well as success. `verified` is `False` for the empty run.

How to notice: `testsRun` (or the "Ran N tests" line) is smaller than the number of tests you wrote. Other causes of the same symptom: a test file whose name does not fit the discovery pattern; a test class that does not name `unittest.TestCase`; two test methods with the same name in one class, where the second definition replaces the first.

**Why a researcher cares.** An experiment's code is believed because its checks ran. If the checks did not run, a green report is not evidence. Automated pipelines read the exit status and nothing else, which is why the lesson says that a custom harness printing `False` is not enough. The checker that verifies this lesson follows the rule of Idea 4: [`code/prereq_steps/pq_checks.py`](../../../code/prereq_steps/pq_checks.py) requires a minimum number of runnable snippets (`MIN_RUN_BLOCKS = 4`, line 65), so a lesson with no snippets cannot pass by having no snippets to fail; and its `main` function returns 1 when any lesson has a problem (line 339), which the last line of the file turns into the process's exit status.

## Numerical and scientific checks have different scopes

Exact integer outputs can often be compared with assertEqual. Approximate floating-point calculations require a chosen tolerance; explain its units and scale. A comparison using `math.isclose` can test one numerical relationship, but an excessively loose tolerance can hide a real error. Test important signs, units, shape, and special cases as well as closeness.

A gradient check compares an analytic derivative with finite differences at chosen parameter values. It can detect a missing chain-rule factor, but both computations may still use the same incorrect forward model. Pair it with hand-forward calculations. Similarly, a parser test can prove that malformed rows are rejected without establishing that the accepted measurements came from a trustworthy instrument. Tests establish their stated observable properties, not every larger scientific claim.

### Step by step: tolerances, and what a passing check does and does not establish

**A correction to the text above.** The section uses three terms before explaining them. An **analytic derivative** is a formula for the exact local slope. **Finite differences** estimate that slope from nearby function values, as `slope_by_differences` did in the `finally` section. A **chain-rule factor** is a slope factor from an inner function when one function is called inside another. Lesson [039](../05_calculus/039_derivatives_as_local_linear_maps.md) defines derivatives; lesson [040](../05_calculus/040_product_quotient_and_chain_rules.md) derives the chain rule. The next example needs only the square expansion worked below.

This part slows down three things from the section above: why floats are compared with a tolerance and how `math.isclose` decides; how a tolerance that is too loose hides a wrong answer; and why a gradient check can pass while the quantity being differentiated is the wrong quantity.

#### Idea 1: the closeness test, written out

**Say it aloud.** Read `math.isclose(a, b, rel_tol=1e-9)` as "math dot is close of a and b, with relative tolerance ten to the minus nine". For finite values, its meaning is: "true when a and b differ by at most one billionth of the larger of their sizes." Read `abs(a - b)` as "the absolute value of a minus b": the distance between the two finite numbers, never negative. Do not say "a equals b approximately" without the tolerance. "Close" has no meaning until you say how close and relative to what.

**How to think about it.** For finite `a` and `b` and finite nonnegative tolerances, use `abs(a-b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)`, with defaults `rel_tol=1e-09` and `abs_tol=0.0`. Special values have separate rules: NaN is never close to anything, including itself; an infinity is close only to the same infinity ([math documentation, isclose](https://docs.python.org/3.13/library/math.html#math.isclose)). For example, with `a=float("inf")`, `b=1.0` and the defaults, the displayed inequality says `inf <= inf`, which is `True`, but `math.isclose(a, b)` is `False`. With both values positive infinity, the subtraction produces NaN and the inequality is false, but `math.isclose` is true. Check finiteness first when your contract requires finite results. For finite values, ask these questions in order.

1. *What is the distance between the two values?* `abs(a - b)`.
2. *What distance is allowed?* The larger of two allowances. The relative allowance is `rel_tol` times the larger of `abs(a)` and `abs(b)`: it grows with the size of the numbers. The absolute allowance is `abs_tol`: a fixed distance in the units of the numbers.
3. *What is the scale of my quantity?* A loss near 3.0, a probability near 0.001 and a parameter count near 100 million need different allowances. A relative tolerance handles scale by itself, except near zero.
4. *What happens when the expected value is zero?* With `0 <= rel_tol < 1` and `abs_tol=0`, the relative allowance for a finite nonzero `a` is `rel_tol * abs(a)`, smaller than `abs(a)` itself, so no such value is close to zero. The documentation says the same: `isclose(x, 0)` "is `False` for any nonzero `x` and `rel_tol` less than `1.0`. So add an appropriate positive `abs_tol` argument to the call". Near zero you must choose an absolute tolerance, and that choice has units.
5. *What is it not checking?* Sign, when the values are tiny. Shape. Units. Whether the expected value is itself right.

**By hand, every step.** Decide `math.isclose(4.0, 4.3, rel_tol=0.1)` by the rule. Work with exact decimal numbers on paper here; the Python display below rounds its binary-float differences and allowances to twelve decimal places.

1. Distance: `abs(4.0 - 4.3) = 0.3`. (Subtract, drop the sign.)
2. Larger size: `max(abs(4.0), abs(4.3)) = 4.3`.
3. Relative allowance: `0.1 * 4.3 = 0.43`. (One tenth of 4.3.)
4. Absolute allowance: `abs_tol` is the default `0.0`.
5. Allowed distance: `max(0.43, 0.0) = 0.43`.
6. Compare: is `0.3 <= 0.43`? Yes. Result: `True`. A value that is 7.5 percent too large is called close.
7. Repeat with `rel_tol=0.01`: allowance `0.01 * 4.3 = 0.043`. Is `0.3 <= 0.043`? No. Result: `False`.
8. Check by a different route: the snippet's output rows for `rel_tol 0.1` and `rel_tol 0.01` show the same difference, the same allowances and the same two verdicts.

**In Python, line by line.** Plain Python and the `math` module only.

<!-- run:035-19 -->
```python
import math

a = 0.1 + 0.2
b = 0.3
print("a =", repr(a), " b =", repr(b))
print("a == b:", a == b)
print("abs(a - b):", abs(a - b))
print("allowed by the default rel_tol:", 1e-09 * max(abs(a), abs(b)))
print("math.isclose(a, b):", math.isclose(a, b))

# Near zero a relative tolerance allows almost nothing.
print("math.isclose(1e-12, 0.0):", math.isclose(1e-12, 0.0))
print("math.isclose(1e-12, 0.0, abs_tol=1e-9):", math.isclose(1e-12, 0.0, abs_tol=1e-9))

# A loose tolerance accepts a wrong answer.
expected, computed = 4.0, 4.3
for rel_tol in (0.1, 0.01, 1e-9):
    allowed = rel_tol * max(abs(expected), abs(computed))
    print("rel_tol", rel_tol, "| difference", round(abs(expected - computed), 12),
          "| allowed", round(allowed, 12), "| close:", math.isclose(expected, computed, rel_tol=rel_tol))

# Closeness does not check the sign of a small quantity.
print("math.isclose(-1e-10, 1e-10, abs_tol=1e-9):", math.isclose(-1e-10, 1e-10, abs_tol=1e-9))
```
<!-- out:035-19 -->
```text
a = 0.30000000000000004  b = 0.3
a == b: False
abs(a - b): 5.551115123125783e-17
allowed by the default rel_tol: 3.0000000000000005e-10
math.isclose(a, b): True
math.isclose(1e-12, 0.0): False
math.isclose(1e-12, 0.0, abs_tol=1e-9): True
rel_tol 0.1 | difference 0.3 | allowed 0.43 | close: True
rel_tol 0.01 | difference 0.3 | allowed 0.043 | close: False
rel_tol 1e-09 | difference 0.3 | allowed 4.3e-09 | close: False
math.isclose(-1e-10, 1e-10, abs_tol=1e-9): True
```

1. Lines 3 and 4 compute `0.1 + 0.2` and store `0.3`. Line 5 prints both with `repr`, which shows enough digits to tell two floats apart: `0.30000000000000004` and `0.3`.
2. Line 6: `==` on floats is exact comparison of the stored values. They differ, so it prints `False`. This is lesson 031's point about representation: neither `0.1` nor `0.2` is stored exactly.
3. Line 7 prints the distance: about `5.55e-17`.
4. Line 8 prints the default relative allowance, `1e-09 * 0.30000000000000004`, about `3e-10`. The distance is millions of times smaller than the allowance.
5. Line 9: `math.isclose(a, b)` is `True`.
6. Line 12: is `1e-12` close to `0.0` with the defaults? The allowance is `1e-09 * 1e-12 = 1e-21`, and the distance is `1e-12`. Not close: `False`. Whether that difference is negligible depends on the quantity, its units and the required accuracy. If the expected value is `1e-12`, replacing it with zero gives relative error `abs(0 - 1e-12) / abs(1e-12) = 1`, or 100 percent. Small magnitude alone does not justify ignoring a value.
7. Line 13 adds `abs_tol=1e-9`. The allowance is now `max(1e-21, 1e-9) = 1e-9`. The distance `1e-12` is within it: `True`.
8. Lines 16 to 20 apply three relative tolerances to an expected 4.0 and a computed 4.3 and print the difference, the allowance and the verdict. `round(x, 12)` rounds to 12 decimal places so that the printed numbers are short. Only the loosest tolerance, 0.1, accepts the wrong value.
9. Line 23: `-1e-10` and `1e-10` have opposite signs. With `abs_tol=1e-9` the distance `2e-10` is within the allowance, so they are "close". If the sign of that quantity matters, for example the direction of an update, a closeness test does not check it; test the sign separately.

**By hand, every step: derive the band.** Let `x` be the computed value, fix the expected value at 4, set `abs_tol=0`, and write the relative tolerance as `r`, with `0 < r < 1`. We use exact arithmetic for these bounds.

1. The rule is `|x − 4| <= r × max(4, |x|)`. A negative `x` cannot pass: its distance is `4 + |x|`, larger than either size and hence larger than the allowance.
2. For `0 <= x <= 4`, the larger size is 4. The rule becomes `4 − x <= 4r`. Add `x` and subtract `4r` to get `x >= 4(1 − r)`.
3. For `x >= 4`, the larger size is `x`. The rule becomes `x − 4 <= rx`, then `(1 − r)x <= 4`. Divide by the positive `1 − r`: `x <= 4 / (1 − r)`.
4. With `r = 0.1`, the lower edge is `4 × 0.9 = 3.6`. The upper edge is `4 / 0.9 = 40/9 ≈ 4.444`, rounded to three decimal places. With `r = 0.01`, the edges are `4 × 0.99 = 3.96` and `4 / 0.99 = 400/99 ≈ 4.040`, again rounded to three places.
5. Check by substitution: at the upper loose edge `x = 40/9`, both the distance `x − 4` and the allowance `x/10` equal `4/9`. At the lower edge 3.6, both equal 0.4. The upper edge lies farther from 4 because the allowance grows with `x` on that side.

**Picture.** The endpoint labels are rounded to three decimal places; binary-float comparisons right at an edge can also reflect rounding. Look first at the red cross at 4.3 on both lines; it is the computed value. The blue dot at 4.0 is the expected value. The horizontal axis is the computed value. On each line the hatched band is the set of computed values that `math.isclose` accepts for the stated `rel_tol`. On the upper line (`rel_tol = 0.1`, diagonal hatching) the displayed band endpoints are 3.600 and 4.444 and the cross is inside it: accepted. On the lower line (`rel_tol = 0.01`, dotted hatching) the displayed band endpoints are 3.960 and 4.040 and the cross is outside: rejected. Conclude: a tolerance is a decision about how wide this band is, and it must be narrower than the smallest error you need to detect.

![Two number lines with the expected value 4 and the computed value 4.3; the acceptance band for relative tolerance 0.1 contains 4.3 and the band for 0.01 does not](../../figures/035_isclose_band.png)

**Common mistake.** Loosening the tolerance until the test passes. The run above shows the effect with its real output: `rel_tol 0.1 ... close: True` for a computed 4.3 against an expected 4.0. How to notice: a tolerance in a test that has no comment explaining its size, or one that was changed in the same commit that made the test pass. The repair is to justify the tolerance from the calculation. In the quadratic example below, exact arithmetic cancels the step-size error; floating-point subtraction still introduces rounding. The displayed run passes with `rel_tol=1e-6`. Smoothness and a step of `1e-5` alone do not guarantee six-digit agreement for other functions or scales; check their errors and vary the step before choosing a tolerance.

#### Idea 2: a check establishes its own stated property and no more

**Say it aloud.** State the scope with the result: "The analytic slope agrees with the finite-difference slope of *this forward code* at *this parameter value* to six digits." Do not say "the gradient is correct". Correct relative to what? The check compares two derivatives of the same forward computation. If the forward computation is not the intended quantity, both derivatives are faithfully wrong together.

**How to think about it.** For any check, ask: what are the two things being compared, and what do they share? Anything they share cannot be tested by comparing them. A gradient check's two sides share the forward code. A parser test's two sides share the file; it cannot test the instrument that produced the file. A second oracle that does not share the suspect part is needed for each shared part.

**By hand, every step: derive formula A.** Hold one target `t` fixed and let `a = p − t`. Use any nonzero step `h`.

1. The value above `p` is `(a + h)² = a² + 2ah + h²`. Below `p` it is `(a − h)² = a² − 2ah + h²`.
2. Subtract the second expansion from the first: the `a²` and `h²` terms cancel, leaving `4ah`.
3. Divide by the input change from `p − h` to `p + h`, `2h`: `4ah / (2h) = 2a = 2(p − t)`. This central difference is independent of `h`. The forward quotient is `((a + h)² − a²) / h = 2a + h`, which approaches `2a` as `h` shrinks to zero. Thus the local slope is also `2(p − t)`.
4. For three targets, the difference of the sums is the sum of the three differences. Division distributes over addition: `(d1 + d2 + d3) / (2h) = d1/(2h) + d2/(2h) + d3/(2h)`. Each term is the slope from step 3, giving `2(p − t1) + 2(p − t2) + 2(p − t3)`. That is formula A.
5. At `p = 4` and targets 1, 2 and 6, the slopes are 6, 4 and −4. They sum to 6. Dividing the forward sum by 3 would also divide this slope by 3, giving 2 for the intended mean.

**In Python, line by line.** The intended quantity is the mean of three squared differences. The forward code has a bug: it sums and does not divide by 3. Formula A is the slope derived correctly from the buggy forward code. Formula B has a second, independent bug. `sum(... for t in targets)` adds the values that the expression takes as `t` runs through the list.

<!-- run:035-20 -->
```python
import math

def slope_by_differences(function, p, step=1e-5):
    return (function(p + step) - function(p - step)) / (2 * step)

# Intended quantity: the mean of the squares of (p - target) over three targets.
targets = [1.0, 2.0, 6.0]

def forward_wrong(p):                      # bug: the division by 3 is missing
    return sum((p - t) ** 2 for t in targets)

def slope_formula_for_wrong(p):            # derived correctly FROM the buggy forward
    return sum(2 * (p - t) for t in targets)

def slope_formula_missing_factor(p):       # a second bug: the factor 2 is missing
    return sum((p - t) for t in targets)

p = 4.0
numeric = slope_by_differences(forward_wrong, p)
print("numeric slope of the forward code:", round(numeric, 6))
print("formula A:", slope_formula_for_wrong(p), "| agrees:", math.isclose(numeric, slope_formula_for_wrong(p), rel_tol=1e-6))
print("formula B:", slope_formula_missing_factor(p), "| agrees:", math.isclose(numeric, slope_formula_missing_factor(p), rel_tol=1e-6))

# A hand-computed forward value is a different oracle.
by_hand = (9 + 4 + 4) / 3
print("forward code gives:", forward_wrong(p), "| by hand:", round(by_hand, 6),
      "| agrees:", math.isclose(forward_wrong(p), by_hand, rel_tol=1e-9))
```
<!-- out:035-20 -->
```text
numeric slope of the forward code: 6.0
formula A: 6.0 | agrees: True
formula B: 3.0 | agrees: False
forward code gives: 17.0 | by hand: 5.666667 | agrees: False
```

1. Lines 3 and 4 define the central-difference slope from the section on `finally`, here for a function of one number.
2. Line 7 stores the three targets.
3. Lines 9 and 10 define the forward code with the bug: a sum of squares where a mean was intended.
4. Lines 12 and 13 define formula A: the slope of that sum, `2 * (p - t)` added over the targets.
5. Lines 15 and 16 define formula B, which lacks the factor 2.
6. Line 18 chooses the parameter value 4.0. Line 19 computes the numeric slope of the forward code. Line 20 prints it: 6.0.
7. Line 21 compares formula A with the numeric slope: they agree. The gradient check passes.
8. Line 22 compares formula B: 3.0 against 6.0. The check fails. This is what a gradient check is for: it catches a missing factor in the derivative.
9. Line 25 computes the intended quantity by hand, as a literal sum of three squares divided by 3. Lines 26 and 27 compare the forward code with it: 17.0 against 5.666667. They disagree. The forward bug, invisible to the gradient check, is exposed by a hand-computed forward value.

**By hand, every step.** Produce the four distinct numerical values the snippet prints, at `p = 4` with targets 1, 2 and 6.

1. Differences: `4 − 1 = 3`, `4 − 2 = 2`, `4 − 6 = −2`.
2. Squares: `3² = 9`, `2² = 4`, `(−2)² = 4`. (A negative number squared is positive.)
3. Sum of squares: `9 + 4 + 4 = 17`. This is what the buggy forward code returns.
4. Intended mean: `17 / 3`, which is `5.666…`. Rounded to six places: `5.666667`.
5. Slope of the sum, formula A: `2 × 3 + 2 × 2 + 2 × (−2) = 6 + 4 − 4 = 6`.
6. Formula B: `3 + 2 + (−2) = 3`.
7. Check by a different route: the slope of the *intended* mean would be `6 / 3 = 2`. Neither formula gives 2, and the gradient check, which reported agreement for formula A, never mentions 2. Only the hand value of step 4 points at the missing division.

**Why a researcher cares.** Every claim in a paper rests on checks with a scope. "Gradients verified" means "backward agrees with forward"; it is silent about whether the loss is the loss in the paper. "The parser rejects malformed rows" is silent about label quality. [Section 15.10 of the backpropagation chapter](../../../tutorial/15_backprop_by_hand.md) states its tolerance choices in the terms of this section: 64-bit floats, a central difference, a relative error, and a noise floor below which entries are counted as exact so that a true zero is not compared relatively. The whole-model check there pairs the gradient check with a separate proof against a second implementation (section 15.12 compares with PyTorch's automatic differentiation), which is the "different oracle" of this section. When scope is misunderstood in research, the usual form is a correct optimizer minimizing the wrong objective, with every test green.

## Mental model

An exception changes the normal route through the program; a handler interprets a failure it understands; cleanup restores or releases resources; a test compares behavior with an independent expectation. “Green tests” is evidence about executed checks. It does not mean every input, environment, or assumption has been examined.

## Speaking the language

Read `with self.assertRaises(ValueError)` as “the enclosed operation must raise ValueError for this test to pass.” Distinguish an assertion failure, an unexpected exception, an expected rejection, and a test that was never discovered.

## Translation practice

Translate “at least enough capacity, but no unnecessary last batch” into the two inequalities used by minimal_cover. Repair “there was no traceback, so it worked”: a program can swallow an error or calculate the wrong result without a traceback. Repair “the test proves everything”: name the cases, properties, and untested domain instead.

## Exercises

1. Classify a missing colon, division by zero, and a wrong-but-executable average formula.
2. Why should a count parser not convert every failed input into zero?
3. Explain what the inner finally in the perturbation example guarantees. Does it suppress the exception?
4. What is the difference between `import math` and `from math import sqrt` for the caller's names?
5. Why put a script's main call under `if __name__ == "__main__":`?
6. Add a useful test case that would distinguish ceiling batching from floor division alone. Give its expected answer independently.
7. A report says zero failures and zero errors. What additional fact must be checked before claiming any test ran?
8. A numerical implementation and its test both contain the same wrong sign. Suggest a different oracle that could expose the error.

## Worked solutions

1. Syntax error; runtime exception; logic error. Only the last can appear to complete normally while answering the wrong mathematical question.
2. Zero is a valid value with its own meaning. Substitution hides malformed data and changes totals. Reject it or use an explicitly documented missing-data policy.
3. It restores the original parameter when the inner try is left normally or by the shown exception. The exception still propagates to the outer handler.
4. The first binds the module name math, allowing `math.sqrt`. The second binds sqrt directly. Neither changes the mathematical meaning of square root.
5. It allows definitions to be imported without automatically starting the directly executed script's main operation.
6. Nine records with size four require three batches because two cover only eight. A floor-only implementation incorrectly returns two.
7. Check the number and identity of executed tests against the required suite. Success with zero discovered tests is not evidence that the intended behavior was checked.
8. Use a hand-computed case with an expected sign, an independently derived conservation property, or an alternative implementation with a different derivation. Explain why it would not repeat the same sign assumption.

## Checkpoint

Specify tests for a mean function: a hand-calculated ordinary case, a one-element boundary, an explicit empty-input policy, and input-preservation behavior. State what each check can catch. Design one intentionally incorrect implementation each test would reject, and explain why this suite still would not establish measurement validity or generalization to a real population.

[Previous lesson](034_functions_scope_and_contracts.md) · [Next lesson](036_files_and_data_validation.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

When a program fails, in this order:

1. At which level is the fault: the text could not be read (syntax), an operation failed while running (exception), or the program ran and the result is wrong (logic)?
2. For an exception: what does the last line of the traceback say? Type first, then message.
3. Where was it raised? The entry directly above the last line: file, line, function.
4. Which value on that line is not what the operation needs, and which earlier line produced that value? Follow the entries upward, and then follow the value backward past the traceback if needed.
5. Is this a failure the program should handle, or a defect to repair? Handle only what you can interpret.

When you write a handler:

6. Which single line do I expect to raise, and which type? Put only that line in the `try` block and name only that type.
7. After the handler runs, is the program's state still true to the data? A substituted value (zero, an empty string, the previous result) is a claim about the data. Is the claim true?
8. Is every exclusion counted and reported beside the result?
9. What state did the `try` block change, and is it restored on every way out?

When you write or read a test:

10. Where does the expected value come from, and is that source independent of the code under test?
11. Which wrong implementation would this test fail? Have I seen the test fail at least once?
12. How many tests ran, and is that the number I wrote?
13. What exactly does a pass establish: which inputs, which property, which tolerance? What is outside it?

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- Reading a traceback bottom up, with five more exception types traced: [Python tracing primer, section T.17](../../../tutorial/00_primer_python_tracing.md). Its section T.18 covers `print`, `assert` and the debugger, and T.20 covers imports and the main guard. The short form of the habit is item 7 of the debugging list in [chapter 4](../../../tutorial/04_coding_from_zero.md): "Read the error's last line first".
- Explicit validation that raises: [`code/sequence_memory.py`](../../../code/sequence_memory.py). `conditional_product` rejects a probability that is not finite or not between 0 and 1 (lines 9 and 10) before it multiplies. `rnn_step` rejects wrong shapes (lines 20 and 21) and non-finite inputs (lines 22 and 23).
- Cleanup in `finally`: [`code/04_model_calls.py`](../../../code/04_model_calls.py), lines 56 to 61. Hooks attached to a model are removed whether or not the forward pass raises.
- Perturb and restore: `finite_difference_check` in [`code/00_foundations.py`](../../../code/00_foundations.py), lines 322 to 325.
- A test with an independent oracle: `test_mlp_backward_matches_finite_differences` in [`code/test_00_foundations.py`](../../../code/test_00_foundations.py), lines 65 to 68. The method and its tolerances: [chapter 15, sections 15.10 and 15.12](../../../tutorial/15_backprop_by_hand.md).
- The main guard: [`code/transformer.py`](../../../code/transformer.py), line 417, and [`code/train_gpu.py`](../../../code/train_gpu.py), line 226.
- Tests of a checker: [`code/prereq_steps/test_prereq_steps.py`](../../../code/prereq_steps/test_prereq_steps.py). Its opening comment says that part of the file tests "the checker itself on small made-up lessons, so the checker is known to fail when it should". That is question 11 above, applied to the tool that checks this lesson. The repository uses pytest, a third-party runner that supports plain test functions and `assert` statements. Run these tests with ordinary, unoptimized Python. Pytest normally rewrites assertions in collected test modules into checks that still execute under `-O`; ordinary assertions in imported application or helper modules that it does not rewrite can disappear. With `--assert=plain`, rewriting is disabled and test assertions can disappear too. The [pytest assertion-rewriting documentation](https://docs.pytest.org/en/stable/how-to/writing_plugins.html#assertion-rewriting) describes that scope.

### A small investigation

**Question.** The lesson's suite has three tests and passes on the correct `batches`. How many *wrong* versions of `batches` does it also pass?

**Method.** Write five wrong versions, each differing from the correct one by one small change (such a version is called a *mutant*): (1) floor division; (2) add `size` where `size - 1` is meant; (3) delete the size check; (4) accept negative record counts; (5) drop the type check on size, so that `True` is accepted. Run the lesson's three tests against the correct version and against each mutant. A mutant that fails at least one test is "caught". A mutant on which every test passes "survives".

**Prediction, written before running.** Mutants 1 and 2 change the arithmetic, and `test_boundaries` and `test_minimal_cover` check arithmetic, so both are caught. Mutant 3 lets `batches(3, 0)` reach the division, which raises `ZeroDivisionError` where `test_invalid_size` expects `ValueError`: caught, as an error. Mutant 4 permits negative integer counts when the size is valid. Mutant 5 removes the entire size type check: it accepts `True` and positive floats or fractions, and raises `TypeError` for text or `None` instead of the required `ValueError`. It still rejects `False` and nonpositive floats with `ValueError`. No test in the suite passes a negative count or a non-integer size. Prediction: mutants 4 and 5 survive. Two survivors of five.

**Criterion, decided before running.** The suite is adequate for this contract only if no mutant survives. If any survives, add the smallest test that catches it, and run again; the extended suite must catch all five and still pass the correct version.

**How the program is built.** The function `make_suite(batches, extended)` defines the test classes inside its body, so that each call builds tests that use the version of `batches` it was given. `suite.addTests(...)` adds the tests of a second class to a suite. `name.ljust(24)` pads text with spaces on the right to width 24, so that the columns line up.

**What would change my mind.** If mutant 4 or 5 were caught by the original three tests, my reading of what those tests exercise would be wrong, and I would trace the failing test by hand to find out why. If a mutant survived the extended suite, the added tests would not be testing what I intended.

**By hand, every step: why True slips through.** Recall lesson 034: `bool` is a subclass of `int`; in arithmetic `True` acts as 1 and `False` as 0. For `batches(3, True)`, the mutant tests `True <= 0`, which is `False`, so it reaches `(3 + True − 1) // True = (3 + 1 − 1) // 1 = 3`. But `type(True)` is `bool`, not `int`, so the correct function rejects it with its exact type check. A string such as `"four"` has no such numeric comparison with zero and raises `TypeError`.

<!-- run:035-21 -->
```python
import unittest

def correct(records, size):
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return (records + size - 1) // size

def mutant_floor(records, size):                  # 1: floor division
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return records // size

def mutant_plus_size(records, size):              # 2: adds size, not size - 1
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return (records + size) // size

def mutant_no_size_check(records, size):          # 3: the size check is deleted
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    return (records + size - 1) // size

def mutant_negative_records(records, size):       # 4: negative counts are accepted
    if type(records) is not int:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return (records + size - 1) // size

def mutant_bool_size(records, size):              # 5: True is accepted as a size
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if size <= 0:
        raise ValueError("invalid batch size")
    return (records + size - 1) // size

def make_suite(batches, extended):
    class BatchTests(unittest.TestCase):
        def test_boundaries(self):
            self.assertEqual(batches(0, 4), 0)
            self.assertEqual(batches(8, 4), 2)
            self.assertEqual(batches(9, 4), 3)

        def test_invalid_size(self):
            with self.assertRaises(ValueError):
                batches(3, 0)

        def test_minimal_cover(self):
            for records in range(1, 20):
                count = batches(records, 4)
                self.assertGreaterEqual(count * 4, records)
                self.assertLess((count - 1) * 4, records)

    class ExtraTests(unittest.TestCase):
        def test_negative_records_rejected(self):
            with self.assertRaises(ValueError):
                batches(-1, 4)

        def test_bool_size_rejected(self):
            with self.assertRaises(ValueError):
                batches(3, True)

    loader = unittest.defaultTestLoader
    suite = loader.loadTestsFromTestCase(BatchTests)
    if extended:
        suite.addTests(loader.loadTestsFromTestCase(ExtraTests))
    return suite

versions = [correct, mutant_floor, mutant_plus_size, mutant_no_size_check,
            mutant_negative_records, mutant_bool_size]
for extended in (False, True):
    print("suite:", "lesson's three tests plus two rejection tests" if extended else "lesson's three tests")
    survivors = 0
    for version in versions:
        result = unittest.TestResult()
        make_suite(version, extended).run(result)
        verdict = "passes" if result.wasSuccessful() else "caught"
        if version is not correct and result.wasSuccessful():
            survivors = survivors + 1
        print("  ", version.__name__.ljust(24), verdict, "| run", result.testsRun,
              "| failures", len(result.failures), "| errors", len(result.errors))
    print("   wrong versions that the suite did not catch:", survivors)
```
<!-- out:035-21 -->
```text
suite: lesson's three tests
   correct                  passes | run 3 | failures 0 | errors 0
   mutant_floor             caught | run 3 | failures 2 | errors 0
   mutant_plus_size         caught | run 3 | failures 2 | errors 0
   mutant_no_size_check     caught | run 3 | failures 0 | errors 1
   mutant_negative_records  passes | run 3 | failures 0 | errors 0
   mutant_bool_size         passes | run 3 | failures 0 | errors 0
   wrong versions that the suite did not catch: 2
suite: lesson's three tests plus two rejection tests
   correct                  passes | run 5 | failures 0 | errors 0
   mutant_floor             caught | run 5 | failures 2 | errors 0
   mutant_plus_size         caught | run 5 | failures 2 | errors 0
   mutant_no_size_check     caught | run 5 | failures 1 | errors 1
   mutant_negative_records  caught | run 5 | failures 1 | errors 0
   mutant_bool_size         caught | run 5 | failures 1 | errors 0
   wrong versions that the suite did not catch: 0
```

**Result.** With the lesson's three tests, the correct version passes, mutants 1, 2 and 3 are caught, and mutants 4 and 5 pass: "wrong versions that the suite did not catch: 2". The prediction held. The detail differs in one place from a quick guess: mutants 1 and 2 each fail two tests (`test_boundaries` and `test_minimal_cover`), and mutant 3 produces one error and no failure. With two rejection tests added (a negative count, and `True` as a size), all five mutants are caught and the correct version passes all five tests. In the extended run mutant 3 shows one failure and one error: `batches(3, True)` no longer raises (failure: "not raised"), and `batches(3, 0)` raises the wrong type (error).

**What it means.** A suite describes the contract only as far as its tests reach. The lesson's function has four rejection rules (wrong type or negative for records; wrong type or nonpositive for size), and the lesson's suite exercised one of them. The investigation method, change the code and see whether a test notices, measures a suite directly. It is called mutation testing.

### Say it in one minute

"A Python program can be wrong at three levels. A syntax error means the text is not a legal program and none of it runs. An exception means one operation failed while running; Python raises an exception object, which travels back through the calls that are in progress until a `try` statement with a matching `except` clause catches it, and if none does, the program stops and prints a traceback. I read a traceback from the bottom: the last line says what happened, the entry above says where, and the entries above that say how the program got there. A logic error raises nothing, so only a test can find it. I catch only the failures I can interpret, on the narrowest region and the narrowest type, and I count what I reject; replacing a failure by zero hides bad data. `finally` runs on every way out of a `try`, so I use it to restore state I changed; it does not suppress the exception. A module is a file of definitions; importing it runs its top level once and binds a name, so a script's action goes under the main guard. A test compares the code's answer with an expected answer that has an independent origin: a hand calculation, a different method, or a property from the contract. Before I trust a green run I check that the expected number of tests ran, and I say exactly which property the tests establish."

## More practice, fully worked

### Problem 1 (routine, trace by hand)

Without running it, write the exact output of this program. Then run it and compare.

<!-- run:035-22 -->
```python
def classify(text):
    try:
        number = float(text)
    except ValueError:
        print("A")
        return "not a number"
    else:
        print("B")
        if number < 0:
            return "negative"
    finally:
        print("C")
    print("D")
    return "nonnegative"

for text in ("2.5", "-1", "two"):
    print(repr(text), "->", classify(text))
```
<!-- out:035-22 -->
```text
B
C
D
'2.5' -> nonnegative
B
C
'-1' -> negative
A
C
'two' -> not a number
```

**Worked solution.** The `try` statement in `classify` has all four clauses. Trace each call.

Call `classify("2.5")`:

1. Try block: `float("2.5")` is `2.5`. No exception. `number = 2.5`.
2. No exception, so the `except` clause is skipped and the `else` clause runs. It prints `B`.
3. In the `else` clause: is `2.5 < 0`? No. The `return "negative"` is skipped. The `else` clause ends.
4. The statement is being left, so the `finally` clause runs. It prints `C`.
5. Control continues after the `try` statement. It prints `D` and returns `"nonnegative"`.
6. The loop's `print` shows `'2.5' -> nonnegative`. Lines so far: `B`, `C`, `D`, then the arrow line. The letters come first because `classify` must finish before the outer `print` can print its arguments.

Call `classify("-1")`:

1. Try block: `float("-1")` is `-1.0`. No exception.
2. `else` clause: prints `B`. Is `-1.0 < 0`? Yes. `return "negative"` begins.
3. A `return` is leaving the `try` statement, so `finally` runs first: prints `C`.
4. The function returns `"negative"`. `D` is not printed.
5. Lines: `B`, `C`, `'-1' -> negative`.

Call `classify("two")`:

1. Try block: `float("two")` raises `ValueError`.
2. The `except ValueError` clause matches. It prints `A` and begins `return "not a number"`.
3. `finally` runs first: prints `C`.
4. The function returns. The `else` clause did not run, and `D` is not printed.
5. Lines: `A`, `C`, `'two' -> not a number`.

Check: the ten output lines are B, C, D, arrow; B, C, arrow; A, C, arrow. `C` appears in all three calls, because `finally` runs on every way out. `D` appears once, in the only call that reaches the end of the `try` statement without a `return`.

### Problem 2 (read a traceback)

The program below reads a configuration and fails. Its real traceback is printed (with the folder removed). Answer: (a) what happened; (b) where; (c) through which calls; (d) where is the wrong value, and what is the repair?

<!-- run:035-23 -->
```python
import os
import traceback

def learning_rate(config):
    return config["optimizer"]["lr"]

def build_optimizer(config):
    rate = learning_rate(config)
    return ("sgd", rate)

def train(config):
    optimizer = build_optimizer(config)
    return optimizer

config = {"optimizer": {"learning_rate": 0.001}, "steps": 100}
try:
    train(config)
except KeyError:
    folder = os.path.dirname(os.path.abspath(__file__)) + os.sep
    print(traceback.format_exc().replace(folder, "").rstrip("\n"))
```
<!-- out:035-23 -->
```text
Traceback (most recent call last):
  File "snippet.py", line 17, in <module>
    train(config)
    ~~~~~^^^^^^^^
  File "snippet.py", line 12, in train
    optimizer = build_optimizer(config)
  File "snippet.py", line 8, in build_optimizer
    rate = learning_rate(config)
  File "snippet.py", line 5, in learning_rate
    return config["optimizer"]["lr"]
           ~~~~~~~~~~~~~~~~~~~^^^^^^
KeyError: 'lr'
```

**Worked solution.** Read from the bottom.

1. (a) Last line: `KeyError: 'lr'`. A dictionary was asked for the key `'lr'` and does not have it. For a `KeyError` the message is only the missing key.
2. (b) The entry above: line 5, in `learning_rate`, source `return config["optimizer"]["lr"]`. The marks are `~` under `config["optimizer"]` and `^` under `["lr"]`. So the first lookup, `config["optimizer"]`, succeeded and produced a dictionary; the second lookup, `["lr"]` on that inner dictionary, failed.
3. (c) Upward: line 8, in `build_optimizer`, called `learning_rate(config)`. Line 12, in `train`, called `build_optimizer(config)`. Line 17, in `<module>`, called `train(config)`. Two of these entries show no marks. In the runs of this lesson, an entry whose line has the form `name = call(...)` or `return call(...)` is printed without marks.
4. (d) The traceback never shows the dictionary's content. Follow the value backward: `config` was passed unchanged through three calls, and it was bound on line 15 of the program: `{"optimizer": {"learning_rate": 0.001}, "steps": 100}`. The inner dictionary has the key `"learning_rate"`, not `"lr"`. Line 5 and line 15 disagree about the key's name.
5. The repair is to make the two agree. Which side to change is a decision about the project's contract for configuration files, not about Python. A poor repair is `config["optimizer"].get("lr", 0.001)`: it removes the exception by substituting a default, and from then on a misspelled key in any configuration silently trains with a rate nobody chose.

Spoken to a colleague: "KeyError for 'lr', raised on line 5 in learning_rate, on the second lookup; reached from train through build_optimizer. The config defines 'learning_rate', so the reader and the config use different key names."

### Problem 3 (find and repair the error)

A colleague wrote `BadTest` below to prove that `parse_rate` rejects a rate above 1. The test passes. The function has no range check. Find the error in the test, and repair it.

<!-- run:035-24 -->
```python
import unittest

def parse_rate(text):
    return float(text)                     # bug: no range check, so "1.5" is accepted

class BadTest(unittest.TestCase):
    def test_rate_above_one_rejected(self):
        with self.assertRaises(ValueError):
            parse_rate("ninety percent")   # raises ValueError for a different reason
            parse_rate("1.5")              # never reached

class RepairedTest(unittest.TestCase):
    def test_text_rejected(self):
        with self.assertRaises(ValueError):
            parse_rate("ninety percent")

    def test_rate_above_one_rejected(self):
        with self.assertRaises(ValueError):
            parse_rate("1.5")

for case in (BadTest, RepairedTest):
    result = unittest.TestResult()
    unittest.defaultTestLoader.loadTestsFromTestCase(case).run(result)
    print(case.__name__, "| run", result.testsRun, "| failures", len(result.failures),
          "| errors", len(result.errors))
    for test, text in result.failures:
        print("  failed:", test.id().split(".")[-1])
        print("  last line of its report:", text.rstrip("\n").split("\n")[-1])
```
<!-- out:035-24 -->
```text
BadTest | run 1 | failures 0 | errors 0
RepairedTest | run 2 | failures 1 | errors 0
  failed: test_rate_above_one_rejected
  last line of its report: AssertionError: ValueError not raised
```

**Worked solution.**

1. The `with self.assertRaises(ValueError):` block in `BadTest` has two lines.
2. The first line, `parse_rate("ninety percent")`, calls `float("ninety percent")`, which raises `ValueError` because the text is not a number.
3. That exception leaves the block at once. The second line, `parse_rate("1.5")`, never runs. (Rule: the rest of a block is skipped when a line raises.)
4. `assertRaises(ValueError)` sees a `ValueError` and is satisfied. The test passes, for a reason unrelated to its name. The output confirms: `BadTest | run 1 | failures 0 | errors 0`.
5. The error in the test: more than one statement that can raise inside one `assertRaises` block. The block proves only that *some* line in it raised.
6. The repair: one behaviour per test, one raising line per block. `RepairedTest` has two tests. `test_text_rejected` passes. `test_rate_above_one_rejected` fails, and the last line of its report is `AssertionError: ValueError not raised`: the block finished without an exception, which is outcome 3 of the three outcomes of `assertRaises`.
7. Now the test suite tells the truth, and the function must be repaired: after converting, check `if not 0 <= value <= 1: raise ValueError(...)`.
8. Check of the repair to the test: it now fails on the buggy function. A test that has been seen to fail for the right reason is worth more than one that has only ever passed.

### Problem 4 (explain aloud)

Explain to a colleague, without notes, the difference between these four reports from a test run: a failure; an error; an expected rejection; a test that was never discovered. Give one example of each for a function `batches(records, size)`.

**Model answer.** "With the default `TestCase`, a *failure* means an `AssertionError` or subclass escaped. A test assertion can raise it for a wrong value, changed state or a missing expected exception; the code under test can also raise it directly. Example: `assertEqual(batches(9, 4), 3)` when the function returns 2; the report says `AssertionError: 2 != 3`. An *error* records another unexpected exception, such as `TypeError`, escaping the test method. Example: the function raises `TypeError` on `batches(8, 'four')` inside a block that expected `ValueError`. An *expected rejection* passes its check: `assertRaises` accepts the named exception or a subclass for an invalid input. Example: `batches(3, 0)` raising `ValueError`. A test that was *never discovered* does not appear in the report in any form: its method name does not start with `test`, or its file name does not fit the discovery pattern, so the framework did not run it. The only sign is that the number of tests run is smaller than the number written. The first two are reported in the result's `failures` and `errors` lists; the expected rejection counts as a pass if the rest of the test succeeds; the undiscovered test is invisible unless I check the count."

Points the answer must contain: the default failure category includes any escaping `AssertionError`, whatever raised it; a rejection check passes *because* a matching exception was raised, including a subclass; an undiscovered test leaves no trace except the count.

### Problem 5 (coding)

Write a function `mean(values)` and a test class for it that follows the Checkpoint of this lesson: a hand-calculated ordinary case, a one-element boundary, an explicit empty-input policy, and input preservation. State what each test can catch.

**Worked solution.** Decide the contract first. Input: a nonempty list of numbers. Output: their sum divided by their count. Empty input: rejected with `ValueError`, because `0 / 0` has no value and returning `0` would invent a measurement. Effect on the input: none.

<!-- run:035-25 -->
```python
import unittest
from fractions import Fraction

def mean(values):
    if len(values) == 0:
        raise ValueError("mean of no values is undefined")
    total = 0
    for value in values:
        total = total + value
    return total / len(values)

class MeanTests(unittest.TestCase):
    def test_hand_calculated(self):
        # (2 + 3 + 7) / 3 = 12 / 3 = 4, worked on paper
        self.assertEqual(mean([2, 3, 7]), 4)

    def test_exact_fractions(self):
        # (1/2 + 1/3) / 2 = (5/6) / 2 = 5/12, worked on paper
        self.assertEqual(mean([Fraction(1, 2), Fraction(1, 3)]), Fraction(5, 12))

    def test_one_element(self):
        self.assertEqual(mean([5]), 5)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            mean([])

    def test_input_not_changed(self):
        values = [7, 2, 3]
        mean(values)
        self.assertEqual(values, [7, 2, 3])

suite = unittest.defaultTestLoader.loadTestsFromTestCase(MeanTests)
result = unittest.TestResult()
suite.run(result)
print("testsRun:", result.testsRun, "| failures:", len(result.failures), "| errors:", len(result.errors))
print("verified:", result.wasSuccessful() and result.testsRun == 5)
```
<!-- out:035-25 -->
```text
testsRun: 5 | failures: 0 | errors: 0
verified: True
```

1. Lines 4 to 10 implement the contract. The empty check comes first, as an explicit `if` and `raise`, not an `assert`.
2. `test_hand_calculated`: the oracle is paper arithmetic, `(2 + 3 + 7) / 3 = 12 / 3 = 4`. It catches a wrong denominator (dividing by `len(values) - 1` would give 6) and a sum that skips an element (skipping the first would give `10 / 3`).
3. `test_exact_fractions`: the oracle is fraction arithmetic by hand. `1/2 + 1/3 = 3/6 + 2/6 = 5/6`; half of that is `5/12`. With `Fraction` inputs the comparison is exact, so no tolerance is needed. It catches an implementation that converts to float too early or starts the total at `0.0`.
4. `test_one_element`: the boundary where the mean equals the only value. It catches an off-by-one in the loop or the denominator: `len(values) - 1` would be a division by zero here.
5. `test_empty_rejected`: the documented rejection rule. The block has one line. It catches an implementation that returns 0 for no data, and one that lets `ZeroDivisionError` escape (that would be reported as an error, not a pass).
6. `test_input_not_changed`: starts with an unsorted list, calls `mean` and then compares the list with a fresh literal in the original order. It catches an implementation that sorts the list in place or removes items while summing.
7. The last two lines print the record and a verification that also checks the count: 5 tests, 0 failures, 0 errors, verified `True`.
8. What the suite does not establish, as the Checkpoint asks: that the values were measured correctly; that the sample represents any population; that the mean is the right summary for the question. Those are claims about the experiment, and no test of `mean` can reach them.

### Problem 6 (connects to machine learning)

An evaluation loop scores eight predictions against eight labels. Three predictions are `None` because the model produced no answer for them. Version 1 wraps the scoring in `except Exception: continue`. What accuracy does it report, what is wrong with that number, and what should the report contain?

`zip(predictions, labels)` supplies pairs: the first prediction with the first label, the second with the second, and so on.

<!-- run:035-26 -->
```python
labels      = ["cat", "dog", "cat", "dog", "cat", "dog", "cat", "dog"]
predictions = ["cat", "dog", "cat", None,  "cat", None,  "dog", None]

def is_correct(prediction, label):
    return prediction.strip() == label      # raises AttributeError when prediction is None

# Version 1: any failure is skipped, and the denominator shrinks silently.
correct = 0
scored = 0
for prediction, label in zip(predictions, labels):
    try:
        hit = is_correct(prediction, label)
    except Exception:
        continue
    scored = scored + 1
    if hit:
        correct = correct + 1
print("version 1 accuracy:", correct / scored)

# Version 2: missing predictions are an explicit, counted outcome.
correct = 0
missing = 0
for prediction, label in zip(predictions, labels):
    if prediction is None:
        missing = missing + 1
        continue
    if is_correct(prediction, label):
        correct = correct + 1
total = len(labels)
print("version 2: correct", correct, "| missing", missing, "| total", total)
print("  accuracy over all examples (missing counted as wrong):", correct / total)
print("  accuracy over answered examples:", correct / (total - missing), "with", missing, "of", total, "unanswered")
missing_dog = sum(1 for p, l in zip(predictions, labels) if p is None and l == "dog")
print("  unanswered examples whose label is dog:", missing_dog, "of", missing)
```
<!-- out:035-26 -->
```text
version 1 accuracy: 0.8
version 2: correct 4 | missing 3 | total 8
  accuracy over all examples (missing counted as wrong): 0.5
  accuracy over answered examples: 0.8 with 3 of 8 unanswered
  unanswered examples whose label is dog: 3 of 3
```

**Worked solution.**

1. By hand, list the eight pairs: (cat, cat) correct; (dog, dog) correct; (cat, cat) correct; (None, dog) no answer; (cat, cat) correct; (None, dog) no answer; (dog, cat) wrong; (None, dog) no answer.
2. Counts: 4 correct, 1 wrong, 3 with no answer. Total 8. Check: `4 + 1 + 3 = 8`.
3. Version 1: `is_correct(None, "dog")` evaluates `None.strip()`, which raises `AttributeError`. The handler skips the pair. So `scored` counts only the 5 answered pairs, and the reported accuracy is `4 / 5 = 0.8`.
4. What is wrong: the denominator changed from 8 to 5 and nothing says so. The number 0.8 is "accuracy on the examples the model answered", reported under the name "accuracy".
5. Version 2 treats a missing prediction as a named outcome, tested with `if prediction is None`, and never uses an exception handler for it. It reports both rates with their denominators: `4 / 8 = 0.5` over all examples, and `4 / 5 = 0.8` over answered examples, with "3 of 8 unanswered".
6. The last line shows why the difference matters scientifically: all 3 unanswered examples have the label `dog`. In these eight examples, all four cat-labelled cases are answered, while three of the four dog-labelled cases are unanswered; the remaining dog-labelled case is answered correctly. The missing fraction within the dog-labelled group is `3 / 4 = 0.75`. The printed `3 of 3` instead describes the dog-labelled fraction among missing answers, `3 / 3 = 1`. Version 1 hides this uneven response rate and reports the higher conditional score.
7. The broad handler would hide other faults in the same way: a misspelled name inside `is_correct` would raise `NameError` on every pair, every pair would be skipped, and the loop would end with `scored = 0` and a `ZeroDivisionError` far from the cause.
8. Rule: an evaluation reports its numerator, its denominator, and the count of every excluded example with the reason. An exception handler is not a data-filtering policy.

### Problem 7 (hard: order of events across three frames)

Without running it, predict the list of events and the returned value for `outer(False)` and for `outer(True)`. Then run it and compare. Three functions call each other; each appends a short text to the list `events` at the points of interest. `events.clear()` empties the list before each run. `enumerate(events, start=1)` supplies each event with a counter that starts at 1.

<!-- run:035-27 -->
```python
events = []

def inner(flag):
    try:
        events.append("inner try")
        if flag:
            raise KeyError("missing")
        return "inner value"
    finally:
        events.append("inner finally")

def middle(flag):
    try:
        value = inner(flag)
        events.append("middle after call")
        return value
    except ValueError:
        events.append("middle except")
        return "middle handled"
    finally:
        events.append("middle finally")

def outer(flag):
    try:
        return middle(flag)
    except LookupError as error:
        events.append("outer except " + type(error).__name__)
        return "outer handled"

for flag in (False, True):
    events.clear()
    print("flag", flag, "->", outer(flag))
    for number, event in enumerate(events, start=1):
        print("  ", number, event)
```
<!-- out:035-27 -->
```text
flag False -> inner value
   1 inner try
   2 inner finally
   3 middle after call
   4 middle finally
flag True -> outer handled
   1 inner try
   2 inner finally
   3 middle finally
   4 outer except KeyError
```

**Worked solution.**

`outer(False)`:

1. `outer` enters its `try` and calls `middle(False)`. `middle` enters its `try` and calls `inner(False)`.
2. `inner` enters its `try`. Event 1: `inner try`. `flag` is false, so no raise. `return "inner value"` begins.
3. A `return` leaves `inner`'s `try`, so its `finally` runs. Event 2: `inner finally`. `inner` returns `"inner value"`.
4. Back in `middle`: `value` is bound. Event 3: `middle after call`. `return value` begins.
5. `middle`'s `finally` runs. Event 4: `middle finally`. `middle` returns `"inner value"`.
6. Back in `outer`: `return middle(flag)` returns `"inner value"`. No handler ran.
7. Result: `inner value`, with four events.

`outer(True)`:

1. As before down to `inner`. Event 1: `inner try`.
2. `flag` is true: `raise KeyError("missing")`.
3. `inner` has no `except` clause. Its `finally` runs. Event 2: `inner finally`. The `KeyError` is raised again and leaves `inner`.
4. In `middle`, the exception appears at `value = inner(flag)`. `value` is not bound, and `middle after call` is not recorded.
5. `middle` has `except ValueError`. Is `KeyError` a kind of `ValueError`? No. (`KeyError` is a kind of `LookupError`.) No match. `middle except` is not recorded.
6. `middle`'s `finally` runs. Event 3: `middle finally`. The `KeyError` is raised again and leaves `middle`.
7. In `outer`, the exception appears at `return middle(flag)`. `outer` has `except LookupError as error`. `KeyError` is a kind of `LookupError`. Match.
8. Event 4: `outer except KeyError`. The event text uses `type(error).__name__`, which is the actual type, `KeyError`, not the type named in the clause. `outer` returns `"outer handled"`.
9. Result: `outer handled`, with four events.

Check: in both runs the two `finally` events appear, innermost first. In the second run the events show the exception passing a handler that names an unrelated type (`ValueError`) and stopping at a handler that names a parent type (`LookupError`). The three ideas used: `finally` on every way out; matching by type family; propagation frame by frame.

## Notebook

The companion notebook is the workbench for this lesson: [`notebooks/prereq_steps/pq035_errors_modules_and_testing.ipynb`](../../../notebooks/prereq_steps/pq035_errors_modules_and_testing.ipynb). It follows the lesson's order. Before each code cell it says what the cell does, gives a line to say aloud and asks for a prediction; after each cell it says what to notice. Values that you can change are marked `# <- edit me`: the fields that are parsed, the call chain whose stack is drawn, the batch size of the staircase plot, the tolerance of the closeness band, and the mutants that a test suite is run against. It draws this lesson's figures from your values and ends with five "Try it" exercises with worked answers that run. It writes files only inside a temporary folder that it removes at the end.

## Sources

Every page below was opened on 2026-12-08, and each quotation in the lesson was checked against the page. The Python pages are the documentation for version 3.13, which is the interpreter that ran every snippet here (3.13.5). The original lesson links to the 3.14 documentation; the added layer cites 3.13 so that the cited text matches the interpreter in use.

**Primary sources**

1. Python Software Foundation. *The Python Tutorial*, chapter 8, "Errors and Exceptions". https://docs.python.org/3.13/tutorial/errors.html (accessed 2026-12-08). Used for: the two kinds of error; reading the last line of a traceback first; the order of execution of `try`, `except` and `else`; matching by derived class; why `else` is better than a wider `try`; `finally`. Sections of this lesson: the three levels; try, except and else; finally.
2. Python Software Foundation. *The Python Language Reference*, section 4.3, "Exceptions". https://docs.python.org/3.13/reference/executionmodel.html#exceptions (accessed 2026-12-08). Used for: where an exception may be handled; the termination model; the traceback printed for an unhandled exception.
3. Python Software Foundation. *The Python Language Reference*, section 8.4, "The try statement". https://docs.python.org/3.13/reference/compound_stmts.html#the-try-statement (accessed 2026-12-08). Used for: the search for a handler; the clearing of the `as` name; the definition of `else`; the saved exception, `return` inside `finally`, and "on the way out".
4. Python Software Foundation. *The Python Standard Library*, "Built-in Exceptions". https://docs.python.org/3.13/library/exceptions.html (accessed 2026-12-08). Used for: the definitions of `TypeError`, `ValueError`, `IndexError`, `KeyError`, `LookupError`, `ZeroDivisionError`, `AssertionError`, `ModuleNotFoundError`; why `KeyboardInterrupt` is outside `Exception`.
5. Python Software Foundation. *The Python Standard Library*, "traceback: Print or retrieve a stack traceback". https://docs.python.org/3.13/library/traceback.html (accessed 2026-12-08). Used for: `format_exc` and `extract_tb`.
6. Python Software Foundation. *The Python Standard Library*, "runpy: Locating and executing Python modules". https://docs.python.org/3.13/library/runpy.html (accessed 2026-12-08). Used for: `run_path` and its `run_name` argument.
7. Python Software Foundation. *The Python Tutorial*, chapter 6, "Modules". https://docs.python.org/3.13/tutorial/modules.html (accessed 2026-12-08). Used for: what a module is; top-level statements run on first import only; the names each import form introduces; the search path and shadowing.
8. Python Software Foundation. *The Python Language Reference*, chapter 5, "The import system", section 5.3.1. https://docs.python.org/3.13/reference/import.html#the-module-cache (accessed 2026-12-08). Used for: `sys.modules` as the cache checked first.
9. Python Software Foundation. *The Python Standard Library*, "`__main__`: Top-level code environment". https://docs.python.org/3.13/library/__main__.html (accessed 2026-12-08). Used for: the two values of `__name__`.
10. Python Software Foundation. "What's New In Python 3.13". https://docs.python.org/3.13/whatsnew/3.13.html (accessed 2026-12-08). Used for: the hint in the error message when a script has the name of a standard-library module ("we now display a more helpful error message").
11. Python Software Foundation. *The Python Standard Library*, "unittest: Unit testing framework". https://docs.python.org/3.13/library/unittest.html (accessed 2026-12-08). Used for: the definitions of fixture, case, suite and runner; the `test` naming convention; failures against errors; `assertRaises` and its three outcomes; `TestResult.testsRun`, `failures`, `errors`, `wasSuccessful`.
12. Python Software Foundation. *The Python Language Reference*, section 7.3, "The assert statement". https://docs.python.org/3.13/reference/simple_stmts.html#the-assert-statement (accessed 2026-12-08). Used for: the equivalent `if __debug__` form; no code emitted under optimization.
13. Python Software Foundation. "Command line and environment", option `-O`. https://docs.python.org/3.13/using/cmdline.html#cmdoption-O (accessed 2026-12-08). Used for: `-O` removes assert statements.
14. Python Software Foundation. *The Python Standard Library*, "Built-in Functions", `compile`. https://docs.python.org/3.13/library/functions.html#compile (accessed 2026-12-08). Used for: the `optimize` levels 0 and 1.
15. Python Software Foundation. *The Python Standard Library*, "math: Mathematical functions", `isclose`. https://docs.python.org/3.13/library/math.html#math.isclose (accessed 2026-12-08). Used for: the closeness rule, the defaults, and the behaviour near zero.
16. Galindo Salgado, P., Taskaya, B., Askar, A. "PEP 657: Include Fine Grained Error Locations in Tracebacks". https://peps.python.org/pep-0657/ (accessed 2026-12-08). Used for: the origin of the `~` and `^` marks under traceback source lines.
17. Python Software Foundation. *The Python Language Reference*, "Traceback objects". https://docs.python.org/3.13/reference/datamodel.html#traceback-objects (accessed 2026-12-08). Used for: the frames recorded during exception propagation, rather than the entire active call stack.
18. pytest development team. "Writing plugins", section "Assertion Rewriting". https://docs.pytest.org/en/stable/how-to/writing_plugins.html#assertion-rewriting (accessed 2026-12-08). Used for: the scope of rewriting in the testing guidance; optimized-mode behaviour was also checked with the installed pytest.

**Secondary sources to expand with**

1. Karpathy, A. "A Recipe for Training Neural Networks" (2019). https://karpathy.github.io/2019/04/25/recipe/ (accessed 2026-12-08). Its section "Neural net training fails silently" is the research-practice statement of this lesson's third level of error, with examples such as a forgotten label flip and clipping the loss where the gradient was meant.
2. Stanford University. CS231n course notes, "Neural Networks Part 3: Learning and Evaluation", section "Gradient Checks". https://cs231n.github.io/neural-networks-3/ (accessed 2026-12-08). Adds practical rules for gradient checks: use relative error, use double precision, check a few dimensions.
3. Barker, C. "PEP 485: A Function for testing approximate equality". https://peps.python.org/pep-0485/ (accessed 2026-12-08). The design discussion behind `math.isclose`, including why the default absolute tolerance is zero and the behaviour near zero.
4. Batchelder, N. "Getting Started Testing". https://nedbatchelder.com/text/test0.html (accessed 2026-12-08). A talk-length walk from no tests, through `unittest`, to pytest, on one small example; a second telling of the testing half of this lesson.
5. pytest development team. "Get Started", pytest documentation. https://docs.pytest.org/en/stable/getting-started.html (accessed 2026-12-08). The runner this repository uses; shows the same ideas with plain `assert` statements and its own failure reports.

**Unverified**

- The statement in the worked solution of Problem 2 that a traceback entry of the form `name = call(...)` or `return call(...)` is printed without `~` and `^` marks is an observation from the runs in this lesson under Python 3.13.5. No documentation page was found that states the rule, so it is reported as observed behaviour only.

[Previous lesson](034_functions_scope_and_contracts.md) · [Next lesson](036_files_and_data_validation.md) · [Course map](../../COURSE_MAP.md)
