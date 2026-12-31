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
# # Prereq 035 workbench: errors, modules and meaningful tests
#
# Companion to [lesson 035](../../prereq/lessons/04_python/035_errors_modules_and_testing.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the fields that are parsed, the program whose call stack is drawn, the inputs sent through `try`/`except`/`else`, the parameter and step of the restore experiment, the batch size of the staircase plot, the tolerance of the closeness band, and the mutants a test suite is run against. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. Every file is written inside one temporary folder, which the last cell removes.

# %% [markdown]
# ## Step 0: imports, the lesson's figure script, and two helpers
#
# This cell loads the tools. The lesson's figures are drawn by `code/prereq_steps/figures/f035.py`; the cell loads that file by its path. It also defines two helpers. `show(draw, ...)` draws one of the lesson's figures with your settings. `run_program(name, source)` writes `source` into a file in the temporary folder and runs it as a program; if the program raises, the helper prints the traceback entries that belong to that file, with the folder removed, so that the output is the same on every machine.
#
# **Syntax preview.** `from ... import ...` selects a name from a module. `try` attempts a block; `except SomeError as error` handles that exception type and names the exception object. `type(error).__name__` gives its class name; `.rstrip("\n")` removes trailing newline characters. The lesson explains these helpers before its first run.
#
# **Say it aloud:** "import traceback" makes the module `traceback` available under that name.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import io
import math
import os
import re
import runpy
import shutil
import sys
import tempfile
import traceback
import unittest
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f035.py"
spec = importlib.util.spec_from_file_location("f035", script)
f035 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f035)

TMP = Path(tempfile.mkdtemp(prefix="pq035_"))
sys.path.insert(0, str(TMP))          # so that modules written into TMP can be imported


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def run_program(name, source):
    """Write source to TMP/name and run it as a program. Return the caught exception, or None."""
    path = TMP / name
    path.write_text(source)
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SyntaxError as error:
        print("SyntaxError:", error.msg, "| line", error.lineno, "|", error.text.rstrip("\n"))
        return error
    except Exception as error:
        own = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename == str(path)]
        text = "Traceback (most recent call last):\n" + "".join(traceback.format_list(own))
        text = text + "".join(traceback.format_exception_only(error))
        print(text.replace(str(TMP) + os.sep, "").rstrip("\n"))
        error.own_frames = own
        return error
    return None


print(sorted(name.strip("_") for name in dir(f035) if name.startswith("_") and not name.startswith("__")))

# %% [markdown]
# **What to notice.** Five figure functions. Nothing was drawn yet. `TMP` is a new empty folder; every file this notebook writes goes there.

# %% [markdown]
# ## Step 1: three levels of error
#
# The cell runs three small programs. The first has a syntax error on its second line. The second is legal and fails while running. The third runs to the end and computes the wrong quantity.
#
# **Say it aloud:** "syntax error: expected a colon" means Python could not read the text as a program. "value error: invalid literal for int" means one operation failed while the program was running.
#
# **Predict first:** each of the first two programs starts with `print("line 1 ran")`. For which of them will that text appear?

# %%
broken = 'print("line 1 ran")\nif 5 > 3\n    print("yes")\n'              # <- edit me: add the colon
run_program("level1.py", broken)
print("---")
failing = 'print("line 1 ran")\nvalue = int("bad")\nprint("line 3 ran")\n'  # <- edit me: change "bad" to "12"
run_program("level2.py", failing)
print("---")
correct_a, total_a = 1, 10       # <- edit me
correct_b, total_b = 45, 90      # <- edit me
mean_of_percentages = (100 * correct_a / total_a + 100 * correct_b / total_b) / 2
pooled = 100 * (correct_a + correct_b) / (total_a + total_b)
print("mean of the two percentages:", mean_of_percentages, "| pooled rate:", pooled)

# %% [markdown]
# **What to notice.** The first program printed nothing of its own: a syntax error stops the whole file before its first line runs. The second printed `line 1 ran` and then failed on its line 2; its line 3 never ran. The third raised nothing and printed two different numbers, 30.0 and 46.0. Python cannot tell you which one answers your question.

# %% [markdown]
# ## Step 2: an exception travels back through the callers
#
# Three functions call each other. Each prints when it starts and when it finishes normally. The last field is not a number.
#
# **Say it aloud:** "`parse_seconds` raised a ValueError; it propagated through `total_seconds` and `report`."
#
# **Predict first:** which of the three "finished normally" lines will be missing for the bad field?

# %%
fields = ["1.5", "fast"]     # <- edit me: try ["1.5", "2.0"], or put the bad field first

program = (
    "def parse_seconds(text):\n"
    "    print('    parse_seconds starts with', repr(text))\n"
    "    value = float(text)\n"
    "    print('    parse_seconds finished normally')\n"
    "    return value\n"
    "\n"
    "def total_seconds(fields):\n"
    "    print('  total_seconds starts')\n"
    "    total = 0.0\n"
    "    for field in fields:\n"
    "        total = total + parse_seconds(field)\n"
    "    print('  total_seconds finished normally')\n"
    "    return total\n"
    "\n"
    "def report(fields):\n"
    "    print('report starts')\n"
    "    result = total_seconds(fields)\n"
    "    print('report finished normally')\n"
    "    return result\n"
    "\n"
    "report(" + repr(fields) + ")\n"
)
caught = run_program("travel.py", program)
print("caught by the notebook:", type(caught).__name__)

# %% [markdown]
# **What to notice.** For `"fast"` no function prints "finished normally": each frame was abandoned at the line it had reached. The displayed traceback lists the program's frames, outermost first: `<module>` line 21, `report` line 17, `total_seconds` line 11, `parse_seconds` line 3. The helper filters out its own frame and the `runpy` frames. In general, an exception traceback records its propagation path, not every active caller: a handler inside a function leaves that function's callers out. Read this display from the bottom: what (`ValueError`, with the text `'fast'`), where (line 3), how it got there (the entries above).

# %% [markdown]
# ## Step 3: draw the call stack of the exception you caught
#
# The cell takes the frames recorded on the exception from Step 2 and draws them with the lesson's figure function. The picture is built from your run: change `fields` or the program in Step 2 and run both cells again.
#
# **Say it aloud:** "calls go down the page; the exception travels up the page, toward the callers."
#
# **Predict first:** how many boxes will the picture have, and which one holds the failing line?

# %%
if caught is None:
    print("Step 2 raised nothing, so there is no stack to draw. Put a bad field back.")
else:
    frames = [(frame.name, "line " + str(frame.lineno) + ":  " + frame.line) for frame in caught.own_frames]
    frames.insert(0, ("run_program", 'runpy.run_path(..., run_name="__main__")'))
    show(f035._call_stack, frames=frames, handler_index=0, exception_name=type(caught).__name__)

# %% [markdown]
# **What to notice.** Five boxes: the helper that catches the exception, followed by the four frames from your program in traceback order. The bottom box is where `float(text)` failed. The dashed arrows climb through every frame without a handler. The top box is `run_program`, where the handler sits; intervening `runpy` library frames are omitted.

# %% [markdown]
# ## Step 4: read a traceback from the bottom up
#
# The cell prints the traceback of Step 2 again with a number in front of each line, so that you can point at lines.
#
# **Say it aloud:** last line first: "value error: could not convert string to float". Then the entry above it: "line three, in parse seconds".
#
# **Predict first:** which numbered line answers "what happened", and which two lines answer "where"?

# %%
if caught is not None:
    text = "Traceback (most recent call last):\n" + "".join(traceback.format_list(caught.own_frames))
    text = text + "".join(traceback.format_exception_only(caught))
    lines = text.replace(str(TMP) + os.sep, "").rstrip("\n").split("\n")
    for number, line in enumerate(lines, start=1):
        print(str(number).rjust(2), "|", line)

# %% [markdown]
# **What to notice.** The last numbered line is the exception type and message: what happened. The two lines above it are the innermost entry: where. Each pair of lines above that is one caller. The first line only reminds you of the order: most recent call last.

# %% [markdown]
# ## Step 5: the common exception types
#
# The cell performs five failing operations and prints the type and message of each exception.
#
# **Say it aloud:** "type error: wrong kind of object. Value error: right kind, unacceptable content. Index error: no such position. Key error: no such key."
#
# **Predict first:** write the exception type for each of the five expressions before you run.

# %%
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
print("IndexError and KeyError are kinds of LookupError:", issubclass(IndexError, LookupError), issubclass(KeyError, LookupError))

# %% [markdown]
# **What to notice.** `"3" + 4` is a `TypeError` (the kind is wrong). `int("3.5")` is a `ValueError` (text is the right kind; this text is not a whole number). The message of a `KeyError` is only the missing key.

# %% [markdown]
# ## Step 6: the route through try, except and else
#
# The lesson's `parse_count` with a letter printed at each decision point.
#
# **Say it aloud:** "try: count gets parse count of text. Except value error: rejected. Else: accepted."
#
# **Predict first:** write the route of letters for each input: `"3"`, `"-2"`, `"bad"`.

# %%
def parse_count(text):
    print("  A. int(text) is attempted for", repr(text))
    value = int(text)
    print("  B. int(text) returned", value)
    if value < 0:
        print("  C. negative, so raise ValueError")
        raise ValueError("count must be nonnegative")
    print("  D. return", value)
    return value

for text in ("3", "-2", "bad"):       # <- edit me: add " 7 ", "0", "3.0"
    try:
        count = parse_count(text)
    except ValueError as error:
        print("  E. except clause; message:", error)
        print("rejected", text)
    else:
        print("  F. else clause")
        print("accepted", count)

# %% [markdown]
# **What to notice.** Routes: A B D F, then A B C E, then A E. The two rejections come from different lines: `-2` from the explicit check, `bad` from `int` itself. One handler serves both because both raise `ValueError`.

# %% [markdown]
# ## Step 7: which clauses run (the lesson's grid)
#
# The cell draws the grid of the lesson: three cases, five parts of a `try` statement.
#
# **Say it aloud:** "except and else never both run; finally always runs."
#
# **Predict first:** in the third row (an exception of a type the clause does not name), does the line after the statement run?

# %%
show(f035._try_paths)

# %% [markdown]
# **What to notice.** Third row, last cell: skipped. The exception is still travelling, so nothing after the statement runs in this function.

# %% [markdown]
# ## Step 8: what a broad handler hides
#
# Three ways to total a list of fields: turn every failure into zero; wrap everything in `except Exception`; or catch only `ValueError` on only the conversion and record each rejection.
#
# **Say it aloud:** "catch the narrowest type on the narrowest region, and count what you reject."
#
# **Predict first:** version 2 has three valid fields that sum to 12 and a misspelled name. What total does it print?

# %%
fields = ["3", "bad", "4", ""]      # <- edit me

total = 0
for text in fields:
    try:
        total = total + int(text)
    except Exception:
        total = total + 0
print("version 1 total:", total, "from", len(fields), "fields, no warning")

total = 0
for text in ["3", "5", "4"]:
    try:
        value = int(text)
        total = totl + value        # the name totl does not exist
    except Exception:
        pass
print("version 2 total:", total, "for three valid fields")

total = 0
rejected = []
for position, text in enumerate(fields):
    try:
        value = int(text)
    except ValueError as error:
        rejected.append((position, text, str(error)))
    else:
        total = total + value
print("version 3 total:", total, "| accepted:", len(fields) - len(rejected), "| rejected:", len(rejected))
for item in rejected:
    print("  rejected field", item)

# %% [markdown]
# **What to notice.** Version 1 reports 7 from four fields and hides that two were not numbers. Version 2 prints 0: the `NameError` from the misspelling was swallowed on every pass. Version 3 gives the same total as version 1 and also says what it rejected and why.

# %% [markdown]
# ## Step 9: finally runs on every way out
#
# One function, three ways to leave its `try` block.
#
# **Say it aloud:** "finally does not catch; it runs, and then the exception continues."
#
# **Predict first:** for the case `"return"`, which is printed first: `finally runs` or the returned value?

# %%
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

for case in ("normal", "return", "exception"):     # <- edit me: reorder, or remove one
    try:
        print("  result:", run(case))
    except ValueError as error:
        print("  the exception still reached the caller:", error)

# %% [markdown]
# **What to notice.** `finally runs` appears in all three cases. For `"return"` it appears before the result: the value is ready, then `finally` runs, then the function returns. For `"exception"` the caller still receives the exception.

# %% [markdown]
# ## Step 10: perturb, fail, restore
#
# The cell changes a parameter, runs an evaluation that fails, and looks at the parameter afterwards, without and with `finally`. Then it draws the lesson's picture for your numbers.
#
# **Say it aloud:** "whatever happens in the try block, put the original value back before leaving."
#
# **Predict first:** after the failure, what does `parameters[0]` hold in each version?

# %%
original_value = 2.0     # <- edit me
step = 0.1               # <- edit me

def failing_loss(parameters):
    raise ValueError("simulated evaluation failure")

parameters = [original_value]
original = parameters[0]
try:
    parameters[0] = original + step
    failing_loss(parameters)
    parameters[0] = original
except ValueError:
    print("without finally:", parameters[0])

parameters = [original_value]
original = parameters[0]
try:
    try:
        parameters[0] = original + step
        failing_loss(parameters)
    finally:
        parameters[0] = original
except ValueError:
    print("with finally:   ", parameters[0])

show(f035._finally_restore, original=original_value, step=step)

# %% [markdown]
# **What to notice.** Without `finally` the parameter stays perturbed (2.1 for the starting numbers). With `finally` it is back at the original. In the picture the two lines differ only at the last moment, which is why a test of the success route cannot tell the two versions apart.

# %% [markdown]
# ## Step 11: what import does
#
# The cell writes a module file into the temporary folder and imports it in three forms.
#
# **Say it aloud:** "import loads a module and binds a name. Nothing is pasted."
#
# For this new module file, Python creates and caches the module object in `sys.modules` before running its top level. After successful execution, it binds the importing name. A failed load removes the failing module from the cache. Later imports reuse the cached object. Default finders try built-in and frozen modules before `sys.path`; this notebook explicitly puts `TMP` first in that path.
#
# **Predict first:** the module's first line is a `print`. How many times will it appear, given that the cell imports the module three times?

# %%
(TMP / "pq035_metrics.py").write_text(
    'print("    [pq035_metrics.py: top-level line runs]")\n'
    "\n"
    "def pooled_rate(correct, total):\n"
    "    return correct / total\n"
    "\n"
    'UNIT = "fraction"\n'
)

print("loaded before:", "pq035_metrics" in sys.modules)
import pq035_metrics
print("loaded after:", "pq035_metrics" in sys.modules)
import pq035_metrics
from pq035_metrics import pooled_rate
import pq035_metrics as m
print("pooled_rate is pq035_metrics.pooled_rate:", pooled_rate is pq035_metrics.pooled_rate)
print("m is pq035_metrics:", m is pq035_metrics)
print("module's own __name__:", pq035_metrics.__name__)
print("the name UNIT exists in this notebook:", "UNIT" in globals())
print("reached through the module:", pq035_metrics.UNIT, "|", m.pooled_rate(46, 100))   # <- edit me

# %% [markdown]
# **What to notice.** The bracketed line appears once (if you run this cell a second time it does not appear at all: the module is already in `sys.modules`). The three forms bind three names to objects that already exist; `is` shows that nothing was copied. `UNIT` is not a name in the notebook; it is reached as `pq035_metrics.UNIT`.

# %% [markdown]
# ## Step 12: the main guard
#
# The cell writes one file and uses it twice: imported as a module, then executed with `run_name="__main__"`. A **main guard** is `if __name__ == "__main__":` around the starting action. Setting that name makes the condition true, as starting the file with Python would, but execution stays inside this notebook process. Without the argument, `runpy.run_path` would set the name to `"<run_path>"` and skip the guarded action.
#
# **Say it aloud:** "if dunder name equals dunder main: this file is the program that was started."
#
# **Predict first:** in which of the two uses does `main()` run?

# %%
(TMP / "pq035_train_tool.py").write_text(
    "def steps_needed(records, size):\n"
    "    return (records + size - 1) // size\n"
    "\n"
    "def main():\n"
    '    print("    main() started: this would launch a long run")\n'
    "\n"
    'print("    the file sees __name__ =", repr(__name__))\n'
    'if __name__ == "__main__":\n'
    "    main()\n"
)
print("A. imported:")
import pq035_train_tool
print("   helper:", pq035_train_tool.steps_needed(9, 4))     # <- edit me
print("B. run as a program:")
result = runpy.run_path(str(TMP / "pq035_train_tool.py"), run_name="__main__")

# %% [markdown]
# **What to notice.** Imported, the file sees its own module name and `main()` does not run. Run as a program, it sees `'__main__'` and `main()` runs. (On a second run of this cell, part A prints no "the file sees" line, because the module is already loaded.) The lesson's shadowing experiment is not repeated here: a notebook has already imported many standard modules, so a local file of the same name would not be picked up in the same way. Run that snippet from the lesson as a file.

# %% [markdown]
# ## Step 13: oracles for the batching function, and the staircase
#
# The cell tests the correct formula and floor division against expected values worked out by hand, then draws both formulas.
#
# **Say it aloud:** "given nine records and size four, I expect three, because two batches hold only eight."
#
# **Predict first:** at which record counts do the two formulas agree for batch size 4?

# %%
size = 4          # <- edit me (then redo the hand table for your size)
marked = 9        # <- edit me: the record count the picture points at

def batches(records, size):
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return (records + size - 1) // size

def smallest_cover(records, size):
    """The contract, by search: the smallest b with b * size >= records."""
    b = 0
    while b * size < records:
        b = b + 1
    return b

print("records expected formula floor")
for records in (0, 1, size, 2 * size, 2 * size + 1):
    expected = smallest_cover(records, size)
    print(str(records).rjust(7), str(expected).rjust(8), str(batches(records, size)).rjust(7), str(records // size).rjust(5))
show(f035._ceiling_staircase, size=size, marked=marked)

# %% [markdown]
# **What to notice.** The column "expected" comes from the contract by search, not from the formula: that is what makes it an oracle. The formula column agrees with it on every row. Floor division agrees only at exact multiples of the size. In the picture the circles and crosses coincide only there.

# %% [markdown]
# ## Step 14: assert disappears under optimization
#
# The cell compiles one function at optimization level 0 and at level 1 and calls it with an empty list.
#
# **Say it aloud:** "assert is a debugging aid; validation is an if with a raise."
#
# **Predict first:** which exception does each level produce?

# %%
source = (
    "def mean_seconds(values):\n"
    "    assert len(values) > 0, 'no measurements'\n"
    "    return sum(values) / len(values)\n"
)
for level in (0, 1):
    namespace = {}
    exec(compile(source, "checks.py", "exec", optimize=level), namespace)
    try:
        namespace["mean_seconds"]([])       # <- edit me: try [1.5, 2.5]
    except AssertionError as error:
        print("optimize =", level, "-> AssertionError:", error)
    except ZeroDivisionError as error:
        print("optimize =", level, "-> the assert was removed; ZeroDivisionError:", error)

# %% [markdown]
# **What to notice.** At level 0 the assert fires. At level 1 it produced no code, and the function went on to divide by zero. A check that must hold for outside data cannot be an `assert`.

# %% [markdown]
# ## Step 15: the lesson's unittest suite
#
# The cell defines the lesson's three tests, shows what the loader found, runs them and prints the record.
#
# **Say it aloud:** "self dot assert equal: batches of eight and four, and two."
#
# **Predict first:** how many tests will `testsRun` report? How many assertions execute in total?

# %%
class BatchTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(batches(0, 4), 0)
        self.assertEqual(batches(8, 4), 2)
        self.assertEqual(batches(9, 4), 3)        # <- edit me: change 3 to 2 and read the failure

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
result = unittest.TestResult()
suite.run(result)
print("testsRun:", result.testsRun, "| failures:", len(result.failures), "| errors:", len(result.errors))
print("wasSuccessful:", result.wasSuccessful())
for test, text in result.failures + result.errors:
    print(test.id().split(".")[-1], "->", text.rstrip("\n").split("\n")[-1])

# %% [markdown]
# **What to notice.** Three tests, although 3 + 1 + 38 = 42 assertions executed: `testsRun` counts test methods. With the starting values nothing is listed under failures or errors.
#
# `assertRaises(ValueError)` accepts `ValueError` or a subclass, such as `UnicodeError`. If the exact class is required, capture with `with self.assertRaises(ValueError) as caught:` and check `self.assertIs(type(caught.exception), ValueError)` after the block. `caught.exception` is the exception that matched.

# %% [markdown]
# ## Step 16: read a failing run
#
# The cell writes a wrong `batches` and a test file into the temporary folder, discovers the tests, runs them with the text runner and prints the report (folder removed, time replaced). `re.sub` replaces matching text. In the raw string `r"in \d+\.\d+s"`, `r` preserves backslashes for the pattern reader, `\d+` means one or more decimal digits, and `\.` means a literal point. Thus the pattern matches the runner's elapsed-time text.
#
# **Say it aloud:** "With the default TestCase, FAIL records an escaping AssertionError or subclass. ERROR records another unexpected exception, such as TypeError." A failed assertion can report a wrong value, changed state or a missing expected exception. An `AssertionError` raised directly by the code under test is also a failure, including when it escapes an `assertRaises(ValueError)` block.
#
# **Predict first:** the implementation is floor division with no type check. Which of the three tests is ok, which fails, which errors?

# %%
(TMP / "pq035_batching.py").write_text(
    "def batches(records, size):\n"
    "    if size <= 0:\n"
    "        raise ValueError('invalid batch size')\n"
    "    return records // size\n"                    # <- edit me: repair the formula, then run again
)
(TMP / "test_pq035_batching.py").write_text(
    "import unittest\n"
    "from pq035_batching import batches\n"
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
for name in ("pq035_batching", "test_pq035_batching"):
    sys.modules.pop(name, None)                       # so that an edited file is imported again
importlib.invalidate_caches()
found = unittest.defaultTestLoader.discover(str(TMP), pattern="test_pq035*.py")
stream = io.StringIO()
outcome = unittest.TextTestRunner(stream=stream, verbosity=2).run(found)
report = stream.getvalue().replace(str(TMP) + os.sep, "")
print(re.sub(r"in \d+\.\d+s", "in <time>s", report).rstrip("\n"))
print("exit status a runner should give:", 0 if outcome.wasSuccessful() and outcome.testsRun > 0 else 1)

# %% [markdown]
# **What to notice.** One `ok`, one `FAIL`, one `ERROR`. The FAIL block ends `AssertionError: 2 != 3`: the function returned 2 and the hand answer is 3. The ERROR block ends with a `TypeError` raised on line 2 of the implementation: text was rejected by accident, with the wrong type, because the type check is missing. Read each traceback from its last line.

# %% [markdown]
# ## Step 17: zero failures can mean zero tests
#
# Two test classes with the same assertion. In the first the method name does not start with `test`.
#
# **Say it aloud:** "before I say the tests pass, I say how many ran."
#
# **Predict first:** the function is wrong. What does the first class report for `wasSuccessful`?

# %%
def wrong_batches(records, size):
    return records // size

class BatchChecks(unittest.TestCase):
    def check_one_beyond_multiple(self):          # <- edit me: rename to test_one_beyond_multiple
        self.assertEqual(wrong_batches(9, 4), 3)

class BatchTestsNamed(unittest.TestCase):
    def test_one_beyond_multiple(self):
        self.assertEqual(wrong_batches(9, 4), 3)

for case in (BatchChecks, BatchTestsNamed):
    record = unittest.TestResult()
    unittest.defaultTestLoader.loadTestsFromTestCase(case).run(record)
    print(case.__name__, "| testsRun:", record.testsRun, "| failures:", len(record.failures),
          "| wasSuccessful:", record.wasSuccessful())

# %% [markdown]
# **What to notice.** The first class ran 0 tests and is "successful". The second ran 1 and failed. Success with zero tests is not evidence.

# %% [markdown]
# ## Step 18: closeness needs a tolerance
#
# The cell applies the finite-input rule for `math.isclose` and draws the acceptance band. Use finite values and finite nonnegative tolerances here. NaN is never close to anything, including itself; an infinity is close only to the same infinity. Those special cases need separate rules, so the inequality alone does not implement them.
#
# **Say it aloud:** "For finite values with zero absolute tolerance, close means: the distance is at most the relative tolerance times the larger size."
#
# **Predict first:** expected 4.0, computed 4.3. Is it accepted with `rel_tol=0.1`? With `rel_tol=0.01`?
#
# **Derive the band on paper.** For expected 4, relative tolerance `r` between 0 and 1, and `abs_tol=0`, the rule is `|x − 4| <= r × max(4, |x|)`. Negative `x` cannot pass: its distance is larger than either magnitude. For `0 <= x <= 4`, the rule is `4 − x <= 4r`, hence `x >= 4(1 − r)`. For `x >= 4`, it is `x − 4 <= rx`, hence `(1 − r)x <= 4`, or `x <= 4/(1 − r)`. With `r=0.1` the edges are 3.6 and `40/9 ≈ 4.444`; with `r=0.01` they are 3.96 and `400/99 ≈ 4.040`. The picture rounds endpoints to three decimal places; binary floats can also round comparisons at an edge.

# %%
expected, computed = 4.0, 4.3      # <- edit me (keep both finite and expected positive for this figure)
loose, tight = 0.1, 0.01           # <- edit me (each must be strictly between 0 and 1)

print("0.1 + 0.2 == 0.3:", 0.1 + 0.2 == 0.3, "| isclose:", math.isclose(0.1 + 0.2, 0.3))
for rel_tol in (loose, tight):
    distance = abs(expected - computed)
    allowed = rel_tol * max(abs(expected), abs(computed))
    print("rel_tol", rel_tol, "| distance", round(distance, 12), "| allowed", round(allowed, 12),
          "| by the rule:", distance <= allowed, "| math.isclose:", math.isclose(expected, computed, rel_tol=rel_tol))
print("isclose(1e-12, 0.0):", math.isclose(1e-12, 0.0), "| with abs_tol=1e-9:", math.isclose(1e-12, 0.0, abs_tol=1e-9))
show(f035._isclose_band, expected=expected, wrong=computed, loose=loose, tight=tight)

# %% [markdown]
# **What to notice.** For these finite inputs, the rule written out by hand gives the same verdicts as `math.isclose`. With the starting numbers the loose tolerance accepts a value that is 7.5 percent too large. Against exactly zero, with relative tolerance below 1 and `abs_tol=0`, no finite nonzero value passes. Whether a small result should count as close to zero depends on its units, scale and required accuracy; use those to choose an absolute tolerance.

# %% [markdown]
# ## Step 19: a gradient check tests the derivative, not the forward code
#
# The forward code should compute a mean of squares and computes a sum. The cell compares two slope formulas with the numeric slope, then compares the forward value with a hand calculation.
#
# An analytic slope is an exact formula for the local slope. A finite difference estimates it from nearby function values.
#
# **Derive formula A on paper.** For one target, put `a=p−t` and choose nonzero `h`. The two squares are `(a+h)²=a²+2ah+h²` and `(a−h)²=a²−2ah+h²`. Subtract to get `4ah`; divide by `2h` to get `2a=2(p−t)`. This central difference does not depend on `h`. The forward quotient is `((a+h)²−a²)/h=2a+h`, which approaches `2a` as `h` shrinks to zero, establishing the local slope too. For three targets, subtracting the sums adds their three differences, and dividing by `2h` distributes over that sum. Thus the three slopes add. At `p=4` they are 6, 4 and −4, with sum 6. The intended mean would divide both value and slope by 3.
#
# **Say it aloud:** "the analytic slope agrees with the finite-difference slope of this forward code, at this parameter value."
#
# **Predict first:** by hand, at `p = 4` with targets 1, 2 and 6: the sum of squares, the intended mean, and the slope of the sum.

# %%
targets = [1.0, 2.0, 6.0]      # <- edit me
p = 4.0                        # <- edit me

def forward_wrong(p):
    return sum((p - t) ** 2 for t in targets)          # bug: no division by len(targets)

def slope_a(p):
    return sum(2 * (p - t) for t in targets)           # derived correctly from the buggy forward

def slope_b(p):
    return sum((p - t) for t in targets)               # a second bug: the factor 2 is missing

step_size = 1e-5
numeric = (forward_wrong(p + step_size) - forward_wrong(p - step_size)) / (2 * step_size)
print("numeric slope:", round(numeric, 6))
print("formula A:", slope_a(p), "| agrees:", math.isclose(numeric, slope_a(p), rel_tol=1e-6))
print("formula B:", slope_b(p), "| agrees:", math.isclose(numeric, slope_b(p), rel_tol=1e-6))
by_hand = sum((p - t) ** 2 for t in targets) / len(targets)
print("forward code:", forward_wrong(p), "| intended mean:", round(by_hand, 6))

# %% [markdown]
# **What to notice.** Formula A passes the gradient check although the forward code is wrong: the two sides of the check share the forward code. Formula B fails, which is what the check is for. Only the comparison with an independently computed forward value shows the missing division. (In this cell the "intended mean" line reuses the same expression with the division added; on paper, compute it yourself: 9 + 4 + 4 = 17, and 17 / 3.)

# %% [markdown]
# ## Step 20: how many wrong versions does a suite pass?
#
# The cell runs the lesson's three tests, and then an extended suite, against the correct `batches` and five wrong versions.
#
# **Say it aloud:** "a test I have never seen fail has not yet shown that it can."
#
# **Predict first:** which of the five wrong versions survive the lesson's three tests?

# %%
def correct(records, size):
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return (records + size - 1) // size

def mutant_floor(records, size):
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return records // size

def mutant_plus_size(records, size):
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return (records + size) // size

def mutant_no_size_check(records, size):
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    return (records + size - 1) // size

def mutant_negative_records(records, size):
    if type(records) is not int:
        raise ValueError("invalid record count")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid batch size")
    return (records + size - 1) // size

def mutant_bool_size(records, size):
    if type(records) is not int or records < 0:
        raise ValueError("invalid record count")
    if size <= 0:
        raise ValueError("invalid batch size")
    return (records + size - 1) // size

def make_suite(function, extended):
    class LessonTests(unittest.TestCase):
        def test_boundaries(self):
            self.assertEqual(function(0, 4), 0)
            self.assertEqual(function(8, 4), 2)
            self.assertEqual(function(9, 4), 3)

        def test_invalid_size(self):
            with self.assertRaises(ValueError):
                function(3, 0)

        def test_minimal_cover(self):
            for records in range(1, 20):
                count = function(records, 4)
                self.assertGreaterEqual(count * 4, records)
                self.assertLess((count - 1) * 4, records)

    class ExtraTests(unittest.TestCase):
        def test_negative_records_rejected(self):
            with self.assertRaises(ValueError):
                function(-1, 4)

        def test_bool_size_rejected(self):
            with self.assertRaises(ValueError):
                function(3, True)

    built = unittest.defaultTestLoader.loadTestsFromTestCase(LessonTests)
    if extended:
        built.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ExtraTests))
    return built

versions = [correct, mutant_floor, mutant_plus_size, mutant_no_size_check,
            mutant_negative_records, mutant_bool_size]       # <- edit me: write a sixth mutant and add it
for extended in (False, True):
    print("extended suite" if extended else "lesson's three tests")
    for version in versions:
        record = unittest.TestResult()
        make_suite(version, extended).run(record)
        print("  ", version.__name__.ljust(24), "passes" if record.wasSuccessful() else "caught",
              "| run", record.testsRun, "| failures", len(record.failures), "| errors", len(record.errors))

# %% [markdown]
# **What to notice.** The lesson's three tests pass two wrong versions: one accepts negative integer counts and one accepts `True` as a size. The latter also accepts positive floats and fractions, and raises the wrong exception type for text or `None`; it still rejects `False` and nonpositive floats with `ValueError`. No original test exercises those missing rejection rules. With two rejection tests added, every listed wrong version is caught and the correct one still passes.
#
# **Trace the Boolean case.** `bool` is a subclass of `int`; `True` acts as 1 in arithmetic, so `True <= 0` is false and `(3 + True − 1) // True = 3`. Its exact type is still `bool`, so `type(size) is not int` rejects it. Text such as `"four"` cannot be compared numerically with zero.

# %% [markdown]
# ## Try it 1
#
# Predict the letters printed by `classify("2.5")`, `classify("-1")` and `classify("two")`, in order. Then run the cell.

# %%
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

answers = [classify(text) for text in ("2.5", "-1", "two")]
print(answers)
assert answers == ["nonnegative", "negative", "not a number"]

# %% [markdown]
# **Worked answer.** `"2.5"`: no exception, so `else` prints B; the number is not negative; `finally` prints C; the line after the statement prints D. `"-1"`: B, then `return "negative"` begins, `finally` prints C, and D is skipped. `"two"`: `float` raises, the handler prints A and begins to return, `finally` prints C. Letters: B C D, B C, A C.

# %% [markdown]
# ## Try it 2
#
# The program below fails. Read its traceback from the bottom and say: what happened, where, and which line of the program holds the wrong value.

# %%
config_program = (
    "def learning_rate(config):\n"
    "    return config['optimizer']['lr']\n"
    "\n"
    "def build_optimizer(config):\n"
    "    rate = learning_rate(config)\n"
    "    return ('sgd', rate)\n"
    "\n"
    "config = {'optimizer': {'learning_rate': 0.001}, 'steps': 100}\n"
    "build_optimizer(config)\n"
)
problem = run_program("config_demo.py", config_program)
assert type(problem) is KeyError and problem.args == ("lr",)

# %% [markdown]
# **Worked answer.** What: `KeyError: 'lr'`, a dictionary has no key `'lr'`. Where: line 2, in `learning_rate`. How: line 9 called `build_optimizer`, whose line 5 called `learning_rate`. The wrong value is not on any of those lines: the dictionary was written on line 8 with the key `'learning_rate'`. Line 2 and line 8 disagree about the key's name. Substituting a default with `.get("lr", 0.001)` would hide the disagreement.

# %% [markdown]
# ## Try it 3
#
# Write the mean function of the lesson's Checkpoint and four tests: a hand-calculated case, one element, the empty-input policy, input preservation. The cell checks that all four ran and passed.

# %%
def mean(values):
    if len(values) == 0:
        raise ValueError("mean of no values is undefined")
    total = 0
    for value in values:
        total = total + value
    return total / len(values)

class MeanTests(unittest.TestCase):
    def test_hand_calculated(self):
        self.assertEqual(mean([2, 3, 7]), 4)            # (2 + 3 + 7) / 3 = 12 / 3 = 4, on paper

    def test_one_element(self):
        self.assertEqual(mean([Fraction(5, 12)]), Fraction(5, 12))

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            mean([])

    def test_input_not_changed(self):
        values = [7, 2, 3]
        mean(values)
        self.assertEqual(values, [7, 2, 3])

record = unittest.TestResult()
unittest.defaultTestLoader.loadTestsFromTestCase(MeanTests).run(record)
print("testsRun:", record.testsRun, "| failures:", len(record.failures), "| errors:", len(record.errors))
assert record.wasSuccessful() and record.testsRun == 4

# %% [markdown]
# **Worked answer.** Each test has its own oracle: paper arithmetic; the boundary where the mean is the only value; the documented rejection rule; a fresh literal to compare the unsorted input list with. An in-place sort changes this order, so the preservation test can detect it. The final `assert` checks the count as well as success, so an empty run cannot pass. The suite says nothing about whether the values were measured correctly.

# %% [markdown]
# ## Try it 4
#
# Eight labels, eight predictions, three of them missing. Compute the accuracy over all examples and over answered examples, and count the missing ones. Do not use an exception handler.

# %%
labels      = ["cat", "dog", "cat", "dog", "cat", "dog", "cat", "dog"]
predictions = ["cat", "dog", "cat", None,  "cat", None,  "dog", None]

correct_count = 0
missing = 0
for prediction, label in zip(predictions, labels):
    if prediction is None:
        missing = missing + 1
    elif prediction == label:
        correct_count = correct_count + 1
total_count = len(labels)
print("correct", correct_count, "| missing", missing, "| total", total_count)
print("over all:", Fraction(correct_count, total_count), "| over answered:", Fraction(correct_count, total_count - missing))
assert (correct_count, missing) == (4, 3)

# %% [markdown]
# **Worked answer.** Four correct, one wrong, three missing. Over all eight: 4/8 = 1/2. Over the five answered: 4/5. A loop that skips failures with `except Exception: continue` reports 4/5 under the name "accuracy" and never mentions the three missing answers, all of which have the label `dog`.

# %% [markdown]
# ## Try it 5
#
# Decide by the written rule whether 99.5 is close to 100.0 with `rel_tol=0.01`, and whether 0.0005 is close to 0.0 with `abs_tol=0.001`. Then confirm with `math.isclose`.

# %%
for a, b, rel_tol, abs_tol in ((100.0, 99.5, 0.01, 0.0), (0.0005, 0.0, 1e-9, 0.001)):
    distance = abs(a - b)
    allowed = max(rel_tol * max(abs(a), abs(b)), abs_tol)
    by_rule = distance <= allowed
    print(a, b, "| distance", distance, "| allowed", allowed, "| close:", by_rule)
    assert by_rule == math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)

# %% [markdown]
# **Worked answer.** First pair: distance 0.5; allowed `0.01 × 100.0 = 1.0`; `0.5 <= 1.0`, close. Second pair: distance 0.0005; the relative allowance is about `5e-13`, the absolute allowance is 0.001, and the larger is 0.001; `0.0005 <= 0.001`, close. Without the absolute tolerance the second pair would not be close.

# %% [markdown]
# ## Clean up
#
# The cell removes the temporary folder and takes it off the import search path.
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
sys.path.remove(str(TMP))
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/04_python/035_errors_modules_and_testing.md) and work its "More practice, fully worked" section on paper.
