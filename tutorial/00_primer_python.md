# Day 0 primer: Python

> **Time:** ~90 min · **You need:** your x86 workstation (called “the laptop” here), this repository and its `.venv/bin/python`; SSH access to `learner@192.0.2.11` for one read-only Spark check · **Deep dive:** Chapter 4 §§4.3–4.4, §4.7, §4.9; Chapter 19; prereq lessons 031–036 and 059–064. · notebook: [notebooks/nb00p_python.ipynb](../notebooks/nb00p_python.ipynb)

Learn to read and change Python, the language of this tutorial’s examples. The environment primer handles package setup; this session uses the existing interpreter. You do not need attention mathematics yet. Spend the first part on the tour, thirty minutes on guided reading, then measure and recall. Run terminal commands from `/home/learner/Research/file.transformer` on the laptop; the Spark checkout is `~/file.transformer`.

## 1. Mental model

> **Model:** Python evaluates expressions, binds names to objects, and executes statements in order, entering indented blocks when their rules say to.
>
> ```text
> source text → Python interpreter → objects and operations → displayed or saved result
>                                  x ─┐
>                                  y ─┴→ one shared list
> ```
>
> **Misconception:** assigning a variable copies its contents, or defining a function immediately runs its body. Assignment binds a name; a call executes a function.
>
> **One-command proof [run here]:** `OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py names`.
> Its recorded output, repeated in entry 2, shows mutation through y affecting x, followed by rebinding y leaving x alone.

An expression produces a value; a statement performs a step. Comments start with `#`. Ask what value is produced, which name keeps it, and which block executes next. **[run here]** means the x86 laptop; **[run on the Spark]** means the remote ARM machine. All output is recorded on 2026-10-06. Timings and error line numbers can vary.

## 2. The 20 things you will use every day

Each entry includes source, the exact invocation, observed output, and a gotcha. `--show` prints a section’s source. `all` runs ordinary sections; failure, pytest, and IPython run separately. Bash fences are terminal commands; do not paste them at a Python `>>>` prompt.

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

### 1. Values and types

A value is data. Its type specifies supported operations: `int` is integer, `float` is a limited-precision number, `bool` is true or false, and `str` is text. `None` represents absence. `type()` inspects type; `print()` displays a value.

```python
count, rate, enabled, missing = 3, 0.5, True, None
print(type(count).__name__, type(rate).__name__)
print(type(enabled).__name__, missing)
print("4" + "2", 4 + 2, 4 / 2)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py types
```

[run here] Recorded output:

```text
int float
bool None
42 6 2.0
```

Gotcha: quotes make numerals into text. Addition joins strings but adds numbers. Decide what an input means before converting it.
### 2. Variables are names for objects

A variable is a name bound to an object, the thing carrying a value. Assignment with `=` binds a name. Mutation changes an existing object, as `append()` does. `is` checks object identity; `==` compares values.

```python
x = [1, 2]
y = x
y.append(3)
print(x, y is x)
y = [9]
print(x, y)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py names
```

[run here] Recorded output:

```text
[1, 2, 3] True
[1, 2, 3] [9]
```

Gotcha: `y = x` shares the list. Rebinding y later leaves x alone. Predict first, following lesson 031 and assessment 04 item 6.
### 3. Strings and f-strings

A string is quoted text. An f-string evaluates expressions inside braces. A method is an operation accessed through an object, such as `.lower()`. `len()` returns length; `:.2f` requests two displayed decimal places.

```python
name = "Spark"
message = f"Hello, {name}!"
print(message)
print(name.lower(), len(name))
print(f"loss={0.125:.2f}")
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py strings
```

[run here] Recorded output:

```text
Hello, Spark!
spark 5
loss=0.12
```

Gotcha: formatting rounds the display, not the stored value. Strings are immutable: lower returns new text rather than changing the original.
### 4. Lists, dictionaries, tuples, and sets

A collection groups values. Lists preserve order and repetition. Dictionaries map unique keys to values. Tuples fix their ordered element references. Sets track distinct membership without positional order. `sorted()` returns a display list; `in` checks membership.

```python
values = [2, 2, 5]
config = {"width": 8, "heads": 2}
shape = (3, 8)
seen = set(values)
print(values, config["heads"], shape)
print(sorted(seen), "width" in config)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py collections
```

[run here] Recorded output:

```text
[2, 2, 5] 2 (3, 8)
[2, 5] True
```

Gotcha: dictionary membership checks keys. Sets discard repetition. A tuple can contain a mutable list. Go deeper: lesson 033 and assessment 04 item 7.
### 5. Indexing and slicing

An index selects a position, counting from zero; negative indices count from the end. A slice uses `start:stop:step`, excluding stop. Missing boundaries use the corresponding ends. `values[:]` copies this outer list.

```python
values = [10, 20, 30, 40]
print(values[0], values[-1])
print(values[1:3], values[::2])
copy = values[:]
copy[0] = 99
print(values, copy)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py slices
```

[run here] Recorded output:

```text
10 40
[20, 30] [10, 30]
[10, 20, 30, 40] [99, 20, 30, 40]
```

Gotcha: nested objects remain shared in a shallow copy. NumPy slices can share storage too. Go deeper: lessons 033 and 061.
### 6. if, for, and while

Control flow is execution order. `if` chooses a branch; `for` visits an iterable, an object offering successive items; `while` repeats while its condition is true. A colon opens a block; consistent indentation groups its statements.

```python
total = 0
for value in (0, 4, -2, 3):
    if value > 0:
        total += value
remaining = 2
while remaining > 0:
    remaining -= 1
print(total, remaining)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py control
```

[run here] Recorded output:

```text
7 0
```

Gotcha: while needs progress toward stopping. This accumulation excludes negatives rather than rejecting them; adapted from assessment 04 item 4.
### 7. Functions, arguments, return, and defaults

A function is a named operation: `def` defines it; a call runs it; `return` supplies its result. Parameters name inputs inside the function; arguments supply them at calls. Defaults supply omitted arguments.

```python
def remember(value, history=None):
    history = [] if history is None else history.copy()
    history.append(value)
    return history
print(remember("a"), remember("b"))
old = ["start"]
print(remember("c", old), old)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py functions
```

[run here] Recorded output:

```text
['a'] ['b']
['start', 'c'] ['start']
```

Gotcha: a default list is shared across calls, because Python evaluates a default value once, when `def` runs ([from docs](https://docs.python.org/3/tutorial/controlflow.html#default-argument-values)). None starts fresh here, and copying preserves supplied lists; adapted from assessment 04 item 9.
### 8. *args and **kwargs

Positional arguments match by position; keyword arguments match by name. In definitions, `*args` collects a tuple and `**kwargs` collects a dictionary. At calls these marks unpack collections into arguments. Their names are conventions.

```python
def describe(*args, **kwargs):
    print(args, kwargs)
describe("loss", 0.5, device="cpu")
settings = {"device": "cpu"}
describe(*["loss", 0.5], **settings)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py variadic
```

[run here] Recorded output:

```text
('loss', 0.5) {'device': 'cpu'}
('loss', 0.5) {'device': 'cpu'}
```

Gotcha: duplicate keyword arguments raise an error. Prefer explicit parameters when required settings should be obvious; trace dictionary keys before unpacking them.
### 9. Comprehensions and range

A comprehension builds a collection by describing an item for each input, optionally filtering with `if`. `range(4)` ends before four. `_` is an ordinary name conventionally used for an ignored value.

```python
squares = [n * n for n in range(4)]
positive = [n for n in (-1, 0, 2) if n > 0]
rows = [[0, 0] for _ in range(3)]
rows[0][1] = 9
print(squares, positive)
print(rows)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py comprehensions
```

[run here] Recorded output:

```text
[0, 1, 4, 9] [2]
[[0, 9], [0, 0], [0, 0]]
```

Gotcha: repeating one nested list shares rows. This comprehension constructs fresh rows; adapted from assessment 04 item 6. Expand dense comprehensions into loops.
### 10. Classes, __init__, and methods

A class describes a kind of object; an instance is one such object. `__init__` initializes state. `self` refers to the instance; attributes store named state. Calling a method supplies self automatically.

```python
class Counter:
    def __init__(self, start=0):
        self.value = start
    def step(self):
        self.value += 1
        return self.value
counter = Counter(2)
print(counter.step(), counter.value)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py classes
```

[run here] Recorded output:

```text
3 3
```

Gotcha: class-level mutable state can be shared. In my_gpt.py, RMSNorm inherits from nn.Module; super initializes its parent. Go deeper: Chapter 4 §4.7.
### 11. Imports, modules, and the main guard

A module is a unit of Python code, commonly a file. `import` binds a module; `from` binds a selected definition; `as` chooses an alias. The standard library consists of modules distributed with Python.

```python
import math
from math import sqrt
import math as m
print(math.sqrt(9), sqrt(9), m.sqrt(9))
print("module:", math.__name__)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py imports
```

[run here] Recorded output:

```text
3.0 3.0 3.0
module: math
```

Gotcha: your math.py can hide the intended import. The main guard `if __name__ == "__main__":` separates direct execution from importing reusable definitions.
### 12. Exceptions and cleanup

An exception reports failure and interrupts execution. `try` surrounds an operation; `except ValueError` handles that failure type. `as error` binds its message-bearing object. `finally` runs cleanup whether the operation succeeded or failed.

```python
try:
    count = int("cat")
except ValueError as error:
    print(type(error).__name__, str(error))
finally:
    print("cleanup ran")
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py exceptions
```

[run here] Recorded output:

```text
ValueError invalid literal for int() with base 10: 'cat'
cleanup ran
```

Gotcha: catch only failures you understand. Substituting zero can hide a failed measurement. Cleanup does not prove correctness; go deeper: lesson 035.
### 13. Files and with

A file stores bytes. A text stream interprets them using an encoding, here UTF-8. `open()` returns a stream; `with` closes it even after failure. `write()` and `read()` transfer text; `strip()` removes boundary whitespace.

```python
from pathlib import Path
path = Path("work/day0/python_note.txt")
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", encoding="utf-8") as stream:
    stream.write("Python on CPU\n")
with path.open(encoding="utf-8") as stream:
    print(stream.read().strip())
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py files
```

[run here] Recorded output:

```text
Python on CPU
```

Gotcha: mode w replaces contents. Use only the practice path. Resource cleanup differs from dataset validation; go deeper: lesson 036.
### 14. argparse in ten lines

A command-line interface accepts terminal settings. `argparse` converts option text into attributes and supplies help and errors. These snippets total ten lines. Explicit argument lists keep them independent of the tour’s own arguments.

```python
import argparse
parser = argparse.ArgumentParser(description="A CPU demo")
parser.add_argument("--width", type=int, default=8)
args = parser.parse_args(["--width", "16"])
print(args.width, type(args.width).__name__)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py cli
```

[run here] Recorded output:

```text
16 int
```

Gotcha: standalone scripts use `parse_args()` to read terminal options. Integer conversion does not guarantee positivity; the benchmark checks that separately.

```python
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--width", type=int, default=8)
args = parser.parse_args([])
print("default width:", args.width)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py cli_args
```

[run here] Recorded output:

```text
default width: 8
```

### 15. dataclass for configuration

A data class receives generated initialization and display behavior for named fields. `@dataclass` is a decorator, an operation transforming the following class. Fields have type hints and defaults; keyword construction identifies changed settings.

```python
from dataclasses import dataclass
@dataclass
class Config:
    width: int = 8
    heads: int = 2
config = Config(width=16)
print(config)
print(config.width)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py dataclass
```

[run here] Recorded output:

```text
Config(width=16, heads=2)
16
```

Gotcha: initialization does not validate constraints. Find GPTConfig in my_gpt.py before reading GPT. Lesson 060 goes deeper into object contracts, promises about accepted operations.
### 16. Type hints describe intent

A type hint describes expected types for readers and checking tools. A colon annotates an input; an arrow annotates the return. Python still executes the body using the actual supplied objects.

```python
def double(value: int) -> int:
    return value * 2
print(double(3))
print(double("ha"))
print("Hints describe intent; this call was not rejected.")
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py hints
```

[run here] Recorded output:

```text
6
haha
Hints describe intent; this call was not rejected.
```

Gotcha: hints enforce neither types, units, nor finiteness; the Python runtime does not enforce annotations ([from docs](https://docs.python.org/3/library/typing.html)). String repetition succeeds here. Outside inputs need runtime validation; adapted from assessment 04 item 12.
### 17. pathlib and JSON

A path identifies a filesystem location; relative paths start at the current working directory. `pathlib.Path` supplies path operations. JSON, JavaScript Object Notation, stores nested values as text. `dumps()` serializes; `loads()` parses.

```python
from pathlib import Path
import json
path = Path("work/day0/python_config.json")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({"width": 8}, allow_nan=False), encoding="utf-8")
loaded = json.loads(path.read_text(encoding="utf-8"))
print(path.as_posix(), loaded["width"])
print(type(loaded).__name__)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py pathjson
```

[run here] Recorded output:

```text
work/day0/python_config.json 8
dict
```

Gotcha: parsing does not validate a schema, the agreed structure and meaning. allow_nan=False rejects nonfinite output only: `nan`, `inf` and `-inf` raise `ValueError` ([from docs](https://docs.python.org/3/library/json.html#json.dump)). Go deeper: lesson 036, assessment 04 item 14.
### 18. NumPy in fifteen lines

NumPy stores numerical arrays indexed along axes. Shape lists axis lengths; dtype specifies stored representation. Broadcasting aligns trailing axes and reuses missing or length-one axes ([from docs](https://numpy.org/doc/stable/user/basics.broadcasting.html)). `*` multiplies entries; `@` sums products along a shared dimension. `.T` transposes this matrix.

```python
import numpy as np
x = np.array([[1., 2.], [3., 4.]])  # (2, 2)
bias = np.array([10., 20.])  # (2,)
print("shape:", x.shape)
print("broadcast:", (x + bias).tolist())  # (2, 2)
print("elementwise:", (x * x).tolist())  # (2, 2)
print("matmul:", (x @ x.T).tolist())  # (2, 2)
print("row sums:", x.sum(axis=1).tolist())  # (2,)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py numpy
```

[run here] Recorded output:

```text
shape: (2, 2)
broadcast: [[11.0, 22.0], [13.0, 24.0]]
elementwise: [[1.0, 4.0], [9.0, 16.0]]
matmul: [[5.0, 11.0], [11.0, 25.0]]
row sums: [3.0, 7.0]
```

Gotcha: compatible shapes can still compute the wrong quantity. The next seven lines complete fifteen: reshape regroups positions; axis selects a reduction; keepdims retains an axis. Go deeper: lessons 061–064.

```python
import numpy as np
x = np.arange(6).reshape(2, 3)  # (2, 3)
print("shape:", x.shape, "transpose:", x.T.shape)  # (3, 2)
print("column:", x[:, :1].shape)  # (2, 1)
print("centered:", (x - x.mean(axis=1, keepdims=True)).tolist())  # (2, 3)
print("dtype:", x.dtype)
print("entries:", x.size)
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py numpy_shapes
```

[run here] Recorded output:

```text
shape: (2, 3) transpose: (3, 2)
column: (2, 1)
centered: [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]
dtype: int64
entries: 6
```

### 19. Print, logging, tracebacks, and pytest

Print displays values. Logging attaches severity, such as INFO, to events. A handler sends events somewhere; a formatter chooses their display. A traceback lists calls leading to an uncaught failure. pytest discovers and runs test functions.

```python
import logging
logger = logging.getLogger("day0")
logger.handlers.clear()
handler = logging.StreamHandler(__import__("sys").stdout)
handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
logger.addHandler(handler)
logger.setLevel(logging.INFO)
print("answer", 7); logger.info("finished on %s", "cpu")
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py logging
```

[run here] Recorded output:

```text
answer 7
INFO:finished on cpu
```

Gotcha: successful printing is not correctness evidence. Read the deliberate traceback upward from its last line. The test checks an independent hand result, adapted from assessment 04 item 10.

```python
def read_width(config):
    return config["width"]
read_width({})
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py traceback
```

[run here] Recorded output excerpt (intentional failing command; exit status 1):

```text
Traceback (most recent call last):
  File "<python_tour:traceback>", line 3, in <module>
  File "<python_tour:traceback>", line 2, in read_width
KeyError: 'width'
```

The last line names the missing key. The final frames point to the example; earlier frames belong to its dispatcher. Fix or validate the input.

```python
def test_square():
    source = [0, 2, 3]
    result = [n * n for n in source]
    assert result == [0, 4, 9]
    assert source == [0, 2, 3]
test_square()
print("hand result and input preservation passed")
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py pytest_example
```

[run here] Recorded output:

```text
hand result and input preservation passed
```

```python
import subprocess
import sys
result = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "code/day0/test_day0.py"], check=True, text=True, capture_output=True)
print(result.stdout.strip())
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py pytest
```

[run here] Recorded output (2026-10-06; the count grows as primers add tests):

```text
........................................................................ [ 86%]
...........                                                              [100%]
83 passed in 1.33s
```

An assertion raises an error when false; Python can disable assertions (the `-O` option emits no code for `assert`; [from docs](https://docs.python.org/3/reference/simple_stmts.html#the-assert-statement)), so external-input validation needs explicit exceptions. This primer's checks in that shared file (`test_python_*`, seven cases) cover sums, rejected inputs, defaults, and source preservation; the rest belong to the other Day 0 primers. Run only yours with `-k test_python_`.

### 20. REPL and IPython inspection

A REPL is a read–evaluate–print loop. Start it with `.venv/bin/python`; exit with `exit()` or Ctrl-D. IPython adds help with `?` and timing with `%time`. A percent command is an IPython magic, not ordinary Python syntax.

```python
from IPython.core.interactiveshell import InteractiveShell
shell = InteractiveShell.instance(colors="NoColor")
shell.run_cell("values = [1, 2, 3]")
shell.run_cell("len?")
shell.run_cell("%time sum(values)")
```

[run here]

```bash
IPYTHONDIR=/tmp/day0-p0e-ipython OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_tour.py repl
```

[run here] Recorded output:

```text
Signature: len(obj, /)
Docstring: Return the number of items in a container.
Type:      builtin_function_or_method
CPU times: user 1 μs, sys: 0 ns, total: 1 μs
Wall time: 2.15 μs
Out[0]: 6
```

Gotcha: prompt state persists. Restart and run top to bottom when checking results. This tiny timing demonstrates syntax; the larger repeated experiment below supports a comparison.
## 3. Do it now: read attention, change d_k, see the result

Spend thirty minutes with the source beside your terminal. Finish when the edited copy prints measurements for new dimensions.

**Start on the laptop.** Open `code/01_attention_numpy.py` and run the baseline, saving output:

[run here]

```bash
cd /home/learner/Research/file.transformer
OMP_NUM_THREADS=4 .venv/bin/python -B code/01_attention_numpy.py > work/day0/attention_original.txt
```

The full transcript is python_baseline.txt (local/historical artifact omitted). Redirection, `>`, saves output, replacing the named file. Here is an excerpt:

[run here] Recorded output excerpt:

```text
d_k=   4  var(q.k)=    3.99  var(q.k/sqrt(d_k))= 1.00
d_k=  64  var(q.k)=   65.27  var(q.k/sqrt(d_k))= 1.02
d_k= 512  var(q.k)=  509.66  var(q.k/sqrt(d_k))= 1.00
```

**Read top to bottom.** A docstring is a quoted description in a module, function, or class. The opening docstring introduces the demonstration. `import numpy as np` binds np. `set_printoptions` changes display; `default_rng(0)` creates a random-number generator with a fixed seed, the starting setting for replaying a sequence. Changing an earlier draw can change later outputs.

`banner` prints labels: `\n` marks a newline, and string multiplication repeats text. Defining it does not print yet. `softmax` reads an array, subtracts its maximum, exponentiates, and normalizes. `axis=-1` selects the last axis; `keepdims=True` retains that axis for broadcasting. Follow x to e to the return. The numerical reason belongs in Chapter 2 §2.9 (“Shift invariance and numerical stability”).

In `scaled_dot_product_attention`, Q, K, and V mean queries, keys, and values. Shape comments name query count n_q, key count n_k, query/key width d_k, and value width d_v. `Q.shape[-1]` reads the input width. `swapaxes(-1, -2)` swaps the final axes; `@` sums along the shared feature dimension. `mask=None` makes masking optional. `np.where` selects entries using a Boolean array; `-np.inf` is negative infinity. `verbose` controls printing. `return out, weights` returns a tuple that callers unpack.

The positional-encoding function creates arrays using arange and zeros. `[:, None]` inserts a length-one axis. `pe[:, 0::2]` selects alternate columns; assignment fills them. Leave the trigonometry for Chapter 7.

`MultiHeadAttention` stores dimensions and matrices on self. `assert` expresses a developer assumption; `%` is remainder and `//` is floor division. `split_heads` reshapes and transposes. `__call__` lets the instance be called like a function, so `mha(x, x)` executes that method. Chapter 4 §4.7 explains PyTorch’s related model-calling convention.

The demonstrations finally call these tools. `demo_tiny_by_hand` builds arrays from nested lists and supplies `verbose=True`. `demo_why_scale` loops over widths, draws random arrays, and prints f-strings; its `einsum` calls express array contractions, sums of products over specified axes. `demo_causal_mask` uses tril for a lower triangle and astype for conversion; `_` receives an unused result. `demo_multihead` constructs the class and prints shapes. `demo_positional_encoding` loops and slices to build a matrix and computes an error. The main guard calls all demonstrations. Mark every definition, call, loop, and return as you read.

**Edit a copy.** Change both width lists in `demo_why_scale` from `[4, 64, 512]` to `[8, 32, 128]`. Keep `d_k = Q.shape[-1]`: it reads the actual input shape. This helper makes the edit and rejects an unexpected source layout:

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_attention_copy.py
```

[run here] Recorded output:

```text
saved work/day0/attention_dk.py
changed both d_k lists: [4, 64, 512] -> [8, 32, 128]
original source preserved
```

[run here]

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B work/day0/attention_dk.py > work/day0/attention_changed.txt
```

[run here] Recorded output excerpt from the changed run:

```text
d_k=   8  var(q.k)=    8.08  var(q.k/sqrt(d_k))= 1.01
d_k=  32  var(q.k)=   32.80  var(q.k/sqrt(d_k))= 1.02
d_k= 128  var(q.k)=  128.28  var(q.k/sqrt(d_k))= 1.00
```

Find the new labels in the saved output: your visible result. Explain which loop and array axis changed. Chapter 8 §8.2 derives the scaling theorem; these measurements alone do not prove it. Read the output as a research answer. The question the 2017 Transformer paper ([Vaswani et al., “Attention Is All You Need”](https://arxiv.org/abs/1706.03762), §3.2.1) had to settle was why attention divides its scores by √d_k. The measurement that answers it here is the variance column: the raw dot product's variance grows with d_k (32.80 at 32, 128.28 at 128), and the scaled one stays near 1. What it rules out is that the scaling is cosmetic; what it leaves open, until Chapter 8, is why a variance near 1 is the right target for softmax.

**Check the Spark read-only.** This uses its interpreter without copying files. BatchMode avoids password prompts. `-F /dev/null` bypasses a local SSH configuration permission failure observed during authoring, changing no configuration; omit it if normal SSH works.

[run on the Spark]

```bash
OMP_NUM_THREADS=4 ssh -o BatchMode=yes -F /dev/null learner@192.0.2.11 'cd ~/file.transformer && OMP_NUM_THREADS=4 .venv/bin/python -B -c '"'"'import platform, numpy as np; print(platform.node(), platform.machine()); print("Python", platform.python_version(), "NumPy", np.__version__); print(np.arange(4).sum())'"'"''
```

[run on the Spark] Recorded output:

```text
example-gpu-host aarch64
Python 3.12.3 NumPy 2.5.2
6
```

The architectures differ while this CPU sum agrees. That verifies this operation on both setups, not GPU behavior or the whole course.

## 4. Measure and record

### 🔬 Do: list versus NumPy sum

**Question.** For an already-created collection of integers, how many times faster is NumPy's sum than Python's built-in `sum` over a list on this laptop, and does that speed-up depend on the input size?

**Research move: a replication with a stated threshold, plus a second condition.** One run prints one ratio. Three runs show how much that ratio moves by itself. Interleaving a second input size (one million, then ten thousand, then one million again...) lets you ask whether size matters without the two sizes being measured at different times of day.

**Hypothesis and prediction (write both in your log before running).** Hypothesis: NumPy's numerical array sum takes less elapsed time. Predict (a) the list/NumPy ratio for one million integers as a number, and yes/no: "it exceeds 10 in all three runs"; and (b) whether the ratio at ten thousand integers is smaller than at one million by more than the run-to-run range.

**Design.** The variable is representation and summation operation; a second variable is the input size (1,000,000 versus 10,000). Held fixed: the same integer values `0 … n−1`, CPU, interpreter, and the measurement protocol. The [benchmark](../code/day0/python_sum_bench.py) builds inputs outside timing, warms both operations, alternates their order, and saves every trial. Python returns an integer; NumPy uses int64, a signed fixed-width integer. Both must match the exact formula `n(n−1)/2`; unequal sums invalidate the comparison. Inputs are deterministic, so no seed is needed.

**Metric.** Median seconds per representation (the middle sorted timing of seven), and the ratio list/NumPy.

**Variance source (the error bar).** The range of the ratio across three runs for each size. Background load and cache state (recently accessed data held nearer the processor) change between runs.

**Command [run here]** (a few seconds; each large run overwrites `work/day0/python_sum.json` and each small run `work/day0/python_sum_small.json`; the `tee` files keep all six):

```bash
mkdir -p work/day0/python
for i in 1 2 3; do
  OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_sum_bench.py \
    | tee work/day0/python/large_run$i.txt
  OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/python_sum_bench.py --n 10000 --output work/day0/python_sum_small.json \
    | tee work/day0/python/small_run$i.txt
done
grep -H ratio work/day0/python/*.txt
```

| Size | Exact sums agree? | Run 1 ratio | Run 2 | Run 3 | Range | Input creation timed? |
|---|---|---|---|---|---|---|
| 1,000,000 | ___ | ___ | ___ | ___ | ___ | no |
| 10,000 | ___ | ___ | ___ | ___ | ___ | no |

<details><summary>Author's reference outputs (open after you have written your predictions and run yours)</summary>

The single run first recorded for this primer **[run here] Recorded output**:

```text
host=example-gpu-host machine=x86_64 Python=3.13.5 NumPy=2.5.3
n=1000000 repeats=7 sum=499999500000 dtype=int64
list median_seconds=0.003328
numpy median_seconds=0.000160
list/numpy ratio=20.77
saved work/day0/python_sum.json
```

The interleaved three-run loop on the same laptop, 2026-10-06 **[run here]**, `grep` lines:

```text
work/day0/python/large_run1.txt:list/numpy ratio=23.09
work/day0/python/large_run2.txt:list/numpy ratio=21.01
work/day0/python/large_run3.txt:list/numpy ratio=22.77
work/day0/python/small_run1.txt:list/numpy ratio=23.43
work/day0/python/small_run2.txt:list/numpy ratio=22.90
work/day0/python/small_run3.txt:list/numpy ratio=23.23
```

An earlier three-run loop the same day (one million only) printed ratios of 36.12, 35.10 and 20.34: the list median stayed near 3.4 ms every time, but the NumPy median was 0.094 and 0.097 ms in two runs and 0.167 ms in the third. Across six runs at one million, the ratio spans 20–36, and all of that spread comes from the smaller term. At ten thousand integers, the NumPy median prints as `0.000001` (the output's six-decimal resolution), so you cannot recompute that ratio from the printed medians; the script computes it from unrounded values.

</details>

**Analysis questions.** Which of the two medians moves between runs? Do the two sizes' ratio ranges overlap? If the NumPy sum of a million integers takes about 0.1–0.17 ms, how many integers per second is that, and how does it compare with the list?

**What would change your mind.** A ratio below 10 in any run at one million would contradict the "an order of magnitude or more" prediction for this workload. Reversed medians would change your conclusion about this workload, not establish universal superiority. If the two sizes' ratio ranges overlap, the data do not show that size matters, whatever you predicted.

**What this does not show.** The cost of *building* the list or array (excluded), of converting between them, or of operations other than a sum; anything about other machines, dtypes or Python versions.

### 📓 Act: the researcher's log

In your editor, create or append to `work/day0/log.md`, your research notebook, in the [research log format](../code/research/research_log_template.md):

```text
### Day 0: Python, list versus NumPy sum
Date (with timezone), machine:
Question: how many times faster is NumPy's sum than a list sum, and does the ratio depend on input size?
Prediction (written before running): ratio at 1M about ____ ; > 10 in 3/3 runs: yes / no ; smaller at 10k beyond the range: yes / no
Result: 1M ratios ____ (range ____); 10k ratios ____ (range ____); equal sums ____ ; raw: work/day0/python/
Surprise:
Prediction score (hit = all three parts right; near = two right; miss = one or none): ____
Next (repeat with one change, e.g. n = 100, where fixed call overhead should dominate):
Critique and my response:
```

**Score the prediction** against the lines you wrote before running.

**Open questions** (one line each):

1. Where does NumPy's advantage come from: no per-element Python objects, contiguous memory, or vector instructions? The [C primer](00_primer_c.md) and [Chapter 31 §31.1](31_cuda_for_pytorch_users.md) build the vocabulary to separate them.
2. Why might NumPy's median change by almost a factor of two between runs while the list's stays fixed? [Chapter 32](32_profiling_and_optimization.md) introduces the tools that look below a Python timer.
3. When would you report the minimum of repeated timings instead of the median? [Chapter 36 §36.4](36_experiments_one_gpu_to_many.md) discusses choosing and recording a summary statistic.

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5; ask whether your claim matches the timed scope:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: Python, list/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW="$(grep -H ratio work/day0/python/*.txt)" > work/day0/python_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry. Following [MENTOR.md](../MENTOR.md), you can extend the entry without adding extra researcher blocks to today's primer.

**Done when** this prints `ok` (it fails on a fresh clone):

```bash
test -s work/day0/python/small_run3.txt && test -s work/day0/python_critique_prompt.txt \
  && sed -n '/^### Day 0: Python, list/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

Read the final error, find your function, change one cause, and rerun the smallest failing example. Preserve useful failure evidence.

| Symptom | Likely cause | First useful action |
|---|---|---|
| `SyntaxError` near a colon or quote | Incomplete Python statement | Compare the whole line and preceding line with the named tour section. |
| `IndentationError` or `TabError` | Block indentation is inconsistent | Use spaces consistently and align statements belonging to the same block. |
| `NameError` for np or a variable | Import or assignment has not executed | Start fresh and run definitions and imports before the call. |
| `TypeError` adding text and a number | Objects support different operations | Inspect `type(value)` and decide whether to parse a number or format text. |
| `IndexError` or `KeyError` | A position or key is absent | Inspect collection length or keys; fix or validate the input. |
| NumPy reports incompatible shapes | Broadcast or matrix dimensions disagree | Print each `.shape`; identify axes before reshaping anything. |
| `ModuleNotFoundError` or missing practice file | Wrong interpreter or working directory | Return to the repository root and use `.venv/bin/python`. |
| SSH reports bad configuration permissions or fails to connect | Local config check or remote access failure | Try the shown `-F /dev/null` read-only command; if connectivity still fails, keep working locally and consult Chapter 27. |

Ctrl-C interrupts an endless loop; inspect its progress variable. Avoid blindly flattening shape mismatches: verify intended coordinates with a hand calculation.

## 6. Go deeper

The curated `file.oai` course is documented in [prereq/README.md](../prereq/README.md). Exercises here are adapted with attribution. Its declared Python 3.14 environment differs from today’s measured interpreters; follow the README’s compatibility notes for its labs.

| Need | Go deeper | What exceeds today’s minimum |
|---|---|---|
| Trace names and scalar behavior | [031](../prereq/lessons/04_python/031_values_names_and_types.md), [032](../prereq/lessons/04_python/032_control_flow_and_invariants.md); Chapter 4 §4.3 | Type/truth distinctions, loop invariants, and termination arguments. |
| Explain copies and defaults | [033](../prereq/lessons/04_python/033_collections_mutation_and_copying.md), [034](../prereq/lessons/04_python/034_functions_scope_and_contracts.md) | Nested sharing, scope, nonmutation promises, and accepted-input contracts. |
| Handle failure and outside data | [035](../prereq/lessons/04_python/035_errors_modules_and_testing.md), [036](../prereq/lessons/04_python/036_files_and_data_validation.md); Chapter 4 §4.9 | Independent tests, cleanup, CSV parsing, JSON validation, and provenance. |
| Read batches and model classes | [059](../prereq/lessons/07_scientific_python/059_iterators_generators_and_batching.md), [060](../prereq/lessons/07_scientific_python/060_classes_methods_and_object_contracts.md); Chapter 4 §4.7, Chapter 19 | Iterator state, generators, inheritance, and object ownership. |
| Understand array behavior | [061](../prereq/lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md), [062](../prereq/lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md); Chapter 4 §4.4 | Views, strides, broadcast coordinates, and reduction derivatives. |
| Trust numerical results | [063](../prereq/lessons/07_scientific_python/063_floating_point_rounding_and_error.md), [064](../prereq/lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md) | Rounding, tolerance, dtype, finite values, and mutation checks. |

For attention, continue to Chapter 6 §§6.3–6.6 and Chapter 8 §§8.1–8.2. Attempt [assessment 04](../prereq/assessments/04_python_core.md) before its [solutions](../prereq/assessments/04_python_core_solutions.md), especially items 6, 9, and 10. The [solutions directory](../prereq/solutions/) supplies arithmetic support; the [scientific-Python assessment](../prereq/assessments/07_scientific_python.md) checks later array readiness.

## 7. ✅ Check yourself

1. After `y = x`, can appending through y change x? **Yes, if both names refer to the same mutable list. Rebinding y later changes its binding, not that old list.**
2. Why use `history=None` instead of a default empty list? **A default list is created once at definition time. None lets the body create a fresh list per omitted argument; preserving explicitly supplied lists is a separate decision.**
3. What differs between `x * x` and `x @ x.T` in the example? **The first multiplies corresponding entries. The second sums products along a shared dimension; it combines rows through matrix multiplication.**
4. Does `width: int` validate a positive model width? **No. It documents expected type. Runtime validation must separately enforce type, positivity, and compatibility with other settings.**
5. What can the benchmark support, and what is excluded? **It supports a measured comparison of sums on already-created integer inputs on this CPU. Input construction, conversion, GPU behavior, and whole training performance are excluded.**

## Sources

Accessed 2026-12-08. Every command output in this primer was re-run on the laptop that day except the `[run on the Spark]` block, the IPython block and the recorded timings; transcripts are in `runs/review_20261208/aud-primers/py_c_net/`.

**Primary sources**

1. *The Python Tutorial*, §4 “More Control Flow Tools”, Python Software Foundation, <https://docs.python.org/3/tutorial/controlflow.html>. Default values are evaluated once; `*args` is a tuple and `**kwargs` a dictionary. Used in entries 7 and 8 and Check yourself 2.
2. *typing — Support for type hints*, Python Software Foundation, <https://docs.python.org/3/library/typing.html>. The runtime does not enforce annotations. Used in entry 16.
3. *json — JSON encoder and decoder*, Python Software Foundation, <https://docs.python.org/3/library/json.html>. `allow_nan`, and the JSON-to-Python table (object → dict, array → list). Used in entry 17.
4. *The Python Language Reference*, §7.3 “The assert statement”, Python Software Foundation, <https://docs.python.org/3/reference/simple_stmts.html#the-assert-statement>. Used in entry 19.
5. *NumPy user guide: Broadcasting*, NumPy Developers, <https://numpy.org/doc/stable/user/basics.broadcasting.html>. Used in entry 18.
6. A. Vaswani et al., “Attention Is All You Need”, 2017, <https://arxiv.org/abs/1706.03762>. Scaled dot-product attention, §3.2.1 of the paper. Used in section 3.

**Secondary sources to expand with**

- *The Python Tutorial*, all chapters (docs.python.org/3/tutorial): the official tour that matches entries 1–13.
- Allen Downey, *Think Python* (Green Tea Press): names, objects and mutation at book length.
- Luciano Ramalho, *Fluent Python* (O'Reilly): data model, references and mutability in depth.
- Charles R. Harris et al., “Array programming with NumPy”, *Nature* 585 (2020): the NumPy design paper.

**Unverified claims**

- The section number §3.2.1 for scaled dot-product attention: only the arXiv abstract page was opened. (unverified)
- The pytest count (`83 passed`), the IPython `%time` block and the benchmark ratios are recorded outputs from 2026-10-06; they were not re-recorded on 2026-12-08. A run on 2026-12-08 printed ratios of 35.37 (one million) and 22.69 (ten thousand), inside the recorded spread.
