#!/usr/bin/env python3
"""Examples and a line tracer for the Day 0 primer on tracing Python programs.

Lesson: tutorial/00_primer_python_tracing.md

Every example in the lesson is a named item in EXAMPLES. Each item runs in a
fresh namespace, as if it were its own file run with `python <file>.py`.

    python code/day0/trace_steps.py --list                 # every item, in lesson order
    python code/day0/trace_steps.py --item while --show    # source with line numbers
    python code/day0/trace_steps.py --item while           # the printed output
    python code/day0/trace_steps.py --item while --trace   # a machine trace table
    python code/day0/trace_steps.py --item while --compare work/day0/primer_python_tracing/while_prediction.txt

The tracer uses sys.settrace. Python calls the trace function before it runs each
line, so a row's "changes" are computed when the next line (or a return) starts.
Nothing here writes a file. Tracebacks are printed on standard output so one
command shows everything; a plain `python file.py` prints them on standard error.
"""

import argparse
import contextlib
import io
import linecache
import sys
import traceback
import types
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------------------
# The lesson's examples, in lesson order. Each string is exactly one Python block of the
# lesson; the tests compare them character for character.
# --------------------------------------------------------------------------------------
EXAMPLES: dict[str, str] = {
    "statements": '''print("first")
x = 2
print("second", x)
x = x + 1
print("third", x)''',
    "value-types": '''print(type(7))
print(type(7.0))
print(type("7"))
print(type(True))
print(type(None))
print(7 == 7.0, "7" == 7)''',
    "names": '''x = 3
y = x
x = 10
print(x, y)
print(x == 10)
print(y == 10)''',
    "trace-table": '''price = 4
count = 3
total = price * count
count = count + 1
total = total + price
print(total, count)''',
    "operators": '''minutes = 135
hours = minutes // 60
left = minutes % 60
share = minutes / 60
print(hours, left, share)''',
    "precedence": '''print(2 + 3 * 4)
print((2 + 3) * 4)
print(7 / 2, 7 // 2, 7 % 2)
print(-7 // 2, -7 % 2)
print(2 ** 3 ** 2)''',
    "strings": '''name = "Ada"
n = 3
line = f"{name} has {n} letters"
print(line)
print(name + "!" * n)
result = print("hi")
print(result)''',
    "if-elif": '''temperature = 12
if temperature > 25:
    advice = "shorts"
elif temperature > 10:
    advice = "jacket"
else:
    advice = "coat"
print(advice)''',
    "truthiness": '''print(bool(0), bool(7), bool(-1))
print(bool(""), bool("no"), bool(" "))
print(bool([]), bool([0]), bool(None))''',
    "while": '''n = 3
total = 0
while n > 0:
    total = total + n
    n = n - 1
print(total)''',
    "while-forever": '''n = 5
while n != 0:
    print(n)
    n = n - 2''',
    "range": '''print(list(range(5)))
print(list(range(2, 6)))
print(list(range(0, 10, 3)))
print(list(range(5, 0, -1)))
print(len(range(2, 6)))''',
    "for-range": '''total = 0
for i in range(1, 4):
    total = total + i
print(i, total)''',
    "off-by-one": '''total = 0
for k in range(1, 5):
    total = total + k
print(total)''',
    "for-list": '''words = ["to", "be"]
counts = [2, 1]
for word in words:
    print(word)
for i, word in enumerate(words):
    print(i, word)
for word, c in zip(words, counts):
    print(word, c)''',
    "lists": '''xs = [10, 20, 30, 40]
print(xs[0], xs[-1])
print(xs[1:3])
xs.append(50)
xs[0] = 99
print(xs, len(xs))''',
    "aliasing": '''a = [1, 2]
b = a
c = a.copy()
b.append(3)
print(a, b, c)
print(b is a, c is a)
print(c == a, c == [1, 2])''',
    "dicts": '''ages = {"ada": 36, "alan": 41}
print(ages["ada"])
ages["grace"] = 85
ages["ada"] = 37
print(ages.get("linus"), ages.get("linus", 0))
for name, age in ages.items():
    print(name, age)''',
    "dict-missing": '''ages = {"ada": 36, "alan": 41}
print(len(ages))
print(ages["linus"])''',
    "functions": '''def double_print(x):
    print(x * 2)

def double_return(x):
    return x * 2

a = double_print(5)
b = double_return(5)
print(a, b)''',
    "call-frame": '''def area(width, height):
    result = width * height
    return result

w = 3
total = area(w, 4) + area(2, 5)
print(total)''',
    "mutate-vs-return": '''def add_mutating(items, x):
    items.append(x)

def add_returning(items, x):
    return items + [x]

a = [1]
add_mutating(a, 2)
b = add_returning(a, 3)
print(a, b)''',
    "mutable-default": '''def remember(item, seen=[]):
    seen.append(item)
    return seen

print(remember("a"))
print(remember("b"))''',
    "default-fixed": '''def remember(item, seen=None):
    if seen is None:
        seen = []
    seen.append(item)
    return seen

print(remember("a"))
print(remember("b"))''',
    "err-name": '''total = 0
for price in [3, 4]:
    total = total + price
print(totl)''',
    "err-type": '''def describe(name, age):
    return name + " is " + age

print(describe("Ada", 36))''',
    "err-index": '''def last_item(items):
    return items[len(items)]

print(last_item([4, 5, 6]))''',
    "err-key": '''counts = {"a": 2, "b": 1}

def count_of(letter):
    return counts[letter]

print(count_of("a"))
print(count_of("c"))''',
    "err-zero": '''def mean(values):
    return sum(values) / len(values)

print(mean([2, 4]))
print(mean([]))''',
    "debug-print": '''def average_length(words):
    total = 0
    for w in words:
        total = len(w)
        print("debug:", w, total)
    return total / len(words)

print(average_length(["hi", "there"]))''',
    "debug-assert": '''def average_length(words):
    assert len(words) > 0, "need at least one word"
    total = 0
    for w in words:
        total = total + len(w)
    return total / len(words)

print(average_length(["hi", "there"]))
print(average_length([]))''',
    "debug-pdb": '''def score(word):
    return len(word)

def total_score(words):
    total = 0
    for w in words:
        breakpoint()
        total = score(w)
    return total

print(total_score(["hi", "there"]))''',
    "class-counter": '''class Counter:
    def __init__(self, start):
        self.count = start

    def add(self, amount):
        self.count = self.count + amount
        return self.count

c = Counter(10)
c.add(5)
print(c.count, c.add(1))''',
    "greet": '''def greet(name):
    return "hello " + name

print("__name__ is", __name__)
if __name__ == "__main__":
    print(greet("Ada"))''',
    "use-greet": '''import greet

print(greet.greet("Alan"))''',
    "bigrams": '''text = "banana"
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
print("most common pair:", best_pair, best_count)''',
    "bigrams-ex1": '''text = "abracadabra"
bigram_counts = {}
for i in range(len(text) - 1):
    pair = text[i] + text[i + 1]
    bigram_counts[pair] = bigram_counts.get(pair, 0) + 1
print(bigram_counts)''',
    "bigrams-ex2": '''bigram_counts = {"ab": 2, "br": 2, "ra": 2, "ac": 1, "ca": 1, "ad": 1, "da": 1}
after_a = 0
for pair, n in bigram_counts.items():
    if pair[0] == "a":
        after_a = after_a + n
for pair, n in bigram_counts.items():
    if pair[0] == "a":
        print(pair[1], "follows a with probability", n / after_a)''',
    "bigrams-ex3": '''def count_bigrams(text):
    counts = {}
    for i in range(len(text) - 1):
        pair = text[i] + text[i + 1]
        counts[pair] = counts.get(pair, 0) + 1
    return counts

print(count_bigrams("banana"))
print(count_bigrams("aaa"))
print(count_bigrams("a"))''',
}

# Commands typed at the (Pdb) prompt in the lesson's recorded debugger session.
PDB_COMMANDS = ["p w", "p total", "n", "s", "n", "p word", "c", "p w", "p total", "n", "n", "p total", "q"]

# Lines typed at the >>> prompt in the lesson's recorded REPL session (T.6).
REPL_COMMANDS = ["2 + 3", "print(2 + 3)", 'x = print("hi")', "x", "print(x)", "type(x)", "exit()"]

# Items that need special handling when run.
FOREVER = {"while-forever": 12}  # stop after this many line events
ERROR_ITEMS = {"dict-missing", "err-name", "err-type", "err-index", "err-key", "err-zero", "debug-assert"}
MODULE_ITEMS = {"use-greet"}  # needs greet.py importable


def filename_for(name: str) -> str:
    """The file name a reader saves an item under, e.g. 'err-name' -> 'err_name.py'."""
    return name.replace("-", "_") + ".py"


def numbered_source(name: str) -> str:
    """Source of an item with line numbers, the view a hand trace starts from."""
    lines = EXAMPLES[name].splitlines()
    width = len(str(len(lines)))
    return "".join(f"{i:>{width}} | {line}".rstrip() + "\n" for i, line in enumerate(lines, 1))


def _register(filename: str, source: str) -> None:
    # Lets tracebacks and pdb show source lines for code that is not on disk.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)


def _compile(name: str) -> tuple[types.CodeType, str]:
    if name not in EXAMPLES:
        raise KeyError(f"unknown item {name!r}; use --list to see the items")
    filename = filename_for(name)
    source = EXAMPLES[name]
    _register(filename, source)
    return compile(source, filename, "exec"), filename


def _greet_module() -> types.ModuleType:
    """Build the module `greet` from the 'greet' item, as `import greet` would."""
    code, _ = _compile("greet")
    module = types.ModuleType("greet")
    module.__file__ = "greet.py"
    exec(code, module.__dict__)
    return module


def _format_error(exc: BaseException, filename: str) -> str:
    tb = exc.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename != filename:
        tb = tb.tb_next
    return "".join(traceback.format_exception(type(exc), exc, tb))


def pty_session(argv: list[str], commands: list[str], cwd: Path, prompt: str = "(Pdb) ",
                timeout: float = 30.0) -> str:
    """Run a program in a pseudo-terminal and type each command after `prompt` appears.

    This records a real interactive session (pdb, the REPL) exactly as a terminal shows
    it, including the typed commands. Linux and macOS only. Writes nothing to disk.
    """
    import os
    import pty
    import select
    import time

    pid, fd = pty.fork()
    if pid == 0:  # the child: become the program
        os.chdir(cwd)
        os.environ.update({"TERM": "dumb", "PYTHON_COLORS": "0", "NO_COLOR": "1", "PYTHON_BASIC_REPL": "1"})
        os.execv(argv[0], argv)
    received, pending = b"", list(commands)
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([fd], [], [], 0.5)
            if not ready:
                continue
            try:
                data = os.read(fd, 4096)
            except OSError:  # the program has ended
                break
            if not data:
                break
            received += data
            if pending and received.endswith(prompt.encode()):
                time.sleep(0.05)
                os.write(fd, (pending.pop(0) + "\n").encode())
    finally:
        os.waitpid(pid, 0)
        os.close(fd)
    return received.decode().replace("\r\n", "\n")


def run_item(name: str) -> str:
    """Run one item in a fresh namespace and return everything it prints."""
    if name in FOREVER:
        rows, out = trace_item(name, max_steps=FOREVER[name])
        return out + f"... stopped by trace_steps.py after {FOREVER[name]} lines; this loop never ends on its own\n"
    code, filename = _compile(name)
    namespace = {"__name__": "__main__", "__file__": filename}
    capture = io.StringIO()
    saved_modules = dict(sys.modules)
    saved_hook = sys.breakpointhook
    try:
        with contextlib.redirect_stdout(capture):
            if name in MODULE_ITEMS:
                sys.modules["greet"] = _greet_module()
            if name == "debug-pdb":
                # Run straight through, as PYTHONBREAKPOINT=0 does; the lesson records the
                # interactive session separately with pty_session.
                sys.breakpointhook = lambda *a, **k: None
            try:
                exec(code, namespace)
            except Exception as exc:  # the lesson reads these tracebacks
                capture.write(_format_error(exc, filename))
    finally:
        sys.breakpointhook = saved_hook
        sys.settrace(None)
        for key in set(sys.modules) - set(saved_modules):
            del sys.modules[key]
    return capture.getvalue()


# --------------------------------------------------------------------------------------
# The line tracer.
# --------------------------------------------------------------------------------------
@dataclass
class Row:
    """One row of a machine trace table."""

    kind: str  # "line", "back", "call", "return", "raise", "stop", "error"
    depth: int  # 0 = the file itself, 1 = inside one call, ...
    line: int | None
    code: str
    changes: list[str] = field(default_factory=list)
    output: str = ""


class TraceLimit(Exception):
    """Raised inside the traced program when it runs more lines than allowed."""


def describe(value: object, defined_here: set[str]) -> str:
    """Show a value the way a hand trace would write it."""
    if isinstance(value, types.FunctionType):
        return f"function {value.__name__}"
    if isinstance(value, type):
        return f"class {value.__name__}"
    if isinstance(value, types.ModuleType):
        return f"module {value.__name__}"
    cls = type(value)
    if cls.__name__ in defined_here and hasattr(value, "__dict__"):
        inside = ", ".join(f"{k}={describe(v, defined_here)}" for k, v in vars(value).items())
        return f"{cls.__name__}({inside})"
    text = repr(value)
    return text if len(text) <= 70 else text[:67] + "..."


_MUTABLE = (list, dict, set, bytearray)


# Bookkeeping names Python creates by itself; a hand trace leaves them out.
_HIDDEN = {"__builtins__", "__name__", "__file__", "__doc__", "__module__", "__qualname__",
           "__firstlineno__", "__static_attributes__", "__classcell__", "__classdictcell__",
           "__loader__", "__spec__", "__package__", "__cached__", "__annotations__"}


def _visible(frame: types.FrameType, module_frame: bool) -> dict[str, object]:
    names = frame.f_globals if module_frame else frame.f_locals
    return {k: v for k, v in dict(names).items() if k not in _HIDDEN}


class Tracer:
    """Record a trace table for code compiled from one file name."""

    def __init__(self, filename: str, max_steps: int) -> None:
        self.filename = filename
        self.max_steps = max_steps
        self.rows: list[Row] = []
        self.steps = 0
        self.stack: list[dict] = []  # one entry per traced frame
        self.defined_here: set[str] = set()

    # Snapshots hold (description, object) so mutation and sharing are both visible.
    def _snapshot(self, entry: dict) -> dict[str, tuple[str, object]]:
        names = _visible(entry["frame"], entry["module"])
        for value in names.values():
            if isinstance(value, type):
                self.defined_here.add(value.__name__)
        return {k: (describe(v, self.defined_here), v) for k, v in names.items()}

    def _changes(self, entry: dict, before: dict, after: dict) -> list[str]:
        out = []
        for name, (text, obj) in after.items():
            if name in before and before[name][0] == text and before[name][1] is obj:
                continue
            note = ""
            if isinstance(obj, _MUTABLE) or type(obj).__name__ in self.defined_here and not isinstance(obj, type):
                shared = [n for n, (_, o) in after.items() if n != name and o is obj]
                # A call can share an object with names in the frames that called it.
                for other in self.stack:
                    if other is entry:
                        continue
                    where = "the file" if other["module"] else other["frame"].f_code.co_qualname
                    shared += [f"{n} in {where}" for n, o in _visible(other["frame"], other["module"]).items()
                               if o is obj]
                if shared:
                    note = " (same object as " + ", ".join(shared) + ")"
            out.append(f"{name} → {text}{note}")
        for name in before:
            if name not in after:
                out.append(f"{name} unbound")
        return out

    def _close(self, entry: dict) -> dict | None:
        seg = entry.get("segment")
        if seg is None:
            return None
        row: Row = seg["row"]
        after = self._snapshot(entry)
        row.changes = self._changes(entry, seg["before"], after)
        if row.kind == "back" and not row.changes and not row.output:
            self.rows.remove(row)
        entry["segment"] = None
        return after

    def _open(self, entry: dict, kind: str, line: int, code: str, before: dict | None = None) -> None:
        row = Row(kind, entry["depth"], line, code)
        self.rows.append(row)
        entry["segment"] = {"row": row, "before": self._snapshot(entry) if before is None else before}

    def write(self, text: str) -> None:
        """Receive printed text and attach it to the row now running."""
        for entry in reversed(self.stack):
            seg = entry.get("segment")
            if seg is not None:
                seg["row"].output += text
                return
        if self.rows:
            self.rows[-1].output += text

    def flush(self) -> None:  # file-like protocol for print()
        pass

    def global_trace(self, frame: types.FrameType, event: str, arg):
        if event != "call" or frame.f_code.co_filename != self.filename:
            return None
        module = not self.stack
        depth = len(self.stack)
        if self.stack:
            parent = self.stack[-1]
            seg = parent.get("segment")
            if seg is not None:
                line = seg["row"].line
                # Remember the caller's names as they were when the call began, so that
                # changes the call makes to shared objects appear when the caller resumes.
                parent["paused"] = self._close(parent)
                parent["resume_line"] = line
        entry = {"frame": frame, "module": module, "depth": depth, "segment": None, "raised": False}
        if not module:
            code = frame.f_code
            if not code.co_flags & 0x1:  # CO_OPTIMIZED is absent only for a class body
                entry["class_body"] = code.co_name
                self.rows.append(Row("call", depth, None, f"run the class body of {code.co_name}"))
            else:
                count = code.co_argcount + code.co_kwonlyargcount
                args = ", ".join(f"{n}={describe(frame.f_locals[n], self.defined_here)}"
                                 for n in code.co_varnames[:count])
                self.rows.append(Row("call", depth, None, f"call {code.co_qualname}({args})"))
        self.stack.append(entry)
        return self.local_trace

    def local_trace(self, frame: types.FrameType, event: str, arg):
        entry = self.stack[-1]
        if event == "line":
            self.steps += 1
            if self.steps > self.max_steps:
                self._close(entry)
                raise TraceLimit(self.max_steps)
            self._close(entry)
            text = linecache.getline(self.filename, frame.f_lineno).strip()
            self._open(entry, "line", frame.f_lineno, text)
        elif event == "exception":
            entry["raised"] = True
        elif event == "return":
            self._close(entry)
            self.stack.pop()
            if entry["module"]:
                return self.local_trace
            name = frame.f_code.co_qualname
            if entry.get("class_body"):
                self.rows.append(Row("return", entry["depth"], None, f"class {entry['class_body']} created"))
            elif entry["raised"] and arg is None:
                self.rows.append(Row("raise", entry["depth"], None, f"{name} stops with an error"))
            else:
                self.rows.append(Row("return", entry["depth"], None,
                                     f"{name} returns {describe(arg, self.defined_here)}"))
            if self.stack:
                parent = self.stack[-1]
                line = parent.pop("resume_line", parent["frame"].f_lineno)
                self._open(parent, "back", line, f"(back in line {line})", parent.pop("paused", None))
        return self.local_trace


def trace_item(name: str, max_steps: int = 500) -> tuple[list[Row], str]:
    """Trace one item. Return its rows and everything it printed."""
    if name in MODULE_ITEMS or name == "debug-pdb":
        raise ValueError(f"item {name!r} imports a second file or starts pdb; run it without --trace")
    code, filename = _compile(name)
    return trace_code(code, filename, max_steps)


def trace_code(code: types.CodeType, filename: str, max_steps: int = 500) -> tuple[list[Row], str]:
    """Trace compiled code whose co_filename is `filename`."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    tracer = Tracer(filename, max_steps)
    namespace = {"__name__": "__main__", "__file__": filename}
    printed = io.StringIO()

    class Tee:
        def write(self, text: str) -> int:
            printed.write(text)
            tracer.write(text)
            return len(text)

        def flush(self) -> None:
            pass

    old = sys.gettrace()
    try:
        with contextlib.redirect_stdout(Tee()):
            sys.settrace(tracer.global_trace)
            try:
                exec(code, namespace)
            except TraceLimit:
                sys.settrace(None)
                tracer.rows.append(Row("stop", 0, None, f"stopped after {max_steps} lines"))
            except Exception as exc:
                sys.settrace(None)
                for entry in reversed(tracer.stack):
                    tracer._close(entry)
                last = traceback.format_exception_only(type(exc), exc)[-1].strip()
                tracer.rows.append(Row("error", 0, None, last))
            finally:
                sys.settrace(None)
    finally:
        sys.settrace(old)
    return tracer.rows, printed.getvalue()


def format_trace(rows: list[Row]) -> str:
    """Render rows as an aligned plain-text table."""
    table = [("step", "line", "code", "changes after the line", "output")]
    for i, row in enumerate(rows, 1):
        bar = "│ " * row.depth
        if row.kind in ("line", "back"):
            where = f"{bar}{row.line}"
        elif row.kind == "call":
            where = f"{bar}→"
        elif row.kind in ("return", "raise"):
            where = f"{bar}←"
        else:
            where = "!"
        output = row.output[:-1] if row.output.endswith("\n") else row.output
        table.append((str(i), where, row.code, "; ".join(row.changes), output.replace("\n", " ⏎ ")))
    widths = [max(len(r[c]) for r in table) for c in range(5)]
    lines = []
    for r in table:
        cells = [r[c].ljust(widths[c]) for c in range(5)]
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines) + "\n"


def compare_prediction(name: str, predicted_text: str) -> tuple[int, int, str]:
    """Compare a written prediction with the item's real output, line by line."""
    actual = run_item(name).splitlines()
    guess = predicted_text.splitlines()
    total = max(len(actual), len(guess))
    report, same = [], 0
    for i in range(total):
        a = actual[i] if i < len(actual) else "(nothing)"
        g = guess[i] if i < len(guess) else "(nothing)"
        ok = i < len(actual) and i < len(guess) and actual[i] == guess[i]
        same += ok
        report.append(f"line {i + 1}: {'same' if ok else 'different'}  predicted={g!r}  actual={a!r}")
    report.append(f"agreement: {same} of {total} lines")
    return same, total, "\n".join(report) + "\n"


def _refuse_author_evidence(path: Path) -> None:
    runs = (ROOT / "runs").resolve()
    if path.resolve().is_relative_to(runs):
        raise ValueError("compare your own prediction under work/, not a file under runs/")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--item", choices=[*EXAMPLES, "all"], help="which example to run")
    parser.add_argument("--list", action="store_true", help="list the items in lesson order")
    parser.add_argument("--show", action="store_true", help="print the item's source with line numbers")
    parser.add_argument("--trace", action="store_true", help="print a machine trace table")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="stop tracing after this many lines (default 500; 12 for while-forever)")
    parser.add_argument("--compare", type=Path, help="a file holding your predicted output")
    args = parser.parse_args(argv)
    if args.list:
        for name in EXAMPLES:
            print(f"{name:<18} {filename_for(name)}")
        return 0
    if args.item is None:
        parser.error("choose --item NAME (or --list)")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    names = list(EXAMPLES) if args.item == "all" else [args.item]
    for name in names:
        if args.item == "all":
            print(f"[{name}]")
        if args.show:
            print(numbered_source(name), end="")
        elif args.compare is not None:
            try:
                _refuse_author_evidence(args.compare)
                predicted = args.compare.read_text()
            except (ValueError, OSError) as exc:
                parser.error(str(exc))
            print(compare_prediction(name, predicted)[2], end="")
        elif args.trace:
            try:
                limit = args.max_steps or FOREVER.get(name, 500)
                rows, _ = trace_item(name, limit)
            except ValueError as exc:
                parser.error(str(exc))
            print(format_trace(rows), end="")
        else:
            print(run_item(name), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
