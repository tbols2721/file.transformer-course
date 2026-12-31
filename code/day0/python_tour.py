"""CPU Python tour. Run from the repository root; select a named section.

Examples are deliberately short and independent. File sections only write work/day0 (relative to the folder you run from).
The traceback section deliberately exits with an error.
"""
import argparse
import json
import sys
from pathlib import Path

SECTIONS = {
    'types': r"""count, rate, enabled, missing = 3, 0.5, True, None
print(type(count).__name__, type(rate).__name__)
print(type(enabled).__name__, missing)
print("4" + "2", 4 + 2, 4 / 2)""",
    'names': r"""x = [1, 2]
y = x
y.append(3)
print(x, y is x)
y = [9]
print(x, y)""",
    'strings': r"""name = "Spark"
message = f"Hello, {name}!"
print(message)
print(name.lower(), len(name))
print(f"loss={0.125:.2f}")""",
    'collections': r"""values = [2, 2, 5]
config = {"width": 8, "heads": 2}
shape = (3, 8)
seen = set(values)
print(values, config["heads"], shape)
print(sorted(seen), "width" in config)""",
    'slices': r"""values = [10, 20, 30, 40]
print(values[0], values[-1])
print(values[1:3], values[::2])
copy = values[:]
copy[0] = 99
print(values, copy)""",
    'control': r"""total = 0
for value in (0, 4, -2, 3):
    if value > 0:
        total += value
remaining = 2
while remaining > 0:
    remaining -= 1
print(total, remaining)""",
    'functions': r"""def remember(value, history=None):
    history = [] if history is None else history.copy()
    history.append(value)
    return history
print(remember("a"), remember("b"))
old = ["start"]
print(remember("c", old), old)""",
    'variadic': r"""def describe(*args, **kwargs):
    print(args, kwargs)
describe("loss", 0.5, device="cpu")
settings = {"device": "cpu"}
describe(*["loss", 0.5], **settings)""",
    'comprehensions': r"""squares = [n * n for n in range(4)]
positive = [n for n in (-1, 0, 2) if n > 0]
rows = [[0, 0] for _ in range(3)]
rows[0][1] = 9
print(squares, positive)
print(rows)""",
    'classes': r"""class Counter:
    def __init__(self, start=0):
        self.value = start
    def step(self):
        self.value += 1
        return self.value
counter = Counter(2)
print(counter.step(), counter.value)""",
    'imports': r"""import math
from math import sqrt
import math as m
print(math.sqrt(9), sqrt(9), m.sqrt(9))
print("module:", math.__name__)""",
    'exceptions': r"""try:
    count = int("cat")
except ValueError as error:
    print(type(error).__name__, str(error))
finally:
    print("cleanup ran")""",
    'files': r"""from pathlib import Path
path = Path("work/day0/python_note.txt")
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", encoding="utf-8") as stream:
    stream.write("Python on CPU\n")
with path.open(encoding="utf-8") as stream:
    print(stream.read().strip())""",
    'cli': r"""import argparse
parser = argparse.ArgumentParser(description="A CPU demo")
parser.add_argument("--width", type=int, default=8)
args = parser.parse_args(["--width", "16"])
print(args.width, type(args.width).__name__)""",
    'dataclass': r"""from dataclasses import dataclass
@dataclass
class Config:
    width: int = 8
    heads: int = 2
config = Config(width=16)
print(config)
print(config.width)""",
    'hints': r"""def double(value: int) -> int:
    return value * 2
print(double(3))
print(double("ha"))
print("Hints describe intent; this call was not rejected.")""",
    'pathjson': r"""from pathlib import Path
import json
path = Path("work/day0/python_config.json")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({"width": 8}, allow_nan=False), encoding="utf-8")
loaded = json.loads(path.read_text(encoding="utf-8"))
print(path.as_posix(), loaded["width"])
print(type(loaded).__name__)""",
    'numpy': r"""import numpy as np
x = np.array([[1., 2.], [3., 4.]])  # (2, 2)
bias = np.array([10., 20.])  # (2,)
print("shape:", x.shape)
print("broadcast:", (x + bias).tolist())  # (2, 2)
print("elementwise:", (x * x).tolist())  # (2, 2)
print("matmul:", (x @ x.T).tolist())  # (2, 2)
print("row sums:", x.sum(axis=1).tolist())  # (2,)""",
    'logging': r"""import logging
logger = logging.getLogger("day0")
logger.handlers.clear()
handler = logging.StreamHandler(__import__("sys").stdout)
handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
logger.addHandler(handler)
logger.setLevel(logging.INFO)
print("answer", 7); logger.info("finished on %s", "cpu")""",
    'repl': r"""from IPython.core.interactiveshell import InteractiveShell
shell = InteractiveShell.instance(colors="NoColor")
shell.run_cell("values = [1, 2, 3]")
shell.run_cell("len?")
shell.run_cell("%time sum(values)")""",
    'traceback': r"""def read_width(config):
    return config["width"]
read_width({})""",
    'pytest': r"""import subprocess
import sys
result = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "code/day0/test_day0.py"], check=True, text=True, capture_output=True)
print(result.stdout.strip())""",
    'numpy_shapes': r"""import numpy as np
x = np.arange(6).reshape(2, 3)  # (2, 3)
print("shape:", x.shape, "transpose:", x.T.shape)  # (3, 2)
print("column:", x[:, :1].shape)  # (2, 1)
print("centered:", (x - x.mean(axis=1, keepdims=True)).tolist())  # (2, 3)
print("dtype:", x.dtype)
print("entries:", x.size)""",
    'cli_args': r"""import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--width", type=int, default=8)
args = parser.parse_args([])
print("default width:", args.width)""",
    'pytest_example': r"""def test_square():
    source = [0, 2, 3]
    result = [n * n for n in source]
    assert result == [0, 4, 9]
    assert source == [0, 2, 3]
test_square()
print("hand result and input preservation passed")""",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=[*SECTIONS, "all"])
    parser.add_argument("--show", action="store_true", help="print source instead of executing")
    args = parser.parse_args()
    names = [name for name in SECTIONS if name not in ("traceback", "pytest", "repl")] if args.section == "all" else [args.section]
    for name in names:
        if len(names) > 1:
            print(f"--- {name} ---")
        source = SECTIONS[name]
        if args.show:
            print(source)
        else:
            exec(compile(source, f"<python_tour:{name}>", "exec"), {"__name__": "__main__"})

if __name__ == "__main__":
    main()
