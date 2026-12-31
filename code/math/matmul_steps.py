#!/usr/bin/env python3
"""Math 2A checks: from a Python list of numbers to matrix multiplication.

Companion to tutorial/00_math_foundations_2a_lists_to_matrix_multiplication.md.

``EXAMPLES`` holds the exact Python snippets printed in the lesson, one per unit.
The CLI runs one in a fresh child interpreter and prints what the reader sees:

    python code/math/matmul_steps.py --unit dot        # one unit
    python code/math/matmul_steps.py --unit all        # every unit, in lesson order
    python code/math/matmul_steps.py --experiment      # the Do block's counting table
    python code/math/matmul_steps.py --experiment --shape 3 5 2
    python code/math/matmul_steps.py --figures tutorial/figures   # write the two PNGs

The plain-Python helper functions below (``dot``, ``matvec``, ``matmul`` ...) are
the same calculations written as reusable, typed functions; the tests compare them
against NumPy. Importing this module prints nothing and writes nothing. Only the
``--figures`` option writes files, and only into the directory you name.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path
from typing import Sequence

Vector = list[float]
Matrix = list[list[float]]

# --------------------------------------------------------------------------------------
# Plain-Python helpers (no NumPy). Each raises ValueError with a readable message when
# the shapes do not fit, instead of silently truncating like zip() does.
# --------------------------------------------------------------------------------------


def check_same_length(u: Sequence[float], v: Sequence[float]) -> int:
    """Return the shared length of u and v, or raise ValueError naming both lengths."""
    if len(u) != len(v):
        raise ValueError(f"length mismatch: {len(u)} entries versus {len(v)} entries")
    return len(u)


def vector_add(u: Sequence[float], v: Sequence[float]) -> Vector:
    """Add matching entries: result[i] = u[i] + v[i]."""
    n = check_same_length(u, v)
    return [u[i] + v[i] for i in range(n)]


def vector_scale(c: float, u: Sequence[float]) -> Vector:
    """Multiply every entry by the same number c."""
    return [c * x for x in u]


def dot(u: Sequence[float], v: Sequence[float]) -> float:
    """Multiply matching entries, then add the products."""
    n = check_same_length(u, v)
    total: float = 0
    for i in range(n):
        total = total + u[i] * v[i]
    return total


def norm(v: Sequence[float]) -> float:
    """Euclidean length: the square root of v dotted with itself."""
    return math.sqrt(dot(v, v))


def cosine_similarity(u: Sequence[float], v: Sequence[float]) -> float:
    """dot(u, v) / (norm(u) * norm(v)); undefined (ValueError) if either vector is zero."""
    lu, lv = norm(u), norm(v)
    if lu == 0 or lv == 0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return dot(u, v) / (lu * lv)


def shape_of(M: Sequence[Sequence[float]]) -> tuple[int, int]:
    """Return (rows, columns) of a list of lists, or raise ValueError if it is ragged or empty."""
    if len(M) == 0:
        raise ValueError("a matrix needs at least one row")
    for i in range(len(M)):
        if len(M[i]) != len(M[0]):
            raise ValueError(f"row {i} has length {len(M[i])}, but row 0 has length {len(M[0])}")
    return (len(M), len(M[0]))


def transpose(M: Sequence[Sequence[float]]) -> Matrix:
    """Swap row and column positions: result[j][i] = M[i][j]."""
    rows, cols = shape_of(M)
    return [[M[i][j] for i in range(rows)] for j in range(cols)]


def matvec(A: Sequence[Sequence[float]], x: Sequence[float]) -> Vector:
    """One dot product per row of A. Needs columns of A == len(x)."""
    m, n = shape_of(A)
    if n != len(x):
        raise ValueError(f"A has {n} columns but x has {len(x)} entries")
    return [dot(A[i], x) for i in range(m)]


def matmul_shape(a_shape: tuple[int, int], b_shape: tuple[int, int]) -> tuple[int, int]:
    """Shape check before you compute: (m, n) @ (n, p) -> (m, p)."""
    m, n = a_shape
    n2, p = b_shape
    if n != n2:
        raise ValueError(f"inner sizes differ: {a_shape} @ {b_shape} needs {n} == {n2}")
    return (m, p)


def matmul_counting(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> tuple[Matrix, int]:
    """Three nested loops. Return (C, number of scalar multiplications performed)."""
    m, p = matmul_shape(shape_of(A), shape_of(B))
    n = len(B)
    count = 0
    C: Matrix = []
    for i in range(m):
        row: Vector = []
        for j in range(p):
            total: float = 0
            for k in range(n):
                total = total + A[i][k] * B[k][j]
                count = count + 1
            row.append(total)
        C.append(row)
    return C, count


def matmul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> Matrix:
    """C[i][j] = row i of A dotted with column j of B."""
    return matmul_counting(A, B)[0]


def identity(n: int) -> Matrix:
    """n-by-n identity: ones on the main diagonal, zeros elsewhere."""
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def add_bias_rows(X: Sequence[Sequence[float]], b: Sequence[float]) -> Matrix:
    """Add the same bias vector b to every row of X (what NumPy broadcasting does for (m,n)+(n,))."""
    _, n = shape_of(X)
    check_same_length(X[0], b)
    return [[X[i][j] + b[j] for j in range(n)] for i in range(len(X))]


# --------------------------------------------------------------------------------------
# The lesson's snippets, verbatim. The test file checks that each one appears in the
# lesson exactly like this and that its printed output matches the lesson.
# --------------------------------------------------------------------------------------

EXAMPLES: dict[str, str] = {
    "list": """\
v = [3, 1, 4]
print(v)
print(len(v))""",
    "index": """\
v = [3, 1, 4]
print(v[0], v[1], v[2])
print(v[-1], v[-2], v[-3])
print(v[len(v) - 1])""",
    "index-error": """\
v = [3, 1, 4]
print(v[3])""",
    "add-loop": """\
u = [1, -2, 2]
v = [3, 0, -1]
total = []
for i in range(len(u)):
    total.append(u[i] + v[i])
print(total)
scaled = []
for i in range(len(u)):
    scaled.append(2 * u[i])
print(scaled)
print(u + v)""",
    "add-zip": """\
u = [1, -2, 2]
v = [3, 0, -1]
print(list(zip(u, v)))
total = []
for a, b in zip(u, v):
    total.append(a + b)
print(total)
scaled = []
for a in u:
    scaled.append(2 * a)
print(scaled)""",
    "add-comprehension": """\
u = [1, -2, 2]
v = [3, 0, -1]
total = [a + b for a, b in zip(u, v)]
scaled = [2 * a for a in u]
print(total)
print(scaled)""",
    "add-numpy": """\
import numpy as np
u = np.array([1, -2, 2])
v = np.array([3, 0, -1])
print(u + v)
print(2 * u)
print((u + v).tolist(), (2 * u).tolist())""",
    "mismatch": """\
import numpy as np
u = [1, -2, 2]
w = [10, 20]
print([a + b for a, b in zip(u, w)])
try:
    print([a + b for a, b in zip(u, w, strict=True)])
except ValueError as err:
    print("ValueError:", err)
try:
    print(np.array(u) + np.array(w))
except ValueError as err:
    print("ValueError:", str(err).strip())""",
    "dot": """\
import numpy as np
a = [1, 2, 3]
b = [4, 5, 6]
total = 0
for i in range(len(a)):
    product = a[i] * b[i]
    total = total + product
    print("i =", i, "product =", product, "running total =", total)
print(total)
print(sum(x * y for x, y in zip(a, b)))
print(np.dot(a, b), np.array(a) @ np.array(b))""",
    "dot-meaning": """\
def dot(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))

a = [2, 1]
print(dot(a, [4, 2]))
print(dot(a, [-1, 2]))
print(dot(a, [-2, -1]))
print(dot(a, [3, -1]))""",
    "norm": """\
import math
import numpy as np
v = [3, 4]
squared_length = sum(x * x for x in v)
print(squared_length)
print(math.sqrt(squared_length))
print(np.linalg.norm(v), math.sqrt(np.dot(v, v)))""",
    "cosine": """\
import math
u = [3, 4]
v = [4, 0]
dot_uv = sum(x * y for x, y in zip(u, v))
length_u = math.sqrt(sum(x * x for x in u))
length_v = math.sqrt(sum(x * x for x in v))
print(dot_uv, length_u, length_v)
print(dot_uv / (length_u * length_v))

def cosine(p, q):
    top = sum(x * y for x, y in zip(p, q, strict=True))
    return top / (math.sqrt(sum(x * x for x in p)) * math.sqrt(sum(y * y for y in q)))

print(cosine([6, 8], [4, 0]))
print(cosine([3, 4], [-4, 3]))
print(cosine([3, 4], [-6, -8]))""",
    "matrix": """\
import numpy as np
A = [[1, 2, 0],
     [-1, 0, 3]]
print(len(A), len(A[0]))
print(A[1])
print(A[1][2])
column_1 = [row[1] for row in A]
print(column_1)
M = np.array(A)
print(M.shape, M[1, 2], M[:, 1].tolist())""",
    "ragged": """\
import numpy as np

def shape_of(M):
    for i in range(len(M)):
        if len(M[i]) != len(M[0]):
            raise ValueError(f"row {i} has length {len(M[i])}, but row 0 has length {len(M[0])}")
    return (len(M), len(M[0]))

print(shape_of([[1, 2, 3], [4, 5, 6]]))
R = [[1, 2, 3],
     [4, 5]]
print([len(row) for row in R])
try:
    shape_of(R)
except ValueError as err:
    print("ValueError:", err)
try:
    np.array(R)
except ValueError as err:
    print("ValueError:", err)""",
    "transpose": """\
import numpy as np
A = [[1, 2, 3],
     [4, 5, 6]]
rows, cols = len(A), len(A[0])
T = []
for j in range(cols):
    new_row = []
    for i in range(rows):
        new_row.append(A[i][j])
    T.append(new_row)
print(T)
print(np.array(A).T.tolist())
print(np.array(A).reshape(3, 2).tolist())""",
    "matvec": """\
import numpy as np
A = [[1, 2, 0],
     [-1, 0, 3]]
x = [2, -1, 4]
y = []
for i in range(len(A)):
    total = 0
    for j in range(len(x)):
        total = total + A[i][j] * x[j]
    y.append(total)
print(y)
print((np.array(A) @ np.array(x)).tolist())""",
    "matvec-error": """\
import numpy as np
A = np.array([[1, 2, 0],
              [-1, 0, 3]])
x = np.array([2, -1])
print(A.shape, x.shape)
print(A @ x)""",
    "matmul": """\
import numpy as np
A = [[1, 2, 0],
     [0, 1, -1]]
B = [[1, 0],
     [0, 1],
     [2, 3]]
m, n, p = len(A), len(B), len(B[0])
C = []
for i in range(m):
    row = []
    for j in range(p):
        total = 0
        for k in range(n):
            total = total + A[i][k] * B[k][j]
        row.append(total)
    C.append(row)
print(C)
print((np.array(A) @ np.array(B)).tolist())""",
    "shapes": """\
import numpy as np

def matmul_shape(a_shape, b_shape):
    m, n = a_shape
    n2, p = b_shape
    if n != n2:
        raise ValueError(f"inner sizes differ: {a_shape} @ {b_shape} needs {n} == {n2}")
    return (m, p)

print(matmul_shape((2, 3), (3, 2)))
print(matmul_shape((3, 2), (2, 3)))
print(matmul_shape((5, 3), (3, 7)))
try:
    matmul_shape((2, 3), (2, 3))
except ValueError as err:
    print("ValueError:", err)
try:
    np.ones((2, 3)) @ np.ones((2, 3))
except ValueError as err:
    print("ValueError:", err)""",
    "order": """\
import numpy as np
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[0, 1],
              [1, 0]])
print((A @ B).tolist())
print((B @ A).tolist())
print(np.array_equal(A @ B, B @ A))""",
    "star": """\
import numpy as np
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[0, 1],
              [1, 0]])
print((A * B).tolist())
print((A @ B).tolist())
try:
    np.ones((2, 3)) * np.ones((3, 2))
except ValueError as err:
    print("ValueError:", str(err).strip())
print([1, 2] * 2)""",
    "identity": """\
import numpy as np
n = 3
I = []
for i in range(n):
    row = []
    for j in range(n):
        if i == j:
            row.append(1)
        else:
            row.append(0)
    I.append(row)
print(I)
print(np.eye(3, dtype=int).tolist())
A = np.array([[1, 2, 0],
              [-1, 0, 3]])
print((np.eye(2, dtype=int) @ A).tolist())
print((A @ np.eye(3, dtype=int)).tolist())""",
    "broadcast": """\
import numpy as np
X = [[1, 2, 3],
     [4, 5, 6]]
b = [10, 20, 30]
out = []
for row in X:
    out.append([x + c for x, c in zip(row, b)])
print(out)
Xa = np.array(X)
ba = np.array(b)
print(Xa.shape, ba.shape, (Xa + ba).shape)
print((Xa + ba).tolist())
col = np.array([[1], [2], [3]])
print(col.shape, ba.shape, (col + ba).shape)
print((col + ba).tolist())""",
    "count": """\
def matmul_counting(A, B):
    m, n, p = len(A), len(B), len(B[0])
    count = 0
    C = []
    for i in range(m):
        row = []
        for j in range(p):
            total = 0
            for k in range(n):
                total = total + A[i][k] * B[k][j]
                count = count + 1
            row.append(total)
        C.append(row)
    return C, count

A = [[1, 2, 0],
     [0, 1, -1]]
B = [[1, 0],
     [0, 1],
     [2, 3]]
C, count = matmul_counting(A, B)
print(C, count, 2 * 3 * 2)
x_as_column = [[2], [-1], [4]]
print(matmul_counting([[1, 2, 0], [-1, 0, 3]], x_as_column))""",
    "linear": """\
import torch
W = [[0.5, -1.0, 2.0],
     [1.0, 0.0, -0.5]]
b = [0.5, -1.0]
x = [2.0, 1.0, 3.0]
y = []
for i in range(len(W)):
    total = 0.0
    for j in range(len(x)):
        total = total + W[i][j] * x[j]
    y.append(total + b[i])
print(y)
layer = torch.nn.Linear(3, 2)
with torch.no_grad():
    layer.weight.copy_(torch.tensor(W))
    layer.bias.copy_(torch.tensor(b))
print(layer.weight.shape, layer.bias.shape)
print(layer(torch.tensor(x)).tolist())""",
    "batch": """\
import numpy as np
import torch
W = np.array([[0.5, -1.0, 2.0],
              [1.0, 0.0, -0.5]])
b = np.array([0.5, -1.0])
X = np.array([[2.0, 1.0, 3.0],
              [1.0, 0.0, 0.0],
              [0.0, 2.0, -2.0],
              [1.0, 1.0, 1.0]])
print(X.shape, W.T.shape, (X @ W.T).shape)
Y = X @ W.T + b
print(Y.tolist())
for row in X:
    print((W @ row + b).tolist())
layer = torch.nn.Linear(3, 2)
with torch.no_grad():
    layer.weight.copy_(torch.tensor(W, dtype=torch.float32))
    layer.bias.copy_(torch.tensor(b, dtype=torch.float32))
print(layer(torch.tensor(X, dtype=torch.float32)).tolist())""",
    "attention": """\
import numpy as np
Q = [[1, 0],
     [0, 1],
     [1, 1]]
K = [[1, 0],
     [1, 1],
     [-1, 2]]
scores = []
for i in range(3):
    row = []
    for j in range(3):
        row.append(sum(q * k for q, k in zip(Q[i], K[j])))
    scores.append(row)
for row in scores:
    print(row)
S = np.array(Q) @ np.array(K).T
print(S.shape)
print(S.tolist())""",
}

#: Units whose snippet ends in an uncaught error; the CLI shows the real traceback.
TRACEBACK_UNITS = frozenset({"index-error", "matvec-error"})


def run_unit(name: str, python: str = sys.executable) -> str:
    """Run one lesson snippet in a fresh, unbuffered child interpreter; return what it prints.

    stdout and stderr are merged so a traceback appears after the lines printed before it.
    """
    code = EXAMPLES[name]
    proc = subprocess.run([python, "-u", "-c", code], capture_output=False, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    expected_failure = name in TRACEBACK_UNITS
    if (proc.returncode != 0) != expected_failure:
        raise RuntimeError(f"unit {name!r} exited with {proc.returncode}:\n{proc.stdout}")
    return proc.stdout


# --------------------------------------------------------------------------------------
# The Do block's experiment: count multiplications and compare with m*n*p.
# --------------------------------------------------------------------------------------

DEFAULT_SHAPES: tuple[tuple[int, int, int], ...] = (
    (2, 3, 2), (3, 2, 3), (1, 4, 1), (4, 1, 4), (4, 6, 4), (8, 12, 8),
)


def _seeded_matrix(rows: int, cols: int, seed: int) -> Matrix:
    import numpy as np
    return np.random.default_rng(seed).integers(-3, 4, size=(rows, cols)).tolist()


def experiment(shapes: Sequence[tuple[int, int, int]] = DEFAULT_SHAPES) -> str:
    """Return the counting table: counted multiplications vs m*n*p, result vs NumPy."""
    import numpy as np
    lines = [f"{'A shape':<9}{'B shape':<9}{'counted':>8}{'m*n*p':>7}  result matches numpy"]
    for seed, (m, n, p) in enumerate(shapes):
        A, B = _seeded_matrix(m, n, 2 * seed), _seeded_matrix(n, p, 2 * seed + 1)
        C, count = matmul_counting(A, B)
        same = bool(np.array_equal(np.array(C), np.array(A) @ np.array(B)))
        lines.append(f"{str((m, n)):<9}{str((n, p)):<9}{count:>8}{m * n * p:>7}  {same}")
    A, B, C = _seeded_matrix(2, 3, 100), _seeded_matrix(3, 2, 101), _seeded_matrix(2, 3, 102)
    AB, c1 = matmul_counting(A, B)
    ABC1, c2 = matmul_counting(AB, C)
    BC, c3 = matmul_counting(B, C)
    ABC2, c4 = matmul_counting(A, BC)
    lines.append(f"chain A(2,3) B(3,2) C(2,3): (AB)C counted {c1 + c2}, "
                 f"A(BC) counted {c3 + c4}, same result {ABC1 == ABC2}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Figures (written only when --figures is given).
# --------------------------------------------------------------------------------------


def make_figures(outdir: Path) -> list[Path]:
    """Write math2a_dot_directions.png and math2a_matmul_entry.png into outdir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    a = (2, 1)
    cases = [((4, 2), "same direction"), ((-1, 2), "perpendicular"), ((-2, -1), "opposite")]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4))
    label_at = {(2, 1): (2.15, 0.25), (4, 2): (3.2, 2.45), (-1, 2): (-2.9, 2.4),
                (-2, -1): (-2.9, -1.75)}
    for ax, (b, label) in zip(axes, cases):
        # b is drawn first and wider, so a stays visible when the two arrows overlap.
        for vec, colour, name, width in ((b, "#c2541b", "b", 4.5), (a, "#1f5fa8", "a", 2.0)):
            ax.annotate("", xy=vec, xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=width))
            ax.text(*label_at[vec], f"{name}={vec}", color=colour, fontsize=10)
        ax.axhline(0, color="#999999", lw=0.6)
        ax.axvline(0, color="#999999", lw=0.6)
        ax.set_xlim(-3, 5.6)
        ax.set_ylim(-2.5, 3.2)
        ax.set_aspect("equal")
        ax.set_xticks(range(-3, 6))
        ax.set_yticks(range(-2, 4))
        ax.tick_params(labelsize=8)
        ax.grid(True, lw=0.3, color="#dddddd")
        ax.set_title(f"{label}: a·b = {dot(a, b)}", fontsize=11)
    fig.suptitle("The sign of the dot product: positive, zero, negative", fontsize=12)
    fig.tight_layout()
    path = outdir / "math2a_dot_directions.png"
    fig.savefig(path, dpi=110, metadata={"Software": None})
    plt.close(fig)
    written.append(path)

    A = [[1, 2, 0], [0, 1, -1]]
    B = [[1, 0], [0, 1], [2, 3]]
    C = matmul(A, B)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6),
                             gridspec_kw={"width_ratios": [3, 2, 2]})
    hi_row, hi_col = 0, 1

    def draw(ax, M, title, highlight):
        rows, cols = len(M), len(M[0])
        for i in range(rows):
            for j in range(cols):
                on = highlight(i, j)
                ax.add_patch(plt.Rectangle((j, rows - 1 - i), 1, 1, fill=True,
                                           facecolor="#ffd9a8" if on else "white",
                                           edgecolor="#333333", lw=1))
                ax.text(j + 0.5, rows - 1 - i + 0.5, str(M[i][j]), ha="center", va="center",
                        fontsize=14, fontweight="bold" if on else "normal")
        ax.set_xlim(-0.1, cols + 0.1)
        ax.set_ylim(-0.1, 3.1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=11)

    draw(axes[0], A, "A, shape (2, 3): row 0", lambda i, j: i == hi_row)
    draw(axes[1], B, "B, shape (3, 2): column 1", lambda i, j: j == hi_col)
    draw(axes[2], C, "C = A @ B, shape (2, 2): C[0][1]",
         lambda i, j: (i, j) == (hi_row, hi_col))
    fig.suptitle("C[0][1] = row 0 of A · column 1 of B = 1·0 + 2·1 + 0·3 = 2", fontsize=12)
    fig.tight_layout()
    path = outdir / "math2a_matmul_entry.png"
    fig.savefig(path, dpi=110, metadata={"Software": None})
    plt.close(fig)
    written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--unit", choices=[*EXAMPLES, "all"], help="run one lesson snippet")
    mode.add_argument("--list", action="store_true", help="list unit names in lesson order")
    mode.add_argument("--experiment", action="store_true", help="the Do block's counting table")
    mode.add_argument("--figures", metavar="DIR", help="write the lesson's two figures into DIR")
    parser.add_argument("--shape", nargs=3, type=int, metavar=("M", "N", "P"),
                        help="with --experiment: count one (M,N) @ (N,P) product of your choice")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(EXAMPLES))
    elif args.experiment:
        if args.shape and min(args.shape) < 1:
            parser.error("--shape sizes must be positive integers")
        shapes = (tuple(args.shape),) if args.shape else DEFAULT_SHAPES
        print(experiment(shapes), end="")
    elif args.figures:
        for path in make_figures(Path(args.figures)):
            print(path)
    elif args.unit == "all":
        for name in EXAMPLES:
            print(f"--- {name}")
            print(run_unit(name), end="")
    else:
        print(run_unit(args.unit), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
