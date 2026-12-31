"""Math 1C: Graphing -- tables, figures and one sampling experiment.

Every table quoted in ``tutorial/00_math_foundations_1c_graphing.md`` is printed
by ``table NAME``; every figure the lesson embeds is redrawn by ``figures``.
The lesson's Python snippets compute the same tables with plain loops; the
tests check that the snippets, this module and the lesson text agree.

Usage (from the repository root)::

    python code/math/graphing.py table --list          # the table names
    python code/math/graphing.py table slopes          # print one table
    python code/math/graphing.py figures --out DIR     # redraw every figure
    python code/math/graphing.py experiment --out DIR  # the sampling experiment

Importing this module writes nothing to disk. ``figures`` and ``experiment``
write only into the folder given by ``--out``; without it they use the
reader's lesson folder ``work/day0/math_foundations_1c_graphing/``. Output
under ``runs/`` (author evidence) is refused.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
READER_DIR = ROOT / "work" / "day0" / "math_foundations_1c_graphing"
DPI = 100
PREFIX = "math1c_"

Point = tuple[float, float]


# ----------------------------------------------------------------------------- computations
def table_of_values(f: Callable[[float], float], xs: Sequence[float]) -> list[Point]:
    """Return the points (x, f(x)) for each input, in input order."""
    return [(x, f(x)) for x in xs]


def slope(p: Point, q: Point) -> float | None:
    """Rise over run from p to q; None when the run is zero (a vertical line)."""
    run = q[0] - p[0]
    if run == 0:
        return None
    return (q[1] - p[1]) / run


def line_through(p: Point, q: Point) -> tuple[float, float]:
    """Slope m and intercept b of the non-vertical line y = m x + b through p and q."""
    m = slope(p, q)
    if m is None:
        raise ValueError("a vertical line has no equation of the form y = m x + b")
    return m, p[1] - m * p[0]


def x_intercept(m: float, b: float) -> float | None:
    """Where y = m x + b crosses the x-axis; None for a horizontal line."""
    if m == 0:
        return None
    return -b / m


def quadratic_vertex(a: float, b: float, c: float) -> Point:
    """Vertex (turning point) of y = a x^2 + b x + c, a != 0."""
    xv = -b / (2 * a)
    return xv, a * xv * xv + b * xv + c


def quadratic_roots(a: float, b: float, c: float) -> tuple[float, ...]:
    """Real roots of a x^2 + b x + c = 0, smallest first (empty if none)."""
    disc = b * b - 4 * a * c
    if disc < 0:
        return ()
    if disc == 0:
        return (-b / (2 * a),)
    r1, r2 = (-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)
    return tuple(sorted((r1, r2)))


def sign_changes(xs: Sequence[float], ys: Sequence[float]) -> list[tuple[str, float, float]]:
    """Zeros and opposite-sign rows: ('at', x, x) or ('between', x_left, x_right).

    Opposite signs imply a zero between rows only for a function defined and
    continuous throughout that interval. A zero need not be a crossing.
    """
    found: list[tuple[str, float, float]] = []
    for i in range(len(xs)):
        if ys[i] == 0:
            found.append(("at", xs[i], xs[i]))
        if i < len(xs) - 1 and ys[i] * ys[i + 1] < 0:
            found.append(("between", xs[i], xs[i + 1]))
    return found


def local_extrema(xs: Sequence[float], ys: Sequence[float]) -> list[tuple[str, float, float]]:
    """Interior table rows higher (or lower) than both neighbours."""
    out: list[tuple[str, float, float]] = []
    for i in range(1, len(xs) - 1):
        if ys[i] > ys[i - 1] and ys[i] > ys[i + 1]:
            out.append(("max", xs[i], ys[i]))
        if ys[i] < ys[i - 1] and ys[i] < ys[i + 1]:
            out.append(("min", xs[i], ys[i]))
    return out


def running_mean(values: Sequence[float], window: int) -> list[float]:
    """Trailing mean of each full window: entry j averages values[j : j + window]."""
    if window < 1:
        raise ValueError("window must be at least 1")
    return [sum(values[i - window + 1:i + 1]) / window for i in range(window - 1, len(values))]


def synthetic_loss(steps: int = 200, seed: int = 0) -> list[float]:
    """An honest synthetic training-loss curve: 0.4 + 2 exp(-step/25) plus N(0, 0.06) noise."""
    rng = np.random.default_rng(seed)
    return [0.4 + 2.0 * math.exp(-s / 25) + rng.normal(0, 0.06) for s in range(steps)]


def sigmoid(x: float) -> float:
    """The logistic sigmoid 1 / (1 + e^(-x)); every output lies strictly between 0 and 1."""
    return 1 / (1 + math.exp(-x))


def relu(x: float) -> float:
    """The rectified linear unit max(0, x)."""
    return max(0, x)


def descent_loss(w: float) -> float:
    """The one-parameter loss slice (w - 3)^2."""
    return (w - 3) ** 2


def descent_slope(w: float) -> float:
    """Slope of (w - 3)^2 at w, namely 2 (w - 3)."""
    return 2 * (w - 3)


def descent_steps(w0: float = 0.0, lr: float = 0.25, steps: int = 6) -> list[tuple[int, float, float, float]]:
    """Gradient-descent rows (step, w, loss, slope) on (w - 3)^2, recorded before each update."""
    rows, w = [], w0
    for step in range(steps):
        rows.append((step, w, descent_loss(w), descent_slope(w)))
        w = w - lr * descent_slope(w)
    return rows


HEATMAP_TOKENS = ["the", "cat", "sat", "down"]
HEATMAP_WEIGHTS = np.array([
    [1.00, 0.00, 0.00, 0.00],
    [0.30, 0.70, 0.00, 0.00],
    [0.10, 0.60, 0.30, 0.00],
    [0.05, 0.15, 0.50, 0.30],
])


def max_gap(n_points: int, phase: float, start: float = 0.0, stop: float = 4 * math.pi,
            fine: int = 4001) -> float:
    """Largest vertical distance between sin(x + phase) and the straight-segment drawing
    through n equally spaced samples on [start, stop], measured on a fine grid."""
    xs = np.linspace(start, stop, n_points)
    grid = np.linspace(start, stop, fine)
    drawn = np.interp(grid, xs, np.sin(xs + phase))
    return float(np.max(np.abs(drawn - np.sin(grid + phase))))


def interpolation_bound(n_points: int, start: float = 0.0, stop: float = 4 * math.pi) -> float:
    """Theorem bound h^2/8 * max|f''| for straight segments of spacing h; max|sin''| = 1."""
    h = (stop - start) / (n_points - 1)
    return h * h / 8


def experiment_rows(points: Sequence[int], seeds: Sequence[int]) -> list[dict[str, float]]:
    """One row per (points, seed): a random phase from the seed and the measured gap."""
    rows = []
    for n in points:
        for seed in seeds:
            phase = float(np.random.default_rng(seed).uniform(0, 2 * math.pi))
            rows.append({"points": n, "seed": seed, "phase": phase,
                         "gap": max_gap(n, phase), "bound": interpolation_bound(n)})
    return rows


# ----------------------------------------------------------------------------- printed tables
# Each function prints exactly what the lesson's snippet of the same name prints.
def t_number_line() -> None:
    values = [-3, -1.5, 0, 2, 3.5]
    for v in values:
        print(f"position {v:>4}   distance from zero {abs(v):>3}   left of zero? {v < 0}")
    print("distance from -3 to 2:", abs(2 - (-3)))


def quadrant(x: float, y: float) -> str:
    """Name the quadrant of (x, y), or say that the point lies on an axis."""
    if x == 0 or y == 0:
        return "on an axis (no quadrant)"
    if x > 0 and y > 0:
        return "quadrant I"
    if x < 0 and y > 0:
        return "quadrant II"
    if x < 0 and y < 0:
        return "quadrant III"
    return "quadrant IV"


QUADRANT_POINTS = [(3, 2), (2, 3), (-3, 2), (-3, -2), (3, -2), (0, 4), (-2, 0)]


def t_quadrants() -> None:
    for x, y in QUADRANT_POINTS:
        print(f"({x:>2}, {y:>2})  ->  {quadrant(x, y)}")


FIRST_POINTS = [(3, -2), (-1, 4)]


def t_first_points() -> None:
    for x, y in FIRST_POINTS:
        across = "right" if x > 0 else "left"
        up = "up" if y > 0 else "down"
        print(f"({x}, {y}): start at the origin, move {across} {abs(x)}, then {up} {abs(y)}")


def t_table_points() -> None:
    pts = table_of_values(lambda x: 2 * x + 1, list(range(-2, 4)))
    for x, y in pts:
        print(f"x = {x:>2}   y = 2 * {x:>2} + 1 = {y:>2}")
    print("xs =", [p[0] for p in pts])
    print("ys =", [p[1] for p in pts])
    print("points =", pts)


def t_mismatch() -> None:
    xs, ys = [-2, -1, 0, 1, 2, 3], [-3, -1, 1, 3, 5]
    print("len(xs) =", len(xs), "  len(ys) =", len(ys))
    fig, ax = plt.subplots()
    try:
        ax.plot(xs, ys, "o")
    except ValueError as error:
        print("ValueError:", error)
    plt.close(fig)


def t_function_graph() -> None:
    for x in [-2, -1, 0, 1, 2]:
        print(f"f({x:>2}) = {x ** 2}")
    xs = np.linspace(-2, 2, 81)
    ys = xs ** 2
    print("number of sample points:", len(xs))
    print("first, second and last input:", xs[0], xs[1], xs[-1])
    print("first, second and last output:", ys[0], ys[1], ys[-1])
    y_top = math.sqrt(4 - 1 ** 2)
    print(f"on the circle, x = 1 pairs with y = {y_top:.4f} and with y = {-y_top:.4f}")


def t_grids() -> None:
    numbers = [1, 2, 3]
    print("list * 2           :", numbers * 2)
    print("array * 2          :", np.array(numbers) * 2)
    print("range(0, 5)        :", list(range(0, 5)))
    print("np.arange(0, 5, 1) :", np.arange(0, 5, 1))
    print("np.linspace(0, 4, 5):", np.linspace(0, 4, 5))
    print("np.linspace(0, 5, 5):", np.linspace(0, 5, 5))
    print("np.arange(1, 1.3, 0.1):", np.arange(1, 1.3, 0.1))
    print("1.3 - 1 is stored as:", 1.3 - 1)


SLOPE_CASES = [
    ("rising", (1, 3), (4, 9)),
    ("falling", (0, 4), (2, 0)),
    ("flat", (-1, 3), (4, 3)),
    ("vertical", (2, -1), (2, 3)),
]


def t_slopes() -> None:
    for name, p, q in SLOPE_CASES:
        rise, run = q[1] - p[1], q[0] - p[0]
        s = slope(p, q)
        result = "undefined (run is 0)" if s is None else s
        print(f"{name:<8} {p} -> {q}: rise = {rise:>2}, run = {run}, slope = {result}")
    print("points (1, 2) and (3, 7):")
    print("  rise / run  =", (7 - 2) / (3 - 1))
    print("  rise // run =", (7 - 2) // (3 - 1))


LINE_P, LINE_Q = (1, 3), (4, 9)


def t_line_equation() -> None:
    (x1, y1), (x2, y2) = LINE_P, LINE_Q
    m, b = line_through(LINE_P, LINE_Q)
    print(f"slope m = ({y2} - {y1}) / ({x2} - {x1}) = {m}")
    print(f"intercept b = {y1} - {m} * {x1} = {b}")
    print(f"equation: y = {m}x + {b}")
    print(f"check the second point: {m} * {x2} + {b} = {m * x2 + b}")
    print(f"y-intercept: (0, {b})")
    print(f"x-intercept: ({x_intercept(m, b)}, 0)")


def cubic(x: float) -> float:
    """The function x^3 - 3x used to practise reading a graph."""
    return x ** 3 - 3 * x


def cubic_table() -> tuple[list[float], list[float]]:
    xs = [-2.5 + 0.5 * i for i in range(11)]
    return xs, [cubic(x) for x in xs]


def t_reading() -> None:
    xs, ys = cubic_table()
    print("   x        y    change  direction")
    for i in range(len(xs)):
        if i == 0:
            print(f"{xs[i]:>4}  {ys[i]:>7.3f}")
        else:
            change = ys[i] - ys[i - 1]
            direction = "up" if change > 0 else "down"
            print(f"{xs[i]:>4}  {ys[i]:>7.3f}  {change:>+7.3f}  {direction}")
    for kind, a, b in sign_changes(xs, ys):
        if kind == "at":
            print(f"meets the x-axis at x = {a}")
        else:
            print(f"crosses the x-axis between x = {a} and x = {b}")
    print(f"largest y in the table: {max(ys)} at x = {xs[ys.index(max(ys))]}")
    for kind, x, y in local_extrema(xs, ys):
        word = "higher than both neighbouring rows" if kind == "max" else "lower than both neighbouring rows"
        print(f"{word}: y = {y} at x = {x}")


def parabola(x: float) -> float:
    """The parabola x^2 - 2x - 3 = (x - 3)(x + 1)."""
    return x ** 2 - 2 * x - 3


def t_parabola() -> None:
    for x in range(-2, 5):
        print(f"x = {x:>2}   f(x) = {parabola(x):>2}   (x - 3)(x + 1) = {(x - 3) * (x + 1):>2}")
    xv, yv = quadratic_vertex(1, -2, -3)
    print("vertex:", (xv, yv))
    r1, r2 = quadratic_roots(1, -2, -3)
    print("roots:", r1, r2)
    print("y-intercept:", parabola(0))


def t_abs_sqrt() -> None:
    for x in [-4, -1, 0, 1, 4, 9]:
        root = math.sqrt(x) if x >= 0 else "undefined (no real square root)"
        print(f"x = {x:>2}   |x| = {abs(x)}   sqrt(x) = {root}")
    try:
        math.sqrt(-1)
    except ValueError as error:
        print("math.sqrt(-1) -> ValueError:", error)


def t_reciprocal() -> None:
    for x in [-2, -1, -0.5, 0.5, 1, 2]:
        print(f"x = {x:>4}   1/x = {1 / x:>4}")
    try:
        1 / 0
    except ZeroDivisionError as error:
        print("1 / 0 -> ZeroDivisionError:", error)
    xs = np.linspace(-2, 2, 20)
    print("the two samples nearest 0:", xs[9], xs[10])
    print("their reciprocals:", 1 / xs[9], 1 / xs[10])


def t_exp_log() -> None:
    for x in [-2, -1, 0, 1, 2, 3]:
        y = 2 ** x
        print(f"x = {x:>2}   2**x = {y:>4}   log2({y}) = {math.log2(y)}")


def t_transformations() -> None:
    f = lambda x: x ** 2  # noqa: E731
    print(" x  f(x)  f(x)+2  f(x-3)  2*f(x)  -f(x)")
    for x in range(0, 5):
        print(f"{x:>2}  {f(x):>4}  {f(x) + 2:>6}  {f(x - 3):>6}  {2 * f(x):>6}  {-f(x):>5}")


def meet_parabola(x: float) -> float:
    return x ** 2 - 1


def meet_line(x: float) -> float:
    return x + 1


def t_intersection() -> None:
    print(" x  parabola  line  difference")
    for x in range(-3, 4):
        d = meet_parabola(x) - meet_line(x)
        note = "   <- the graphs meet" if d == 0 else ""
        print(f"{x:>2}  {meet_parabola(x):>8}  {meet_line(x):>4}  {d:>10}{note}")
    for x in [-1, 2]:
        print(f"check x = {x:>2}: parabola {meet_parabola(x)}, line {meet_line(x)}, "
              f"equal? {meet_parabola(x) == meet_line(x)}")
    for x in [1.3, 1.4, 1.5]:
        print(f"x = {x}: x**2 - 2 = {x ** 2 - 2:+.2f}")
    print("algebra: sqrt(2) =", 2 ** 0.5)


SCALE_WEEKS = [1, 2, 3, 4, 5]
SCALE_ACCURACY = [90.0, 90.5, 91.0, 91.5, 92.0]


def t_scale() -> None:
    change = SCALE_ACCURACY[-1] - SCALE_ACCURACY[0]
    print("change:", change, "percentage points")
    print("relative change:", round(100 * change / SCALE_ACCURACY[0], 2), "%")


def t_log_axis() -> None:
    for x in range(0, 11, 2):
        y = 2 ** x
        print(f"x = {x:>2}   y = 2**x = {y:>4}   log10(y) = {math.log10(y):.3f}")


def t_sampling() -> None:
    for n in [5, 6]:
        print(f"{n} samples of sin(x) between 0 and 4*pi:")
        for x in np.linspace(0, 4 * np.pi, n):
            print(f"   x = {x:6.3f}   sin(x) = {np.sin(x):.3g}")


CHART_SENTENCE = "the cat sat on the mat the end"
CHART_EDGES = [-3, -2, -1, 0, 1, 2, 3]


def word_counts(sentence: str) -> dict[str, int]:
    """Count each word, in first-appearance order."""
    counts: dict[str, int] = {}
    for word in sentence.split():
        counts[word] = counts.get(word, 0) + 1
    return counts


def histogram_counts(values: Sequence[float], edges: Sequence[float]) -> list[int]:
    """Count [left, right) bins, including the right endpoint of the final bin."""
    return [sum(1 for v in values if left <= v < right or (right == edges[-1] and v == right))
            for left, right in zip(edges[:-1], edges[1:])]


def t_chart_types() -> None:
    print("bar data (word counts):", word_counts(CHART_SENTENCE))
    values = np.random.default_rng(1).normal(0, 1, 200)
    for (left, right), n in zip(zip(CHART_EDGES[:-1], CHART_EDGES[1:]), histogram_counts(values, CHART_EDGES)):
        closing = "]" if right == CHART_EDGES[-1] else ")"
        print(f"bin [{left:>2}, {right:>2}{closing}: {n}")
    print("values outside [-3, 3]:", int(np.sum((values < -3) | (values > 3))))


LOSS_WINDOW = 10
LOSS_ROWS = [0, 1, 2, 9, 10, 50, 100, 199]


def t_loss_curve() -> None:
    loss = synthetic_loss()
    smooth = running_mean(loss, LOSS_WINDOW)
    print("step   raw loss   running mean (window 10)")
    for i in LOSS_ROWS:
        if i < LOSS_WINDOW - 1:
            print(f"{i:>4}   {loss[i]:.4f}     (window not full yet)")
        else:
            print(f"{i:>4}   {loss[i]:.4f}     {smooth[i - LOSS_WINDOW + 1]:.4f}")
    print("lowest raw loss:", round(min(loss), 4), "at step", loss.index(min(loss)))
    print("lowest running mean:", round(min(smooth), 4))


def t_activations() -> None:
    print("   x  sigmoid     tanh  relu")
    for x in range(-3, 4):
        print(f"{x:>4}   {sigmoid(x):.4f}  {math.tanh(x):+.4f}  {relu(x):>4}")


def t_descent() -> None:
    h = 0.001
    print("slope check at w = 0:", round((descent_loss(0 + h) - descent_loss(0)) / h, 6),
          "  formula 2*(w - 3) gives", descent_slope(0))
    print("step        w        loss     slope")
    for step, w, loss, s in descent_steps():
        print(f"{step:>4}  {w:>7.5f}  {loss:>10.6f}  {s:>8.4f}")


def t_heatmap() -> None:
    weights = HEATMAP_WEIGHTS
    print("shape (rows, columns):", weights.shape)
    for i, token in enumerate(HEATMAP_TOKENS):
        print(f"row {i} {token:>4}: {weights[i]}   row sum = {weights[i].sum():.2f}")
    print("cell [2, 1] =", weights[2, 1], "-> row 'sat' puts", weights[2, 1], "of its weight on column 'cat'")


TABLES: dict[str, Callable[[], None]] = {
    "number_line": t_number_line,
    "quadrants": t_quadrants,
    "first_points": t_first_points,
    "table_points": t_table_points,
    "mismatch": t_mismatch,
    "function_graph": t_function_graph,
    "grids": t_grids,
    "slopes": t_slopes,
    "line_equation": t_line_equation,
    "reading": t_reading,
    "parabola": t_parabola,
    "abs_sqrt": t_abs_sqrt,
    "reciprocal": t_reciprocal,
    "exp_log": t_exp_log,
    "transformations": t_transformations,
    "intersection": t_intersection,
    "scale": t_scale,
    "log_axis": t_log_axis,
    "sampling": t_sampling,
    "chart_types": t_chart_types,
    "loss_curve": t_loss_curve,
    "activations": t_activations,
    "descent": t_descent,
    "heatmap": t_heatmap,
}


def render_table(name: str) -> str:
    """Return the text that ``table NAME`` prints."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        TABLES[name]()
    return buffer.getvalue()


# ----------------------------------------------------------------------------- figures
def _axes_through_origin(ax) -> None:
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)


def figure_number_line() -> Figure:
    values = [-3, -1.5, 0, 2, 3.5]
    fig, ax = plt.subplots(figsize=(7, 1.8))
    ax.axhline(0, color="black", linewidth=1)
    ax.plot(values, [0] * len(values), "o", color="tab:blue", markersize=8)
    for v in values:
        ax.annotate(str(v), (v, 0), textcoords="offset points", xytext=(0, 10), ha="center")
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-1, 1)
    ax.set_xticks(range(-4, 5))
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_position("zero")
    ax.set_xlabel("position on the number line (negative to the left, positive to the right)")
    ax.set_title("Five positions on one number line")
    return fig


def figure_quadrants() -> Figure:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    _axes_through_origin(ax)
    for x, y in QUADRANT_POINTS:
        colour = "tab:red" if (x, y) in [(3, 2), (2, 3)] else "tab:blue"
        ax.plot(x, y, "o", color=colour, markersize=7)
        ax.annotate(f"({x}, {y})", (x, y), textcoords="offset points", xytext=(6, 6))
    for text, (tx, ty) in [("I  (+, +)", (2.6, 4.3)), ("II  (-, +)", (-4.4, 4.3)),
                           ("III  (-, -)", (-4.4, -4.5)), ("IV  (+, -)", (2.6, -4.5))]:
        ax.text(tx, ty, text, fontsize=11, color="dimgray")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (first number of the pair)")
    ax.set_ylabel("y (second number of the pair)")
    ax.set_title("Quadrants; (3, 2) and (2, 3) in red are different points")
    ax.grid(True, alpha=0.3)
    return fig


def figure_first_points() -> Figure:
    points = FIRST_POINTS
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    for x, y in points:
        ax.plot(x, y, "o", color="tab:blue", markersize=8)
        ax.plot([x, x], [0, y], "--", color="gray", linewidth=1)
        ax.plot([0, x], [y, y], "--", color="gray", linewidth=1)
        ax.annotate(f"({x}, {y})", (x, y), textcoords="offset points", xytext=(8, 8))
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_xlabel("x (horizontal position)")
    ax.set_ylabel("y (vertical position)")
    ax.set_title("Two plotted points")
    ax.grid(True, alpha=0.3)
    return fig


def figure_anatomy() -> Figure:
    xs = [0, 1, 2, 3, 4]
    ys = [1, 3, 5, 7, 9]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(xs, ys, "o-", label="y = 2x + 1")
    ax.set_xlabel("x (input)")
    ax.set_ylabel("y (output)")
    ax.set_title("Title: one line saying what the graph shows")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(-1, 12)
    box = dict(boxstyle="round", fc="lightyellow", ec="gray")
    arrow = dict(arrowstyle="->", color="tab:red")
    notes = [
        ("line (connects the markers)", (2.5, 6), (3.3, 3.4)),
        ("marker (one data point)", (3, 7), (4.0, 6.4)),
        ("legend (names each line)", (0.9, 10.9), (2.2, 9.9)),
        ("grid line", (5, 3), (5.25, 1.6)),
        ("tick mark and tick label", (6, -1), (2.6, 0.0)),
        ("spine (edge of the axes box)", (6.5, 9.0), (4.1, 8.4)),
    ]
    for text, xy, xytext in notes:
        ax.annotate(text, xy=xy, xytext=xytext, bbox=box, arrowprops=arrow, fontsize=9)
    ax.annotate("x-axis label", xy=(0.5, -0.09), xycoords="axes fraction", xytext=(0.72, -0.16),
                textcoords="axes fraction", bbox=box, arrowprops=arrow, fontsize=9)
    ax.annotate("y-axis label", xy=(-0.075, 0.5), xycoords="axes fraction", xytext=(0.03, 0.35),
                textcoords="axes fraction", bbox=box, arrowprops=arrow, fontsize=9)
    ax.annotate("title", xy=(0.5, 1.02), xycoords="axes fraction", xytext=(0.8, 0.93),
                textcoords="axes fraction", bbox=box, arrowprops=arrow, fontsize=9)
    ax.text(0.97, 0.47, "axes = this plotting area", transform=ax.transAxes, ha="right", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="tab:green"))
    fig.patch.set_edgecolor("tab:green")
    fig.patch.set_linewidth(3)
    fig.text(0.01, 0.01, "figure = the whole canvas (green border)", fontsize=9, color="tab:green")
    return fig


def figure_table_points() -> Figure:
    xs = list(range(-2, 4))
    ys = [2 * x + 1 for x in xs]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
    left.plot(xs, ys, "o")
    left.set_title("Points only: what we computed")
    right.plot(xs, ys, "o-")
    right.set_title("Points joined: a claim about the gaps")
    for ax in (left, right):
        ax.axhline(0, color="black", linewidth=1)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_xlabel("x")
        ax.set_ylabel("y = 2x + 1")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def figure_function_graph() -> Figure:
    xs = np.linspace(-2, 2, 81)
    ys = xs ** 2
    y_top = math.sqrt(4 - 1 ** 2)
    xc = np.linspace(-2, 2, 201)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
    left.plot(xs, ys)
    left.axvline(1.5, color="tab:red", linestyle="--")
    left.plot(1.5, 1.5 ** 2, "o", color="tab:red")
    left.set_title("y = x**2: every vertical line meets it once")
    right.plot(xc, np.sqrt(4 - xc ** 2), color="tab:blue")
    right.plot(xc, -np.sqrt(4 - xc ** 2), color="tab:blue")
    right.axvline(1, color="tab:red", linestyle="--")
    right.plot([1, 1], [y_top, -y_top], "o", color="tab:red")
    right.set_title("circle: the line x = 1 meets it twice")
    right.set_aspect("equal")
    for ax in (left, right):
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def figure_grids() -> Figure:
    rows = [
        ("list(range(0, 5))", list(range(0, 5))),
        ("np.arange(0, 5, 1)", np.arange(0, 5, 1)),
        ("np.linspace(0, 4, 5)", np.linspace(0, 4, 5)),
        ("np.linspace(0, 5, 5)", np.linspace(0, 5, 5)),
    ]
    fig, ax = plt.subplots(figsize=(7, 3))
    for height, (name, values) in enumerate(rows):
        ax.plot(values, [height] * len(values), "o", markersize=8)
    ax.axvline(5, color="tab:red", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(rows)), labels=[name for name, _ in rows])
    ax.set_xlabel("value produced (the red dashed line marks 5)")
    ax.set_title("Which grids include their stop value?")
    ax.grid(True, axis="x", alpha=0.3)
    return fig


def figure_slopes() -> Figure:
    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    xs = np.linspace(-2, 5, 2)
    for ax, (name, p, q) in zip(axes.flat, SLOPE_CASES):
        ax.axhline(0, color="black", linewidth=1)
        ax.axvline(0, color="black", linewidth=1)
        run = q[0] - p[0]
        if run == 0:
            ax.axvline(p[0], color="tab:blue")
            ax.set_title(f"{name}: slope undefined")
        else:
            m = (q[1] - p[1]) / run
            ax.plot(xs, p[1] + m * (xs - p[0]), color="tab:blue")
            ax.set_title(f"{name}: slope = {m}")
        ax.plot([p[0], q[0]], [p[1], q[1]], "o", color="tab:red")
        ax.set_xlim(-2, 5)
        ax.set_ylim(-2, 10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def figure_line_equation() -> Figure:
    m, b = line_through(LINE_P, LINE_Q)
    xs = np.linspace(-2, 5, 2)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    ax.plot(xs, m * xs + b, label=f"y = {m}x + {b}")
    ax.plot([LINE_P[0], LINE_Q[0]], [LINE_P[1], LINE_Q[1]], "o", color="tab:red", label="the two given points")
    ax.plot(0, b, "s", color="tab:green", label=f"y-intercept (0, {b})")
    ax.plot(-b / m, 0, "D", color="tab:purple", label=f"x-intercept ({-b / m}, 0)")
    ax.plot([1, 4], [3, 3], ":", color="gray")
    ax.plot([4, 4], [3, 9], ":", color="gray")
    ax.text(2.2, 2.2, "run = 3", color="gray")
    ax.text(4.15, 5.8, "rise = 6", color="gray")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("The line through (1, 3) and (4, 9)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    return fig


def figure_reading() -> Figure:
    xs, ys = cubic_table()
    fine = np.linspace(-2.5, 2.5, 201)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    ax.plot(fine, fine ** 3 - 3 * fine, label="y = x**3 - 3x")
    ax.plot(xs, ys, "o", color="tab:orange", label="table rows")
    ax.plot(-1, 2, "^", color="tab:red", markersize=10, label="hilltop (-1, 2)")
    ax.plot(1, -2, "v", color="tab:green", markersize=10, label="valley (1, -2)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Reading a graph: crossings, rises, falls, turns")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    return fig


def figure_parabola() -> Figure:
    xs = np.linspace(-2.5, 4.5, 141)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    ax.plot(xs, xs ** 2 - 2 * xs - 3, label="y = x**2 - 2x - 3")
    ax.axvline(1, color="gray", linestyle="--", label="axis of symmetry x = 1")
    ax.plot(1, -4, "o", color="tab:red", label="vertex (1, -4)")
    ax.plot([-1, 3], [0, 0], "s", color="tab:green", label="roots x = -1 and x = 3")
    ax.plot(0, -3, "D", color="tab:purple", label="y-intercept (0, -3)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("A parabola: vertex, symmetry, roots")
    ax.legend(loc="upper center")
    ax.grid(True, alpha=0.3)
    return fig


def figure_abs_sqrt() -> Figure:
    xa = np.linspace(-4, 4, 161)
    xr = np.linspace(0, 9, 181)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
    left.plot(xa, np.abs(xa))
    left.plot(0, 0, "o", color="tab:red")
    left.set_title("y = |x|: a corner at (0, 0)")
    right.plot(xr, np.sqrt(xr))
    right.plot(0, 0, "o", color="tab:red")
    right.set_xlim(-4, 9)
    right.set_title("y = sqrt(x): nothing left of x = 0")
    for ax in (left, right):
        ax.axhline(0, color="black", linewidth=1)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def figure_reciprocal() -> Figure:
    xs = np.linspace(-2, 2, 20)
    left_x = np.linspace(-2, -0.1, 50)
    right_x = np.linspace(0.1, 2, 50)
    fig, (wrong, fixed) = plt.subplots(1, 2, figsize=(9, 4))
    wrong.plot(xs, 1 / xs)
    wrong.set_title("Wrong: one line joins across x = 0")
    fixed.plot(left_x, 1 / left_x, color="tab:blue")
    fixed.plot(right_x, 1 / right_x, color="tab:blue")
    fixed.set_title("Fixed: two separate pieces")
    for ax in (wrong, fixed):
        ax.axhline(0, color="black", linewidth=1)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_ylim(-10, 10)
        ax.set_xlabel("x")
        ax.set_ylabel("y = 1/x")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def figure_exp_log() -> Figure:
    xe = np.linspace(-3, 3, 121)
    xl = np.linspace(0.125, 8, 200)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    ax.plot(xe, 2 ** xe, label="y = 2**x")
    ax.plot(xl, np.log2(xl), label="y = log2(x)")
    ax.plot([-3, 8], [-3, 8], "--", color="gray", label="mirror line y = x")
    ax.plot([1, 2], [2, 1], "o", color="tab:red")
    ax.annotate("(1, 2)", (1, 2), textcoords="offset points", xytext=(-38, 4))
    ax.annotate("(2, 1)", (2, 1), textcoords="offset points", xytext=(6, -14))
    ax.set_xlim(-3, 8)
    ax.set_ylim(-3, 8)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("2**x and log2(x) are mirror images")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    return fig


def figure_transformations() -> Figure:
    xs = np.linspace(-3, 6, 181)
    base = xs ** 2
    cases = [
        ("shift up 2: y = x**2 + 2", xs ** 2 + 2),
        ("shift right 3: y = (x - 3)**2", (xs - 3) ** 2),
        ("stretch by 2: y = 2 * x**2", 2 * xs ** 2),
        ("flip: y = -(x**2)", -(xs ** 2)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, (title, ys) in zip(axes.flat, cases):
        ax.axhline(0, color="black", linewidth=1)
        ax.axvline(0, color="black", linewidth=1)
        ax.plot(xs, base, "--", color="gray", label="before: y = x**2")
        ax.plot(xs, ys, color="tab:blue", label="after")
        ax.set_ylim(-10, 12)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def figure_intersection() -> Figure:
    xs = np.linspace(-3, 3, 121)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    ax.plot(xs, xs ** 2 - 1, label="y = x**2 - 1")
    ax.plot(xs, xs + 1, label="y = x + 1")
    ax.plot([-1, 2], [0, 3], "o", color="tab:red", markersize=8, label="meeting points (-1, 0) and (2, 3)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Where two graphs meet")
    ax.legend(loc="upper center")
    ax.grid(True, alpha=0.3)
    return fig


def figure_scale() -> Figure:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax in axes:
        ax.plot(SCALE_WEEKS, SCALE_ACCURACY, "o-")
        ax.set_xlabel("week")
        ax.set_ylabel("accuracy (%), synthetic")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylim(0, 100)
    axes[0].set_title("y from 0 to 100: looks flat")
    axes[1].set_ylim(89.5, 92.5)
    axes[1].set_title("y from 89.5 to 92.5: looks steep")
    axes[2].set_ylim(89.5, 92.5)
    axes[2].set_box_aspect(0.3)
    axes[2].set_title("same limits, wide short box")
    fig.tight_layout()
    return fig


def figure_log_axis() -> Figure:
    xs = list(range(0, 11))
    ys = [2 ** x for x in xs]
    fig, (lin, log) = plt.subplots(1, 2, figsize=(9, 4))
    lin.plot(xs, ys, "o-")
    lin.set_title("linear y-axis: equal distances, equal differences")
    log.plot(xs, ys, "o-")
    log.set_yscale("log")
    log.set_title("log y-axis: equal distances, equal ratios")
    for ax in (lin, log):
        ax.set_xlabel("x")
        ax.set_ylabel("y = 2**x")
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    return fig


def figure_sampling() -> Figure:
    fine = np.linspace(0, 4 * np.pi, 400)
    six = np.linspace(0, 4 * np.pi, 6)
    five = np.linspace(0, 4 * np.pi, 5)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    axes[0].plot(fine, np.sin(fine))
    axes[0].set_title("400 samples: the true wave")
    axes[1].plot(fine, np.sin(fine), color="lightgray")
    axes[1].plot(six, np.sin(six), "o-")
    axes[1].set_title("6 samples: wrong peaks")
    axes[2].plot(fine, np.sin(fine), color="lightgray")
    axes[2].plot(five, np.sin(five), "o-")
    axes[2].set_title("5 samples: the wave vanishes")
    for ax in axes:
        ax.set_xlabel("x")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("sin(x)")
    fig.tight_layout()
    return fig


def figure_chart_types() -> Figure:
    rng = np.random.default_rng(2)
    hours = rng.uniform(0, 10, 30)
    score = 50 + 4 * hours + rng.normal(0, 5, 30)
    steps = np.arange(50)
    counts = word_counts(CHART_SENTENCE)
    values = np.random.default_rng(1).normal(0, 1, 200)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    axes[0, 0].scatter(hours, score)
    axes[0, 0].set(xlabel="hours studied", ylabel="test score",
                   title="scatter: do two quantities move together?")
    axes[0, 1].plot(steps, 0.5 + 2 * np.exp(-steps / 15))
    axes[0, 1].set(xlabel="training step", ylabel="loss",
                   title="line: how does one quantity change in order?")
    axes[1, 0].bar(list(counts.keys()), list(counts.values()))
    axes[1, 0].set(xlabel="word", ylabel="count", title="bar: how do named categories compare?")
    axes[1, 1].hist(values, bins=CHART_EDGES, edgecolor="black")
    axes[1, 1].set(xlabel="value", ylabel="how many values fall in the bin",
                   title="histogram: how are the values spread?")
    fig.suptitle("Four chart types, four questions (synthetic data)")
    fig.tight_layout()
    return fig


def figure_loss_curve() -> Figure:
    loss = synthetic_loss()
    steps = list(range(len(loss)))
    smooth = running_mean(loss, LOSS_WINDOW)
    smooth_steps = steps[LOSS_WINDOW - 1:]
    fig, (lin, log) = plt.subplots(1, 2, figsize=(10, 4))
    for ax in (lin, log):
        ax.plot(steps, loss, color="tab:blue", alpha=0.4, linewidth=1, label="raw loss (noisy)")
        ax.plot(smooth_steps, smooth, color="tab:orange", linewidth=2, label="running mean, window 10")
        ax.set_xlabel("training step")
        ax.set_ylabel("loss (synthetic)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    lin.set_title("linear y-axis")
    log.set_yscale("log")
    log.set_title("log y-axis: the late, small changes become visible")
    fig.tight_layout()
    return fig


def figure_activations() -> Figure:
    xs = np.linspace(-4, 4, 161)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    ax.plot(xs, 1 / (1 + np.exp(-xs)), label="sigmoid: between 0 and 1")
    ax.plot(xs, np.tanh(xs), label="tanh: between -1 and 1")
    ax.plot(xs, np.maximum(0, xs), label="ReLU: 0, then the input itself")
    ax.axhline(1, color="gray", linestyle=":")
    ax.axhline(-1, color="gray", linestyle=":")
    ax.set_ylim(-1.5, 4)
    ax.set_xlabel("input x")
    ax.set_ylabel("output")
    ax.set_title("Three activation functions")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    return fig


def figure_descent() -> Figure:
    rows = descent_steps()
    ws = [r[1] for r in rows]
    fine = np.linspace(-1, 6, 141)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fine, (fine - 3) ** 2, label="loss = (w - 3)**2")
    ax.plot(ws, [descent_loss(w) for w in ws], "o", color="tab:red", label="gradient-descent steps")
    for i in range(len(ws) - 1):
        ax.annotate("", xy=(ws[i + 1], descent_loss(ws[i + 1])), xytext=(ws[i], descent_loss(ws[i])),
                    arrowprops=dict(arrowstyle="->", color="tab:red"))
    ax.axvline(3, color="gray", linestyle="--", label="minimum at w = 3")
    ax.set_xlabel("w (the parameter)")
    ax.set_ylabel("loss")
    ax.set_title("Gradient descent on a loss slice, learning rate 0.25")
    ax.legend(loc="upper center")
    ax.grid(True, alpha=0.3)
    return fig


def figure_heatmap() -> Figure:
    tokens, weights = HEATMAP_TOKENS, HEATMAP_WEIGHTS
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(weights, cmap="viridis", vmin=0, vmax=1)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("weight (0 = none, 1 = all)")
    ax.set_xticks(range(len(tokens)), labels=tokens)
    ax.set_yticks(range(len(tokens)), labels=tokens)
    for i in range(len(tokens)):
        for j in range(len(tokens)):
            colour = "black" if weights[i, j] > 0.5 else "white"
            ax.text(j, i, f"{weights[i, j]:.2f}", ha="center", va="center", color=colour)
    ax.set_xlabel("column: the word being looked at")
    ax.set_ylabel("row: the word doing the looking")
    ax.set_title("A 4 x 4 matrix as a heatmap (made-up weights)")
    return fig


def figure_experiment(rows: Sequence[dict[str, float]]) -> Figure:
    points = sorted({int(r["points"]) for r in rows})
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for n in points:
        gaps = [r["gap"] for r in rows if r["points"] == n]
        ax.plot([n] * len(gaps), gaps, "o", color="tab:blue", alpha=0.6)
    ax.plot(points, [interpolation_bound(n) for n in points], "--", color="tab:red", label="bound h**2/8")
    ax.axhline(0.01, color="gray", linestyle=":", label="target gap 0.01")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of sample points")
    ax.set_ylabel("largest gap between drawing and sin")
    ax.set_title("How many points does a wave need?")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    return fig


FIGURES: dict[str, Callable[[], Figure]] = {
    "number_line": figure_number_line,
    "quadrants": figure_quadrants,
    "first_points": figure_first_points,
    "anatomy": figure_anatomy,
    "table_points": figure_table_points,
    "function_graph": figure_function_graph,
    "grids": figure_grids,
    "slopes": figure_slopes,
    "line_equation": figure_line_equation,
    "reading": figure_reading,
    "parabola": figure_parabola,
    "abs_sqrt": figure_abs_sqrt,
    "reciprocal": figure_reciprocal,
    "exp_log": figure_exp_log,
    "transformations": figure_transformations,
    "intersection": figure_intersection,
    "scale": figure_scale,
    "log_axis": figure_log_axis,
    "sampling": figure_sampling,
    "chart_types": figure_chart_types,
    "loss_curve": figure_loss_curve,
    "activations": figure_activations,
    "descent": figure_descent,
    "heatmap": figure_heatmap,
}


# ----------------------------------------------------------------------------- output
def checked_out_dir(out: Path) -> Path:
    """Refuse author-evidence folders; the reader writes under work/, the author to a temp dir."""
    resolved = out.resolve()
    if resolved.is_relative_to((ROOT / "runs").resolve()):
        raise SystemExit(f"refusing to write under runs/ (author evidence): {out}")
    return resolved


def save_figure(fig: Figure, path: Path) -> None:
    """Save at the fixed resolution used throughout the lesson, then release the figure."""
    fig.savefig(path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def write_figures(out: Path, names: Sequence[str] | None = None) -> list[Path]:
    out = checked_out_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name in names or list(FIGURES):
        path = out / f"{PREFIX}{name}.png"
        save_figure(FIGURES[name](), path)
        written.append(path)
    return written


def run_experiment(out: Path, points: Sequence[int], seeds: Sequence[int]) -> str:
    """Measure the gaps, write results.csv and gaps.png into out, return the printed summary."""
    out = checked_out_dir(out)
    rows = experiment_rows(points, seeds)
    lines = [f"seeds: {' '.join(str(s) for s in seeds)}",
             "points  spacing h  bound h^2/8   gap min  gap median   gap max  all below 0.01?"]
    for n in points:
        gaps = [r["gap"] for r in rows if r["points"] == n]
        h = 4 * math.pi / (n - 1)
        lines.append(f"{n:>6}  {h:>9.4f}  {interpolation_bound(n):>11.5f}  {min(gaps):>8.5f}  "
                     f"{float(np.median(gaps)):>10.5f}  {max(gaps):>8.5f}  {max(gaps) < 0.01}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["points", "seed", "phase", "gap", "bound"])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.10f}" if isinstance(v, float) else v) for k, v in r.items()})
    save_figure(figure_experiment(rows), out / "gaps.png")
    lines.append("wrote results.csv and gaps.png")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("table", help="print one of the lesson's tables")
    t.add_argument("name", nargs="?", choices=list(TABLES))
    t.add_argument("--list", action="store_true", help="list the table names")
    f = sub.add_parser("figures", help="redraw the lesson's figures")
    f.add_argument("--out", type=Path, default=READER_DIR / "figures")
    f.add_argument("--only", nargs="+", choices=list(FIGURES), help="redraw only these figures")
    e = sub.add_parser("experiment", help="run the sampling experiment from the Do block")
    e.add_argument("--out", type=Path, default=READER_DIR / "experiment")
    e.add_argument("--points", type=int, nargs="+", default=[5, 9, 17, 33, 65, 129])
    e.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args(argv)
    if args.command == "table":
        if args.list or args.name is None:
            print("\n".join(TABLES))
        else:
            print(render_table(args.name), end="")
    elif args.command == "figures":
        for path in write_figures(args.out, args.only):
            print(f"wrote {path.name}")
    else:
        if min(args.points) < 2:
            parser.error("--points values must be at least 2")
        print(run_experiment(args.out, args.points, args.seeds), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
