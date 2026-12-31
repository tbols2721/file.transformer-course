"""f000.py -- figures for prereq reference page 000 (Python for the step-by-step layer).

make(outdir) draws every figure of the page into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a text label, a line style, a position or a hatch pattern.
Every value shown in a figure is computed here by the Python construct the figure explains.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"
PALE = "#F3F3F3"
MONO = "DejaVu Sans Mono"


def _blank(ax, xlim, ylim):
    """An axes used as a drawing board: no ticks, no frame."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _box(ax, x, y, w, h, text, face=PALE, edge="black", size=12, mono=True, hatch=None, weight="normal"):
    """A rectangle with its lower-left corner at (x, y) and text in the middle."""
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=1.5, hatch=hatch))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            family=MONO if mono else "DejaVu Sans", fontweight=weight)


def _arrow(ax, start, end, color="black", style="-", width=1.8):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=16))


def _names_and_objects(plt, path: Path) -> Path:
    """Names on the left, objects on the right, one arrow per name. Two programs, two panels."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))

    # Panel 1: rebinding a name. The values come from running the three lines.
    x = 5
    y = x
    x = x + 1
    ax = axes[0]
    _blank(ax, (0, 10), (0, 10))
    ax.set_title("x = 5\ny = x\nx = x + 1", fontsize=12, family=MONO, loc="left")
    ax.text(1.5, 8.6, "names", ha="center", fontsize=12, fontweight="bold")
    ax.text(7.2, 8.6, "objects", ha="center", fontsize=12, fontweight="bold")
    _box(ax, 0.6, 6.3, 1.8, 1.3, "x", face="white")
    _box(ax, 0.6, 2.3, 1.8, 1.3, "y", face="white")
    _box(ax, 6.0, 6.3, 2.4, 1.3, f"int {x}", face="#CFE8F7")
    _box(ax, 6.0, 2.3, 2.4, 1.3, f"int {y}", face="#CFE8F7")
    _arrow(ax, (2.4, 6.95), (6.0, 6.95), color=BLUE)
    _arrow(ax, (2.4, 2.95), (6.0, 2.95), color=BLUE)
    _arrow(ax, (2.4, 6.6), (6.0, 3.4), color=GREY, style="--", width=1.3)
    ax.text(3.9, 5.25, "before line 3\n(dashed, grey)", fontsize=10, color=GREY, ha="center", va="center",
            rotation=-37)
    ax.text(5.0, 0.9, f"Line 3 moves the arrow of x to a new object {x}.\ny keeps its arrow: y is still {y}.",
            ha="center", va="center", fontsize=11)

    # Panel 2: two names, one list. The list shown is the list after the append.
    a = [1, 2, 3]
    b = a
    b.append(4)
    ax = axes[1]
    _blank(ax, (0, 10), (0, 10))
    ax.set_title("a = [1, 2, 3]\nb = a\nb.append(4)", fontsize=12, family=MONO, loc="left")
    ax.text(1.5, 8.6, "names", ha="center", fontsize=12, fontweight="bold")
    ax.text(7.0, 8.6, "objects", ha="center", fontsize=12, fontweight="bold")
    _box(ax, 0.6, 6.3, 1.8, 1.3, "a", face="white")
    _box(ax, 0.6, 2.3, 1.8, 1.3, "b", face="white")
    _box(ax, 5.0, 4.3, 4.2, 1.3, f"list {a}", face="#FBE3B5")
    _arrow(ax, (2.4, 6.95), (5.0, 5.3), color=RED)
    _arrow(ax, (2.4, 2.95), (5.0, 4.6), color=RED)
    ax.text(5.0, 0.9, f"One list, two names. The append through b\nis seen through a: a is {a}. a is b: {a is b}.",
            ha="center", va="center", fontsize=11)
    fig.suptitle("Assignment makes a name refer to an object. It never copies the object.", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _format_spec_anatomy(plt, path: Path) -> Path:
    """One replacement field cut into its parts, and a table of real results shown cell by cell."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 7.6), gridspec_kw={"height_ratios": [1.0, 1.45]})

    _blank(top, (0, 24), (0, 10))
    parts = [("f", "f before the quote:\nan f-string", GREY), ('"', "string\nstarts", GREY), ("{", "field\nstarts", "black"),
             ("x", "the expression\nto show", BLUE), (":", "format spec\nstarts", "black"), (">", "align\nright", ORANGE),
             ("8", "width: at least\n8 characters", GREEN), (".3", "precision:\n3 digits after\nthe point", RED),
             ("f", "type f:\nfixed-point\nnotation", BLUE), ("}", "field\nends", "black"), ('"', "string\nends", GREY)]
    x0 = 1.0
    step = 2.0
    for i, (ch, label, color) in enumerate(parts):
        _box(top, x0 + i * step, 5.6, 1.7, 2.2, ch, face="white", edge=color, size=20)
        top.text(x0 + i * step + 0.85, 4.9, label, ha="center", va="top", fontsize=9.5, color=color)
    top.set_title('Read a replacement field one character at a time:  f"{x:>8.3f}"', fontsize=13, loc="left")

    _blank(bottom, (0, 24), (0, 12.4))
    rows = [("{x:.3f}", 3.14159265), ("{x:>8.3f}", 3.14159265), ("{x:<8.3f}", 3.14159265), ("{x:+.2f}", 3.14159265),
            ("{x:.2e}", 123456.789), ("{x:,}", 1234567), ("{x:6d}", 42), ("{x:>8}", "loss"), ("{x!r}", "loss"),
            ("{x:.1%}", 0.75)]
    bottom.text(0.4, 11.6, "field", fontsize=11, fontweight="bold")
    bottom.text(4.6, 11.6, "value of x", fontsize=11, fontweight="bold")
    bottom.text(9.6, 11.6, "result, one box per character (an empty box is a space)", fontsize=11, fontweight="bold")
    for r, (field, value) in enumerate(rows):
        yy = 10.3 - r * 1.08
        result = ("{" + field[2:]).format(value) if not field.startswith("{x!") else "{!r}".format(value)
        bottom.text(0.4, yy + 0.4, field, fontsize=12, family=MONO, va="center")
        bottom.text(4.6, yy + 0.4, repr(value), fontsize=12, family=MONO, va="center")
        for k, ch in enumerate(result):
            _box(bottom, 9.6 + k * 0.72, yy, 0.72, 0.8, ch, face="white" if ch != " " else "#DDDDDD", size=12)
        bottom.text(9.6 + len(result) * 0.72 + 0.4, yy + 0.4, f"{len(result)} characters", fontsize=10, va="center",
                    color=GREY)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _list_index_positions(plt, path: Path) -> Path:
    """A list as a row of cells: indices from the left, from the right, and the cut points a slice uses."""
    values = [10, 20, 30, 40, 50]
    n = len(values)
    fig, ax = plt.subplots(figsize=(11, 5.4))
    _blank(ax, (-2.6, 2 * n + 1.2), (-4.4, 6.2))
    chosen = values[1:4]
    for i, v in enumerate(values):
        inside = 1 <= i < 4
        _box(ax, 2 * i, 0, 2, 2, str(v), face="#CFE8F7" if inside else "white", size=18,
             hatch="//" if inside else None)
        ax.text(2 * i + 1, 2.5, str(i), ha="center", fontsize=14, color=BLUE, family=MONO)
        ax.text(2 * i + 1, 3.5, str(i - n), ha="center", fontsize=14, color=RED, family=MONO)
    ax.text(-0.3, 2.5, "index from the left", ha="right", fontsize=11, color=BLUE)
    ax.text(-0.3, 3.5, "index from the right", ha="right", fontsize=11, color=RED)
    for k in range(n + 1):
        ax.plot([2 * k, 2 * k], [-0.9, 0], color="black", linewidth=1.2)
        ax.text(2 * k, -1.5, str(k), ha="center", fontsize=13, family=MONO)
    ax.text(-0.3, -1.4, "cut points for slices", ha="right", fontsize=11)
    ax.annotate("", xy=(2 * 1, -2.3), xytext=(2 * 4, -2.3),
                arrowprops=dict(arrowstyle="<->", color=GREEN, linewidth=2))
    ax.text(5, -3.2, f"values[1:4] is {chosen}: from cut 1 to cut 4, so {len(chosen)} = 4 - 1 items (hatched cells)",
            ha="center", fontsize=12, color=GREEN)
    ax.text(n, 5.3, f"values = {values}      len(values) is {n}      values[0] is {values[0]}      "
                    f"values[-1] is {values[-1]}", ha="center", fontsize=12, family=MONO)
    ax.set_title("An index names a cell. A slice names two cut points between cells: start included, stop excluded.",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _loop_passes(plt, path: Path) -> Path:
    """A for loop as a table: one row per pass, one column per name."""
    values = [3, 1, 4]
    rows = []
    total = 0
    for number, x in enumerate(values, start=1):
        before = total
        total = total + x
        rows.append((number, x, before, f"{before} + {x}", total))
    fig, ax = plt.subplots(figsize=(11, 5.6))
    _blank(ax, (0, 22), (0, 11))
    ax.text(0.5, 10.2, "total = 0\nfor x in [3, 1, 4]:\n    total = total + x\nprint(total)", fontsize=12, family=MONO,
            va="top")
    heads = ["pass", "x", "total before", "right side computes", "total after"]
    widths = [2.2, 2.0, 3.4, 4.2, 3.2]
    left = 6.6
    xs = [left + sum(widths[:i]) for i in range(len(widths))]
    for xh, w, h in zip(xs, widths, heads):
        _box(ax, xh, 8.2, w, 1.4, h, face="#DDDDDD", size=11, mono=False, weight="bold")
    for r, row in enumerate(rows):
        for c, (xh, w, cell) in enumerate(zip(xs, widths, row)):
            last = c == len(row) - 1
            _box(ax, xh, 6.8 - 1.4 * r, w, 1.4, str(cell), face="#FBE3B5" if last else "white", size=13)
        if r + 1 < len(rows):
            _arrow(ax, (xs[4] + 0.5, 6.8 - 1.4 * r), (xs[2] + widths[2] - 0.5, 6.8 - 1.4 * r - 0.15), color=RED,
                   width=1.4)
    ax.text(left, 2.9, "Red arrows: 'total after' of one pass is 'total before' of the next pass.", fontsize=11,
            color=RED)
    ax.text(left, 2.0, f"After the last pass the loop ends and print(total) shows {total}.", fontsize=11)
    ax.text(left, 1.1, f"The list has {len(values)} items, so the body runs {len(rows)} times.", fontsize=11)
    ax.set_title("Trace a loop as a table: one row per pass, one column per name", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _function_call_box(plt, path: Path) -> Path:
    """A call as a box: arguments go in, parameters name them inside, one value comes out."""
    def mean(values, digits=2):
        total = sum(values)
        count = len(values)
        return round(total / count, digits)

    scores = [2, 3, 5]
    result = mean(scores)
    fig, ax = plt.subplots(figsize=(12, 5.8))
    _blank(ax, (0, 26.4), (0, 11.5))
    ax.text(0.4, 11.1, "scores = [2, 3, 5]\nresult = mean(scores)", fontsize=12, family=MONO, va="top")
    _box(ax, 0.6, 5.0, 4.4, 1.5, f"{scores}", face="#FBE3B5", size=13)
    ax.text(2.8, 6.9, "argument: the object\nthe caller passes", ha="center", fontsize=10)
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((7.2, 1.2), 11.6, 8.6, facecolor="#F7FBFF", edgecolor=BLUE, linewidth=2.2))
    ax.text(7.5, 9.2, "def mean(values, digits=2):", fontsize=12, family=MONO, color=BLUE, fontweight="bold")
    lines = [f"values  -> {scores}   (parameter, bound to the argument)",
             "digits  -> 2           (default: no argument was given)",
             f"total   = sum(values)          -> {sum(scores)}",
             f"count   = len(values)          -> {len(scores)}",
             f"return round(total / count, digits) -> {result}"]
    for i, text in enumerate(lines):
        ax.text(7.5, 8.0 - i * 1.3, text, fontsize=10.5, family=MONO, va="center")
    ax.text(13.0, 1.7, "local names: they exist only while this call runs", fontsize=10, ha="center", color=GREY)
    _arrow(ax, (5.0, 5.75), (7.2, 5.75), color=ORANGE, width=2.2)
    _box(ax, 21.2, 5.0, 4.2, 1.5, f"{result}", face="#CDEBDD", size=14)
    ax.text(23.3, 6.9, "return value: it replaces\nthe call mean(scores)", ha="center", fontsize=10)
    _arrow(ax, (18.8, 5.75), (21.2, 5.75), color=GREEN, width=2.2)
    ax.text(23.3, 4.3, f"so result is {result}", ha="center", fontsize=11, family=MONO)
    ax.set_title("A function call is a box: arguments in, local names inside, one return value out", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _array_axes(plt, path: Path) -> Path:
    """A 2 by 3 array with the two axes named and the two axis sums beside it."""
    import numpy as np
    m = np.array([[1, 2, 3], [4, 5, 6]])
    down = m.sum(axis=0)
    across = m.sum(axis=1)
    fig, ax = plt.subplots(figsize=(11, 6.2))
    _blank(ax, (-5.2, 14.5), (-4.6, 8.2))
    rows, cols = m.shape
    for i in range(rows):
        for j in range(cols):
            _box(ax, 2 * j, 4 - 2 * i, 2, 2, str(m[i, j]), face="white", size=18)
            ax.text(2 * j + 1.0, 4 - 2 * i + 0.25, f"m[{i}, {j}]", ha="center", fontsize=8.5, color=GREY, family=MONO)
    _arrow(ax, (-0.8, 5.9), (-0.8, 2.1), color=BLUE, width=2.2)
    ax.text(-1.2, 4.0, "axis 0\n(down the rows,\nlength 2)", ha="right", va="center", fontsize=11, color=BLUE)
    _arrow(ax, (0.1, 6.7), (5.9, 6.7), color=RED, width=2.2)
    ax.text(3.0, 7.2, "axis 1 (across the columns, length 3)", ha="center", fontsize=11, color=RED)
    for j in range(cols):
        _box(ax, 2 * j, -1.2, 2, 1.6, str(down[j]), face="#CFE8F7", size=16)
    ax.text(-0.3, -0.4, "m.sum(axis=0)", ha="right", va="center", fontsize=12, family=MONO, color=BLUE)
    ax.text(3.0, -2.0, f"adds down each column: axis 0 disappears, shape {down.shape}", ha="center", fontsize=10.5,
            color=BLUE)
    for i in range(rows):
        _box(ax, 7.4, 4 - 2 * i, 2, 2, str(across[i]), face="#F7D9C8", size=16)
    ax.text(8.4, 6.5, "m.sum(axis=1)", ha="center", fontsize=12, family=MONO, color=RED)
    ax.text(9.8, 4.0, f"adds across each row:\naxis 1 disappears,\nshape {across.shape}", ha="left", va="center",
            fontsize=10.5, color=RED)
    ax.text(3.0, -3.4, f"m = np.array([[1, 2, 3], [4, 5, 6]])     m.shape is {m.shape}     m.sum() is {m.sum()}",
            ha="center", fontsize=12, family=MONO)
    ax.set_title("axis= names the direction that is added away: the axis you name is the one that disappears",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _smallest_plot(plt, path: Path) -> Path:
    """The plot made by the page's smallest Matplotlib program: five points of y = x squared."""
    xs = [0, 1, 2, 3, 4]
    ys = [x ** 2 for x in xs]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(xs, ys, marker="o", color=BLUE)
    for x, y in zip(xs, ys):
        ax.annotate(f"({x}, {y})", (x, y), textcoords="offset points", xytext=(-9, 8), ha="right", fontsize=10)
    ax.set_xlabel("x (the first list given to ax.plot)")
    ax.set_ylabel("y = x squared (the second list)")
    ax.set_title("ax.plot(xs, ys, marker='o') joins the points (xs[i], ys[i]) in order")
    ax.set_xlim(-0.6, 4.3)
    ax.set_ylim(-1.0, 18.0)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _classes_and_parents(plt, path: Path) -> Path:
    """Separate identity from equality, then draw actual stored parent references."""
    class Amount:
        def __init__(self, data):
            self.data = data

        def __eq__(self, other):
            if type(other) is not Amount:
                return NotImplemented
            return self.data == other.data

    class Value:
        def __init__(self, data, parents=(), operation="input"):
            self.data = data
            self.parents = parents
            self.operation = operation

        def __add__(self, other):
            return Value(self.data + other.data, (self, other), "+")

        def __mul__(self, other):
            return Value(self.data * other.data, (self, other), "*")

    a = Amount(3)
    alias = a
    equal = Amount(3)
    left = Value(3)
    right = Value(4)
    total = left + right
    result = total * left
    assert total.parents == (left, right)
    assert result.parents == (total, left)

    fig, (identity, graph) = plt.subplots(1, 2, figsize=(14, 6.5),
                                         gridspec_kw={"width_ratios": [1, 1.5]})
    _blank(identity, (0, 10), (0, 10))
    identity.set_title("Equal data can live in different objects", fontsize=13)
    for name, y in [("a", 7.5), ("alias", 5.4), ("equal", 2.4)]:
        _box(identity, 0.2, y, 2, 1, name, face="white", size=12)
    _box(identity, 5.0, 6.0, 4.5, 2.2, f"Amount A\ndata = {a.data}", face="#CFE8F7")
    _box(identity, 5.0, 1.9, 4.5, 2.2, f"Amount B\ndata = {equal.data}", face="#CFE8F7")
    _arrow(identity, (2.2, 8.0), (5, 7.5), BLUE)
    _arrow(identity, (2.2, 5.9), (5, 6.5), BLUE)
    _arrow(identity, (2.2, 2.9), (5, 2.9), BLUE)
    identity.text(5, 0.4, f"a is alias: {a is alias}\na is equal: {a is equal}    a == equal: {a == equal}",
                  ha="center", fontsize=11, family=MONO)

    _blank(graph, (0, 15), (0, 10))
    graph.set_title("Each result keeps its direct input objects", fontsize=13)
    _box(graph, 0.3, 0.9, 4.3, 1.8, f"a: data = {left.data}\nparents = ()", face="#CFE8F7")
    _box(graph, 10.4, 0.9, 4.3, 1.8, f"b: data = {right.data}\nparents = ()", face="#CFE8F7")
    _box(graph, 7.6, 4.2, 6.6, 1.9,
         f"total = a + b\ndata = {total.data}; operation = '+'", face="#FBE3B5", size=11)
    _box(graph, 0.6, 7.4, 7.7, 1.9,
         f"result = total * a\ndata = {result.data}; operation = '*'", face="#FBE3B5", size=11)
    _arrow(graph, (7.5, 7.4), (10.7, 6.1), RED)
    graph.text(10.5, 7.1, "parents[0]", fontsize=11, family=MONO)
    _arrow(graph, (2.0, 7.4), (2.0, 2.7), RED)
    graph.text(0.5, 5, "parents[1]", fontsize=10.5, family=MONO, rotation=90,
               ha="center", va="center")
    _arrow(graph, (8.4, 4.2), (4.3, 2.7), RED)
    graph.text(5.1, 3.9, "parents[0]", fontsize=10.5, family=MONO, ha="center")
    _arrow(graph, (12.5, 4.2), (12.5, 2.7), RED)
    graph.text(11.5, 3.3, "parents[1]", fontsize=10.5, family=MONO, ha="right")
    graph.text(7.5, 0.15, "Arrows point from a result to its parents; both links to a reach one object.",
               ha="center", fontsize=10.5)
    fig.suptitle("A name refers to an object. A parent tuple keeps references to input objects.", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


DRAWERS = {
    "000_names_and_objects.png": _names_and_objects,
    "000_format_spec_anatomy.png": _format_spec_anatomy,
    "000_list_index_positions.png": _list_index_positions,
    "000_loop_passes.png": _loop_passes,
    "000_function_call_box.png": _function_call_box,
    "000_classes_and_parents.png": _classes_and_parents,
    "000_array_axes.png": _array_axes,
    "000_smallest_plot.png": _smallest_plot,
}


def make(outdir: Path) -> list[Path]:
    """Draw every figure of page 000 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [draw(plt, outdir / name) for name, draw in DRAWERS.items()]
