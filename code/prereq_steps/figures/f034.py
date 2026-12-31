"""f034.py -- figures for prereq lesson 034 (functions, scope, and contracts).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a line style or a text label.

The pictures are "frames and objects" diagrams: a large labelled box is a FRAME (the names of the
module, or the local names of one call), a row of square cells is a LIST OBJECT, and an arrow means
"refers to".
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"
PALE = "#F2F2F2"

CELL = 0.8


def _blank(ax, xlim, ylim, title=None):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title, fontsize=11.5, loc="left")


def _arrow(ax, start, end, color="black", style="-", rad=0.0):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.5, linestyle=style,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=2))


def _row(ax, x, y, cells, title=None, face=PALE, hatch=None, title_color="black"):
    """A list object: a row of cells whose lower left corner is (x, y). Returns the middle of its left edge."""
    import matplotlib.patches as mpatches

    for k, text in enumerate(cells):
        ax.add_patch(mpatches.Rectangle((x + k * CELL, y), CELL, CELL, facecolor=face, edgecolor="black",
                                        linewidth=1.5, hatch=hatch))
        ax.text(x + k * CELL + CELL / 2, y + CELL / 2, text, ha="center", va="center", fontsize=12,
                family="monospace", bbox=dict(facecolor="white", edgecolor="none", pad=1.5) if hatch else None)
    if not cells:
        ax.add_patch(mpatches.Rectangle((x, y), CELL * 0.6, CELL, facecolor=face, edgecolor="black", linewidth=1.5))
        ax.text(x + CELL * 0.3, y + CELL / 2, "[ ]", ha="center", va="center", fontsize=9, family="monospace")
    if title:
        ax.text(x, y + CELL + 0.1, title, ha="left", va="bottom", fontsize=10, color=title_color)
    return (x, y + CELL / 2)


def _frame(ax, x, y, width, title, rows, color=BLUE, style="-", face="white", line_height=0.62):
    """A frame: a box whose top left corner is (x, y), a title bar, and one line per (name, value) pair.

    value None draws the name only (the arrow to its object is drawn by the caller).
    Returns {name: point at the right edge of that line}.
    """
    import matplotlib.patches as mpatches

    height = 0.75 + line_height * max(len(rows), 1)
    ax.add_patch(mpatches.FancyBboxPatch((x, y - height), width, height, boxstyle="round,pad=0.04", facecolor=face,
                                         edgecolor=color, linewidth=2, linestyle=style))
    ax.text(x + 0.15, y - 0.32, title, ha="left", va="center", fontsize=10.5, color=color, fontweight="bold")
    anchors = {}
    for k, (name, value) in enumerate(rows):
        ly = y - 0.75 - line_height * k - line_height / 2 + 0.1
        text = name if value is None else f"{name}  →  {value}"
        ax.text(x + 0.25, ly, text, ha="left", va="center", fontsize=11.5, family="monospace")
        anchors[name] = (x + width, ly)
    anchors["_bottom"] = (x + width / 2, y - height)
    anchors["_height"] = height
    return anchors


def _call_frames(plt, path: Path, x: int = 3, slope: int = 2, offset: int = 1) -> Path:
    """Three moments of result = affine(x, slope, offset): before the call, during it, after the return."""
    value = slope * x + offset
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    moments = [
        ("1. BEFORE the call: the def line has run", False, False),
        (f"2. DURING the call affine({x}, {slope}, {offset})", True, False),
        ("3. AFTER the return", False, True),
    ]
    for ax, (title, during, after) in zip(axes, moments):
        _blank(ax, (-0.3, 11.2), (-0.6, 7.2), title)
        g_rows = [("affine", "function object")]
        if after:
            g_rows.append(("result", str(value)))
        _frame(ax, 0.2, 2.6, 6.6, "module frame (global names)", g_rows, color=BLUE)
        if during:
            _frame(ax, 0.2, 6.6, 6.6, "call frame of affine (local names)",
                   [("x", str(x)), ("slope", str(slope)), ("offset", str(offset))], color=RED, style="--",
                   face="#FFF4E8")
            ax.text(7.2, 5.5, f"body computes\nslope * x + offset\n= {slope} * {x} + {offset}\n= {value}", ha="left",
                    va="center", fontsize=10.5, family="monospace")
            ax.text(7.2, 1.6, "the module's line\nresult = affine(...)\nis paused here", ha="left", va="center",
                    fontsize=10, color=GREY)
            ax.text(3.5, 3.35, "the call stack: newest frame on top", ha="center", va="center", fontsize=10,
                    color=GREY)
        elif after:
            _frame(ax, 0.2, 6.6, 6.6, "call frame of affine: removed", [("x, slope, offset", "gone")], color=GREY,
                   style=":", face="white")
            _arrow(ax, (7.3, 5.2), (6.9, 1.02), color=RED, style="--", rad=-0.25)
            ax.text(8.3, 4.3, f"return value {value}\nwas handed to\nthe paused line", ha="left", va="center",
                    fontsize=10.5, color=RED)
        else:
            ax.text(3.5, 5.2, "no call frame exists yet:\nthe body has not run", ha="center", va="center",
                    fontsize=11, color=GREY)
    fig.suptitle("A call makes a frame for its parameters, runs the body, hands back one value, and the frame is "
                 "removed", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _scope_lookup(plt, path: Path) -> Path:
    """Four nested scopes for one small program, and the order in which a name that is READ is looked up."""
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    _blank(ax, (0, 14), (0, 9))
    boxes = [
        (0.3, 0.3, 9.6, 8.2, GREY, ":", "4. BUILT-IN scope: names Python provides", "min   len   print   range   ...", None),
        (0.8, 0.8, 8.6, 6.6, BLUE, "-", "3. GLOBAL scope: names bound at the top level of the file",
         "limit → 10      outer → function object", None),
        (1.3, 1.3, 7.6, 4.9, GREEN, "-.", "2. ENCLOSING scope: the local names of outer",
         "factor → 3      inner → function object", "//"),
        (1.8, 1.8, 6.6, 3.1, RED, "--", "1. LOCAL scope: names of the running call to inner",
         "value → 4      scaled → 12", None),
    ]
    for x, y, w, h, color, style, title, names, hatch in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", facecolor="white",
                                             edgecolor=color, linewidth=2.2, linestyle=style))
        ax.text(x + 0.2, y + h - 0.35, title, ha="left", va="center", fontsize=10.5, color=color, fontweight="bold")
        ax.text(x + 0.3, y + h - 0.95, names, ha="left", va="center", fontsize=11.5, family="monospace")
    ax.text(2.1, 2.75, "the line being run:", ha="left", va="center", fontsize=10, color=GREY)
    ax.text(2.1, 2.25, "return min(scaled, limit)", ha="left", va="center", fontsize=12, family="monospace",
            fontweight="bold")
    # lookup ladder on the right
    ax.text(10.3, 8.2, "Looking up a name that is READ", ha="left", va="center", fontsize=11.5, fontweight="bold")
    ax.text(10.3, 7.7, "start at 1; stop at the first scope\nthat has the name", ha="left", va="center", fontsize=10)
    rows = [("scaled", "found in 1 (local)", RED), ("factor", "not in 1; found in 2", GREEN),
            ("limit", "not in 1, 2; found in 3", BLUE), ("min", "not in 1, 2, 3; found in 4", GREY),
            ("total", "in none: NameError", "black")]
    for k, (name, where, color) in enumerate(rows):
        y = 6.6 - 1.05 * k
        ax.text(10.3, y, name, ha="left", va="center", fontsize=12, family="monospace", fontweight="bold")
        ax.text(10.3, y - 0.42, where, ha="left", va="center", fontsize=10.5, color=color)
    for k in range(3):
        _arrow(ax, (9.0 + 0.25 * k, 2.4 + 1.3 * k), (9.0 + 0.25 * k, 3.4 + 1.3 * k), color="black")
    ax.text(9.05, 1.95, "search\noutward", ha="center", va="center", fontsize=9.5)
    ax.set_title("A read searches outward: local, enclosing, global, built-in.\n"
                 "Assignment to a bare name is local unless declared global or nonlocal.", fontsize=11.5, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _pass_object(plt, path: Path) -> Path:
    """The parameter refers to the caller's list. Left: mutation reaches the caller. Right: rebinding does not."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))

    ax = axes[0]
    _blank(ax, (-0.3, 10.2), (-1.3, 7.0), "append_marker(data): inside the call, after values.append(9)")
    g = _frame(ax, 0.2, 2.4, 3.6, "module frame", [("data", None)], color=BLUE)
    f = _frame(ax, 0.2, 6.2, 3.6, "call frame: append_marker", [("values", None)], color=RED, style="--", face="#FFF4E8")
    left = _row(ax, 6.0, 3.3, ["1", "2", "9"], title="ONE list object", face="#FCE8C8", hatch="//")
    _arrow(ax, g["data"], (left[0], left[1] - 0.2), color=BLUE)
    _arrow(ax, f["values"], (left[0], left[1] + 0.2), color=RED, style="--")
    ax.text(7.2, 2.9, "9 appended through `values`", ha="center", va="top", fontsize=10, color=RED)
    ax.text(5.0, -0.6, "values is data: True\nafter the call, print(data) shows [1, 2, 9]", ha="center", va="center",
            fontsize=11, family="monospace")

    ax = axes[1]
    _blank(ax, (-0.3, 10.2), (-1.3, 7.0), "replace_local(data): inside the call, after values = [100]")
    g = _frame(ax, 0.2, 2.4, 3.6, "module frame", [("data", None)], color=BLUE)
    f = _frame(ax, 0.2, 6.2, 3.6, "call frame: replace_local", [("values", None)], color=RED, style="--", face="#FFF4E8")
    left_old = _row(ax, 6.0, 1.3, ["1", "2", "9"], title="the caller's list (untouched)")
    left_new = _row(ax, 6.0, 4.9, ["100"], title="a NEW list object", face="#D5ECF7", hatch="..")
    _arrow(ax, g["data"], left_old, color=BLUE)
    _arrow(ax, f["values"], left_new, color=RED, style="--")
    _arrow(ax, (3.95, 5.0), (left_old[0], left_old[1] + 0.3), color=GREY, style=":")
    ax.text(2.3, 3.6, "dotted: where `values` pointed\nwhen the call began", ha="center", va="center", fontsize=9.5,
            color=GREY)
    ax.text(5.0, -0.6, "values is data: False\nafter the call, print(data) still shows [1, 2, 9]", ha="center",
            va="center", fontsize=11, family="monospace")
    fig.suptitle("Passing an argument binds the parameter to the same object: no copy. Mutation is shared; "
                 "rebinding is local.", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _default_shared(plt, path: Path) -> Path:
    """Left: one default list, made when def ran, used by every call. Right: default None, a new list per call."""
    import matplotlib.patches as mpatches

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

    ax = axes[0]
    _blank(ax, (-0.3, 11.0), (-1.4, 7.6), "def collect_shared(value, items=[]): after two calls")
    ax.add_patch(mpatches.FancyBboxPatch((0.2, 5.0), 5.3, 1.9, boxstyle="round,pad=0.04", facecolor="#EEF6FB",
                                         edgecolor=BLUE, linewidth=2))
    ax.text(0.35, 6.55, "function object collect_shared", ha="left", va="center", fontsize=10.5, color=BLUE,
            fontweight="bold")
    ax.text(0.45, 5.65, "default for items", ha="left", va="center", fontsize=11.5, family="monospace")
    c1 = _frame(ax, 0.2, 4.1, 5.3, "call 1: collect_shared(1)", [("items", None)], color=RED, style="--",
                face="#FFF4E8")
    c2 = _frame(ax, 0.2, 1.9, 5.3, "call 2: collect_shared(2)", [("items", None)], color=RED, style="--",
                face="#FFF4E8")
    left = _row(ax, 7.6, 3.4, ["1", "2"], title="ONE list, built when def ran", face="#FCE8C8", hatch="//")
    _arrow(ax, (5.55, 5.65), (left[0], left[1] + 0.25), color=BLUE)
    _arrow(ax, c1["items"], left, color=RED, style="--")
    _arrow(ax, c2["items"], (left[0], left[1] - 0.25), color=RED, style="--")
    ax.text(5.4, -0.8, "call 1 returns [1]; call 2 returns [1, 2]\nboth results are the same object", ha="center",
            va="center", fontsize=11, family="monospace")

    ax = axes[1]
    _blank(ax, (-0.3, 11.0), (-1.4, 7.6), "def collect_fresh(value, items=None): after two calls")
    ax.add_patch(mpatches.FancyBboxPatch((0.2, 5.0), 5.3, 1.9, boxstyle="round,pad=0.04", facecolor="#EEF6FB",
                                         edgecolor=BLUE, linewidth=2))
    ax.text(0.35, 6.55, "function object collect_fresh", ha="left", va="center", fontsize=10.5, color=BLUE,
            fontweight="bold")
    ax.text(0.45, 5.65, "default for items  →  None", ha="left", va="center", fontsize=11.5, family="monospace")
    c1 = _frame(ax, 0.2, 4.1, 5.3, "call 1: collect_fresh(1)", [("items", None)], color=RED, style="--",
                face="#FFF4E8")
    c2 = _frame(ax, 0.2, 1.9, 5.3, "call 2: collect_fresh(2)", [("items", None)], color=RED, style="--",
                face="#FFF4E8")
    l1 = _row(ax, 7.6, 2.7, ["1"], title="list built inside call 1", face="#D5ECF7", hatch="..")
    l2 = _row(ax, 7.6, 0.5, ["2"], title="list built inside call 2", face="#D5ECF7", hatch="..")
    _arrow(ax, c1["items"], l1, color=RED, style="--")
    _arrow(ax, c2["items"], l2, color=RED, style="--")
    ax.text(5.4, -0.8, "call 1 returns [1]; call 2 returns [2]\nthe results are two objects", ha="center",
            va="center", fontsize=11, family="monospace")
    fig.suptitle("A default value is built once, when the def statement runs. With None as the default, the body "
                 "builds a new list in each call.", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _batch_count(plt, path: Path, batch_size: int = 4, max_records: int = 13) -> Path:
    """batch_count(records) for every whole number of records, against the exact quotient records / batch_size."""
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    records = list(range(max_records + 1))
    counts = [(n + batch_size - 1) // batch_size for n in records]
    ax.plot(records, [n / batch_size for n in records], color=GREY, linestyle="--", linewidth=1.5,
            label=f"exact quotient records / {batch_size} (not a whole number of batches)")
    ax.plot(records, counts, linestyle="none", marker="o", markersize=8, color=BLUE,
            label=f"batch_count = (records + {batch_size - 1}) // {batch_size}")
    multiples = [n for n in records if n % batch_size == 0]
    ax.plot(multiples, [n // batch_size for n in multiples], linestyle="none", marker="s", markersize=13,
            markerfacecolor="none", markeredgecolor=RED, markeredgewidth=2,
            label=f"records is a multiple of {batch_size}: the two agree")
    for n in (2 * batch_size, 2 * batch_size + 1):
        if n <= max_records:
            c = (n + batch_size - 1) // batch_size
            ax.annotate(f"{n} records\n{c} batches", xy=(n, c), xytext=(n - 3.6 if n == 2 * batch_size else n + 0.9, c + 0.75),
                        fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlabel("records (a nonnegative integer)", fontsize=11)
    ax.set_ylabel("batches", fontsize=11)
    ax.set_xticks(records)
    ax.set_yticks(range(0, max(counts) + 2))
    ax.set_ylim(-0.3, max(counts) + 1.4)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title(f"The batch count is the ceiling of records / {batch_size}: it jumps by one just after each "
                 f"multiple of {batch_size}", fontsize=11.5, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 034 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _call_frames(plt, outdir / "034_call_frames.png"),
        _scope_lookup(plt, outdir / "034_scope_lookup.png"),
        _pass_object(plt, outdir / "034_pass_object.png"),
        _default_shared(plt, outdir / "034_default_shared.png"),
        _batch_count(plt, outdir / "034_batch_count.png"),
    ]
