"""f033.py -- figures for prereq lesson 033 (collections, mutation, and copying).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a line style or a text label.

The pictures are "names and objects" diagrams: a rounded tag is a NAME, a row of square cells is a
LIST OBJECT, and an arrow means "refers to". A cell that holds a dot refers to another object.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"
PALE = "#F2F2F2"

CELL = 0.8      # width and height of one list cell, in data units


def _tag(ax, x, y, text, color=BLUE):
    """A name: a rounded tag whose right edge is at (x, y). Returns the point an arrow starts from."""
    ax.text(x, y, text, ha="right", va="center", fontsize=12, family="monospace", fontweight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, linewidth=1.6))
    return (x + 0.12, y)


def _row(ax, x, y, cells, title=None, face=PALE, edge="black", hatch=None, title_color="black"):
    """A list object: a row of cells whose lower left corner is (x, y).

    cells is a list of strings; the string "*" draws a dot (a reference to another object).
    Returns the centre of every cell and the middle of the left edge.
    """
    import matplotlib.patches as mpatches

    centres = []
    for k, text in enumerate(cells):
        ax.add_patch(mpatches.Rectangle((x + k * CELL, y), CELL, CELL, facecolor=face, edgecolor=edge,
                                        linewidth=1.5, hatch=hatch))
        cx, cy = x + k * CELL + CELL / 2, y + CELL / 2
        if text == "*":
            ax.plot([cx], [cy], marker="o", markersize=6, color="black")
        else:
            ax.text(cx, cy, text, ha="center", va="center", fontsize=12, family="monospace",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5) if hatch else None)
        centres.append((cx, cy))
    if not cells:
        ax.add_patch(mpatches.Rectangle((x, y), CELL * 0.5, CELL, facecolor=face, edgecolor=edge, linewidth=1.5))
    if title:
        ax.text(x, y + CELL + 0.1, title, ha="left", va="bottom", fontsize=10, color=title_color)
    return centres, (x, y + CELL / 2)


def _arrow(ax, start, end, color="black", style="-", rad=0.0):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.5, linestyle=style,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=2))


def _blank(ax, xlim, ylim, title=None):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title, fontsize=11.5, loc="left")


def _index_positions(plt, path: Path, values=(10, 20, 30, 40, 50), start: int = 1, stop: int = 4) -> Path:
    """Top: items with their index from the left and from the right. Bottom: the fence posts a slice cuts at."""
    import matplotlib.patches as mpatches

    values = list(values)
    n = len(values)
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.2))

    ax = axes[0]
    _blank(ax, (-2.6, n + 2.6), (-1.5, 2.0), "An index names one item: count from 0 on the left, or from -1 on the right")
    for k, v in enumerate(values):
        ax.add_patch(mpatches.Rectangle((k, 0), 1, 0.9, facecolor=PALE, edgecolor="black", linewidth=1.5))
        ax.text(k + 0.5, 0.45, str(v), ha="center", va="center", fontsize=14, family="monospace")
        ax.text(k + 0.5, 1.15, str(k), ha="center", va="bottom", fontsize=13, color=BLUE, fontweight="bold")
        ax.text(k + 0.5, -0.25, str(k - n), ha="center", va="top", fontsize=13, color=RED, fontweight="bold")
    ax.text(-0.2, 1.15, "index from the left:", ha="right", va="bottom", fontsize=11, color=BLUE)
    ax.text(-0.2, -0.25, "index from the right:", ha="right", va="top", fontsize=11, color=RED)
    ax.text(-0.2, 0.45, "items:", ha="right", va="center", fontsize=11)
    ax.text(n + 0.2, 0.45, f"len = {n}", ha="left", va="center", fontsize=12)
    ax.text(n / 2, -1.25, f"same item: index k from the right is index k + {n} from the left (so -1 is {n - 1})",
            ha="center", va="center", fontsize=10.5)

    ax = axes[1]
    _blank(ax, (-2.6, n + 2.6), (-1.6, 2.2),
           f"A slice cuts at fence posts: [{start}:{stop}] keeps the items between post {start} and post {stop}")
    for k, v in enumerate(values):
        inside = start <= k < stop
        ax.add_patch(mpatches.Rectangle((k, 0), 1, 0.9, facecolor=ORANGE if inside else PALE, edgecolor="black",
                                        linewidth=1.5, hatch="//" if inside else None, alpha=0.9 if inside else 1.0))
        ax.text(k + 0.5, 0.45, str(v), ha="center", va="center", fontsize=14, family="monospace",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    for k in range(n + 1):
        cut = k in (start, stop)
        ax.plot([k, k], [-0.25, 1.15], color=RED if cut else GREY, linewidth=3 if cut else 1,
                linestyle="-" if cut else ":")
        ax.text(k, 1.25, str(k), ha="center", va="bottom", fontsize=13, color=RED if cut else GREY,
                fontweight="bold" if cut else "normal")
    ax.text(-0.2, 1.25, "post number:", ha="right", va="bottom", fontsize=11, color=GREY)
    ax.text(start, -0.35, "start\n(first item kept\nhas this index)", ha="center", va="top", fontsize=10, color=RED)
    ax.text(stop, -0.35, "stop\n(item with this index\nis NOT kept)", ha="center", va="top", fontsize=10, color=RED)
    kept = values[start:stop]
    ax.text(n + 0.2, 0.45, f"{kept}\n{stop} - {start} = {len(kept)} items", ha="left", va="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _rebind_vs_mutate(plt, path: Path) -> Path:
    """Left: b.append(3) changes the one shared list. Right: b = b + [3] builds a second list and moves b."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

    ax = axes[0]
    _blank(ax, (-0.3, 7.2), (-1.4, 4.0), "MUTATION: a = [1, 2]; b = a; b.append(3)")
    cells, left = _row(ax, 3.2, 1.6, ["1", "2", "3"], title="one list object", face="#FCE8C8", hatch=None)
    ax.text(cells[2][0], 1.35, "appended", ha="center", va="top", fontsize=10, color=RED)
    p = _tag(ax, 1.5, 3.0, "a")
    _arrow(ax, p, (left[0], left[1] + 0.2))
    p = _tag(ax, 1.5, 1.0, "b")
    _arrow(ax, p, (left[0], left[1] - 0.2))
    ax.text(3.4, -0.7, "a is b: True\nprint(a) shows [1, 2, 3]", ha="center", va="center", fontsize=11,
            family="monospace")

    ax = axes[1]
    _blank(ax, (-0.3, 7.2), (-1.4, 4.0), "REBINDING: a = [1, 2]; b = a; b = b + [3]")
    cells, left_a = _row(ax, 3.2, 2.6, ["1", "2"], title="the first list object (unchanged)")
    cells, left_b = _row(ax, 3.2, 0.6, ["1", "2", "3"], title="a NEW list object", face="#D5ECF7", hatch="..")
    p = _tag(ax, 1.5, 3.0, "a")
    _arrow(ax, p, left_a)
    p = _tag(ax, 1.5, 1.0, "b")
    _arrow(ax, p, left_b)
    _arrow(ax, (1.62, 1.25), (left_a[0], left_a[1] - 0.25), color=GREY, style=":")
    ax.text(2.0, 2.05, "b's old\narrow", ha="center", va="center", fontsize=9, color=GREY)
    ax.text(3.4, -0.7, "a is b: False\nprint(a) shows [1, 2]", ha="center", va="center", fontsize=11,
            family="monospace")
    fig.suptitle("A mutating method changes the object; assignment to a name moves the name", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _nested_panel(ax, title, second_name, outer_shared, inner_shared, note):
    """One panel of the alias / shallow copy / deep copy figure for original = [[1], [2]]."""
    _blank(ax, (-0.4, 8.6), (-2.3, 6.6), title)
    # the original structure, top
    out_cells, out_left = _row(ax, 2.6, 4.6, ["*", "*"], title="outer list A")
    in0, _ = _row(ax, 5.6, 5.4, ["1"], title="inner list P")
    in1, _ = _row(ax, 7.2, 5.4, ["2"], title="inner list Q")
    _arrow(ax, out_cells[0], (5.6, 5.6), rad=-0.15)
    _arrow(ax, out_cells[1], (7.2, 5.55), rad=0.25)
    p = _tag(ax, 1.7, 5.0, "original")
    _arrow(ax, p, out_left)
    q = _tag(ax, 1.7, 1.6, second_name, color=RED)
    if outer_shared:
        _arrow(ax, q, (out_left[0], out_left[1] - 0.25), color=RED, style="--", rad=-0.15)
        ax.text(4.6, 1.6, "no second outer list:\nthe name points at A", ha="center", va="center", fontsize=10,
                color=RED)
    else:
        c_cells, c_left = _row(ax, 2.6, 1.2, ["*", "*"], title="outer list B (new)", face="#D5ECF7", hatch="..",
                               title_color=RED)
        _arrow(ax, q, c_left, color=RED, style="--")
        if inner_shared:
            _arrow(ax, c_cells[0], (5.75, 5.4), color=RED, style="--", rad=0.1)
            _arrow(ax, c_cells[1], (7.45, 5.4), color=RED, style="--", rad=0.2)
        else:
            _row(ax, 5.2, -0.3, ["1"], face="#D5ECF7", hatch="..")
            _row(ax, 7.2, 1.2, ["2"], face="#D5ECF7", hatch="..")
            ax.text(6.15, 0.1, "inner list R\n(new)", ha="left", va="center", fontsize=10, color=RED)
            ax.text(7.2, 2.15, "inner list S\n(new)", ha="left", va="bottom", fontsize=10, color=RED)
            _arrow(ax, c_cells[0], (5.2, 0.1), color=RED, style="--", rad=0.3)
            _arrow(ax, c_cells[1], (7.2, 1.6), color=RED, style="--", rad=0.0)
    ax.text(4.1, -1.5, note, ha="center", va="center", fontsize=10.5, family="monospace")


def _alias_shallow_deep(plt, path: Path) -> Path:
    """Three ways to get a second name for original = [[1], [2]], and how many list objects exist after each."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    _nested_panel(axes[0], "ALIAS: alias = original", "alias", True, True,
                  "3 list objects\nalias is original: True\nalias[0] is original[0]: True")
    _nested_panel(axes[1], "SHALLOW COPY: shallow = original.copy()", "shallow", False, True,
                  "4 list objects\nshallow is original: False\nshallow[0] is original[0]: True")
    _nested_panel(axes[2], "DEEP COPY: deep = copy.deepcopy(original)", "deep", False, False,
                  "6 list objects\ndeep is original: False\ndeep[0] is original[0]: False")
    fig.suptitle("original = [[1], [2]]: solid black = the original's references, dashed red = the second name's. "
                 "Count the boxes.", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _grid_rows(plt, path: Path, width: int = 2) -> Path:
    """[[0] * width] * 2 has one row object referenced twice; the comprehension builds two row objects."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    row_after = ["7"] + ["0"] * (width - 1)
    row_plain = ["0"] * width

    ax = axes[0]
    _blank(ax, (-0.4, 8.4), (-1.9, 4.6), f"bad_grid = [[0] * {width}] * 2, then bad_grid[0][0] = 7")
    out, left = _row(ax, 2.3, 1.6, ["*", "*"], title="outer list (2 cells)")
    cells, row_left = _row(ax, 5.3, 1.6, row_after, title="ONE row object", face="#FCE8C8", hatch="//")
    _arrow(ax, out[0], (row_left[0], row_left[1] + 0.2), rad=-0.3)
    _arrow(ax, out[1], (row_left[0], row_left[1] - 0.2), rad=0.3)
    p = _tag(ax, 1.5, 2.0, "bad_grid", color=RED)
    _arrow(ax, p, left)
    ax.text(4.0, -1.0, f"bad_grid[0] is bad_grid[1]: True\nprints {[[7] + [0] * (width - 1)] * 2}", ha="center",
            va="center", fontsize=11, family="monospace")

    ax = axes[1]
    _blank(ax, (-0.4, 8.4), (-1.9, 4.6), f"good_grid = [[0] * {width} for unused in range(2)], then good_grid[0][0] = 7")
    out, left = _row(ax, 2.3, 1.6, ["*", "*"], title="outer list (2 cells)")
    cells, r0 = _row(ax, 5.3, 2.9, row_after, title="row object 0", face="#FCE8C8", hatch="//")
    cells, r1 = _row(ax, 5.3, 0.4, row_plain, title="row object 1", face="#D5ECF7", hatch="..")
    _arrow(ax, out[0], r0, rad=-0.2)
    _arrow(ax, out[1], r1, rad=0.2)
    p = _tag(ax, 1.5, 2.0, "good_grid", color=GREEN)
    _arrow(ax, p, left)
    ax.text(4.0, -1.0, f"good_grid[0] is good_grid[1]: False\nprints {[[7] + [0] * (width - 1), [0] * width]}",
            ha="center", va="center", fontsize=11, family="monospace")
    fig.suptitle("Sequence multiplication repeats a reference; a comprehension runs the expression again for every row",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _slice_list_vs_array(plt, path: Path) -> Path:
    """A list slice is a new list; a NumPy slice is a window on the same numbers."""
    import matplotlib.patches as mpatches

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    ax = axes[0]
    _blank(ax, (-0.5, 8.6), (-2.2, 5.2), "LIST: part = values[1:3]; part[0] = 99")
    cells, left = _row(ax, 2.6, 3.2, ["10", "20", "30", "40"], title="list object `values` refers to (unchanged)")
    cells2, left2 = _row(ax, 2.6, 0.6, ["99", "30"], title="a NEW list object", face="#D5ECF7", hatch="..")
    p = _tag(ax, 1.7, 3.6, "values")
    _arrow(ax, p, left)
    p = _tag(ax, 1.7, 1.0, "part", color=RED)
    _arrow(ax, p, left2, color=RED, style="--")
    ax.text(4.0, -1.3, "values prints [10, 20, 30, 40]\nthe write stayed in the new list", ha="center", va="center",
            fontsize=11, family="monospace")

    ax = axes[1]
    _blank(ax, (-0.5, 8.6), (-2.2, 5.2), "NUMPY ARRAY: part = values[1:3]; part[0] = 99")
    cells, left = _row(ax, 2.6, 3.2, ["10", "99", "30", "40"], title="ONE block of numbers (the array's data)\n")
    ax.add_patch(mpatches.Rectangle((2.6 + CELL, 3.2 - 0.12), 2 * CELL, CELL + 0.18, facecolor="none", edgecolor=RED,
                                    linewidth=2.5, linestyle="--"))
    ax.text(2.6 + 2 * CELL, 2.85, "the window `part` looks through", ha="center", va="top", fontsize=10, color=RED)
    p = _tag(ax, 1.7, 3.6, "values")
    _arrow(ax, p, left)
    p = _tag(ax, 1.7, 1.0, "part", color=RED)
    _arrow(ax, p, (2.6 + CELL + 0.1, 3.05), color=RED, style="--", rad=0.25)
    ax.text(4.0, -1.3, "values prints [10 99 30 40]\nthe write went into the shared numbers", ha="center",
            va="center", fontsize=11, family="monospace")
    fig.suptitle("The same two lines, two results: a list slice copies the references; an array slice is a view",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _dict_counting(plt, path: Path, names=("red", "blue", "red")) -> Path:
    """The dictionary `counts` after each pass of the counting loop: keys on the left, values on the right."""
    import matplotlib.patches as mpatches

    names = list(names)
    counts: dict[str, int] = {}
    states = [dict(counts)]
    for name in names:
        counts[name] = counts.get(name, 0) + 1
        states.append(dict(counts))
    fig, axes = plt.subplots(1, len(states), figsize=(3.4 * len(states), 4.4))
    for i, (ax, state) in enumerate(zip(axes, states)):
        title = "before the loop: {}" if i == 0 else f"after pass {i}: name = {names[i - 1]!r}"
        _blank(ax, (-0.2, 5.2), (-1.2, 4.2), title)
        if not state:
            ax.text(2.5, 2.0, "empty dictionary\n(no keys)", ha="center", va="center", fontsize=11, color=GREY)
        for row, (key, value) in enumerate(state.items()):
            y = 3.0 - 1.3 * row
            changed = i > 0 and key == names[i - 1]
            ax.add_patch(mpatches.FancyBboxPatch((0.2, y - 0.35), 1.9, 0.7, boxstyle="round,pad=0.05",
                                                 facecolor="white", edgecolor=BLUE, linewidth=1.5))
            ax.text(1.15, y, repr(key), ha="center", va="center", fontsize=12, family="monospace")
            ax.add_patch(mpatches.Rectangle((3.4, y - 0.4), 0.9, 0.8, facecolor="#FCE8C8" if changed else PALE,
                                            edgecolor="black", linewidth=1.5, hatch="//" if changed else None))
            ax.text(3.85, y, str(value), ha="center", va="center", fontsize=13, family="monospace",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
            _arrow(ax, (2.2, y), (3.4, y))
            if changed:
                ax.text(4.45, y, "new" if value == 1 else "+1", ha="left", va="center", fontsize=10, color=RED)
        ax.text(1.15, 3.85, "key", ha="center", va="center", fontsize=10, color=BLUE)
        ax.text(3.85, 3.85, "value", ha="center", va="center", fontsize=10)
        ax.text(2.5, -0.8, f"len(counts) = {len(state)}", ha="center", va="center", fontsize=10.5,
                family="monospace")
    fig.suptitle("counts[name] = counts.get(name, 0) + 1: one key per distinct name, in order of first arrival "
                 "(hatched = changed in this pass)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _names_and_objects(plt, path: Path, bindings=None) -> Path:
    """Draw YOUR names and lists: one tag per name, one row of cells per distinct list object.

    bindings maps a name (text) to a list. Lists are told apart by identity (`is`), never by value, so two
    equal but separate lists are drawn as two rows and two names for one list point at one row. Items that
    are lists are drawn as a dot with an arrow to their own row (one level of nesting is followed).
    The notebook calls this with the reader's own objects; the lesson does not show it.
    """
    if bindings is None:
        row = [0, 0]
        bindings = {"grid": [row, row], "copy_": [row, [0, 0]]}

    def position(obj, seen):
        for k, other in enumerate(seen):
            if other is obj:
                return k
        seen.append(obj)
        return len(seen) - 1

    outers: list = []
    inners: list = []
    for value in bindings.values():
        position(value, outers)
    for outer in outers:
        for item in outer:
            if isinstance(item, list) and not any(item is o for o in outers):
                position(item, inners)
    widest_outer = max([len(o) for o in outers] + [1])
    widest_inner = max([len(o) for o in inners] + [1])
    x_outer = 3.2
    x_inner = x_outer + widest_outer * CELL + 2.2
    gap = 1.9
    rows = max(len(bindings), len(outers), len(inners), 1)
    fig, ax = plt.subplots(figsize=(min(16, 4.5 + 0.9 * (widest_outer + widest_inner) + 2.5), 1.6 + 1.25 * rows))
    _blank(ax, (-0.6, x_inner + widest_inner * CELL + 0.8), (-gap * (rows - 1) - 1.0, 1.9),
           "tags = names, rows = list objects (one row per object, found with `is`), arrows = refers to")
    outer_left = {}
    outer_cells = {}
    for k, outer in enumerate(outers):
        cells = ["*" if isinstance(item, list) else repr(item)[:5] for item in outer]
        centres, left = _row(ax, x_outer, -gap * k, cells, title=f"list object {k + 1}")
        outer_left[k], outer_cells[k] = left, centres
    inner_left = {}
    for k, inner in enumerate(inners):
        cells = ["[..]" if isinstance(item, list) else repr(item)[:5] for item in inner]
        _, left = _row(ax, x_inner, -gap * k, cells, title=f"inner list {k + 1}", face="#D5ECF7", hatch="..")
        inner_left[k] = left
    for k, (name, value) in enumerate(bindings.items()):
        start = _tag(ax, 1.9, -gap * k + CELL / 2, name)
        target = outer_left[position(value, outers)]
        _arrow(ax, start, target, color=BLUE)
    for k, outer in enumerate(outers):
        for item, centre in zip(outer, outer_cells[k]):
            if isinstance(item, list):
                hit = [j for j, o in enumerate(outers) if o is item]
                target = outer_left[hit[0]] if hit else inner_left[position(item, inners)]
                _arrow(ax, centre, target, color=RED, style="--", rad=-0.12)
    ax.text(-0.5, -gap * (rows - 1) - 0.75,
            f"{len(bindings)} names, {len(outers)} outer list objects, {len(inners)} inner list objects",
            ha="left", va="center", fontsize=10.5, family="monospace")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 033 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _index_positions(plt, outdir / "033_index_positions.png"),
        _rebind_vs_mutate(plt, outdir / "033_rebind_vs_mutate.png"),
        _alias_shallow_deep(plt, outdir / "033_alias_shallow_deep.png"),
        _grid_rows(plt, outdir / "033_grid_rows.png"),
        _slice_list_vs_array(plt, outdir / "033_slice_list_vs_array.png"),
        _dict_counting(plt, outdir / "033_dict_counting.png"),
    ]
