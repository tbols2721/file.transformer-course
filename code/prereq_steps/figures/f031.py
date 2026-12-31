"""f031.py -- figures for prereq lesson 031 (values, names, and types).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a marker shape or a text label.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"
LIGHT = "#F2F2F2"


def _blank(ax, xlim=(0, 1), ylim=(0, 1)):
    """An empty drawing area with no axes: used for box-and-arrow diagrams."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _box(ax, x, y, w, h, text, face="white", edge="black", style="-", size=11, round_=False, weight="normal",
         color="black"):
    """A rectangle (or rounded label) centred at (x, y) with text inside."""
    from matplotlib.patches import FancyBboxPatch
    shape = "round,pad=0.0,rounding_size=%.3f" % (min(w, h) * 0.45) if round_ else "square,pad=0.0"
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=shape, facecolor=face, edgecolor=edge,
                                linestyle=style, linewidth=1.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, fontweight=weight, color=color)


def _arrow(ax, tail, tip, color="black", style="-", width=1.8):
    ax.annotate("", xy=tip, xytext=tail,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=width, linestyle=style, shrinkA=0, shrinkB=0,
                                mutation_scale=16))


def trace_assignments(lines):
    """Run simple assignments `name = expression` one at a time.

    Returns one state per line: (line, {name: object_index}, objects) where objects is the list of
    (value, type_name) first seen so far. Reuse an object's index when evaluation returns that
    same object, including a conversion that returns its input. This traces immutable values;
    it does not snapshot mutations of collections.
    """
    names: dict[str, int] = {}
    objects: list[tuple[object, str]] = []
    states = []
    for line in lines:
        target, expression = (part.strip() for part in line.split("=", 1))
        if expression in names:
            index = names[expression]
        else:
            values = {name: objects[i][0] for name, i in names.items()}
            value = eval(expression, {"__builtins__": {"int": int, "float": float, "str": str, "abs": abs,
                                                       "round": round, "bool": bool}}, values)
            index = next((i for i, (seen, _) in enumerate(objects) if seen is value), None)
            if index is None:
                objects.append((value, type(value).__name__))
                index = len(objects) - 1
        names[target] = index
        states.append((line, dict(names), list(objects)))
    return states


def _names_and_objects(plt, path: Path, program=("x = 3", "y = 2 * x + 1", "x = x + 1", "x = 10")) -> Path:
    """One panel per assignment: names on the left, objects on the right, an arrow for 'refers to'."""
    states = trace_assignments(list(program))
    n = len(states)
    all_names = list(states[-1][1])
    n_objects = len(states[-1][2])
    rows = max(n_objects, len(all_names))
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 1.5 + 0.95 * rows))
    axes = [axes] if n == 1 else list(axes)
    for k, (ax, (line, names, objects)) in enumerate(zip(axes, states)):
        _blank(ax, (0, 1), (-0.6, rows + 0.4))
        ax.set_title(f"after assignment {k + 1}:\n{line}", fontsize=12, family="monospace")
        ax.text(0.17, rows + 0.05, "names", ha="center", fontsize=10, color=GREY)
        ax.text(0.74, rows + 0.05, "objects", ha="center", fontsize=10, color=GREY)
        name_y = {name: rows - 0.6 - i * 1.0 for i, name in enumerate(all_names)}
        object_y = {i: rows - 0.6 - i * 1.0 for i in range(n_objects)}
        for i, (value, type_name) in enumerate(objects):
            alive = i in names.values()
            _box(ax, 0.74, object_y[i], 0.40, 0.72, f"{type_name}\n{value!r}", face="white" if alive else LIGHT,
                 edge="black" if alive else GREY, style="-" if alive else "--", size=11,
                 color="black" if alive else GREY)
            if not alive:
                ax.text(0.74, object_y[i] - 0.50, "no name refers to it", ha="center", fontsize=8, color=GREY)
        for name in all_names:
            if name in names:
                _box(ax, 0.17, name_y[name], 0.22, 0.5, name, face="#DCEBF7", edge=BLUE, round_=True, size=13,
                     weight="bold")
                _arrow(ax, (0.29, name_y[name]), (0.53, object_y[names[name]]), color=BLUE)
            else:
                _box(ax, 0.17, name_y[name], 0.22, 0.5, name, face="white", edge=GREY, style=":", round_=True,
                     size=13, color=GREY)
                ax.text(0.17, name_y[name] - 0.42, "unbound", ha="center", fontsize=8, color=GREY)
    fig.suptitle("An assignment moves one arrow: name -> object. It never links two names.", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _object_three_parts(plt, path: Path) -> Path:
    """Objects as boxes with identity, type and value; then one object against two equal objects."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))

    def obj(ax, x, y, tag, type_name, value, w=0.40):
        _box(ax, x, y + 0.14, w, 0.13, f"identity: {tag}", face=LIGHT, size=10)
        _box(ax, x, y, w, 0.15, f"type: {type_name}", face="#FFF1CC", size=11, weight="bold")
        _box(ax, x, y - 0.15, w, 0.15, f"value: {value}", face="white", size=11)

    ax = axes[0][0]
    _blank(ax)
    ax.set_title('the literal 12', fontsize=12, family="monospace")
    obj(ax, 0.5, 0.62, "object A", "int", "12")
    ax.text(0.5, 0.27, "print shows:  12\n+ 3  adds  ->  15", ha="center", va="center", fontsize=12,
            family="monospace")
    ax = axes[0][1]
    _blank(ax)
    ax.set_title('the literal "12"', fontsize=12, family="monospace")
    obj(ax, 0.5, 0.62, "object B", "str", '"12"')
    ax.text(0.5, 0.27, 'print shows:  12\n+ 3  ->  TypeError\n+ "3"  joins  ->  "123"', ha="center", va="center",
            fontsize=12, family="monospace")

    ax = axes[1][0]
    _blank(ax)
    ax.set_title("two names, ONE object\nfirst = [1, 2]; other_name = first", fontsize=11)
    _box(ax, 0.16, 0.70, 0.24, 0.13, "first", face="#DCEBF7", edge=BLUE, round_=True, size=12, weight="bold")
    _box(ax, 0.16, 0.36, 0.24, 0.13, "other_name", face="#DCEBF7", edge=BLUE, round_=True, size=11, weight="bold")
    obj(ax, 0.72, 0.53, "object C", "list", "[1, 2]")
    _arrow(ax, (0.29, 0.70), (0.51, 0.58), color=BLUE)
    _arrow(ax, (0.29, 0.36), (0.51, 0.48), color=BLUE)
    ax.text(0.5, 0.09, "first is other_name -> True\nfirst == other_name -> True", ha="center", va="center",
            fontsize=10.5, family="monospace")

    ax = axes[1][1]
    _blank(ax)
    ax.set_title("two names, TWO equal objects\nfirst = [1, 2]; second = [1, 2]", fontsize=11)
    _box(ax, 0.14, 0.80, 0.22, 0.12, "first", face="#DCEBF7", edge=BLUE, round_=True, size=12, weight="bold")
    _box(ax, 0.14, 0.33, 0.22, 0.12, "second", face="#DCEBF7", edge=BLUE, round_=True, size=12, weight="bold")
    for y, tag in ((0.80, "object C"), (0.33, "object D")):
        _box(ax, 0.70, y + 0.085, 0.40, 0.085, f"identity: {tag}", face=LIGHT, size=9.5)
        _box(ax, 0.70, y, 0.40, 0.085, "type: list", face="#FFF1CC", size=10, weight="bold")
        _box(ax, 0.70, y - 0.085, 0.40, 0.085, "value: [1, 2]", face="white", size=10)
        _arrow(ax, (0.26, y), (0.50, y), color=BLUE)
    ax.text(0.5, 0.09, "first is second -> False\nfirst == second -> True", ha="center", va="center",
            fontsize=10.5, family="monospace")
    fig.suptitle("Identity, type and value are three separate questions; print answers only part of the third",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _floor_division(plt, path: Path, top: int = 7, bottom: int = -7, divisor: int = 3) -> Path:
    """For positive b, the multiple b * (a // b) lies at or left of a; a % b is the distance."""
    if divisor <= 0:
        raise ValueError("this picture is drawn for a positive divisor")
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2))
    for ax, a in zip(axes, (top, bottom)):
        q, r = a // divisor, a % divisor
        lo = min(a, divisor * q, 0) - divisor - 1
        hi = max(a, divisor * (q + 1), 0) + divisor + 1
        ax.hlines(0, lo, hi, color="black", linewidth=1.3)
        for v in range(lo, hi + 1):
            ax.vlines(v, -0.07, 0.07, color="black", linewidth=0.8)
            ax.text(v, -0.2, str(v), ha="center", va="top", fontsize=9, color=GREY)
        multiples = [m for m in range(lo, hi + 1) if m % divisor == 0]
        ax.plot(multiples, [0] * len(multiples), "o", color=BLUE, markersize=11, zorder=3,
                label=f"multiples of {divisor}")
        ax.plot([a], [0], marker="v", color=RED, markersize=15, zorder=4, linestyle="none", label=f"a = {a}")
        floor_point = divisor * q
        if r:
            _arrow(ax, (a, 0.42), (floor_point, 0.42), color=RED, width=2.4)
            ax.text((a + floor_point) / 2, 0.52, f"// goes left: length {r} = a % b", ha="center", va="bottom",
                    fontsize=11, color=RED)
        ax.text(floor_point, -0.52, f"{divisor} x ({q}) = {floor_point}\nquotient {q}", ha="center", va="top",
                fontsize=10.5, color=BLUE, fontweight="bold")
        trunc = int(a / divisor)
        if trunc != q:
            _arrow(ax, (a, -1.25), (divisor * trunc, -1.25), color=GREY, style="--")
            ax.text(divisor * trunc + 0.3, -1.25, f"int(a / b) = {trunc}: goes toward zero\n(a different operation)",
                    ha="left", va="center", fontsize=10, color=GREY)
        ax.set_title(f"{a} // {divisor} = {q}   and   {a} % {divisor} = {r}      check: "
                     f"{divisor} x ({q}) + {r} = {divisor * q + r}", fontsize=12, loc="left", family="monospace")
        ax.set_ylim(-1.75, 1.0)
        ax.set_xlim(lo - 0.5, hi + 0.5)
        ax.set_yticks([])
        ax.set_xticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.legend(loc="upper right", fontsize=9, frameon=False, ncol=2)
    axes[1].set_xlabel("the integers on a number line (blue circles: multiples of the divisor b; red triangle: a)",
                       fontsize=11)
    fig.suptitle("For b > 0, b * (a // b) lies at or left of a; the remainder is the distance",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _tree(ax, node, x, y, dx, dy=0.25):
    """Draw an expression tree. node = (label, value_text, [children])."""
    label, value, children = node
    spread = [0.0] if len(children) == 1 else [-dx, dx]
    for child, offset in zip(children, spread):
        ax.plot([x, x + offset], [y - 0.045, y - dy + 0.045], color="black", linewidth=1.3, zorder=1)
        _tree(ax, child, x + offset, y - dy, dx * 0.55, dy)
    leaf = not children
    _box(ax, x, y, 0.13 if leaf else 0.15, 0.09, label, face="white" if leaf else "#FFF1CC", size=13,
         round_=not leaf, weight="normal" if leaf else "bold")
    if not leaf:
        ax.text(x + 0.095, y + 0.005, f"= {value}", ha="left", va="center", fontsize=11, color=RED)


def _expression_trees(plt, path: Path) -> Path:
    """Four trees: parentheses change the shape of the tree and the shape decides the value."""
    n = lambda text: (text, text, [])  # noqa: E731  (a leaf)
    trees = [
        ("-3**2", ("neg", "-9", [("**", "9", [n("3"), n("2")])])),
        ("(-3)**2", ("**", "9", [("neg", "-3", [n("3")]), n("2")])),
        ("3 + 7 / 2", ("+", "6.5", [n("3"), ("/", "3.5", [n("7"), n("2")])])),
        ("(3 + 7) / 2", ("/", "5.0", [("+", "10", [n("3"), n("7")]), n("2")])),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.6))
    for ax, (source, tree) in zip(axes, trees):
        _blank(ax, (0, 1), (0.05, 1))
        ax.set_title(source, fontsize=14, family="monospace")
        _tree(ax, tree, 0.42, 0.84, 0.21)
        ax.text(0.5, 0.10, f"value {tree[1]}", ha="center", fontsize=13, color=RED, fontweight="bold")
    fig.suptitle("The operator applied LAST is at the top ('neg' is the minus sign in front). "
                 "Evaluate each tree from the bottom up.", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _short_circuit(plt, path: Path) -> Path:
    """Flow diagrams for `a and b` and `a or b`: two routes each, one of which skips b."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.6))
    spec = [
        ("a and b", "no (a is falsy)", "yes (a is truthy)",
         'example:  0 and 1/0\na is 0, falsy -> result is 0\n1/0 is never evaluated: no error'),
        ("a or b", "yes (a is truthy)", "no (a is falsy)",
         'example:  "" or "missing"\na is "", falsy -> evaluate b\nresult is "missing"'),
    ]
    for k, (ax, (title, stop_label, go_label, example)) in enumerate(zip(axes, spec)):
        _blank(ax)
        ax.set_title(title, fontsize=15, family="monospace")
        thick_stop, thick_go = (3.4, 1.6) if k == 0 else (1.6, 3.4)
        _box(ax, 0.60, 0.90, 0.30, 0.09, "evaluate a", face="white", size=12)
        _arrow(ax, (0.60, 0.855), (0.60, 0.775), width=2.4)
        from matplotlib.patches import Polygon
        ax.add_patch(Polygon([(0.60, 0.77), (0.80, 0.685), (0.60, 0.60), (0.40, 0.685)], closed=True,
                             facecolor="#FFF1CC", edgecolor="black", linewidth=1.5))
        ax.text(0.60, 0.685, "does a count\nas true?", ha="center", va="center", fontsize=11)
        # the route that stops early
        ax.plot([0.40, 0.17], [0.685, 0.685], color=RED, linewidth=thick_stop)
        _arrow(ax, (0.17, 0.685), (0.17, 0.355), color=RED, width=thick_stop)
        ax.text(0.285, 0.705, stop_label, ha="center", va="bottom", fontsize=10.5, color=RED)
        _box(ax, 0.17, 0.30, 0.28, 0.10, "result is a\n(b is skipped)", face="white", edge=RED, size=11,
             weight="bold")
        # the route that goes on
        _arrow(ax, (0.60, 0.60), (0.60, 0.505), color=BLUE, style="--", width=thick_go)
        ax.text(0.62, 0.552, go_label, ha="left", va="center", fontsize=10.5, color=BLUE)
        _box(ax, 0.60, 0.46, 0.30, 0.09, "evaluate b", face="#DCEBF7", edge=BLUE, size=12)
        _arrow(ax, (0.60, 0.415), (0.60, 0.355), color=BLUE, style="--", width=thick_go)
        _box(ax, 0.60, 0.30, 0.30, 0.10, "result is b", face="white", edge=BLUE, size=11, weight="bold")
        ax.text(0.5, 0.13, example, ha="center", va="center", fontsize=11.5, family="monospace",
                bbox=dict(boxstyle="round,pad=0.5", facecolor=LIGHT, edgecolor=GREY))
        ax.text(0.5, 0.005, "thick line: the route this example takes", ha="center", fontsize=9.5, color=GREY)
    fig.suptitle("and / or stop as soon as the answer is known, and the result is one of the two operands\n"
                 "(solid red route: stop with a;  dashed blue route: go on to b)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def float_grid_positions(typed: str = "0.3", terms=("0.1", "0.2")):
    """Exact positions, in units of the spacing of floats at float(typed), measured from float(typed).

    Returns (unit, true_position, exact_sum_position, result_position): the true decimal number typed,
    the exact sum of the stored terms, and the float the machine returns for the sum.
    """
    centre = float(typed)
    unit = Fraction(math.ulp(centre))
    stored = [Fraction(float(t)) for t in terms]
    total = 0.0
    for t in terms:
        total = total + float(t)
    return (unit, (Fraction(typed) - Fraction(centre)) / unit, (sum(stored) - Fraction(centre)) / unit,
            (Fraction(total) - Fraction(centre)) / unit)


def _float_grid(plt, path: Path, typed: str = "0.3", terms=("0.1", "0.2")) -> Path:
    """Neighbouring floats as ticks; where the typed decimal and the exact sum of the terms fall."""
    unit, true_pos, sum_pos, result_pos = float_grid_positions(typed, terms)
    lo = math.floor(min(-2, float(sum_pos) - 1.5, float(result_pos) - 1))
    hi = math.ceil(max(2, float(sum_pos) + 1.5, float(result_pos) + 1))
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.hlines(0, lo - 0.4, hi + 0.4, color="black", linewidth=1.3)
    for k in range(lo, hi + 1):
        ax.vlines(k, -0.5, 0.5, color="black", linewidth=2.2)
        ax.text(k, -0.62, f"{k:+d}" if k else "0", ha="center", va="top", fontsize=12)
    expression = " + ".join(terms)
    ax.plot([0, float(result_pos)], [0, 0], "o", markersize=30, markerfacecolor="none", markeredgecolor=BLUE,
            markeredgewidth=2.2, linestyle="none", zorder=3)
    ax.text(0, -1.05, f"the float {typed}\n(nearest float to the\ntyped number {typed})", ha="center", va="top",
            fontsize=10.5, color=BLUE)
    if result_pos != 0:
        ax.text(float(result_pos), -1.05, f"the float returned\nby {expression}\nprints as {eval(expression)!r}",
                ha="center", va="top", fontsize=10.5, color=BLUE)
    ax.plot([float(true_pos)], [0.95], marker="D", color=GREEN, markersize=11, linestyle="none", zorder=4)
    ax.text(float(true_pos) - 0.09, 0.98, f"the true number {typed}\n(at {float(true_pos):+.1f} units: not a float)",
            ha="right", va="center", fontsize=10.5, color=GREEN)
    _arrow(ax, (float(true_pos), 0.88), (0.02, 0.56), color=GREEN)
    ax.plot([float(sum_pos)], [1.9], marker="s", color=RED, markersize=12, linestyle="none", zorder=4)
    ax.text(float(sum_pos) + 0.08, 2.02, f"exact sum of the stored {' and the stored '.join(terms)}\n"
            f"(at {float(sum_pos):+.1f} units)", ha="left", va="bottom", fontsize=10.5, color=RED)
    if sum_pos != result_pos:
        _arrow(ax, (float(sum_pos), 1.8), (float(result_pos) - 0.03 * (1 if result_pos > sum_pos else -1), 0.56),
               color=RED, style="--")
        tie = (sum_pos - math.floor(sum_pos)) == Fraction(1, 2)
        ax.text((float(sum_pos) + float(result_pos)) / 2 + 0.10, 1.22,
                "a tie: rounded to the\neven neighbour" if tie else "rounded to the\nnearest float",
                ha="left", va="center", fontsize=10, color=RED)
    ax.set_xlim(lo - 0.6, hi + 0.6)
    ax.set_ylim(-2.2, 2.9)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    power = unit.denominator.bit_length() - 1
    ax.set_xlabel(f"position measured in units of u = 1/2**{power} (about {float(unit):.2e}) from the float {typed}; "
                  "each tall tick is a float, and no float lies between two ticks", fontsize=10.5)
    verdict = "the same float" if result_pos == 0 else "two different floats"
    ax.set_title(f"{expression} == {typed} compares the two circled ticks: {verdict}", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _names_and_objects(plt, outdir / "031_names_and_objects.png"),
        _object_three_parts(plt, outdir / "031_object_three_parts.png"),
        _floor_division(plt, outdir / "031_floor_division.png"),
        _expression_trees(plt, outdir / "031_expression_trees.png"),
        _short_circuit(plt, outdir / "031_short_circuit.png"),
        _float_grid(plt, outdir / "031_float_grid.png"),
    ]


if __name__ == "__main__":
    import sys

    for p in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("prereq/figures")):
        print(p)
