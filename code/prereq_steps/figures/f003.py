"""f003.py -- figures for prereq lesson 003 (signed numbers and operation order).

Each `fig_...` function builds one Matplotlib figure and returns it, so the companion notebook can call it
with other numbers. `make(outdir)` draws every figure of the lesson with the lesson's numbers and saves it.
Importing this file does nothing.

Colours are from the Okabe-Ito colour-blind-safe set. No fact is carried by colour alone: direction is also
shown by the arrow head and a written label, sign by a written "+" or "-" and a hatch pattern.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREEN = "#009E73"
GREY = "#555555"


def _plt():
    """Import pyplot with whatever backend is active (the notebook's inline one, or Agg set by make)."""
    import matplotlib.pyplot as plt
    return plt


def _number_line(ax, lo, hi, y=0.0, labels=True, fontsize=11):
    """Draw a horizontal number line from lo to hi with a tick and a label at every integer."""
    ax.annotate("", xy=(hi + 0.7, y), xytext=(lo - 0.7, y),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    for k in range(lo, hi + 1):
        ax.plot([k, k], [y - 0.08, y + 0.08], color="black", lw=1.5 if k == 0 else 1.0)
        if labels:
            ax.text(k, y - 0.14, str(k), ha="center", va="top", fontsize=fontsize,
                    fontweight="bold" if k == 0 else "normal")


def _order_chain(values, magnitudes=False):
    """Compare adjacent sorted values, preserving ties in either kind of order."""
    key = abs if magnitudes else lambda value: value
    ordered = sorted(values, key=key)
    labels = [f"|{value}|" if magnitudes else str(value) for value in ordered]
    chain = labels[0]
    for previous, current, label in zip(ordered, ordered[1:], labels[1:]):
        relation = "  =  " if key(previous) == key(current) else "  <  "
        chain += relation + label
    return chain


def fig_number_line_order(a=-7, b=-2, c=3, lo=-8, hi=8):
    """Signed order (position on the line) against magnitude (distance from zero) for three values."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    _number_line(ax, lo, hi)
    style = [(a, RED, "s"), (b, BLUE, "o"), (c, GREEN, "^")]
    for i, (v, colour, marker) in enumerate(style):
        ax.plot([v], [0], marker=marker, color=colour, markersize=13, zorder=5)
        level = 0.55 + 0.42 * i
        ax.annotate("", xy=(v, level), xytext=(0, level),
                    arrowprops=dict(arrowstyle="<->", color=colour, lw=2))
        ax.plot([v, v], [0.1, level], color=colour, lw=0.8, ls=":")
        ax.text(-0.2 if v < 0 else 0.2, level + 0.05, f"distance from zero: |{v}| = {abs(v)}",
                ha="right" if v < 0 else "left", va="bottom", fontsize=11, color=colour)
    ax.plot([0, 0], [0.1, 0.55 + 0.42 * 2], color="black", lw=0.8, ls=":")
    ax.text((lo + hi) / 2, -0.62, "signed order reads left to right:   " + _order_chain([a, b, c]),
            ha="center", va="top", fontsize=13)
    ax.text((lo + hi) / 2, -0.95, "magnitude order (distance from zero):   "
            + _order_chain([a, b, c], magnitudes=True), ha="center", va="top", fontsize=13)
    ax.text(lo - 0.7, 0.2, "smaller", ha="left", va="bottom", fontsize=11, color=GREY)
    ax.text(hi + 0.7, 0.2, "larger", ha="right", va="bottom", fontsize=11, color=GREY)
    ax.set_xlim(lo - 1.2, hi + 1.2)
    ax.set_ylim(-1.3, 1.9)
    ax.set_xlabel("value (position on the number line)", fontsize=12)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("Signed order compares positions; magnitude compares distances from zero",
                 fontsize=13)
    fig.tight_layout()
    return fig


def fig_addition_as_movement(cases=((3, -5), (-8, 3), (-3, 3))):
    """One number line per sum start + move: an arrow from the start to the result."""
    plt = _plt()
    n = len(cases)
    fig, axes = plt.subplots(n, 1, figsize=(10.5, 2.5 * n + 0.6))
    if n == 1:
        axes = [axes]
    for ax, (start, move) in zip(axes, cases):
        end = start + move
        lo = min(start, end, 0) - 2
        hi = max(start, end, 0) + 2
        _number_line(ax, lo, hi)
        colour = BLUE if move > 0 else RED if move < 0 else GREY
        ax.plot([start], [0], "o", color="black", markersize=10, zorder=5)
        ax.plot([end], [0], "*", color=colour, markersize=18, zorder=5)
        if move != 0:
            ax.annotate("", xy=(end, 0.42), xytext=(start, 0.42),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=2.5, mutation_scale=20))
        direction = "right" if move > 0 else "left"
        movement = f"move {abs(move)} {direction}" if move != 0 else "stay put"
        ax.text((start + end) / 2, 0.5, f"add {move}: {movement}", ha="center", va="bottom",
                fontsize=11, color=colour)
        if move == 0:
            ax.text(start, 0.16, "start = finish", ha="center", va="bottom", fontsize=10, color=colour)
        else:
            ax.text(start, 0.16, "start", ha="center", va="bottom", fontsize=10)
            ax.text(end, 0.16, "finish", ha="center", va="bottom", fontsize=10, color=colour)
        shown = f"({move})" if move < 0 else str(move)
        ax.set_title(f"{start} + {shown} = {end}", fontsize=13, loc="left")
        ax.set_xlim(lo - 1.2, hi + 1.2)
        ax.set_ylim(-0.5, 0.95)
        ax.axis("off")
    fig.suptitle("Adding a positive number moves right; adding a negative number moves left", fontsize=13)
    fig.tight_layout()
    return fig


def fig_subtraction_as_adding_the_inverse(a=4, b=-3):
    """a - b drawn as a + (-b): the arrow for b is turned round."""
    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.2))
    lo = min(a, a + b, a - b, 0) - 2
    hi = max(a, a + b, a - b, 0) + 2
    rows = [(b, f"{a} + ({b}) = {a + b}", f"adding {b}"),
            (-b, f"{a} - ({b}) = {a} + {-b} = {a - b}", f"subtracting {b} = adding its inverse {-b}")]
    for ax, (move, title, label) in zip(axes, rows):
        _number_line(ax, lo, hi)
        colour = BLUE if move > 0 else RED if move < 0 else GREY
        ax.plot([a], [0], "o", color="black", markersize=10, zorder=5)
        ax.plot([a + move], [0], "*", color=colour, markersize=18, zorder=5)
        if move != 0:
            ax.annotate("", xy=(a + move, 0.42), xytext=(a, 0.42),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=2.5, mutation_scale=20))
        side = "right" if move > 0 else "left"
        movement = f"move {abs(move)} {side}" if move != 0 else f"stay at {a}"
        ax.text(a + move / 2, 0.5, f"{label}: {movement}", ha="center", va="bottom",
                fontsize=11, color=colour)
        ax.set_title(title, fontsize=13, loc="left")
        ax.set_xlim(lo - 1.2, hi + 1.2)
        ax.set_ylim(-0.5, 0.95)
        ax.axis("off")
    fig.suptitle("Subtracting a number turns its arrow round", fontsize=13)
    fig.tight_layout()
    return fig


def fig_sign_table(n=3):
    """The multiplication table for -n..n. Each row changes by a fixed step, which forces the signs."""
    plt = _plt()
    values = list(range(n, -n - 1, -1))          # rows from n down to -n
    cols = list(range(-n, n + 1))
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    for i, r in enumerate(values):
        for j, c in enumerate(cols):
            p = r * c
            if p > 0:
                face, hatch = "#cfe5f5", ""
            elif p < 0:
                face, hatch = "#fbe3c8", "///"
            else:
                face, hatch = "white", ""
            ax.add_patch(plt.Rectangle((j, -i), 1, 1, facecolor=face, edgecolor="black", hatch=hatch, lw=0.8))
            ax.text(j + 0.5, -i + 0.5, f"{p:+d}" if p else "0", ha="center", va="center", fontsize=14,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"))
    for j, c in enumerate(cols):
        ax.text(j + 0.5, 1.3, str(c), ha="center", va="center", fontsize=13)
    for i, r in enumerate(values):
        ax.text(-0.45, -i + 0.5, str(r), ha="center", va="center", fontsize=13)
    ax.text(len(cols) / 2, 1.85, "second factor", ha="center", fontsize=12)
    ax.text(-1.75, -len(values) / 2 + 1, "first factor", va="center", rotation=90, fontsize=12)
    # the column for the second factor -n: going down a row adds +n each time
    ax.annotate("", xy=(-0.95, -len(values) + 1.0), xytext=(-0.95, 1.0),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.2, mutation_scale=18),
                annotation_clip=False)
    ax.text(-1.15, -len(values) / 2 + 1, f"left column: add {n} per row going down", va="center", ha="center",
            rotation=90, fontsize=10, color=GREEN)
    ax.text(len(cols) / 2, -len(values) + 0.55,
            f"Read the left column downward: each row adds {n}.  "
            f"{-n * n}, {-n * (n - 1)}, ... , 0, then +{n}, ... , +{n * n}.\n"
            "The step that held above zero must still hold below it, so (-)x(-) is +.",
            ha="center", va="top", fontsize=11, color="black")
    ax.text(len(cols) + 0.25, 0.5, "plain = positive", fontsize=10, va="center")
    ax.text(len(cols) + 0.25, 0.0, "hatched = negative", fontsize=10, va="center")
    ax.set_xlim(-2.1, len(cols) + 2.6)
    ax.set_ylim(-len(values) - 0.6, 2.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Products of signed numbers: the pattern in each row and column fixes every sign", fontsize=12)
    fig.tight_layout()
    return fig


def fig_absolute_value(a=-2, b=3, lo=-6, hi=6):
    """Left: the graph of |x|. Right: the distance between two points is |a - b|."""
    plt = _plt()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
    xs = list(range(lo, hi + 1))
    ax1.plot(xs, [abs(x) for x in xs], color=BLUE, lw=2.2, marker="o", label="|x|  (distance from zero)")
    ax1.plot(xs, xs, color=GREY, lw=1.2, ls="--", label="x itself (keeps its sign)")
    for v in (-5, 5):
        ax1.plot([v, v], [0, 5], color=RED, lw=1, ls=":")
        ax1.text(v, 6.9, f"|{v}| = 5", ha="center", fontsize=11, color=RED)
        ax1.plot([v, v], [5.2, 6.7], color=RED, lw=1, ls=":")
    ax1.axhline(0, color="black", lw=0.8)
    ax1.axvline(0, color="black", lw=0.8)
    ax1.set_xlabel("input x", fontsize=12)
    ax1.set_ylabel("output", fontsize=12)
    ax1.set_title("Absolute value folds the negative side up", fontsize=12)
    ax1.set_xticks(xs)
    ax1.set_ylim(lo - 0.6, hi + 1.8)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right", fontsize=10)

    _number_line(ax2, lo, hi)
    ax2.plot([a], [0], "s", color=RED, markersize=12, zorder=5)
    ax2.plot([b], [0], "^", color=GREEN, markersize=13, zorder=5)
    ax2.annotate("", xy=(b, 0.5), xytext=(a, 0.5), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=2.4))
    ax2.text((a + b) / 2, 0.58, f"distance = |{a} - {b}| = |{a - b}| = {abs(a - b)}", ha="center",
             fontsize=12, color=BLUE)
    ax2.text((a + b) / 2, 0.92, f"the other order: |{b} - ({a})| = |{b - a}| = {abs(b - a)}", ha="center",
             fontsize=11, color=GREY)
    if a == b:
        ax2.text(a, -0.48, f"a = b = {a}", ha="center", fontsize=11, color=GREY)
    else:
        ax2.text(a, -0.48, f"a = {a}", ha="center", fontsize=11, color=RED)
        ax2.text(b, -0.48, f"b = {b}", ha="center", fontsize=11, color=GREEN)
    ax2.set_xlim(lo - 1.2, hi + 1.2)
    ax2.set_ylim(-0.8, 1.3)
    ax2.axis("off")
    ax2.set_title("Distance between two points: subtract, then drop the sign", fontsize=12)
    fig.tight_layout()
    return fig


def _tree(ax, node, x, y, dx, dy=1.0):
    """Draw an expression tree. A node is a string (leaf) or (operator, child, child) or (operator, child)."""
    if isinstance(node, str):
        ax.text(x, y, node, ha="center", va="center", fontsize=13,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GREY))
        return
    op, *children = node
    ax.text(x, y, op, ha="center", va="center", fontsize=13, fontweight="bold",
            bbox=dict(boxstyle="circle,pad=0.3", facecolor="#cfe5f5", edgecolor=BLUE))
    if len(children) == 1:
        xs = [x]
    else:
        xs = [x - dx, x + dx]
    for cx, child in zip(xs, children):
        ax.plot([x, cx], [y - 0.22, y - dy + 0.22], color="black", lw=1)
        _tree(ax, child, cx, y - dy, dx / 2, dy)


def fig_expression_trees():
    """Four expression trees: the operation done LAST sits at the top."""
    plt = _plt()
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.8))
    items = [
        ("2 + 3 × 4 = 14", ("+", "2", ("×", "3", "4")), "× first: 12\nthen +: 14"),
        ("(2 + 3) × 4 = 20", ("×", ("+", "2", "3"), "4"), "+ first: 5\nthen ×: 20"),
        ("-3^2 = -9", ("neg", ("^", "3", "2")), "^ first: 9\nthen negate: -9"),
        ("(-3)^2 = 9", ("^", ("neg", "3"), "2"), "negate first: -3\nthen ^: 9"),
    ]
    for ax, (title, tree, note) in zip(axes, items):
        _tree(ax, tree, 0, 2, 0.8)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.3, 2.6)
        ax.set_title(title, fontsize=13)
        ax.text(0, -0.75, note, ha="center", va="center", fontsize=11, color=GREY)
        ax.axis("off")
    fig.suptitle("Read a tree from the bottom up: the lowest operation is done first, the top one last "
                 "(neg = \"the negative of\")", fontsize=12)
    fig.tight_layout()
    return fig


def fig_floor_division(a=-7, b=3, lo=-9, hi=9):
    """Top: the exact quotient a/b between two integers, floor to the left, truncation toward zero.
    Bottom: n // b and n % b for every integer n from lo to hi."""
    plt = _plt()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw=dict(height_ratios=[1, 1.5]))
    q = a / b
    fl = math.floor(q)
    tr = math.trunc(q)
    line_lo = min(-5, fl - 1, tr - 1)
    line_hi = max(5, fl + 1, tr + 1)
    _number_line(ax1, line_lo, line_hi)
    ax1.plot([q], [0], "D", color="black", markersize=10, zorder=5)
    ax1.text(q, 0.2, f"exact quotient {a}/{b}", ha="center", va="bottom", fontsize=11)
    ax1.annotate("", xy=(fl, 0.62), xytext=(q, 0.62),
                 arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4, mutation_scale=18))
    floor_move = "stay at" if q == fl else "go LEFT to"
    ax1.text(fl, 0.72, f"floor: {floor_move} {fl}\n(Python's {a} // {b})", ha="center", va="bottom", fontsize=11,
             color=BLUE)
    ax1.annotate("", xy=(tr, -0.55), xytext=(q, -0.55),
                 arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.4, mutation_scale=18, ls="--"))
    trunc_move = "stay at" if q == tr else "go TOWARD ZERO to"
    comparison = "same result as // here" if tr == fl else "different result from // here"
    ax1.text(tr + 0.1, -0.68, f"truncation: {trunc_move} {tr}\n({comparison})", ha="left", va="top",
             fontsize=11, color=RED)
    ax1.set_xlim(line_lo - 1.2, line_hi + 1.2)
    ax1.set_ylim(-1.35, 1.45)
    ax1.axis("off")
    ax1.set_title(f"Floor means the nearest integer to the LEFT of the exact quotient (or the quotient itself)",
                  fontsize=12)

    ns = list(range(lo, hi + 1))
    ax2.step(ns, [n // b for n in ns], where="mid", color=BLUE, lw=1.2)
    ax2.plot(ns, [n // b for n in ns], "o", color=BLUE, markersize=7, label=f"n // {b}  (quotient)")
    ax2.plot(ns, [n % b for n in ns], "s", color=ORANGE, markersize=7, markeredgecolor="black",
             label=f"n % {b}  (remainder, always 0 to {b - 1})")
    ax2.plot([a], [a // b], "o", markersize=17, markerfacecolor="none", markeredgecolor="black", lw=2)
    ax2.plot([a], [a % b], "s", markersize=17, markerfacecolor="none", markeredgecolor="black", lw=2)
    ax2.annotate(f"n = {a}:  {a} // {b} = {a // b},  {a} % {b} = {a % b}\n{a} = {b} × ({a // b}) + {a % b}",
                 xy=(a, a // b),
                 xytext=(a + 1.4 if a < 0 else a - 1.4, a // b + (0.3 if a < 0 else -0.3)), fontsize=11,
                 ha="left" if a < 0 else "right", va="baseline" if a < 0 else "top",
                 bbox=dict(boxstyle="round", facecolor="white", edgecolor=GREY),
                 arrowprops=dict(arrowstyle="->", color="black"))
    ax2.axhline(0, color="black", lw=0.8)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_xticks(ns)
    ax2.set_yticks(range(min(n // b for n in ns), max(max(n // b for n in ns), b - 1) + 1))
    ax2.grid(alpha=0.3)
    ax2.set_xlabel("dividend n", fontsize=12)
    ax2.set_ylabel("result", fontsize=12)
    ax2.legend(loc="upper left", fontsize=10)
    ax2.set_title(f"Dividing every n by {b}: the quotient steps up by one every {b} steps, "
                  f"the remainder repeats 0..{b - 1} with no break at zero", fontsize=12)
    fig.tight_layout()
    return fig


def fig_net_change_vs_total(start=10, changes=(-4, 7, -2)):
    """The worked example: a reading after each change, the net change and the total distance moved."""
    plt = _plt()
    readings = [start]
    for c in changes:
        readings.append(readings[-1] + c)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    steps = list(range(len(readings)))
    ax.plot(steps, readings, "o", color="black", markersize=9, zorder=5)
    for i, c in enumerate(changes):
        colour = BLUE if c > 0 else RED if c < 0 else GREY
        if c != 0:
            ax.annotate("", xy=(i + 1, readings[i + 1]), xytext=(i + 1, readings[i]),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=2.4, mutation_scale=18))
        ax.plot([i, i + 1], [readings[i], readings[i]], color=GREY, lw=1)
        if c == 0:
            ax.text(i + 0.5, readings[i] + 0.5, "0\n(no change)",
                    ha="center", va="bottom", fontsize=11, color=colour)
        else:
            ax.text(i + 1.07, (readings[i] + readings[i + 1]) / 2,
                    f"{c:+d}\n({'up' if c > 0 else 'down'} {abs(c)})",
                    va="center", fontsize=11, color=colour)
    for i, r in enumerate(readings):
        ax.text(i - 0.08, r + 0.45, str(r), ha="right", va="center", fontsize=12, fontweight="bold")
    net = sum(changes)
    total = sum(abs(c) for c in changes)
    ax.axhline(start, color=GREEN, lw=1.2, ls="--")
    ax.text(len(changes) + 0.42, start, f"reference {start}", va="center", ha="left", fontsize=10, color=GREEN,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    signed = " ".join(f"{'+' if c >= 0 else '-'} {abs(c)}" for c in changes).lstrip("+ ")
    sizes = " + ".join(str(abs(c)) for c in changes)
    net_label = f"{net:+d}" if net else "0"
    ax.text(0.02, 0.97,
            f"net change = {signed} = {net_label}   (signs kept)\n"
            f"total distance = {sizes} = {total}   (signs dropped)\n"
            f"final reading = {start} + ({net}) = {readings[-1]}",
            transform=ax.transAxes, va="top", ha="left", fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor=GREY))
    ax.set_xticks(steps)
    ax.set_xticklabels(["start"] + [f"after change {i + 1}" for i in range(len(changes))])
    ax.set_xlim(-0.5, len(changes) + 1.1)
    span = max(readings) - min(readings)
    ax.set_ylim(min(readings) - 2, max(readings) + max(4.5, 0.35 * span))
    ax.set_xlabel("time order", fontsize=12)
    ax.set_ylabel("sensor reading (units)", fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_title("Net change keeps the signs; total distance moved drops them", fontsize=13)
    fig.tight_layout()
    return fig


FIGURES = {
    "003_number_line_order.png": fig_number_line_order,
    "003_addition_as_movement.png": fig_addition_as_movement,
    "003_subtraction_as_adding_inverse.png": fig_subtraction_as_adding_the_inverse,
    "003_sign_table.png": fig_sign_table,
    "003_absolute_value.png": fig_absolute_value,
    "003_expression_trees.png": fig_expression_trees,
    "003_floor_division.png": fig_floor_division,
    "003_net_change_vs_total.png": fig_net_change_vs_total,
}


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 003 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    plt = _plt()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, draw in FIGURES.items():
        fig = draw()
        path = outdir / name
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "prereq" / "figures"
    for p in make(target):
        print(p.name)
