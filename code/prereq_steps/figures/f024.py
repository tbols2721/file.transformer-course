"""f024.py -- figures for prereq lesson 024 (elimination, linear systems and inverses).

make(outdir) draws every figure of the lesson into outdir and returns the paths. Each fig_* function
returns one Matplotlib figure and takes its data as arguments, so the companion notebook can call it with
other numbers. Importing this file does nothing.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#555555"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _num(v) -> str:
    """Write a number for a cell: whole numbers without a point, fractions as a/b, a true minus sign."""
    f = Fraction(v).limit_denominator(10**6)
    text = str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
    return text.replace("-", "−")


def draw_augmented(ax, M, x0=0.0, y0=0.0, n_left=None, outlined=(), shaded=(), title=None, fontsize=12,
                   row_names=True):
    """Draw the augmented matrix M as a grid, top-left corner at (x0, y0), y growing downward.

    n_left: number of coefficient columns (a heavy bar is drawn after them). outlined: (i, j) cells to
    outline (pivots). shaded: (i, j) cells to shade (entries an operation has just made zero).
    """
    from matplotlib.patches import Rectangle
    m, n = len(M), len(M[0])
    n_left = n - 1 if n_left is None else n_left
    for i in range(m):
        for j in range(n):
            face, hatch = "white", None
            if (i, j) in shaded:
                face, hatch = "#cfe5f5", "//"
            if j >= n_left:
                face = "#f3f3f3" if (i, j) not in shaded else face
            ax.add_patch(Rectangle((x0 + j, y0 + i), 1, 1, facecolor=face, edgecolor="#999999", hatch=hatch,
                                   linewidth=0.9))
            ax.text(x0 + j + 0.5, y0 + i + 0.5, _num(M[i][j]), ha="center", va="center", fontsize=fontsize,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85))
    for (i, j) in outlined:
        ax.add_patch(Rectangle((x0 + j + 0.06, y0 + i + 0.06), 0.88, 0.88, fill=False, edgecolor=RED, linewidth=3))
    ax.add_patch(Rectangle((x0, y0), n, m, fill=False, edgecolor="black", linewidth=1.6))
    ax.plot([x0 + n_left, x0 + n_left], [y0, y0 + m], color="black", linewidth=3)
    if row_names:
        for i in range(m):
            ax.text(x0 - 0.15, y0 + i + 0.5, f"R{chr(0x2081 + i)}", ha="right", va="center", fontsize=fontsize - 2)
    if title:
        ax.text(x0 + n / 2, y0 - 0.35, title, ha="center", va="center", fontsize=fontsize - 1)


def _grid_axes(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(ylim[1], ylim[0])
    ax.set_aspect("equal")
    ax.axis("off")


def _line(ax, a, b, c, lim, **style):
    """Plot the line a*x + b*y = c inside the square window lim = (lo, hi)."""
    lo, hi = lim
    if b != 0:
        xs = [lo, hi]
        ys = [(c - a * x) / b for x in xs]
    else:
        xs = [c / a, c / a]
        ys = [lo, hi]
    ax.plot(xs, ys, **style)


def _equation(a, b, c) -> str:
    def term(coef, name, first):
        if coef == 0:
            return ""
        sign = "−" if coef < 0 else ("" if first else "+")
        size = abs(Fraction(coef))
        body = name if size == 1 else f"{_num(size)}{name}"
        return f"{sign}{body}" if first else f" {sign} {body}"
    left = term(a, "x", True)
    left += term(b, "y", left == "")
    return f"{left.strip()} = {_num(c)}"


def fig_row_picture(states=None, solution=(2, 1)):
    """One panel for each state of a 2-by-2 system during elimination: two lines and their crossing point."""
    plt = _plt()
    if states is None:
        states = (
            ("start", ((1, 2, 4), (3, 1, 7))),
            ("after R₂ ← R₂ − 3R₁", ((1, 2, 4), (0, -5, -5))),
            ("after R₂ ← (−1/5)R₂", ((1, 2, 4), (0, 1, 1))),
            ("after R₁ ← R₁ − 2R₂", ((1, 0, 2), (0, 1, 1))),
        )
    fig, axes = plt.subplots(1, len(states), figsize=(4.1 * len(states), 4.9))
    lim = (-1.0, 5.0)
    for ax, (label, rows) in zip(axes, states):
        (a1, b1, c1), (a2, b2, c2) = rows
        _line(ax, a1, b1, c1, lim, color=BLUE, linewidth=2.4, linestyle="-", label="row 1:  " + _equation(a1, b1, c1))
        _line(ax, a2, b2, c2, lim, color=RED, linewidth=2.4, linestyle="--", label="row 2:  " + _equation(a2, b2, c2))
        ax.plot([solution[0]], [solution[1]], marker="*", color="black", markersize=16, linestyle="none",
                label=f"crossing point ({_num(solution[0])}, {_num(solution[1])})")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.grid(True, color="#e6e6e6")
        ax.axhline(0, color="#bbbbbb", linewidth=0.8)
        ax.axvline(0, color="#bbbbbb", linewidth=0.8)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(label, fontsize=11)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
    fig.suptitle("Row operations change the lines; the crossing point (the solution) never moves", fontsize=13)
    fig.tight_layout()
    return fig


def fig_elimination_steps():
    """The lesson's 3-by-3 system as four augmented matrices, one after each stage of elimination."""
    plt = _plt()
    states = (
        ("start", [[1, 1, 1, 6], [2, 3, 1, 11], [1, -1, 2, 5]], ((0, 0),), ()),
        ("R₂ ← R₂ − 2R₁", [[1, 1, 1, 6], [0, 1, -1, -1], [1, -1, 2, 5]], ((0, 0),), ((1, 0),)),
        ("R₃ ← R₃ − R₁", [[1, 1, 1, 6], [0, 1, -1, -1], [0, -2, 1, -1]], ((0, 0), (1, 1)), ((2, 0),)),
        ("R₃ ← R₃ + 2R₂", [[1, 1, 1, 6], [0, 1, -1, -1], [0, 0, -1, -3]], ((0, 0), (1, 1), (2, 2)), ((2, 1),)),
    )
    fig, ax = plt.subplots(figsize=(15, 4.6))
    x = 0.0
    for k, (label, M, outlined, shaded) in enumerate(states):
        draw_augmented(ax, M, x, 0.0, outlined=outlined, shaded=shaded, title=label)
        if k < len(states) - 1:
            ax.annotate("", xy=(x + 5.45, 1.5), xytext=(x + 4.25, 1.5),
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6, mutation_scale=16))
        x += 6.2
    ax.text(x / 2 - 0.6, 3.75, "Heavy outline: a pivot.  Striped cell: the entry the operation written above the grid "
            "has turned into 0.  Grey column after the bar: the right-hand sides.", ha="center", fontsize=11)
    ax.text(x / 2 - 0.6, 4.45, "Last grid, read upward:  −z = −3 so z = 3;   y − z = −1 so y = 2;   "
            "x + y + z = 6 so x = 1.", ha="center", fontsize=11)
    _grid_axes(ax, (-0.9, x - 0.9), (-0.9, 4.9))
    ax.set_title("Elimination, one row operation at a time: zeros appear below each pivot, column by column",
                 fontsize=13)
    fig.tight_layout()
    return fig


def fig_echelon():
    """Three coefficient grids: echelon form, reduced echelon form, and a matrix that is not in echelon form."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(14, 4.9))
    E = [[2, 1, 0, 3], [0, 0, 5, 1], [0, 0, 0, 4], [0, 0, 0, 0]]
    R = [[1, 3, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
    N = [[1, 2, 0, 1], [0, 0, 0, 0], [0, 3, 1, 2], [0, 0, 4, 1]]
    draw_augmented(ax, E, 0, 0, n_left=4, outlined=((0, 0), (1, 2), (2, 3)), title="row echelon form")
    ax.plot([0, 0, 2, 2, 3, 3, 4], [0, 1, 1, 2, 2, 3, 3], color=GREEN, linewidth=3.5, linestyle="--")
    draw_augmented(ax, R, 6, 0, n_left=4, outlined=((0, 0), (1, 2), (2, 3)), title="reduced row echelon form")
    ax.plot([6, 6, 8, 8, 9, 9, 10], [0, 1, 1, 2, 2, 3, 3], color=GREEN, linewidth=3.5, linestyle="--")
    draw_augmented(ax, N, 12, 0, n_left=4, outlined=((0, 0), (2, 1), (3, 2)), title="not in echelon form")
    notes = (
        (2, "pivots 2, 5, 4 step down and to the right;\nonly zeros under the dashed staircase;\nthe zero row is last"),
        (8, "the same staircase, and also:\nevery pivot is 1 and is the only\nnonzero entry in its column"),
        (14, "a zero row sits above nonzero rows:\nswap rows 2 and 4, then rows 2 and 3,\nto form the staircase"),
    )
    for xc, text in notes:
        ax.text(xc, 4.9, text, ha="center", va="center", fontsize=10.5)
    _grid_axes(ax, (-0.9, 16.4), (-0.9, 5.7))
    ax.set_title("Echelon form is a staircase of pivots (outlined) with zeros below it", fontsize=13)
    fig.tight_layout()
    return fig


def fig_three_outcomes(systems=None):
    """Three 2-by-2 systems: one crossing point, no common point, a whole line of common points."""
    plt = _plt()
    if systems is None:
        systems = (
            ("exactly one solution", ((1, 1, 2), (1, -1, 0)), "the lines cross once, at (1, 1)"),
            ("no solution", ((1, 1, 2), (2, 2, 5)), "parallel lines: no common point\nelimination gives [0 0 | 1]"),
            ("infinitely many solutions", ((1, 1, 2), (2, 2, 4)), "the same line twice: every point\n(t, 2 − t) works; elimination gives [0 0 | 0]"),
        )
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    lim = (-1.0, 4.0)
    for ax, (title, rows, note) in zip(axes, systems):
        (a1, b1, c1), (a2, b2, c2) = rows
        _line(ax, a1, b1, c1, lim, color=BLUE, linewidth=5, linestyle="-", alpha=0.55, label="row 1:  " + _equation(a1, b1, c1))
        _line(ax, a2, b2, c2, lim, color=RED, linewidth=2.2, linestyle="--", label="row 2:  " + _equation(a2, b2, c2))
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.grid(True, color="#e6e6e6")
        ax.axhline(0, color="#bbbbbb", linewidth=0.8)
        ax.axvline(0, color="#bbbbbb", linewidth=0.8)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(title, fontsize=12)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
        ax.text(-0.8, -0.75, note, fontsize=9.5, va="bottom", ha="left",
                bbox=dict(facecolor="white", edgecolor="#bbbbbb", pad=3))
    axes[0].plot([1], [1], marker="*", color="black", markersize=16)
    fig.suptitle("Two equations in two unknowns: the three possible outcomes", fontsize=13)
    fig.tight_layout()
    return fig


def _apply(M, p):
    return (M[0][0] * p[0] + M[0][1] * p[1], M[1][0] * p[0] + M[1][1] * p[1])


def fig_invertible_vs_singular(A=((2, 1), (-1, 1)), S=((1, 2), (2, 4)), v=(-2, 1)):
    """A grid of input points, its image under an invertible matrix, and its image under a singular matrix."""
    plt = _plt()
    from matplotlib.patches import Polygon
    pts = [(i, j) for i in range(-2, 3) for j in range(-2, 3)]
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.3))

    def panel(ax, M, title):
        image = [_apply(M, p) for p in pts] if M else pts
        sq = [_apply(M, p) for p in square] if M else square
        ax.scatter([p[0] for p in image], [p[1] for p in image], s=26, facecolors="none", edgecolors=GREY)
        ax.add_patch(Polygon(sq, closed=True, facecolor="#cfe5f5", edgecolor=BLUE, linewidth=2, hatch="..", alpha=0.8))
        tip = _apply(M, v) if M else v
        if tip != (0, 0):
            ax.annotate("", xy=tip, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.6, mutation_scale=16))
            ax.plot([0], [0], marker="+", color="black", markersize=13, mew=1.5)
        else:
            ax.plot([0], [0], marker="X", color=RED, markersize=14)
        xs = [p[0] for p in image] + [0]
        ys = [p[1] for p in image] + [0]
        pad = 0.12 * max(max(xs) - min(xs), max(ys) - min(ys), 1)
        lo, hi = min(xs + ys) - pad, max(xs + ys) + pad
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.grid(True, color="#e6e6e6")
        ax.axhline(0, color="#bbbbbb", linewidth=0.8)
        ax.axvline(0, color="#bbbbbb", linewidth=0.8)
        ax.set_xlabel("first coordinate")
        ax.set_ylabel("second coordinate")
        ax.set_title(title, fontsize=10.5)

    def name(M):
        return f"[[{_num(M[0][0])}, {_num(M[0][1])}], [{_num(M[1][0])}, {_num(M[1][1])}]]"

    panel(axes[0], None, f"inputs: 25 grid points, the unit square (dotted fill)\nand the arrow v = ({_num(v[0])}, {_num(v[1])})")
    panel(axes[1], A, f"after the invertible A = {name(A)}\n25 different outputs: each can be traced back to one input")
    panel(axes[2], S, f"after the singular A = {name(S)}\nall outputs on one line; v is sent to 0 (the X at the origin)")
    fig.suptitle("An invertible matrix keeps different inputs apart; a singular matrix collapses them, so it cannot be reversed",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def fig_sensitivity(d2=0.001, radius=0.001, n=40):
    """Right-hand sides on a small circle around b, and the solutions of diag(1, d2) x = b they produce."""
    import math
    plt = _plt()
    angles = [2 * math.pi * k / n for k in range(n)]
    db = [(radius * math.cos(t), radius * math.sin(t)) for t in angles]
    dx = [(p[0] / 1.0, p[1] / d2) for p in db]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    lim = 1.25 * max(abs(q[1]) for q in dx)
    for ax, pts, title, labels in (
        (axes[0], db, f"changes made to the right-hand side b\n(a circle of radius {radius:g})",
         ("change in b₁", "change in b₂")),
        (axes[1], dx, f"resulting changes in the solution x\n(second coordinate divided by {d2:g})",
         ("change in x₁", "change in x₂")),
    ):
        ax.plot([p[0] for p in pts] + [pts[0][0]], [p[1] for p in pts] + [pts[0][1]], color=BLUE, linewidth=1.5,
                marker="o", markersize=4)
        ax.plot([0], [0], marker="+", color="black", markersize=14, mew=1.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.grid(True, color="#e6e6e6")
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.set_title(title, fontsize=11)
    axes[0].annotate(f"the whole circle is this dot:\nradius {radius:g} on axes that run to {lim:.2f}",
                     xy=(0, 0), xytext=(0.25 * lim, 0.55 * lim), fontsize=10,
                     arrowprops=dict(arrowstyle="->", color=GREY))
    axes[1].annotate(f"top of the curve: {max(q[1] for q in dx):.3g}\n= {radius:g} / {d2:g}",
                     xy=(0, max(q[1] for q in dx)), xytext=(0.25 * lim, 0.55 * lim), fontsize=10,
                     arrowprops=dict(arrowstyle="->", color=GREY))
    fig.suptitle(f"Sensitivity of diag(1, {d2:g}) x = b: both panels use the same scale; a change of {radius:g} in b "
                 f"becomes a change of up to {radius / d2:g} in x", fontsize=12)
    fig.tight_layout()
    return fig


FIGURES = (
    ("024_row_picture.png", fig_row_picture),
    ("024_elimination_steps.png", fig_elimination_steps),
    ("024_echelon_staircase.png", fig_echelon),
    ("024_three_outcomes.png", fig_three_outcomes),
    ("024_invertible_vs_singular.png", fig_invertible_vs_singular),
    ("024_sensitivity.png", fig_sensitivity),
)


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 024 into outdir and return the paths."""
    plt = _plt()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, draw in FIGURES:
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
