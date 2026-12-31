"""f021.py -- figures for prereq lesson 021 (vectors, coordinates and shapes).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set, and every
arrow also differs by line style and carries a text label, so no information is carried by colour alone.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"


def _arrow(ax, tail, tip, color, style="-", width=2.6):
    """One arrow from the point tail to the point tip."""
    ax.annotate("", xy=tip, xytext=tail,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=18))


def _plane(ax, xlim, ylim, title, xlabel="first component (x)", ylabel="second component (y)"):
    """A square-scaled coordinate plane with a grid and the two axes drawn."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks(range(int(xlim[0]), int(xlim[1]) + 1))
    ax.set_yticks(range(int(ylim[0]), int(ylim[1]) + 1))
    ax.grid(True, color="#dddddd", linewidth=0.8)
    ax.axhline(0, color=BLACK, linewidth=1.0)
    ax.axvline(0, color=BLACK, linewidth=1.0)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)


def _label(ax, xy, text, color=BLACK, size=11, ha="center", va="center"):
    ax.text(xy[0], xy[1], text, color=color, fontsize=size, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))


def fig_components(plt, path):
    """Order matters: (3, 2) and (2, 3) are different arrows; the slots of a 3-component vector."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
    _plane(a, (-1, 5), (-1, 5), "Same numbers, different order: two different vectors")
    _arrow(a, (0, 0), (3, 2), BLUE)
    _arrow(a, (0, 0), (2, 3), ORANGE, style="--")
    a.plot([3, 3], [0, 2], color=BLUE, linestyle=":", linewidth=1.6)
    a.plot([0, 3], [0, 0], color=BLUE, linewidth=4, alpha=0.35)
    a.plot([2, 2], [0, 3], color=ORANGE, linestyle=":", linewidth=1.6)
    _label(a, (3.75, 2.05), "v = (3, 2)", BLUE)
    _label(a, (2.0, 3.45), "w = (2, 3)", ORANGE)
    _label(a, (1.5, -0.45), "3 along x", BLUE, 10)
    _label(a, (3.62, 1.0), "2 along y", BLUE, 10)

    b.set_xlim(0, 7)
    b.set_ylim(0, 5)
    b.axis("off")
    b.set_title("v = (2, −1, 3): three slots, each with a position", fontsize=12)
    values = ["2", "−1", "3"]
    for k, value in enumerate(values):
        x = 1.0 + 1.7 * k
        b.add_patch(plt.Rectangle((x, 2.0), 1.5, 1.2, facecolor="#e8f1f8", edgecolor=BLACK, linewidth=1.5))
        b.text(x + 0.75, 2.6, value, fontsize=20, ha="center", va="center")
        b.text(x + 0.75, 3.55, f"math: v{'₁₂₃'[k]}", fontsize=12, ha="center", color=BLUE)
        b.text(x + 0.75, 1.55, f"v[{k}]", fontsize=12, ha="center", color=ORANGE, family="monospace")
    b.text(3.5, 4.35, "mathematics counts positions 1, 2, 3", fontsize=11, ha="center", color=BLUE)
    b.text(3.5, 0.85, "Python writes v[0], v[1], v[2]: positions 0, 1, 2", fontsize=11, ha="center", color=ORANGE)
    b.text(3.5, 0.3, "d = 3 components, so v is in ℝ³", fontsize=11, ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_displacement(plt, path):
    """One displacement (4, -2) drawn from two different starting points."""
    fig, ax = plt.subplots(figsize=(8.2, 7.4))
    _plane(ax, (-4, 7), (-1, 9), "A displacement is a change: Q − P = (4, −2) from any start")
    P, Q, R, S = (1, 4), (5, 2), (-3, 7), (1, 5)
    _arrow(ax, P, Q, BLUE)
    _arrow(ax, R, S, ORANGE, style="--")
    for point, name, dx, dy in ((P, "P = (1, 4)", -0.2, 0.45), (Q, "Q = (5, 2)", 0.3, -0.5),
                                (R, "R = (−3, 7)", 0.3, 0.5), (S, "R + (Q − P) = (1, 5)", 1.9, 0.45)):
        ax.plot(*point, "o", color=BLACK, markersize=7)
        _label(ax, (point[0] + dx, point[1] + dy), name)
    ax.plot([1, 5], [4, 4], color=BLUE, linestyle=":", linewidth=1.6)
    ax.plot([5, 5], [4, 2], color=BLUE, linestyle=":", linewidth=1.6)
    _label(ax, (3, 4.4), "+4 in x", BLUE, 10)
    _label(ax, (5.85, 3.0), "−2 in y", BLUE, 10)
    ax.plot([-3, 1], [7, 7], color=ORANGE, linestyle=":", linewidth=1.6)
    ax.plot([1, 1], [7, 5], color=ORANGE, linestyle=":", linewidth=1.6)
    _label(ax, (-1, 7.4), "+4 in x", ORANGE, 10)
    _label(ax, (1.85, 6.1), "−2 in y", ORANGE, 10)
    _label(ax, (2.6, 0.5), "solid arrow and dashed arrow: same components, different start", BLACK, 10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_addition(plt, path):
    """Tip-to-tail addition in both orders (a parallelogram), and the lesson's collinear example."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5.6))
    _plane(a, (-1, 5), (-1, 4), "u + v and v + u end at the same point (4, 3)")
    u, v = (3, 1), (1, 2)
    _arrow(a, (0, 0), u, BLUE)
    _arrow(a, u, (4, 3), ORANGE, style="--")
    _arrow(a, (0, 0), v, ORANGE, style="--", width=1.6)
    _arrow(a, v, (4, 3), BLUE, width=1.6)
    _arrow(a, (0, 0), (4, 3), GREEN, style="-.", width=3.0)
    _label(a, (1.7, 0.2), "u = (3, 1)", BLUE)
    _label(a, (4.25, 1.9), "then v = (1, 2)", ORANGE, 10)
    _label(a, (0.05, 1.45), "v", ORANGE)
    _label(a, (2.3, 2.85), "then u", BLUE, 10)
    _label(a, (2.6, 1.55), "u + v = (4, 3)", GREEN)
    a.plot(4, 3, "o", color=BLACK, markersize=7)

    _plane(b, (-5, 3), (-2, 3), "The lesson's moves: (2, −1) then (−4, 2) gives (−2, 1)")
    _arrow(b, (0, 0.06), (2, -0.94), BLUE)
    _arrow(b, (2, -1.06), (-2, 0.94), ORANGE, style="--")
    _arrow(b, (0, 0), (-2, 1), GREEN, style="-.", width=3.0)
    _label(b, (1.4, -1.25), "first move (2, −1)", BLUE, 10)
    _label(b, (-0.2, 1.05), "second move (−4, 2)", ORANGE, 10)
    _label(b, (-2.6, 0.45), "total (−2, 1)", GREEN, 10)
    b.plot(-2, 1, "o", color=BLACK, markersize=7)
    _label(b, (-1, -1.6), "the second move points exactly backwards along the first,\nso all three arrows lie on one line",
           BLACK, 9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_scaling(plt, path):
    """One vector and four scalar multiples of it, drawn on separate rows so they do not overlap."""
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    v = (2, 1)
    rows = [(2.0, "2v = (4, 2): twice as long, same direction", BLUE, "-"),
            (1.0, "1v = v = (2, 1)", BLACK, "-"),
            (0.5, "0.5v = (1, 0.5): half as long", GREEN, "-."),
            (0.0, "0v = (0, 0): no arrow left, only a point", GREY, ":"),
            (-1.0, "−1v = (−2, −1): same length, reversed", ORANGE, "--")]
    ax.set_xlim(-3, 10.5)
    ax.set_ylim(-1.2, 11.2)
    ax.set_aspect("equal")
    ax.grid(True, color="#dddddd", linewidth=0.8)
    ax.set_xticks(range(-3, 6))
    ax.set_yticks([])
    ax.set_xlabel("first component (x); each row has its own baseline, drawn as a thin line", fontsize=11)
    ax.set_title("A scalar multiplies every component: length scales by |a|, a < 0 reverses", fontsize=12)
    for i, (a, text, color, style) in enumerate(rows):
        base = 9.0 - 2.2 * i
        ax.axhline(base, color="#bbbbbb", linewidth=0.8)
        ax.plot(0, base, "o", color=BLACK, markersize=5)
        if a != 0:
            _arrow(ax, (0, base), (a * v[0], base + a * v[1]), color, style)
        ax.text(5.0, base + 0.35, text, fontsize=10.5, color=color, va="center")
    ax.axvline(0, color=BLACK, linewidth=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_segment(plt, path):
    """Points R(t) = (1 - t) P + t Q for several t: inside the segment and beyond it."""
    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    _plane(ax, (-4, 10), (-1, 7), "R(t) = (1 − t)P + tQ: on the segment only when 0 ≤ t ≤ 1")
    P, Q = (1, 4), (5, 2)
    ax.plot([-3, 9], [6, 0], color=GREY, linestyle=":", linewidth=1.6, label="the whole line (every real t)")
    ax.plot([1, 5], [4, 2], color=BLUE, linewidth=4, label="the segment (0 ≤ t ≤ 1)")
    marks = [(-1, "t = −1\n(−3, 6)", "s", ORANGE, (0.0, 0.75)), (0, "t = 0\nP = (1, 4)", "o", BLUE, (0.0, 0.75)),
             (0.25, "t = 1/4\n(2, 7/2)", "D", GREEN, (0.0, -0.8)), (0.5, "t = 1/2\n(3, 3)", "o", BLUE, (0.0, 0.75)),
             (1, "t = 1\nQ = (5, 2)", "o", BLUE, (0.0, 0.75)), (2, "t = 2\n(9, 0)", "s", ORANGE, (0.0, 0.75))]
    for t, text, marker, color, (dx, dy) in marks:
        x = (1 - t) * P[0] + t * Q[0]
        y = (1 - t) * P[1] + t * Q[1]
        ax.plot(x, y, marker, color=color, markersize=9, markeredgecolor=BLACK)
        _label(ax, (x + dx, y + dy), text, color, 10)
    ax.legend(loc="lower left", fontsize=10)
    _label(ax, (5.5, 5.8), "squares: t outside [0, 1], beyond an endpoint", ORANGE, 10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_shapes(plt, path):
    """Grids for the shapes (3,), (3, 1), (1, 3) and (4, 3)."""
    fig, ax = plt.subplots(figsize=(12.0, 5.6))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("The same three numbers in three shapes, and a table of four examples", fontsize=12)

    def grid(x0, y0, rows, face):
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                ax.add_patch(plt.Rectangle((x0 + 1.2 * j, y0 - 1.2 * i), 1.2, 1.2, facecolor=face,
                                           edgecolor=BLACK, linewidth=1.3))
                ax.text(x0 + 1.2 * j + 0.6, y0 - 1.2 * i + 0.6, value, fontsize=12, ha="center", va="center")

    grid(0.4, 5.2, [["2", "−1", "3"]], "#e8f1f8")
    ax.text(2.2, 7.0, "shape (3,)", fontsize=12, ha="center", family="monospace")
    ax.text(2.2, 4.6, "one axis:\n3 entries, no rows\nor columns yet", fontsize=10, ha="center", va="top")

    grid(5.6, 6.4, [["2"], ["−1"], ["3"]], "#fdebd9")
    ax.text(6.2, 8.1, "shape (3, 1)", fontsize=12, ha="center", family="monospace")
    ax.text(6.2, 3.6, "column:\n3 rows, 1 column", fontsize=10, ha="center", va="top")

    grid(8.2, 5.2, [["2", "−1", "3"]], "#e3f4ee")
    ax.text(10.0, 7.0, "shape (1, 3)", fontsize=12, ha="center", family="monospace")
    ax.text(10.0, 4.6, "row:\n1 row, 3 columns", fontsize=10, ha="center", va="top")

    table = [["1.8", "12", "0"], ["1.6", "9", "1"], ["1.7", "15", "0"], ["1.9", "11", "1"]]
    grid(14.6, 6.2, table, "#f6e6ef")
    ax.text(16.4, 8.3, "shape (4, 3)", fontsize=12, ha="center", family="monospace")
    for i in range(4):
        ax.text(14.3, 6.8 - 1.2 * i, f"example {i}", fontsize=10, ha="right", va="center")
    for j in range(3):
        ax.text(15.2 + 1.2 * j, 7.65, f"f{j}", fontsize=10, ha="center", va="center")
    ax.text(16.4, 2.2, "4 rows (examples) by 3 columns (features)\nrow index first, column index second",
            fontsize=10, ha="center", va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = {
    "021_components.png": fig_components,
    "021_displacement.png": fig_displacement,
    "021_addition.png": fig_addition,
    "021_scaling.png": fig_scaling,
    "021_segment.png": fig_segment,
    "021_shapes.png": fig_shapes,
}


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 021 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for name, draw in FIGURES.items():
        path = outdir / name
        draw(plt, path)
        made.append(path)
    return made


if __name__ == "__main__":
    import sys
    for p in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")):
        print(p.name)
