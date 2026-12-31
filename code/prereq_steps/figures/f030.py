"""f030.py -- figures for prereq lesson 030 (tensors, shapes, broadcasting and contractions).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every highlighted
cell also carries a hatch pattern or a text label, so no information is carried by colour alone.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"
PALE_BLUE, PALE_ORANGE, PALE_GREEN, PALE_GREY = "#dbeaf5", "#fbe3d3", "#d8f0e6", "#eeeeee"


def _grid(ax, x0, y0, values, cell=1.0, face=None, hatch=None, size=11, edge=BLACK, alpha=1.0, lw=1.3,
          text_color=BLACK, style="-", zorder=1.0):
    """Draw a table of cells with its top-left corner at (x0, y0). values is a list of rows of strings.

    face and hatch may be one value or a function (row, column) -> value."""
    import matplotlib.patches as mp
    for r, row in enumerate(values):
        for c, value in enumerate(row):
            f = face(r, c) if callable(face) else (face or "white")
            h = hatch(r, c) if callable(hatch) else hatch
            ax.add_patch(mp.Rectangle((x0 + c * cell, y0 - (r + 1) * cell), cell, cell, facecolor=f,
                                      edgecolor=edge, linewidth=lw, hatch=h, alpha=alpha, linestyle=style,
                                      zorder=zorder))
            ax.text(x0 + (c + 0.5) * cell, y0 - (r + 0.5) * cell, str(value), ha="center", va="center",
                    fontsize=size, color=text_color, alpha=max(alpha, 0.55), zorder=zorder + 0.5,
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.92) if h else None)


def _text(ax, x, y, s, size=11, color=BLACK, ha="center", va="center", weight="normal", family=None):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, family=family)


def _arrow(ax, tail, tip, color=BLACK, width=1.8, style="-"):
    ax.annotate("", xy=tip, xytext=tail,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=15))


def _blank(ax, xlim, ylim, title=None):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=12)


def fig_stacked_grids(plt, path, shape=(2, 3, 4)):
    """Scalar, vector, matrix, and a three-axis array drawn as stacked grids."""
    n0, n1, n2 = shape
    fig, ax = plt.subplots(figsize=(13.0, 6.2))
    _blank(ax, (-0.5, 21.5), (-0.4, 8.8), "Zero, one, two and three axes: the shape lists the length of each axis in order")

    _grid(ax, 0.2, 5.5, [["7"]], face=PALE_GREY)
    _text(ax, 0.7, 6.4, "scalar", 11, weight="bold")
    _text(ax, 0.7, 3.9, "shape ()\n0 axes\n1 entry", 10)

    _grid(ax, 2.6, 5.5, [["2", "−1", "3"]], face=PALE_GREY)
    _text(ax, 4.1, 6.4, "vector", 11, weight="bold")
    _text(ax, 4.1, 3.9, "shape (3,)\n1 axis\n3 entries", 10)
    _arrow(ax, (2.6, 5.75), (5.6, 5.75), BLUE)
    _text(ax, 4.1, 5.98, "axis 0", 9, BLUE)

    _grid(ax, 7.0, 5.5, [["1", "2", "3"], ["4", "5", "6"]], face=PALE_GREY)
    _text(ax, 8.5, 6.6, "matrix", 11, weight="bold")
    _text(ax, 8.5, 2.6, "shape (2, 3)\n2 axes\n6 entries", 10)
    _arrow(ax, (6.75, 5.5), (6.75, 3.5), ORANGE)
    _text(ax, 6.4, 4.5, "axis 0", 9, ORANGE, ha="right")
    _arrow(ax, (7.0, 5.75), (10.0, 5.75), BLUE)
    _text(ax, 8.5, 5.98, "axis 1", 9, BLUE)

    # the three-axis array: grid i = n0-1 drawn first (behind), grid 0 last (in front)
    base_x, base_y, dx, dy = 12.6, 4.6, 2.0, 1.0
    for i in reversed(range(n0)):
        values = [[str(100 * i + 10 * j + k) for k in range(n2)] for j in range(n1)]
        x0, y0 = base_x + i * dx, base_y + i * dy
        _grid(ax, x0, y0, values, face=PALE_BLUE if i == 0 else PALE_ORANGE, size=10, zorder=10.0 - 2 * i)
        _text(ax, x0 + n2 + 0.15, y0 - 0.45 if i else y0 - n1 + 0.4, f"i = {i}", 10,
              BLUE if i == 0 else ORANGE, ha="left", weight="bold")
    _text(ax, base_x + n2 / 2 + 1.2, 8.2, f"three axes: shape ({n0}, {n1}, {n2}), {n0 * n1 * n2} entries", 11, weight="bold")
    _arrow(ax, (base_x - 0.25, base_y), (base_x - 0.25, base_y - n1), ORANGE)
    _text(ax, base_x - 0.4, base_y - n1 / 2, f"axis 1\n(row j,\nlength {n1})", 9, ORANGE, ha="right")
    _arrow(ax, (base_x, base_y - n1 - 0.25), (base_x + n2, base_y - n1 - 0.25), BLUE)
    _text(ax, base_x + n2 / 2, base_y - n1 - 0.6, f"axis 2 (column k, length {n2})", 9, BLUE)
    _arrow(ax, (base_x + n2 + 0.9, base_y - n1 - 0.1), (base_x + n2 + 0.9 + dx * 0.9, base_y - n1 - 0.1 + dy * 0.9), GREEN)
    _text(ax, base_x + n2 + 2.9, base_y - n1 - 0.45, f"axis 0\n(which grid i,\nlength {n0})", 9, GREEN, ha="left")
    _text(ax, 5.2, 0.6, "Each entry of the three-axis array is written as 100·i + 10·j + k,\n"
                         "so the entry 123 sits at index (i, j, k) = (1, 2, 3).", 10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_reduction(plt, path):
    """Summing a (2, 3) array over each axis: the named axis disappears."""
    fig, ax = plt.subplots(figsize=(11.6, 5.6))
    _blank(ax, (-2.2, 14.5), (-4.6, 3.4), "A reduction removes the axis it sums over")
    X = [[1, 2, 3], [4, 5, 6]]
    _grid(ax, 0, 2, [[str(v) for v in row] for row in X], face=PALE_GREY, size=13)
    _text(ax, 1.5, 2.9, "X, shape (B, D) = (2, 3)", 11, weight="bold")
    _text(ax, -0.25, 1.5, "example 0", 9.5, ha="right")
    _text(ax, -0.25, 0.5, "example 1", 9.5, ha="right")
    for c in range(3):
        _text(ax, c + 0.5, 2.25, f"feature {c}", 8.5)
    # sum over axis 1
    for r in range(2):
        _arrow(ax, (3.15, 1.5 - r), (5.3, 1.5 - r), BLUE)
    _grid(ax, 5.5, 2, [["6"], ["15"]], face=PALE_BLUE, hatch="//", size=13)
    _text(ax, 4.2, 2.45, "sum over axis 1\n(features)", 9.5, BLUE)
    _text(ax, 8.9, 1.0, "X.sum(axis=1)\nshape (2,): one number per example\n"
                         "with keepdims=True: shape (2, 1)", 10, ha="center")
    # sum over axis 0
    for c in range(3):
        _arrow(ax, (c + 0.5, -0.15), (c + 0.5, -1.3), ORANGE)
    _grid(ax, 0, -1.5, [["5", "7", "9"]], face=PALE_ORANGE, hatch="..", size=13)
    _text(ax, -0.25, -0.75, "sum over axis 0\n(examples)", 9.5, ORANGE, ha="right")
    _text(ax, 1.5, -3.3, "X.sum(axis=0)\nshape (3,): one number per feature\n"
                          "with keepdims=True: shape (1, 3)", 10)
    # total
    _arrow(ax, (3.15, -2.0), (5.3, -2.0), GREEN)
    _grid(ax, 5.5, -1.5, [["21"]], face=PALE_GREEN, hatch="xx", size=13)
    _text(ax, 8.9, -2.0, "X.sum()\nshape (): a scalar", 10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_broadcasting(plt, path):
    """Three broadcasts: (2,3)+(3,), (2,3)+(2,1), and the trap (3,1)-(3,) -> (3,3)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.4))
    X = [["1", "2", "3"], ["4", "5", "6"]]

    ax = axes[0]
    _blank(ax, (-0.6, 12.4), (-3.4, 3.2), "(2, 3) + (3,) → (2, 3): the row is reused for every example")
    _grid(ax, 0, 2, X, face=PALE_GREY)
    _text(ax, 3.5, 1, "+", 16)
    _grid(ax, 4, 2, [["10", "20", "30"]], face=PALE_BLUE, hatch="//")
    _grid(ax, 4, 1, [["10", "20", "30"]], face="white", alpha=0.45, style="--", text_color=BLUE)
    _text(ax, 7.5, 1, "=", 16)
    _grid(ax, 8, 2, [["11", "22", "33"], ["14", "25", "36"]], face=PALE_GREEN)
    _text(ax, 1.5, 2.5, "X  (2, 3)", 10.5, weight="bold")
    _text(ax, 5.5, 2.5, "b  (3,) → (1, 3)", 10.5, BLUE, weight="bold")
    _text(ax, 9.5, 2.5, "(2, 3)", 10.5, weight="bold")
    _text(ax, 5.5, -0.5, "dashed row: virtual copy,\nnot stored", 9.5, BLUE)
    _text(ax, 6, -2.4, "align from the right:  (2, 3)\n                              (1, 3)   1 → 2", 10, family="monospace")

    ax = axes[1]
    _blank(ax, (-0.6, 12.4), (-3.4, 3.2), "(2, 3) + (2, 1) → (2, 3): the column is reused for every feature")
    _grid(ax, 0, 2, X, face=PALE_GREY)
    _text(ax, 3.5, 1, "+", 16)
    _grid(ax, 4, 2, [["100"], ["200"]], face=PALE_ORANGE, hatch="..")
    _grid(ax, 5, 2, [["100", "100"], ["200", "200"]], face="white", alpha=0.45, style="--", text_color=ORANGE)
    _text(ax, 7.5, 1, "=", 16)
    _grid(ax, 8, 2, [["101", "102", "103"], ["204", "205", "206"]], face=PALE_GREEN, size=10)
    _text(ax, 1.5, 2.5, "X  (2, 3)", 10.5, weight="bold")
    _text(ax, 5.5, 2.5, "c  (2, 1)", 10.5, ORANGE, weight="bold")
    _text(ax, 9.5, 2.5, "(2, 3)", 10.5, weight="bold")
    _text(ax, 6, -0.5, "dashed columns: virtual copies", 9.5, ORANGE)
    _text(ax, 6, -2.4, "align from the right:  (2, 3)\n                              (2, 1)   1 → 3", 10, family="monospace")

    ax = axes[2]
    _blank(ax, (-0.6, 12.4), (-3.4, 3.2), "The trap: (3, 1) − (3,) → (3, 3), with no error")
    _grid(ax, 0, 2.5, [["1"], ["2"], ["3"]], face=PALE_ORANGE, hatch="..")
    _text(ax, 1.75, 1, "−", 16)
    _grid(ax, 2.5, 1.5, [["1", "2", "3"]], face=PALE_BLUE, hatch="//")
    _text(ax, 6.25, 1, "=", 16)
    _grid(ax, 7, 2.5, [["0", "−1", "−2"], ["1", "0", "−1"], ["2", "1", "0"]], face=PALE_GREEN)
    _text(ax, 0.5, 2.9, "(3, 1)", 10.5, ORANGE, weight="bold")
    _text(ax, 4, 1.9, "(3,)", 10.5, BLUE, weight="bold")
    _text(ax, 8.5, 2.9, "(3, 3)", 10.5, weight="bold")
    _text(ax, 6, -2.2, "both arrays are stretched:\nevery prediction minus every target,\n9 numbers where 3 were intended", 10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_contraction(plt, path, i=1, j=0):
    """C = A B: row i of A meets column j of B; k is summed."""
    A = [[1, 2, 3], [4, 5, 6]]
    B = [[1, 0], [0, 1], [2, -1]]
    C = [[sum(A[r][k] * B[k][c] for k in range(3)) for c in range(2)] for r in range(2)]
    fig, ax = plt.subplots(figsize=(13.0, 5.8))
    _blank(ax, (-1.6, 16.2), (-3.6, 3.6), "A contraction: multiply along the shared index k, add, and k is gone")
    _grid(ax, 0, 2, [[str(v) for v in row] for row in A],
          face=lambda r, c: PALE_BLUE if r == i else "white", hatch=lambda r, c: "//" if r == i else None, size=13)
    _text(ax, 1.5, 2.6, "A  shape (m, d) = (2, 3)", 11, weight="bold")
    _text(ax, -0.25, 1.5 - i, f"row i = {i}", 10, BLUE, ha="right")
    for c in range(3):
        _text(ax, c + 0.5, -0.3, f"k = {c}", 9.5, GREY)
    _grid(ax, 5, 2.5, [[str(v) for v in row] for row in B],
          face=lambda r, c: PALE_ORANGE if c == j else "white", hatch=lambda r, c: ".." if c == j else None, size=13)
    _text(ax, 6, 3.1, "B  shape (d, n) = (3, 2)", 11, weight="bold")
    _text(ax, 5 + j + 0.5, -0.8, f"column j = {j}", 10, ORANGE)
    for r in range(3):
        _text(ax, 7.25, 2.0 - r, f"k = {r}", 9.5, GREY, ha="left")
    _text(ax, 9.3, 1, "=", 18)
    _grid(ax, 10.3, 2, [[str(v) for v in row] for row in C],
          face=lambda r, c: PALE_GREEN if (r, c) == (i, j) else "white",
          hatch=lambda r, c: "xx" if (r, c) == (i, j) else None, size=13)
    _text(ax, 11.3, 2.6, "C  shape (m, n) = (2, 2)", 11, weight="bold")
    terms = " + ".join(f"{A[i][k]}·{B[k][j]}" for k in range(3))
    _text(ax, 7.3, -2.0, f"C[{i}][{j}] = Σ over k of A[{i}][k]·B[k][{j}] = {terms} = {C[i][j]}", 12.5)
    _text(ax, 7.3, -3.0, "i and j are free: they index the result.   k is contracted: it is summed and does not appear in the result.", 10.5)
    _text(ax, 14.4, 1.0, "einsum string:\n'ik,kj->ij'", 11, PURPLE, family="monospace")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_einsum_string(plt, path):
    """Anatomy of 'bik,kj->bij' with shapes (2, 3, 4) and (4, 5)."""
    import matplotlib.patches as mp
    fig, ax = plt.subplots(figsize=(12.6, 5.8))
    _blank(ax, (-0.5, 17.5), (-4.4, 4.6), "Reading an einsum string: letters name axes; a letter missing after -> is summed")
    first = [("b", 2), ("i", 3), ("k", 4)]
    second = [("k", 4), ("j", 5)]
    out = [("b", 2), ("i", 3), ("j", 5)]

    def boxes(x0, y, items, face, label):
        for n, (letter, size) in enumerate(items):
            summed = letter == "k"
            ax.add_patch(mp.Rectangle((x0 + n * 1.5, y), 1.3, 1.3, facecolor=PALE_ORANGE if summed else face,
                                      edgecolor=BLACK, linewidth=1.4, hatch=".." if summed else None))
            _text(ax, x0 + n * 1.5 + 0.65, y + 0.72, letter, 18, family="monospace", weight="bold")
            _text(ax, x0 + n * 1.5 + 0.65, y - 0.35, f"length {size}", 9.5)
        _text(ax, x0 + len(items) * 0.75 - 0.1, y + 1.85, label, 10.5, weight="bold")

    boxes(0.5, 2.0, first, PALE_BLUE, "first operand, shape (2, 3, 4)")
    _text(ax, 5.4, 2.6, ",", 22, family="monospace")
    boxes(6.3, 2.0, second, PALE_BLUE, "second operand, shape (4, 5)")
    _text(ax, 10.2, 2.65, "->", 20, family="monospace")
    boxes(11.8, 2.0, out, PALE_GREEN, "result, shape (2, 3, 5)")
    _arrow(ax, (4.15, 1.3), (6.3 + 0.65, 1.3), ORANGE, style="--")
    _text(ax, 5.5, 0.75, "same letter k:\nlengths must match (4 = 4)", 9.5, ORANGE)
    _text(ax, 8.6, -1.3,
          "1. Split at the arrow:  groups  bik  and  kj  on the left,  bij  on the right.\n"
          "2. Give every letter the length of the axis it names:  b = 2,  i = 3,  k = 4,  j = 5.\n"
          "3. Check repeated letters: a letter used twice must have one length. Here k is 4 in both operands.\n"
          "4. Output letters must occur in the inputs and not repeat:  b i j  →  shape (2, 3, 5).\n"
          "5. Find the summed letters: every letter that is not after -> is summed. Here only k (dotted boxes).\n"
          "Then the entry rule:  C[b, i, j] = Σ over k of  A[b, i, k] · W[k, j].", 11, ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_reshape_vs_transpose(plt, path):
    """The same six numbers: reshape (2,3)->(3,2) against transpose."""
    fig, ax = plt.subplots(figsize=(13.0, 5.8))
    _blank(ax, (-0.8, 17.2), (-3.6, 4.0), "Reshape and transpose can give the same shape and different values")
    face_row = lambda value: PALE_BLUE if value <= 3 else PALE_ORANGE
    hatch_row = lambda value: "//" if value <= 3 else ".."
    M = [[1, 2, 3], [4, 5, 6]]
    R = [[1, 2], [3, 4], [5, 6]]
    Tm = [[1, 4], [2, 5], [3, 6]]

    def draw(x0, y0, table):
        _grid(ax, x0, y0, [[str(v) for v in row] for row in table], size=14,
              face=lambda r, c: face_row(table[r][c]), hatch=lambda r, c: hatch_row(table[r][c]))

    draw(0, 2.5, M)
    _text(ax, 1.5, 3.2, "M, shape (2, 3)", 11, weight="bold")
    _text(ax, 1.5, -0.2, "row 0: hatched //\nrow 1: dotted", 9.5)
    _arrow(ax, (3.3, 2.0), (6.2, 2.6), BLACK)
    _text(ax, 4.6, 2.95, "reshape(3, 2)", 10.5, family="monospace")
    draw(6.5, 3.5, R)
    _text(ax, 7.5, 3.85, "shape (3, 2)", 10.5, weight="bold")
    _text(ax, 11.7, 2.0, "read row by row:\n1 2 3 4 5 6\nthen cut into rows of 2.\nNeighbours in reading order\nstay neighbours.", 10)
    _arrow(ax, (3.3, 1.0), (6.2, -0.8), BLACK)
    _text(ax, 4.2, -0.35, "transpose", 10.5, family="monospace")
    draw(6.5, -0.2, Tm)
    _text(ax, 7.5, 0.15, "shape (3, 2)", 10.5, weight="bold")
    _text(ax, 11.7, -1.7, "swap the two indices:\nnew[j][i] = M[i][j].\nEach old row becomes\na column.", 10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_head_split(plt, path):
    """(B, T, D) -> (B, H, T, Dk): reshape then transpose, against the wrong direct reshape."""
    fig, ax = plt.subplots(figsize=(14.2, 6.6))
    _blank(ax, (-1.2, 23.4), (-6.2, 4.6), "Splitting D = 4 features into H = 2 heads of width Dk = 2 (B = 1, T = 2)")
    x = [[10, 11, 12, 13], [20, 21, 22, 23]]
    head = lambda value: 0 if value % 10 < 2 else 1          # features 0,1 -> head 0; features 2,3 -> head 1
    face = lambda value: PALE_BLUE if head(value) == 0 else PALE_ORANGE
    hatch = lambda value: "//" if head(value) == 0 else ".."

    def draw(x0, y0, table, size=12):
        _grid(ax, x0, y0, [[str(v) for v in row] for row in table], size=size,
              face=lambda r, c: face(table[r][c]), hatch=lambda r, c: hatch(table[r][c]))

    draw(0, 3, x)
    _text(ax, 2, 3.7, "x[0], shape (T, D) = (2, 4)", 11, weight="bold")
    _text(ax, -0.2, 2.5, "position 0", 9.5, ha="right")
    _text(ax, -0.2, 1.5, "position 1", 9.5, ha="right")
    _text(ax, 2, 0.45, "features 0, 1 (hatched //) belong to head 0\nfeatures 2, 3 (dotted) belong to head 1", 9.5)

    _arrow(ax, (4.3, 2.0), (7.2, 2.0), GREEN, width=2.2)
    _text(ax, 5.75, 2.75, "reshape(B, T, H, Dk)\nthen\ntranspose(0, 2, 1, 3)", 9.5, GREEN, family="monospace")
    draw(7.6, 3.6, [[10, 11], [20, 21]])
    draw(10.6, 3.6, [[12, 13], [22, 23]])
    _text(ax, 8.6, 4.0, "head 0", 10.5, BLUE, weight="bold")
    _text(ax, 11.6, 4.0, "head 1", 10.5, ORANGE, weight="bold")
    _text(ax, 13.1, 3.1, "position 0", 9.5, ha="left")
    _text(ax, 13.1, 2.1, "position 1", 9.5, ha="left")
    _text(ax, 18.6, 2.6, "CORRECT, shape (B, H, T, Dk) = (1, 2, 2, 2)\neach head holds its own two features\nfor both positions", 10.5, GREEN)

    _arrow(ax, (4.3, 1.2), (7.2, -2.6), PURPLE, width=2.2, style="--")
    _text(ax, 4.6, -1.6, "reshape(B, H, T, Dk)\nalone", 9.5, PURPLE, family="monospace")
    draw(7.6, -1.6, [[10, 11], [12, 13]])
    draw(10.6, -1.6, [[20, 21], [22, 23]])
    _text(ax, 8.6, -1.2, '"head 0"', 10.5, weight="bold")
    _text(ax, 11.6, -1.2, '"head 1"', 10.5, weight="bold")
    _text(ax, 18.6, -2.6, "WRONG, same shape (1, 2, 2, 2)\n\"head 0\" is all of position 0 and\n\"head 1\" is all of position 1:\npositions and heads are mixed up", 10.5, PURPLE)
    _text(ax, 11, -5.4, "A shape check cannot tell the two results apart. Only the values, or the index rule, can.", 11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 030 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("030_stacked_grids.png", fig_stacked_grids),
        ("030_reduction.png", fig_reduction),
        ("030_broadcasting.png", fig_broadcasting),
        ("030_contraction.png", fig_contraction),
        ("030_einsum_string.png", fig_einsum_string),
        ("030_reshape_vs_transpose.png", fig_reshape_vs_transpose),
        ("030_head_split.png", fig_head_split),
    ]
    paths = []
    for name, draw in jobs:
        path = outdir / name
        draw(plt, path)
        paths.append(path)
    return paths
