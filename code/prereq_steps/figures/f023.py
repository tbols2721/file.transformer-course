"""f023.py -- figures for prereq lesson 023 (matrices, composition and linear maps).

make(outdir) draws every figure of the lesson into outdir and returns the paths. Each fig_* function
returns one Matplotlib figure and takes the matrices as arguments, so the companion notebook can call it
with other numbers. Importing this file does nothing.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#555555"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _num(v) -> str:
    """Write a number for a cell: integers without a decimal point, a true minus sign."""
    if float(v) == int(v):
        text = str(int(v))
    else:
        text = f"{float(v):g}"
    return text.replace("-", "−")


def draw_matrix(ax, M, x0=0.0, y0=0.0, rows=(), cols=(), cells=(), name=None, shape_label=True,
                row_names=None, col_names=None, face="white", fontsize=13):
    """Draw the matrix M as a grid of cells with its top-left corner at (x0, y0); y grows downward.

    rows, cols: zero-based indices of rows / columns to shade. cells: (i, j) pairs to outline heavily.
    Returns (width, height) of the grid in data units.
    """
    from matplotlib.patches import Rectangle
    m, n = len(M), len(M[0])
    for i in range(m):
        for j in range(n):
            shade, hatch = face, None
            if i in rows:
                shade, hatch = "#cfe5f5", "//"
            if j in cols:
                shade, hatch = "#fbe3b3", "\\\\"
            if i in rows and j in cols:
                shade, hatch = "#d9d9d9", "xx"
            ax.add_patch(Rectangle((x0 + j, y0 + i), 1, 1, facecolor=shade, edgecolor="#888888",
                                   hatch=hatch, linewidth=1.0))
            ax.text(x0 + j + 0.5, y0 + i + 0.5, _num(M[i][j]), ha="center", va="center", fontsize=fontsize,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))
    for (i, j) in cells:
        ax.add_patch(Rectangle((x0 + j, y0 + i), 1, 1, fill=False, edgecolor=RED, linewidth=3.5))
    ax.add_patch(Rectangle((x0, y0), n, m, fill=False, edgecolor="black", linewidth=1.8))
    if name:
        label = f"{name}   ({m}×{n})" if shape_label else name
        ax.text(x0 + n / 2, y0 + m + 0.45, label, ha="center", va="center", fontsize=fontsize)
    if row_names:
        for i, text in enumerate(row_names):
            ax.text(x0 - 0.15, y0 + i + 0.5, text, ha="right", va="center", fontsize=fontsize - 3)
    if col_names:
        for j, text in enumerate(col_names):
            ax.text(x0 + j + 0.5, y0 - 0.25, text, ha="center", va="center", fontsize=fontsize - 3)
    return n, m


def _matmul(A, B):
    return [[sum(A[i][j] * B[j][k] for j in range(len(B))) for k in range(len(B[0]))] for i in range(len(A))]


def _grid_axes(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(ylim[1], ylim[0])      # y grows downward, like rows on a page
    ax.set_aspect("equal")
    ax.axis("off")


def fig_entry_addresses(A=((1, 2, 0), (-1, 0, 3)), i=2, j=3):
    """The matrix as a grid; the entry in row i, column j (one-based) is outlined, with both index styles."""
    plt = _plt()
    m, n = len(A), len(A[0])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    draw_matrix(ax, A, 0, 0, rows=(i - 1,), cols=(j - 1,), cells=((i - 1, j - 1),),
                row_names=[f"row {r + 1}" for r in range(m)], col_names=[f"column {c + 1}" for c in range(n)])
    _grid_axes(ax, (-1.6, n + 0.4), (-0.9, m + 1.3))
    ax.set_title("Mathematics counts from one", fontsize=12)
    ax.text(n / 2, m + 0.7, f"$A_{{{i},{j}}}$ = {_num(A[i - 1][j - 1])}:  row {i} first, then column {j}",
            ha="center", fontsize=12)
    ax = axes[1]
    draw_matrix(ax, A, 0, 0, rows=(i - 1,), cols=(j - 1,), cells=((i - 1, j - 1),),
                row_names=[f"A[{r}]" for r in range(m)], col_names=[f"[{c}]" for c in range(n)])
    _grid_axes(ax, (-1.6, n + 0.4), (-0.9, m + 1.3))
    ax.set_title("Python counts from zero", fontsize=12)
    ax.text(n / 2, m + 0.7, f"A[{i - 1}][{j - 1}] = {_num(A[i - 1][j - 1])}:  the same cell",
            ha="center", fontsize=12)
    fig.suptitle(f"One entry, two addresses: the shaded row and the shaded column cross at one cell "
                 f"(shape {m}×{n})", fontsize=13)
    fig.tight_layout()
    return fig


def fig_row_and_column_views(A=((1, 2, 0), (-1, 0, 3)), x=(2, -1, 4)):
    """Left: each row of A dotted with x. Right: the columns of A, scaled by x and added tip to tail."""
    plt = _plt()
    m, n = len(A), len(A[0])
    y = [sum(A[i][j] * x[j] for j in range(n)) for i in range(m)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    draw_matrix(ax, A, 0, 0, name="A", row_names=[f"row {r + 1}" for r in range(m)])
    draw_matrix(ax, [[v] for v in x], n + 0.8, 0, name="x")
    draw_matrix(ax, [[v] for v in y], n + 3.3, 0, cells=tuple((r, 0) for r in range(m)), name="Ax")
    ax.text(n + 2.55, m / 2, "=", fontsize=18, ha="center", va="center")
    for r in range(m):
        terms = " + ".join(f"({_num(A[r][c])})({_num(x[c])})" for c in range(n))
        ax.text(-1.2, n + 1.6 + 0.8 * r, f"output {r + 1} = row {r + 1} · x = {terms} = {_num(y[r])}",
                fontsize=11, ha="left", va="center")
    _grid_axes(ax, (-1.4, n + 5.2), (-0.6, n + 1.6 + 0.8 * m))
    ax.set_title("Row view: one dot product per row", fontsize=12)

    ax = axes[1]
    colours = [BLUE, ORANGE, GREEN, PURPLE]
    styles = ["-", "--", "-."]
    px, py = 0.0, 0.0
    from matplotlib.lines import Line2D
    handles = []
    for c in range(n):
        dx, dy = x[c] * A[0][c], x[c] * A[1][c]
        ax.annotate("", xy=(px + dx, py + dy), xytext=(px, py),
                    arrowprops=dict(arrowstyle="-|>", color=colours[c % 4], lw=2.4, linestyle=styles[c % 3],
                                    mutation_scale=18))
        ax.text(px + dx / 2 + 0.25, py + dy / 2 + 0.25, f"step {c + 1}", color=colours[c % 4], fontsize=10.5,
                ha="left", va="bottom")
        handles.append(Line2D([0], [0], color=colours[c % 4], lw=2.4, linestyle=styles[c % 3],
                              label=f"step {c + 1}: {_num(x[c])} \u00d7 column {c + 1} = "
                                    f"{_num(x[c])} \u00d7 ({_num(A[0][c])}, {_num(A[1][c])}) = ({_num(dx)}, {_num(dy)})"))
        px, py = px + dx, py + dy
    handles.append(Line2D([0], [0], color="black", lw=1.6, linestyle=":", label="the sum: straight from start to Ax"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.36, 0.5), fontsize=9.5, framealpha=0.95)
    ax.annotate("", xy=(px, py), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6, linestyle=":", mutation_scale=16))
    ax.plot([0], [0], "ko", ms=6)
    ax.plot([px], [py], marker="*", color=RED, ms=17)
    ax.text(px + 0.5, py, f"Ax = ({_num(px)}, {_num(py)})", color=RED, fontsize=12, ha="left", va="center")
    ax.text(-0.25, 0.35, "start (0, 0)", fontsize=10, ha="right")
    xs = [0, px] + [x[0] * A[0][0], x[0] * A[0][0] + x[1] * A[0][1]]
    ys = [0, py] + [x[0] * A[1][0], x[0] * A[1][0] + x[1] * A[1][1]]
    ax.set_xlim(min(xs) - 3.0, max(xs) + 9.5)
    ax.set_ylim(min(ys) - 1.5, max(ys) + 1.5)
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.axvline(0, color="#bbbbbb", lw=0.8)
    ax.grid(True, color="#e6e6e6")
    ax.set_xlabel("first output component")
    ax.set_ylabel("second output component")
    ax.set_title("Column view: scale each column by its input, add tip to tail", fontsize=12)
    fig.suptitle("Two ways to compute the same Ax: by rows (left) and by columns (right)", fontsize=13)
    fig.tight_layout()
    return fig


def _apply(M, b, p):
    return (M[0][0] * p[0] + M[0][1] * p[1] + b[0], M[1][0] * p[0] + M[1][1] * p[1] + b[1])


def draw_square_image(ax, M=((1, 0), (0, 1)), b=(0, 0), title="", lim=None, label_basis=True):
    """Draw where the 2-by-2 matrix M (plus the shift b) sends the unit square, its corner dot and e1, e2."""
    from matplotlib.patches import Polygon
    corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
    image = [_apply(M, b, p) for p in corners]
    ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor=GREY, linestyle=":", linewidth=1.5))
    ax.add_patch(Polygon(image, closed=True, facecolor="#cfe5f5", edgecolor=BLUE, linewidth=2, alpha=0.8,
                         hatch=".."))
    o = _apply(M, b, (0, 0))
    e1 = _apply(M, b, (1, 0))
    e2 = _apply(M, b, (0, 1))
    far = _apply(M, b, (1, 1))
    ax.annotate("", xy=e1, xytext=o, arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.6, mutation_scale=16))
    ax.annotate("", xy=e2, xytext=o, arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.6, linestyle="--",
                                                    mutation_scale=16))
    ax.plot([far[0]], [far[1]], marker="s", color=PURPLE, ms=8)
    ax.plot([o[0]], [o[1]], marker="o", color="black", ms=7)
    ax.plot([0], [0], marker="+", color="black", ms=14, mew=1.5)
    if label_basis:
        ax.text(0.97, 0.95, f"solid arrow: e₁ → ({_num(e1[0])}, {_num(e1[1])})", color=RED, fontsize=10,
                ha="right", va="top", transform=ax.transAxes)
        ax.text(0.97, 0.86, f"dashed arrow: e₂ → ({_num(e2[0])}, {_num(e2[1])})", color=GREEN, fontsize=10,
                ha="right", va="top", transform=ax.transAxes)
    if lim is None:
        pts = image + corners
        lo = min(min(p) for p in pts) - 0.8
        hi = max(max(p) for p in pts) + 0.8
        lim = ((lo, hi), (lo, hi))
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.set_aspect("equal")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.axvline(0, color="#bbbbbb", lw=0.8)
    ax.grid(True, color="#e6e6e6")
    ax.set_xlabel("first coordinate")
    ax.set_ylabel("second coordinate")
    ax.set_title(title, fontsize=11)


def fig_unit_square_linear_affine(M=((2, 1), (0, -1)), b=(3, 1)):
    """The unit square, its image under x -> Mx, and its image under x -> Mx + b."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))
    lim = ((-1.4, 6.8), (-2.4, 3.0))
    draw_square_image(axes[0], title="Before: the unit square",
                      lim=lim)
    draw_square_image(axes[1], M, title=f"Linear map x → Mx, M = [[{_num(M[0][0])}, {_num(M[0][1])}], "
                      f"[{_num(M[1][0])}, {_num(M[1][1])}]]\nthe arrows are the columns of M; the dot stays on the +", lim=lim)
    draw_square_image(axes[2], M, b, title=f"Affine map x → Mx + b, b = ({_num(b[0])}, {_num(b[1])})\n"
                      "same shape, moved by b: the dot left the +", lim=lim, label_basis=False)
    fig.suptitle("A linear map keeps the origin fixed (black dot on the +); adding a bias b moves everything by b",
                 fontsize=13)
    fig.tight_layout()
    return fig


def fig_order_matters(D=((2, 0), (0, 1)), S=((1, 1), (0, 1))):
    """Top row: S first, then D (the product DS). Bottom row: D first, then S (the product SD)."""
    plt = _plt()
    DS, SD = _matmul(D, S), _matmul(S, D)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    lim = ((-0.7, 4.7), (-0.9, 2.6))

    def name(M):
        return f"[[{_num(M[0][0])}, {_num(M[0][1])}], [{_num(M[1][0])}, {_num(M[1][1])}]]"

    draw_square_image(axes[0][0], title="start: the unit square", lim=lim)
    draw_square_image(axes[0][1], S, title=f"after S = {name(S)}\n(add the second coordinate to the first)", lim=lim)
    draw_square_image(axes[0][2], DS, title=f"then D: the product DS = {name(DS)}\n(square corner ends at "
                      f"({_num(DS[0][0] + DS[0][1])}, {_num(DS[1][0] + DS[1][1])}))", lim=lim)
    draw_square_image(axes[1][0], title="start: the unit square", lim=lim)
    draw_square_image(axes[1][1], D, title=f"after D = {name(D)}\n(double the first coordinate)", lim=lim)
    draw_square_image(axes[1][2], SD, title=f"then S: the product SD = {name(SD)}\n(square corner ends at "
                      f"({_num(SD[0][0] + SD[0][1])}, {_num(SD[1][0] + SD[1][1])}))", lim=lim)
    fig.suptitle("Order matters: S then D (top, written DS) is not D then S (bottom, written SD)", fontsize=13)
    fig.tight_layout()
    return fig


def fig_product_entry(A=((1, 2, 0), (-1, 0, 3)), B=((1, 0), (0, 1), (1, -1)), i=2, k=1):
    """A, B and AB as grids; row i of A and column k of B (one-based) are shaded, entry (i, k) of AB outlined."""
    plt = _plt()
    AB = _matmul(A, B)
    m, n, p = len(A), len(B), len(B[0])
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    top = max(0, (n - m) / 2)
    draw_matrix(ax, A, 0, top, rows=(i - 1,), name="A", row_names=[f"row {r + 1}" for r in range(m)])
    bx = n + 1.6
    draw_matrix(ax, B, bx, 0, cols=(k - 1,), name="B", col_names=[f"col {c + 1}" for c in range(p)])
    cx = bx + p + 1.8
    draw_matrix(ax, AB, cx, top, cells=((i - 1, k - 1),), name="AB")
    ax.text(bx + p + 0.9, top + m / 2, "=", fontsize=18, ha="center", va="center")
    terms = " + ".join(f"({_num(A[i - 1][j])})({_num(B[j][k - 1])})" for j in range(n))
    ax.text((cx + p) / 2, n + 1.5, f"(AB)$_{{{i},{k}}}$ = row {i} of A · column {k} of B = {terms} = "
            f"{_num(AB[i - 1][k - 1])}", ha="center", fontsize=12)
    ax.text((cx + p) / 2, n + 2.3, f"shapes: ({m}×{n})({n}×{p}) → ({m}×{p});  the two inner "
            f"numbers ({n} and {n}) must match, the outer numbers give the result's shape", ha="center", fontsize=11)
    _grid_axes(ax, (-1.6, cx + p + 0.5), (-0.7, n + 2.8))
    ax.set_title("One entry of a matrix product: a row of the left factor dotted with a column of the right factor",
                 fontsize=12)
    fig.tight_layout()
    return fig


def fig_transpose(A=((1, 2, 0), (-1, 0, 3)), i=2, j=3):
    """A and its transpose side by side; entry (i, j) of A and entry (j, i) of the transpose are outlined."""
    plt = _plt()
    m, n = len(A), len(A[0])
    At = [[A[r][c] for r in range(m)] for c in range(n)]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    draw_matrix(ax, A, 0, 0.5, rows=(0,), cells=((i - 1, j - 1),), name="A",
                row_names=[f"row {r + 1}" for r in range(m)], col_names=[f"col {c + 1}" for c in range(n)])
    tx = n + 3.2
    draw_matrix(ax, At, tx, 0, cols=(0,), cells=((j - 1, i - 1),), name="A transpose",
                row_names=[f"row {r + 1}" for r in range(n)], col_names=[f"col {c + 1}" for c in range(m)])
    ax.annotate("", xy=(tx - 1.3, 1.5), xytext=(n + 0.4, 1.5),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6, mutation_scale=16))
    ax.text(n + 1.15, 1.2, "transpose", ha="center", fontsize=10)
    ax.text((tx + m) / 2, n + 1.35, f"Row 1 of A (striped) becomes column 1 of the transpose (striped the other way).  "
            f"$A_{{{i},{j}}}$ = {_num(A[i - 1][j - 1])} moves to position ({j},{i}).", ha="center", fontsize=11)
    _grid_axes(ax, (-1.5, tx + m + 0.5), (-0.7, n + 1.8))
    ax.set_title("Transpose: rows become columns; an entry's two addresses swap", fontsize=12)
    fig.tight_layout()
    return fig


def fig_batch_layout(X=((2, -1, 4), (1, 0, 2)), W=((1, 2, 0), (-1, 0, 3)), b=(3, 1)):
    """X (examples in rows) times W transpose (one neuron per column), then the bias added to each column."""
    plt = _plt()
    N, d, h = len(X), len(X[0]), len(W)
    Wt = [[W[r][c] for r in range(h)] for c in range(d)]
    Z = _matmul(X, Wt)
    Y = [[Z[r][c] + b[c] for c in range(h)] for r in range(N)]
    fig, ax = plt.subplots(figsize=(14, 5.6))
    top = (d - N) / 2
    draw_matrix(ax, X, 0, top, rows=(0,), name="X", row_names=[f"example {r + 1}" for r in range(N)],
                col_names=[f"feat. {c + 1}" for c in range(d)])
    x1 = d + 1.4
    draw_matrix(ax, Wt, x1, 0, cols=(1,), name="W transpose", col_names=[f"neuron {c + 1}" for c in range(h)])
    x2 = x1 + h + 1.6
    ax.text(x2 - 0.8, top + N / 2, "=", fontsize=18, ha="center", va="center")
    draw_matrix(ax, Z, x2, top, cells=((0, 1),), name="X W transpose",
                col_names=[f"neuron {c + 1}" for c in range(h)])
    x3 = x2 + h + 2.2
    ax.text(x3 - 1.1, top + N / 2, "+ b →", fontsize=14, ha="center", va="center")
    draw_matrix(ax, Y, x3, top, cells=((0, 1),), name="with bias", col_names=[f"neuron {c + 1}" for c in range(h)])
    draw_matrix(ax, [list(b)], x3, top - 1.9, name=None, col_names=[f"b{chr(0x2081 + c)}" for c in range(h)])
    ax.text(x3 + h + 0.2, top - 1.4, "bias: one number\nper neuron,\nadded down\nits column", fontsize=9.5, va="center")
    ax.text((x3 + h) / 2, d + 1.25, f"outlined entry = example 1 · neuron 2 weights = "
            + " + ".join(f"({_num(X[0][c])})({_num(W[1][c])})" for c in range(d))
            + f" = {_num(Z[0][1])};   with bias {_num(Z[0][1])} + {_num(b[1])} = {_num(Y[0][1])}",
            ha="center", fontsize=11)
    ax.text((x3 + h) / 2, d + 2.0, f"shapes: ({N}×{d})({d}×{h}) → ({N}×{h}):  rows stay "
            "examples, columns become neurons", ha="center", fontsize=11)
    _grid_axes(ax, (-2.3, x3 + h + 2.6), (min(-0.7, top - 2.4), d + 2.5))
    ax.set_title("A batch through one layer: every row of X (an example) meets every column of W transpose (a neuron)",
                 fontsize=12)
    fig.tight_layout()
    return fig


FIGURES = (
    ("023_entry_addresses.png", fig_entry_addresses),
    ("023_row_and_column_views.png", fig_row_and_column_views),
    ("023_unit_square_linear_affine.png", fig_unit_square_linear_affine),
    ("023_product_entry.png", fig_product_entry),
    ("023_order_matters.png", fig_order_matters),
    ("023_transpose.png", fig_transpose),
    ("023_batch_layout.png", fig_batch_layout),
)


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 023 into outdir and return the paths."""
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
