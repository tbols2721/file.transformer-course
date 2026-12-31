"""fNN06.py -- figures for neural-network chapter 06 (array reverse mode).

make(outdir) draws every figure of the chapter into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every highlighted
cell also has a thick border or hatching and every arrow a text label, so no information is carried by
colour alone.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"
PALE_BLUE, PALE_ORANGE, PALE_GREEN, PALE_PURPLE = "#e8f1f8", "#fdebd9", "#e3f4ee", "#f6e6f0"


def _fmt(value):
    if isinstance(value, str):
        return value
    return f"{value:g}"


def _grid(ax, x0, y0, rows, face=PALE_BLUE, cell=1.0, title=None, highlight=(), size=11, hatch_face=PALE_ORANGE,
          below=None):
    """Draw a matrix as a grid of cells with its top-left corner at (x0, y0). rows: list of lists.
    highlight: set of (row, column) cells drawn with a thick border, a different face and hatching."""
    from matplotlib.patches import Rectangle
    n_rows, n_cols = len(rows), len(rows[0])
    for r in range(n_rows):
        for c in range(n_cols):
            hot = (r, c) in highlight
            ax.add_patch(Rectangle((x0 + c * cell, y0 - (r + 1) * cell), cell, cell,
                                   facecolor=hatch_face if hot else face, edgecolor=BLACK,
                                   linewidth=2.6 if hot else 1.0, hatch="///" if hot else None, zorder=2))
            ax.text(x0 + (c + 0.5) * cell, y0 - (r + 0.5) * cell, _fmt(rows[r][c]), ha="center", va="center",
                    fontsize=size, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85) if hot else None)
    if title:
        ax.text(x0 + n_cols * cell / 2, y0 + 0.25, title, ha="center", va="bottom", fontsize=size)
    if below:
        ax.text(x0 + n_cols * cell / 2, y0 - n_rows * cell - 0.25, below, ha="center", va="top", fontsize=size - 1)


def _arrow(ax, tail, tip, text=None, color=BLACK, style="-", lw=2.0, rad=0.0, text_offset=(0, 0.3), size=10):
    ax.annotate("", xy=tip, xytext=tail, zorder=6,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=style, shrinkA=0, shrinkB=0,
                                mutation_scale=18, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((tail[0] + tip[0]) / 2 + text_offset[0], (tail[1] + tip[1]) / 2 + text_offset[1], text, ha="center",
                va="center", fontsize=size, color=color, zorder=7,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9))


def _blank(ax, xlim, ylim, title, size=11):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=size)


def _box(ax, xy, text, face=PALE_BLUE, width=2.6, height=1.1, size=10):
    from matplotlib.patches import FancyBboxPatch
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0.04",
                                facecolor=face, edgecolor=BLACK, linewidth=1.4, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, zorder=4)


# ---------------------------------------------------------------- figures
def fig_seed_jacobian(plt, path):
    """The Jacobian of a 3-input, 2-output map, and what a seed does: it weights the rows and adds them."""
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    _blank(ax, (0, 21), (0.2, 6.4), "A seed g gives one weight to each OUTPUT. The reverse pass returns the weighted sum "
           "of the Jacobian's rows: Jᵀg.\nMap: y₀ = x₀·x₁, y₁ = x₁ + x₂², at x = (2, 3, −1)")
    _grid(ax, 1.2, 5.2, [[2], [-1]], face=PALE_ORANGE, title="seed g", below="one entry\nper output")
    ax.text(0.3, 4.7, "y₀", fontsize=11, ha="center", va="center")
    ax.text(0.3, 3.7, "y₁", fontsize=11, ha="center", va="center")
    _grid(ax, 4.6, 5.2, [[3, 2, 0], [0, 1, -2]], face=PALE_BLUE, title="Jacobian J (2 rows, 3 columns)",
          below="row = output, column = input")
    for c, name in enumerate(("x₀", "x₁", "x₂")):
        ax.text(5.1 + c, 2.3, name, fontsize=11, ha="center")
    _arrow(ax, (2.4, 4.7), (4.4, 4.7), "weight 2", ORANGE)
    _arrow(ax, (2.4, 3.7), (4.4, 3.7), "weight −1", ORANGE, style="--", text_offset=(0, -0.32))
    ax.text(9.2, 4.2, "→", fontsize=22, ha="center", va="center")
    _grid(ax, 10.6, 4.7, [["2·3 + (−1)·0", "2·2 + (−1)·1", "2·0 + (−1)·(−2)"]], face="white", cell=1.0, size=1)
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((10.4, 3.5), 9.9, 1.4, facecolor="white", edgecolor="white", zorder=8))
    for c, (work, value) in enumerate((("2·3 + (−1)·0", 6), ("2·2 + (−1)·1", 3), ("2·0 + (−1)·(−2)", 2))):
        x = 10.6 + c * 3.3
        ax.add_patch(Rectangle((x, 3.6), 3.1, 1.2, facecolor=PALE_GREEN, edgecolor=BLACK, linewidth=1.2, zorder=9))
        ax.text(x + 1.55, 4.42, work, ha="center", va="center", fontsize=9.5, zorder=10)
        ax.text(x + 1.55, 3.92, f"= {value}", ha="center", va="center", fontsize=12, fontweight="bold", zorder=10)
        ax.text(x + 1.55, 3.2, ("bar x₀", "bar x₁", "bar x₂")[c], ha="center", va="center", fontsize=10, zorder=10)
    ax.text(15.5, 5.45, "Jᵀg: one entry per INPUT", ha="center", fontsize=11, zorder=10)
    ax.text(10.5, 0.9, "Seed (1, 0) returns row 0 = (3, 2, 0). Seed (0, 1) returns row 1 = (0, 1, −2). "
            "Seed (1, 1) returns their sum (3, 3, −2).\nOne backward pass gives one weighted row sum, never the whole table.",
            ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_broadcast_and_reduce(plt, path):
    """Four panels: broadcast forward / collect backward; sum forward / distribute backward."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.4))
    ax = axes[0, 0]
    _blank(ax, (0, 12), (0, 6.6), "Broadcast, forward: each entry of b is COPIED into 2 rows")
    _grid(ax, 0.6, 3.8, [[10, 20, 30]], face=PALE_GREEN, title="b, shape (3,)")
    _grid(ax, 7.2, 4.6, [[10, 20, 30], [10, 20, 30]], face=PALE_BLUE, title="b as used in X + b, shape (2, 3)",
          highlight={(0, 1), (1, 1)})
    _arrow(ax, (3.7, 3.5), (7.1, 4.1), "copy", BLUE, text_offset=(0, 0.45))
    _arrow(ax, (3.7, 3.1), (7.1, 3.1), "copy", BLUE, style="--", text_offset=(0, -0.4))
    ax.text(6.0, 0.6, "The hatched cells are the two uses of b[1] = 20.", ha="center", fontsize=10)
    ax = axes[0, 1]
    _blank(ax, (0, 12), (0, 6.6), "Broadcast, backward: the sensitivities of the copies are ADDED")
    _grid(ax, 0.6, 4.6, [[1, -1, 2], [0, 3, -2]], face=PALE_ORANGE, title="G, shape (2, 3)", highlight={(0, 1), (1, 1)},
          hatch_face=PALE_PURPLE)
    _grid(ax, 7.6, 3.8, [[1, 2, 0]], face=PALE_GREEN, title="bar_b = G.sum(axis=0), shape (3,)", highlight={(0, 1)},
          hatch_face=PALE_PURPLE)
    _arrow(ax, (3.7, 3.6), (7.5, 3.3), "sum down\neach column", ORANGE, text_offset=(0, 0.75))
    ax.text(6.0, 0.6, "bar_b[1] = (−1) + 3 = 2. A sum, not a mean: nothing was divided going forward.", ha="center",
            fontsize=10)
    ax = axes[1, 0]
    _blank(ax, (0, 12), (0, 6.6), "Sum over axis 1, forward: each row is ADDED into one number")
    _grid(ax, 0.6, 4.6, [[1, 2, 3], [4, 5, 6]], face=PALE_BLUE, title="X, shape (2, 3)", highlight={(1, 0), (1, 1), (1, 2)})
    _grid(ax, 8.6, 4.6, [[6], [15]], face=PALE_GREEN, title="X.sum(axis=1), shape (2,)", highlight={(1, 0)})
    _arrow(ax, (3.7, 3.6), (8.5, 3.6), "add along\neach row", BLUE, text_offset=(0, 0.75))
    ax.text(6.0, 0.6, "The hatched row 4 + 5 + 6 makes the hatched 15.", ha="center", fontsize=10)
    ax = axes[1, 1]
    _blank(ax, (0, 12), (0, 6.6), "Sum, backward: each member receives a COPY of its sum's sensitivity")
    _grid(ax, 0.9, 4.6, [[10], [20]], face=PALE_ORANGE, title="g, shape (2,)", highlight={(1, 0)}, hatch_face=PALE_PURPLE)
    _grid(ax, 7.6, 4.6, [[10, 10, 10], [20, 20, 20]], face=PALE_GREEN, title="bar_X, shape (2, 3)",
          highlight={(1, 0), (1, 1), (1, 2)}, hatch_face=PALE_PURPLE)
    _arrow(ax, (2.0, 3.6), (7.5, 3.6), "restore the axis,\nthen broadcast", ORANGE, text_offset=(0, 0.8))
    ax.text(6.0, 0.6, "Forward copy ↔ backward add. Forward add ↔ backward copy.", ha="center", fontsize=10)
    fig.suptitle("Broadcasting and summing are the two directions of one relationship between coordinates", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_matmul_shapes(plt, path):
    """Rectangles drawn to scale for m = 2, k = 3, n = 4: forward product and the two reverse products."""
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    _blank(ax, (0, 27), (0, 14), "Shapes of the matrix-product rule for m = 2, k = 3, n = 4 (each rectangle is drawn "
           "rows × columns to scale)\nIn every product the two INNER sizes touch and must be equal", size=11)

    def rect(x, y, rows, cols, label, face):
        ax.add_patch(Rectangle((x, y - rows), cols, rows, facecolor=face, edgecolor=BLACK, linewidth=1.5, zorder=2))
        ax.text(x + cols / 2, y - rows / 2, label, ha="center", va="center", fontsize=10.5, zorder=3)
        return x + cols

    def line(y, items, result, note):
        x = 1.0
        for i, (rows, cols, label, face) in enumerate(items):
            x = rect(x, y, rows, cols, label, face)
            ax.text(x + 0.6, y - 1.0, "@" if i == 0 else "=", fontsize=15, ha="center", va="center")
            x += 1.2
        rect(x, y, *result)
        ax.text(15.3, y - 1.2, note, fontsize=10.5, va="center", ha="left")

    line(13.0, [(2, 3, "A\n(2, 3)", PALE_BLUE), (3, 4, "B\n(3, 4)", PALE_BLUE)], (2, 4, "C = A @ B\n(2, 4)", PALE_GREEN),
         "forward:  (m, k) @ (k, n) → (m, n)\ninner sizes: k and k")
    line(8.6, [(2, 4, "G = bar_C\n(2, 4)", PALE_ORANGE), (4, 3, "B.T\n(4, 3)", PALE_BLUE)],
         (2, 3, "bar_A\n(2, 3)", PALE_PURPLE),
         "reverse to A:  G @ B.T\n(m, n) @ (n, k) → (m, k), the shape of A\ninner sizes: n and n")
    line(3.6, [(3, 2, "A.T\n(3, 2)", PALE_BLUE), (2, 4, "G = bar_C\n(2, 4)", PALE_ORANGE)],
         (3, 4, "bar_B\n(3, 4)", PALE_PURPLE),
         "reverse to B:  A.T @ G\n(k, m) @ (m, n) → (k, n), the shape of B\ninner sizes: m and m")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_matmul_entries(plt, path):
    """Which entries of G and B make one entry of bar_A, with the chapter's second worked example."""
    A = [[1, 0, -1], [2, 1, 0]]
    B = [[1, 2, 0, -1], [0, 1, 3, 2], [2, 0, 1, 1]]
    G = [[1, -1, 2, 0], [0, 3, -2, 1]]
    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    _blank(ax, (0, 24), (0, 9.6), "One entry of bar_A = G @ B.T: the coefficient of dA[0, 1] pairs ROW 0 of G with "
           "ROW 1 of B\n(A[0, 1] multiplies row 1 of B, and the results land in row 0 of C)")
    _grid(ax, 0.8, 7.4, A, face=PALE_BLUE, title="A, shape (2, 3)", highlight={(0, 1)})
    _grid(ax, 5.4, 7.4, B, face=PALE_BLUE, title="B, shape (3, 4)", highlight={(1, 0), (1, 1), (1, 2), (1, 3)})
    _grid(ax, 11.0, 7.4, G, face=PALE_ORANGE, title="G, shape (2, 4)", highlight={(0, 0), (0, 1), (0, 2), (0, 3)},
          hatch_face=PALE_PURPLE)
    _grid(ax, 17.2, 7.4, [[-1, 5, 4], [5, -1, -1]], face=PALE_GREEN, title="bar_A = G @ B.T, shape (2, 3)",
          highlight={(0, 1)}, hatch_face=PALE_PURPLE)
    ax.text(12.0, 2.9, "bar_A[0, 1] = G[0,0]·B[1,0] + G[0,1]·B[1,1] + G[0,2]·B[1,2] + G[0,3]·B[1,3]", ha="center", fontsize=12)
    ax.text(12.0, 2.0, "= 1·0 + (−1)·1 + 2·3 + 0·2 = 5", ha="center", fontsize=12)
    ax.text(12.0, 0.8, "The row index of bar_A comes from G (index i). The column index comes from the row of B (index l). "
            "The shared index j is summed.", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_graph_shapes(plt, path):
    """The affine layer and its loss as a graph with a shape on every edge, forward and backward."""
    fig, ax = plt.subplots(figsize=(15.5, 7.4))
    _blank(ax, (0, 35), (0, 16), "L = Σ(X @ W.T + b − T)² / (2N): every forward edge (solid, black) carries a value with a shape;\n"
           "every backward edge (dashed, orange) carries a sensitivity with the SAME shape as the value it belongs to. "
           "Here N = 2, D = 3, H = 1")
    top, low = 10.0, 4.0
    xs = {"W": 2.8, "Wt": 8.6, "M": 14.4, "P": 20.2, "R": 26.0, "L": 31.8}
    text = {"W": "W\n(H, D) = (1, 3)", "Wt": "W.T\n(D, H) = (3, 1)", "M": "M = X @ W.T\n(N, H) = (2, 1)",
            "P": "P = M + b\n(N, H) = (2, 1)", "R": "R = P − T\n(N, H) = (2, 1)", "L": "L = ΣR²/(2N)\nshape ( )"}
    for name, x in xs.items():
        _box(ax, (x, top), text[name], face=PALE_GREEN if name == "W" else PALE_BLUE, width=4.3, height=1.8, size=10)
    lows = {"M": ("X\n(N, D) = (2, 3)", PALE_GREEN), "P": ("b\n(1, H) = (1, 1)", PALE_GREEN), "R": ("T (data)\n(N, H) = (2, 1)", "#eeeeee")}
    for name, (label, face) in lows.items():
        _box(ax, (xs[name], low), label, face=face, width=4.3, height=1.8, size=10)
    order = ["W", "Wt", "M", "P", "R", "L"]
    back = ["bar_W = (bar of W.T).T\n(1, 3)", "bar of W.T = X.T @ bar_M\n(3, 1)", "bar_M = bar_P\n(2, 1)", "bar_P = bar_R\n(2, 1)",
            "bar_R = R/N\n(2, 1)"]
    for i, (left, right) in enumerate(zip(order, order[1:])):
        x0, x1 = xs[left] + 2.2, xs[right] - 2.2
        _arrow(ax, (x0, top + 0.35), (x1, top + 0.35), lw=1.8)
        _arrow(ax, (x1, top - 0.35), (x0, top - 0.35), color=ORANGE, style="--", lw=1.6)
        ax.text((x0 + x1) / 2, top + (2.3 if i % 2 == 0 else 3.9), back[i], ha="center", va="center", fontsize=9.5, color=ORANGE)
        ax.plot([(x0 + x1) / 2] * 2, [top - 0.2, top + (1.5 if i % 2 == 0 else 3.1)], color=ORANGE, lw=0.7, linestyle=":")
    down = {"M": "bar_X = bar_M @ W\n(2, 3)", "P": "bar_b = column sums\nof bar_P: (1, 1)", "R": "no backward edge:\nT is data"}
    for name, label in down.items():
        x = xs[name]
        _arrow(ax, (x - 0.4, low + 0.95), (x - 0.4, top - 0.95), lw=1.8)
        if name != "R":
            _arrow(ax, (x + 0.4, top - 0.95), (x + 0.4, low + 0.95), color=ORANGE, style="--", lw=1.6)
        ax.text(x + 0.8, (top + low) / 2, label, ha="left", va="center", fontsize=9.5, color=ORANGE if name != "R" else GREY)
    ax.text(17.5, 1.2, "Green boxes are leaves that receive a gradient. b is used by both rows of P, so its two contributions are added "
            "(the reverse of broadcasting).", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_scatter_add(plt, path):
    """Row lookup with a repeated index, and its reverse: scatter-add."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.2))
    _blank(ax, (0, 12), (0, 8.4), "Forward, Y = W[ids] with ids = (2, 0, 2): row 2 of W is read twice")
    _grid(ax, 1.0, 6.4, [[0, 1], [2, 3], [4, 5], [6, 7]], face=PALE_GREEN, title="W, shape (4, 2)", highlight={(2, 0), (2, 1)})
    for r in range(4):
        ax.text(0.5, 5.9 - r, f"row {r}", fontsize=9.5, ha="right", va="center")
    _grid(ax, 8.0, 5.9, [[4, 5], [0, 1], [4, 5]], face=PALE_BLUE, title="Y, shape (3, 2)",
          highlight={(0, 0), (0, 1), (2, 0), (2, 1)})
    _arrow(ax, (3.1, 3.9), (7.9, 5.4), "ids[0] = 2", BLUE, text_offset=(0, 0.45))
    _arrow(ax, (3.1, 5.9), (7.9, 4.4), "ids[1] = 0", GREY, style=":", text_offset=(1.0, 0.45))
    _arrow(ax, (3.1, 3.7), (7.9, 3.4), "ids[2] = 2", BLUE, style="--", text_offset=(0, -0.4))
    ax.text(6.0, 0.8, "Rows 1 and 3 of W are not read at all.", ha="center", fontsize=10)
    _blank(bx, (0, 12), (0, 8.4), "Backward: every output row ADDS its sensitivity into the row it read (scatter-add)")
    _grid(bx, 0.8, 5.9, [[1, 10], [2, 20], [3, 30]], face=PALE_ORANGE, title="G, shape (3, 2)",
          highlight={(0, 0), (0, 1), (2, 0), (2, 1)}, hatch_face=PALE_PURPLE)
    _grid(bx, 8.2, 6.4, [[2, 20], [0, 0], [4, 40], [0, 0]], face=PALE_GREEN, title="bar_W, shape (4, 2)",
          highlight={(2, 0), (2, 1)}, hatch_face=PALE_PURPLE)
    _arrow(bx, (2.9, 5.4), (8.1, 4.0), "+ (1, 10)", ORANGE, text_offset=(0.2, 0.5))
    _arrow(bx, (2.9, 3.4), (8.1, 3.8), "+ (3, 30)", ORANGE, style="--", text_offset=(0, -0.45))
    bx.text(6.0, 1.4, "bar_W[2] = (1, 10) + (3, 30) = (4, 40). Rows never read keep 0.", ha="center", fontsize=10)
    bx.text(6.0, 0.6, "np.add.at(bar_W, ids, G) adds once per occurrence;  bar_W[ids] += G keeps only (3, 30).",
            ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _costs(D, H, N):
    """Scalar multiplications in the cost model of the chapter's snippet NN06-13."""
    value = N * D * H + N * H + N                       # X@W1.T, A@w2, r*r
    backward = H * N + N * H + N * H + N * H + H * N * D  # A.T@gz, gz@w2.T, A*A, gA*(..), gP.T@X
    directional = N * D * H + N * H + N * H + N * H + N * H + N   # X@dW1.T, A*A, (..)*dP, dA@w2, A@dw2, r*dz
    P = H * D + H + H + 1
    return P, value, value + backward, P * (value + directional)


def fig_forward_vs_reverse(plt, path):
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    hs = [2, 4, 8, 16, 32, 64, 128, 256]
    data = [_costs(3, h, 5) for h in hs]
    ps = [d[0] for d in data]
    ax.loglog(ps, [d[1] for d in data], "^:", color=GREY, label="one value pass (no derivatives)")
    ax.loglog(ps, [d[2] for d in data], "o-", color=BLUE, label="reverse mode: value pass + ONE backward pass")
    ax.loglog(ps, [d[3] for d in data], "s--", color=ORANGE, label="forward mode: one directional pass PER PARAMETER")
    i = hs.index(64)
    ax.annotate(f"P = {ps[i]}: {data[i][2]:,} multiplications", xy=(ps[i], data[i][2]), xytext=(ps[i] * 0.9, data[i][2] * 0.08),
                fontsize=10, arrowprops=dict(arrowstyle="->"))
    ax.annotate(f"P = {ps[i]}: {data[i][3]:,} multiplications", xy=(ps[i], data[i][3]), xytext=(ps[i] * 0.75, data[i][3] * 0.06),
                fontsize=10, arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("number of parameters P (two-layer network, D = 3 inputs, N = 5 examples, hidden width 2 to 256)", fontsize=10)
    ax.set_ylabel("scalar multiplications for the loss and ALL P derivatives", fontsize=10.5)
    ax.set_title("One scalar loss, P parameters: reverse mode costs a few value passes;\nforward mode costs about P of them",
                 fontsize=11)
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_audit_matrix(plt, path):
    """Which fixture detects which deliberate fault (the table printed by snippet NN06-17)."""
    import numpy as np
    from matplotlib.patches import Rectangle

    def loss(W, b, X, T):
        R = X @ W.T + b - T
        return float(np.sum(R * R) / (2 * X.shape[0]))

    def gradients(W, b, X, T, fault):
        N = X.shape[0]
        G = (X @ W.T + b - T) / N
        bar_b, bar_W = G.sum(axis=0, keepdims=True), G.T @ X
        if fault == "missing bias sum":
            bar_b = G[:1]
        if fault == "double average":
            bar_W, bar_b = bar_W / N, bar_b / N
        if fault == "misplaced transpose":
            bar_W = X.T @ G
        return bar_W, bar_b

    def nudged(W, b, X, T, h=1e-6):
        out_W, out_b = np.zeros_like(W), np.zeros_like(b)
        for index in np.ndindex(*W.shape):
            E = np.zeros_like(W)
            E[index] = h
            out_W[index] = (loss(W + E, b, X, T) - loss(W - E, b, X, T)) / (2 * h)
        for index in np.ndindex(*b.shape):
            E = np.zeros_like(b)
            E[index] = h
            out_b[index] = (loss(W, b + E, X, T) - loss(W, b - E, X, T)) / (2 * h)
        return out_W, out_b

    def passes(actual, reference, atol=1e-8, rtol=1e-5):
        if actual.shape != reference.shape:
            return False
        if not (np.isfinite(actual).all() and np.isfinite(reference).all()):
            return False
        if not (np.isfinite(atol) and np.isfinite(rtol) and atol > 0 and rtol > 0):
            return False
        with np.errstate(over="ignore", invalid="ignore"):
            difference = np.abs(actual - reference)
            allowance = atol + rtol * np.maximum(np.abs(actual), np.abs(reference))
        return bool(np.all(np.isfinite(difference) & np.isfinite(allowance)
                           & (difference <= allowance)))

    fixtures = [("N = 1\nD = 2, H = 2", (1, 2, 2)), ("N = 3\nD = 2, H = 2", (3, 2, 2)), ("N = 3\nD = 2, H = 4", (3, 2, 4))]
    faults = [None, "missing bias sum", "double average", "misplaced transpose"]
    table = []
    for fault in faults:
        rng = np.random.default_rng(3)  # identical numerical fixtures across fault rows
        row = []
        for _, (N, D, H) in fixtures:
            X, T = rng.standard_normal((N, D)), rng.standard_normal((N, H))
            W, b = rng.standard_normal((H, D)), rng.standard_normal((1, H))
            ref_W, ref_b = nudged(W, b, X, T)
            got_W, got_b = gradients(W, b, X, T, fault)
            if got_W.shape != W.shape:
                row.append("shape error")
            else:
                row.append("passes" if passes(got_W, ref_W) and passes(got_b, ref_b) else "DETECTED")
        table.append(row)
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    _blank(ax, (0, 17), (0, 9), "Which test fixture catches which deliberate fault in the affine-layer gradient?\n"
           "A fault that 'passes' (hatched) is invisible to that fixture", size=11)
    ax.set_aspect("auto")
    for c, (name, _) in enumerate(fixtures):
        ax.text(7.2 + c * 3.2, 7.5, name, ha="center", va="center", fontsize=10.5)
    labels = ["no fault (correct code)", "missing bias sum", "double average", "misplaced transpose"]
    for r, (label, row) in enumerate(zip(labels, table)):
        y = 6.0 - r * 1.4
        ax.text(5.3, y, label, ha="right", va="center", fontsize=10.5)
        for c, cell in enumerate(row):
            bad = cell == "passes" and r > 0
            face = PALE_ORANGE if bad else (PALE_GREEN if cell in ("DETECTED", "shape error") or r == 0 else "white")
            ax.add_patch(Rectangle((5.7 + c * 3.2, y - 0.55), 3.0, 1.1, facecolor=face, edgecolor=BLACK,
                                   linewidth=2.4 if bad else 1.0, hatch="///" if bad else None))
            shown = {"passes": "passes" if r == 0 else "passes (MISSED)", "DETECTED": "detected",
                     "shape error": "shape error\n(caught earlier)"}[cell]
            ax.text(7.2 + c * 3.2, y, shown, ha="center", va="center", fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.85))
    ax.text(8.5, 0.5, "With N = 1 a sum over one example and a mean over one example are the same number, so two faults pass.",
            ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [("NN06_seed_jacobian.png", fig_seed_jacobian), ("NN06_broadcast_and_reduce.png", fig_broadcast_and_reduce),
            ("NN06_matmul_shapes.png", fig_matmul_shapes), ("NN06_matmul_entries.png", fig_matmul_entries),
            ("NN06_graph_shapes.png", fig_graph_shapes), ("NN06_scatter_add.png", fig_scatter_add),
            ("NN06_forward_vs_reverse.png", fig_forward_vs_reverse), ("NN06_audit_matrix.png", fig_audit_matrix)]
    paths = []
    for name, job in jobs:
        path = outdir / name
        job(plt, path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    import sys
    for made in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")):
        print(made)
