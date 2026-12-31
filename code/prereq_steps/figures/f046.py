"""f046.py -- figures for prereq lesson 046 (the multivariable chain rule and reverse mode).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a marker shape, a hatch pattern or a text label.
Each drawing function takes (plt, path, **settings) so the companion notebook can redraw a figure
with the reader's own numbers.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"
LIGHT = "#DDDDDD"


def _fmt(value) -> str:
    """A short label for a number: integers without a decimal point, others to three places."""
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.3g}"


def _grid(ax, x0, y0, rows, cols, cell, colour, hatch, label):
    """Draw a rows-by-cols grid of cells with its lower-left corner at (x0, y0)."""
    import matplotlib.patches as patches
    for i in range(rows):
        for j in range(cols):
            ax.add_patch(patches.Rectangle((x0 + j * cell, y0 + i * cell), cell, cell, facecolor=colour,
                                           alpha=0.35, edgecolor="black", hatch=hatch, linewidth=1.0))
    ax.text(x0 + cols * cell / 2, y0 - 0.12, label, ha="center", va="top", fontsize=10)


def _chain_shapes(plt, path: Path, sizes=(2, 3, 2, 1), names=("g", "f", "k")) -> Path:
    """Boxes for the spaces of a chain of maps, the Jacobian grid of each map, and the product order."""
    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    n_maps = len(names)
    colours = [BLUE, ORANGE, GREEN, PURPLE]
    hatches = ["//", "..", "xx", "\\\\"]
    cell = 0.32
    xs = [1.0 + 3.4 * i for i in range(len(sizes))]
    top = 5.6
    for i, size in enumerate(sizes):
        ax.add_patch(plt.Rectangle((xs[i] - 0.55, top - 0.45), 1.1, 0.9, facecolor="white", edgecolor="black",
                                   linewidth=1.8))
        role = "input" if i == 0 else ("output" if i == len(sizes) - 1 else "intermediate")
        ax.text(xs[i], top, f"{size} number" + ("s" if size != 1 else ""), ha="center", va="center", fontsize=11)
        ax.text(xs[i], top + 0.62, role, ha="center", va="bottom", fontsize=10, color=GREY)
    for i in range(n_maps):
        ax.annotate("", xy=(xs[i + 1] - 0.6, top), xytext=(xs[i] + 0.6, top),
                    arrowprops=dict(arrowstyle="->", color="black", linewidth=1.8))
        mid = (xs[i] + xs[i + 1]) / 2
        ax.text(mid, top + 0.12, names[i], ha="center", va="bottom", fontsize=13, fontweight="bold")
        rows, cols = sizes[i + 1], sizes[i]
        _grid(ax, mid - cols * cell / 2, top - 0.75 - rows * cell, rows, cols, cell, colours[i], hatches[i],
              f"J_{names[i]}: {rows} by {cols}\n(outputs by inputs)")
    ax.text(0.3, 3.25, "The product, last function on the left:", ha="left", va="center", fontsize=11)
    x = 1.4
    base = 0.75
    positions = []
    for i in reversed(range(n_maps)):
        rows, cols = sizes[i + 1], sizes[i]
        _grid(ax, x, base, rows, cols, cell, colours[i], hatches[i], f"J_{names[i]}\n{rows} × {cols}")
        positions.append((x, rows, cols))
        x += cols * cell + 1.25
    for a in range(len(positions) - 1):
        xa, rows_a, cols_a = positions[a]
        xb, rows_b, cols_b = positions[a + 1]
        left = xa + cols_a * cell
        ax.annotate("", xy=(xb - 0.05, base + 1.45), xytext=(left + 0.05, base + 1.45),
                    arrowprops=dict(arrowstyle="<->", color=RED, linewidth=1.5))
        ax.text((left + xb) / 2, base + 1.55, f"inner sizes agree:\n{cols_a} and {rows_b}", ha="center", va="bottom",
                fontsize=9, color=RED)
        ax.text((left + xb) / 2, base + 0.35, "times", ha="center", va="center", fontsize=10)
    ax.text(x - 0.6, base + 0.35, "=", ha="center", va="center", fontsize=16)
    _grid(ax, x, base, sizes[-1], sizes[0], cell, LIGHT, "", f"whole chain\n{sizes[-1]} × {sizes[0]}")
    ax.set_xlim(0, 12.6)
    ax.set_ylim(-0.3, 6.9)
    ax.axis("off")
    ax.set_title("The chain rule as a product of Jacobians: each grid is outputs by inputs, "
                 "and neighbouring inner sizes must agree", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _push_forward_pull_back(plt, path: Path, direction=(1.0, -1.0)) -> Path:
    """Two lanes over the lesson's two-map chain: a tangent pushed forward, an adjoint pulled back."""
    A = ((1.0, 1.0), (2.0, 1.0))
    B = (6.0, 3.0)
    v = direction
    Av = (A[0][0] * v[0] + A[0][1] * v[1], A[1][0] * v[0] + A[1][1] * v[1])
    BAv = B[0] * Av[0] + B[1] * Av[1]
    xbar = (A[0][0] * B[0] + A[1][0] * B[1], A[0][1] * B[0] + A[1][1] * B[1])
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    xs = [1.6, 6.2, 10.8]
    labels = ["input (x, y)\n= (1, 2)", "intermediate (u, v)\n= g(x, y) = (3, 2)", "output\nf(u, v) = 15"]
    for x, label in zip(xs, labels):
        ax.add_patch(plt.Rectangle((x - 1.25, 2.55), 2.5, 1.1, facecolor="white", edgecolor="black", linewidth=1.8))
        ax.text(x, 3.1, label, ha="center", va="center", fontsize=11)
    for a, b, name in [(0, 1, "g"), (1, 2, "f")]:
        ax.annotate("", xy=(xs[b] - 1.3, 3.1), xytext=(xs[a] + 1.3, 3.1),
                    arrowprops=dict(arrowstyle="->", color="black", linewidth=1.5))
        ax.text((xs[a] + xs[b]) / 2, 3.2, name, ha="center", va="bottom", fontsize=13, fontweight="bold")
    top = 4.9
    ax.text(0.2, top + 0.75, "Forward mode (top lane, left to right): push one input direction through",
            ha="left", va="center", fontsize=11, color=BLUE, fontweight="bold")
    forward_text = [f"direction v\n= ({_fmt(v[0])}, {_fmt(v[1])})", f"A v\n= ({_fmt(Av[0])}, {_fmt(Av[1])})",
                    f"B (A v)\n= {_fmt(BAv)}"]
    for x, text in zip(xs, forward_text):
        ax.text(x, top, text, ha="center", va="center", fontsize=11, color=BLUE,
                bbox=dict(facecolor="white", edgecolor=BLUE, pad=4))
    for a, b, name in [(0, 1, "multiply by A = J_g"), (1, 2, "multiply by B = J_f")]:
        ax.annotate("", xy=(xs[b] - 1.05, top), xytext=(xs[a] + 1.05, top),
                    arrowprops=dict(arrowstyle="->", color=BLUE, linewidth=2.2))
        ax.text((xs[a] + xs[b]) / 2, top + 0.12, name, ha="center", va="bottom", fontsize=10, color=BLUE)
    bottom = 1.3
    ax.text(0.2, bottom - 0.8, "Reverse mode (bottom lane, right to left): pull one output sensitivity back",
            ha="left", va="center", fontsize=11, color=RED, fontweight="bold")
    reverse_text = [f"x bar = Aᵀ z bar\n= ({_fmt(xbar[0])}, {_fmt(xbar[1])})",
                    f"z bar = Bᵀ · 1\n= ({_fmt(B[0])}, {_fmt(B[1])})", "seed\n= 1"]
    for x, text in zip(xs, reverse_text):
        ax.text(x, bottom, text, ha="center", va="center", fontsize=11, color=RED,
                bbox=dict(facecolor="white", edgecolor=RED, pad=4, linestyle="--"))
    for a, b, name in [(2, 1, "multiply by Bᵀ"), (1, 0, "multiply by Aᵀ")]:
        ax.annotate("", xy=(xs[b] + 1.25, bottom), xytext=(xs[a] - 1.25, bottom),
                    arrowprops=dict(arrowstyle="->", color=RED, linewidth=2.2, linestyle="--"))
        ax.text((xs[a] + xs[b]) / 2, bottom + 0.12, name, ha="center", va="bottom", fontsize=10, color=RED)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("Same chain, two directions of travel: a change goes forward through J, "
                 "a sensitivity comes back through Jᵀ", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


_POS = {"x": (0.6, 1.5), "q": (3.0, 2.6), "r": (5.6, 3.5), "s": (5.6, 1.1), "L": (8.2, 2.3)}


def _lesson_graph(x=2.0):
    """Forward values, edges (parent, child, local derivative, curvature) and adjoints of the lesson's graph."""
    values = {"x": x, "q": x * x, "r": 3 * x * x, "s": x * x + x, "L": 4 * x * x + x}
    edges = [("x", "q", x, 0.28), ("x", "q", x, -0.28), ("q", "r", 3.0, 0.0), ("q", "s", 1.0, 0.0),
             ("x", "s", 1.0, 0.2), ("r", "L", 1.0, 0.0), ("s", "L", 1.0, 0.0)]
    adjoints = {"L": 1.0, "r": 1.0, "s": 1.0, "q": 4.0, "x": 8 * x + 1}
    return values, edges, adjoints


def _draw_graph(ax, node_text, edges, edge_labels=True, backward=False, highlight=None, node_colour="white",
                fontsize=11, radius=0.52):
    """Draw the lesson's graph on ax. highlight is a set of edge indices to draw thick."""
    import matplotlib.patches as patches
    for index, (parent, child, local, bend) in enumerate(edges):
        (x0, y0), (x1, y1) = _POS[parent], _POS[child]
        length = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        start = (x0 + radius * ux, y0 + radius * uy)
        end = (x1 - radius * ux, y1 - radius * uy)
        thick = highlight is not None and index in highlight
        colour = RED if thick else (GREY if highlight is not None else "black")
        width = 3.4 if thick else (1.0 if highlight is not None else 1.6)
        a, b = (end, start) if backward else (start, end)
        sign = -1 if backward else 1
        arrow = patches.FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={sign * bend}", arrowstyle="-|>",
                                        mutation_scale=16, color=colour, linewidth=width,
                                        linestyle="--" if backward else "-", zorder=2)
        ax.add_patch(arrow)
        if edge_labels:
            mx = (x0 + x1) / 2 + 0.5 * bend * (y1 - y0)
            my = (y0 + y1) / 2 - 0.5 * bend * (x1 - x0)
            ax.text(mx, my, _fmt(local), ha="center", va="center", fontsize=fontsize - 1,
                    bbox=dict(facecolor="white", edgecolor=colour, pad=2), zorder=3)
    for name, (x, y) in _POS.items():
        ax.add_patch(plt_circle(x, y, radius, node_colour))
        ax.text(x, y, node_text[name], ha="center", va="center", fontsize=fontsize, zorder=5)
    ax.set_xlim(-0.3, 9.2)
    ax.set_ylim(-0.1, 4.6)
    ax.set_aspect("equal")
    ax.axis("off")


def plt_circle(x, y, radius, colour):
    """A node circle (kept as a helper so the drawing code above reads in one piece)."""
    import matplotlib.patches as patches
    return patches.Circle((x, y), radius, facecolor=colour, edgecolor="black", linewidth=1.6, zorder=4)


def _graph_values_and_adjoints(plt, path: Path, x=2.0) -> Path:
    """The lesson's graph twice: forward values with local derivatives, then adjoints with their sums."""
    values, edges, adjoints = _lesson_graph(x)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    forward_text = {name: f"{name}\n{_fmt(value)}" for name, value in values.items()}
    _draw_graph(axes[0], forward_text, edges)
    ops = {"x": "input", "q": "q = x · x", "r": "r = 3 · q", "s": "s = q + x", "L": "L = r + s"}
    for name, (px, py) in _POS.items():
        axes[0].text(px, py + 0.66, ops[name], ha="center", va="bottom", fontsize=9, color=GREY)
    axes[0].set_title("Forward pass: each node holds its value;\neach arrow carries its local derivative (boxed)",
                      fontsize=11)
    backward_text = {name: f"{name} bar\n{_fmt(adjoints[name])}" for name in values}
    _draw_graph(axes[1], backward_text, edges, backward=True, node_colour="#FBE9D0")
    lx = x
    sums = {"L": "seed 1", "r": "1·1", "s": "1·1", "q": "1·3 + 1·1",
            "x": f"4·{_fmt(lx)} + 4·{_fmt(lx)} + 1·1"}
    for name, (px, py) in _POS.items():
        above = name == "q"
        axes[1].text(px, py + 0.66 if above else py - 0.66, sums[name], ha="center",
                     va="bottom" if above else "top", fontsize=9, color=RED,
                     bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=6)
    axes[1].set_title("Reverse pass: adjoints travel against the arrows (dashed),\n"
                      "each multiplied by the boxed number, and they add at a parent", fontsize=11)
    fig.suptitle(f"q = x², r = 3q, s = q + x, L = r + s at x = {_fmt(x)}: forward values and adjoints", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _five_paths(plt, path: Path, x=2.0) -> Path:
    """Small multiples: each path from x to L drawn thick, titled with its product."""
    values, edges, adjoints = _lesson_graph(x)
    paths = [((0, 2, 5), "x → q (first) → r → L"), ((1, 2, 5), "x → q (second) → r → L"),
             ((0, 3, 6), "x → q (first) → s → L"), ((1, 3, 6), "x → q (second) → s → L"),
             ((4, 6), "x → s → L")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    total = 0.0
    names = {name: name for name in values}
    for ax, (indices, label) in zip(axes.flat, paths):
        product = 1.0
        factors = []
        for index in indices:
            product *= edges[index][2]
            factors.append(_fmt(edges[index][2]))
        total += product
        _draw_graph(ax, names, edges, highlight=set(indices), fontsize=10)
        ax.set_title(f"{label}\nproduct {' · '.join(factors)} = {_fmt(product)}", fontsize=10)
    last = axes.flat[5]
    last.axis("off")
    products = []
    for indices, _ in paths:
        p = 1.0
        for index in indices:
            p *= edges[index][2]
        products.append(_fmt(p))
    last.text(0.5, 0.62, "Sum over the five paths:", ha="center", va="center", fontsize=13)
    last.text(0.5, 0.45, " + ".join(products) + f" = {_fmt(total)}", ha="center", va="center", fontsize=15,
              fontweight="bold")
    last.text(0.5, 0.25, f"the reverse sweep's answer:\nx bar = {_fmt(adjoints['x'])}", ha="center", va="center",
              fontsize=12, color=RED)
    fig.suptitle("The derivative of L with respect to x is the sum, over every path from x to L, "
                 "of the product of the local derivatives along it (thick arrows)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _topological_sweep(plt, path: Path) -> Path:
    """The engine's six nodes in topological order, and the right-to-left sweep with completed adjoints."""
    import matplotlib.patches as patches
    order = ["three", "x", "q", "r", "s", "L"]
    values = {"three": 3, "x": 2, "q": 4, "r": 12, "s": 6, "L": 18}
    adjoints = {"three": 4, "x": 17, "q": 4, "r": 1, "s": 1, "L": 1}
    edges = [("x", "q", 0.9), ("x", "q", 0.55), ("three", "r", 1.05), ("q", "r", 0.5), ("q", "s", 0.75),
             ("x", "s", 1.3), ("r", "L", 0.8), ("s", "L", 0.45)]
    xpos = {name: 1.0 + 2.0 * i for i, name in enumerate(order)}
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for ax, backward in zip(axes, (False, True)):
        y = 0.0
        for parent, child, height in edges:
            x0, x1 = xpos[parent], xpos[child]
            a, b = ((x1 - 0.1, y + 0.58), (x0 + 0.1, y + 0.58)) if backward else ((x0 + 0.1, y + 0.58), (x1 - 0.1, y + 0.58))
            rad = (0.45 * height) if backward else (-0.45 * height)
            ax.add_patch(patches.FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                                 mutation_scale=14, color=RED if backward else "black",
                                                 linewidth=1.5, linestyle="--" if backward else "-"))
        for name in order:
            ax.add_patch(patches.Circle((xpos[name], y), 0.56, facecolor="#FBE9D0" if backward else "white",
                                        edgecolor="black", linewidth=1.6, zorder=4))
            text = f"{name}\n{values[name]}" if not backward else f"{name} bar\n{adjoints[name]}"
            ax.text(xpos[name], y, text, ha="center", va="center", fontsize=9, zorder=5)
        if backward:
            for turn, name in enumerate(reversed(order), start=1):
                ax.text(xpos[name], y - 0.7, f"turn {turn}", ha="center", va="top", fontsize=10, color=RED)
            ax.annotate("", xy=(xpos[order[0]] - 0.3, y - 1.35), xytext=(xpos[order[-1]] + 0.3, y - 1.35),
                        arrowprops=dict(arrowstyle="->", color=RED, linewidth=3))
            ax.text((xpos[order[0]] + xpos[order[-1]]) / 2, y - 1.5, "visiting direction of the reverse sweep",
                    ha="center", va="top", fontsize=11, color=RED)
            ax.set_title("Reverse sweep: visited right to left, a node has already heard from every node that used it;\n"
                         "the number in each node is its adjoint when its turn comes", fontsize=11)
        else:
            ax.annotate("", xy=(xpos[order[-1]] + 0.3, y - 0.95), xytext=(xpos[order[0]] - 0.3, y - 0.95),
                        arrowprops=dict(arrowstyle="->", color="black", linewidth=3))
            ax.text((xpos[order[0]] + xpos[order[-1]]) / 2, y - 1.1, "order of computation (a topological order)",
                    ha="center", va="top", fontsize=11)
            ax.set_title("Topological order: every node is to the right of its parents, so every arrow points right;\n"
                         "the number in each node is its forward value", fontsize=11)
        ax.set_xlim(0, 12)
        ax.set_ylim(-2.0, 2.3)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _cost_counts(plt, path: Path, sizes=(1, 2, 4, 8, 16, 32, 64, 128), rows=3, cols=5) -> Path:
    """Operation counts for a gradient by forward and reverse mode, and the column/row picture."""
    import matplotlib.patches as patches
    ns = list(sizes)
    evaluation = [2 * n for n in ns]
    forward = [4 * n * n for n in ns]
    reverse = [6 * n - 1 for n in ns]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    ax.loglog(ns, evaluation, ":", color=GREY, linewidth=2.5, marker="^", markersize=7,
              label="one evaluation of the function: 2n")
    ax.loglog(ns, reverse, "-", color=BLUE, linewidth=2.5, marker="s", markersize=7,
              label="gradient by reverse mode: 6n − 1")
    ax.loglog(ns, forward, "--", color=RED, linewidth=2.5, marker="o", markersize=7,
              label="gradient by forward mode (n passes): 4n²")
    ax.set_xlabel("number of inputs n", fontsize=11)
    ax.set_ylabel("counted operations for the full gradient", fontsize=11)
    ax.grid(which="both", alpha=0.3)
    ax.legend(fontsize=10, loc="upper left")
    ax.set_title("L = tanh(w₁x₁ + … + w_n x_n): reverse mode stays about 3 evaluations;\n"
                 "forward mode costs about 2n evaluations", fontsize=11)
    ax = axes[1]
    cell = 0.6
    for block, (title, mode) in enumerate([("one forward pass (seed at one input) fills one column", "column"),
                                           ("one reverse pass (seed at one output) fills one row", "row")]):
        y0 = 3.3 - block * 3.3
        for i in range(rows):
            for j in range(cols):
                chosen = (mode == "column" and j == 1) or (mode == "row" and i == 1)
                ax.add_patch(patches.Rectangle((1.2 + j * cell, y0 + (rows - 1 - i) * cell), cell, cell,
                                               facecolor=(RED if mode == "column" else BLUE) if chosen else "white",
                                               alpha=0.55 if chosen else 1.0, edgecolor="black",
                                               hatch=("//" if mode == "column" else "..") if chosen else "",
                                               linewidth=1.2))
        ax.text(1.2 + cols * cell / 2, y0 + rows * cell + 0.12, title, ha="center", va="bottom", fontsize=10)
        ax.text(1.05, y0 + rows * cell / 2, f"{rows} outputs\n(rows)", ha="right", va="center", fontsize=9)
        ax.text(1.2 + cols * cell / 2, y0 - 0.1, f"{cols} inputs (columns)", ha="center", va="top", fontsize=9)
        need = f"whole Jacobian: {cols} forward passes" if mode == "column" else f"whole Jacobian: {rows} reverse passes"
        ax.text(1.2 + cols * cell + 0.15, y0 + rows * cell / 2, need, ha="left", va="center", fontsize=9)
    ax.set_xlim(-0.3, 7.6)
    ax.set_ylim(-0.6, 6.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A Jacobian is outputs by inputs", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _dense_shapes(plt, path: Path, B=4, D=3, H=2) -> Path:
    """Rectangles in proportion to the shapes of the dense layer's arrays, forward and backward.

    The default sizes B=4, D=3, H=2 are three different numbers, so that no two arrays whose
    shapes differ in symbols are drawn with the same proportions (G and its transpose differ)."""
    import matplotlib.patches as patches
    unit = 0.42
    fig, ax = plt.subplots(figsize=(15, 6.8))

    def box(x, y, rows, cols, name, shape, colour, hatch):
        ax.add_patch(patches.Rectangle((x, y), cols * unit, rows * unit, facecolor=colour, alpha=0.35,
                                       edgecolor="black", hatch=hatch, linewidth=1.5))
        for i in range(1, rows):
            ax.plot([x, x + cols * unit], [y + i * unit, y + i * unit], color="black", linewidth=0.6)
        for j in range(1, cols):
            ax.plot([x + j * unit, x + j * unit], [y, y + rows * unit], color="black", linewidth=0.6)
        ax.text(x + cols * unit / 2, y + rows * unit + 0.1, name, ha="center", va="bottom", fontsize=12,
                fontweight="bold")
        ax.text(x + cols * unit / 2, y - 0.1, shape, ha="center", va="top", fontsize=10)
        return x + cols * unit

    def sign(x, y, text):
        ax.text(x, y, text, ha="center", va="center", fontsize=15)

    bottom = 0.7
    backward_label = bottom + max(B, D, H) * unit + 0.75
    top = backward_label + 1.35
    forward_label = top + max(B, D) * unit + 0.75
    ax.text(0.1, forward_label, "Forward:  A = X Wᵀ + b", ha="left", va="center", fontsize=12, fontweight="bold")
    x = 0.6
    e = box(x, top, B, D, "X", f"(B, D) = ({B}, {D})", BLUE, "//")
    sign(e + 0.4, top + B * unit / 2, "·")
    e2 = box(e + 0.8, top, D, H, "Wᵀ", f"(D, H) = ({D}, {H})", ORANGE, "..")
    sign(e2 + 0.9, top + B * unit / 2, "+")
    e3 = box(e2 + 1.8, top, 1, H, "b", f"(H) = ({H})\nadded to each row", GREEN, "xx")
    sign(e3 + 1.1, top + B * unit / 2, "=")
    box(e3 + 1.9, top, B, H, "A", f"(B, H) = ({B}, {H})", PURPLE, "\\\\")
    ax.text(e + 0.4, top - 0.75, "inner sizes of X and Wᵀ agree: D and D", ha="center", va="top", fontsize=9,
            color=RED)

    ax.text(0.1, backward_label, "Backward:  given G = ∂L/∂A, the same shape as A", ha="left", va="center",
            fontsize=12, fontweight="bold")
    x = 0.6
    e = box(x, bottom, H, B, "Gᵀ", f"(H, B)", PURPLE, "\\\\")
    sign(e + 0.3, bottom + H * unit / 2, "·")
    e = box(e + 0.6, bottom, B, D, "X", f"(B, D)", BLUE, "//")
    sign(e + 0.3, bottom + H * unit / 2, "=")
    e = box(e + 0.6, bottom, H, D, "gradient for W", f"(H, D): shape of W", ORANGE, "..")
    x = e + 1.0
    e = box(x, bottom, B, H, "G", f"(B, H)", PURPLE, "\\\\")
    sign(e + 0.3, bottom + B * unit / 2, "·")
    e = box(e + 0.6, bottom, H, D, "W", f"(H, D)", ORANGE, "..")
    sign(e + 0.3, bottom + B * unit / 2, "=")
    e = box(e + 0.6, bottom, B, D, "gradient for X", f"(B, D): shape of X", BLUE, "//")
    x = e + 1.0
    e = box(x, bottom, B, H, "G", "sum down\nthe batch", PURPLE, "\\\\")
    sign(e + 0.35, bottom + B * unit / 2, "→")
    box(e + 0.7, bottom, 1, H, "gradient for b", f"(H): shape of b", GREEN, "xx")
    ax.set_xlim(0, 15.2)
    ax.set_ylim(-0.3, forward_label + 0.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Dense layer: every gradient has the shape of the array it belongs to, "
                 "and that fixes where the transposes go", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _neuron_graph(plt, path: Path, x=2.0, w=0.5, b=-1.0, v=3.0, c=0.0, y=1.0) -> Path:
    """The one-neuron chain with forward values, local derivatives and adjoints."""
    import matplotlib.patches as patches
    a = w * x + b
    h = math.tanh(a)
    z = v * h + c
    loss = math.log(1.0 + math.exp(z)) - y * z
    delta = 1.0 / (1.0 + math.exp(-z)) - y
    bar = {"L": 1.0, "z": delta, "h": delta * v, "v": delta * h, "c": delta}
    bar["a"] = bar["h"] * (1 - h * h)
    bar["w"], bar["x"], bar["b"] = bar["a"] * x, bar["a"] * w, bar["a"]
    values = {"x": x, "w": w, "b": b, "v": v, "c": c, "a": a, "h": h, "z": z, "L": loss}
    pos = {"a": (3.2, 4.0), "h": (6.2, 4.0), "z": (9.2, 4.0), "L": (12.2, 4.0),
           "w": (1.0, 1.2), "x": (2.6, 1.2), "b": (4.2, 1.2), "v": (7.6, 1.2), "c": (9.6, 1.2)}
    edges = [("w", "a", x), ("x", "a", w), ("b", "a", 1.0), ("a", "h", 1 - h * h), ("h", "z", v),
             ("v", "z", h), ("c", "z", 1.0), ("z", "L", delta)]
    ops = {"a": "a = w·x + b", "h": "h = tanh(a)", "z": "z = v·h + c", "L": "L = ln(1 + eᶻ) − y·z"}
    fig, ax = plt.subplots(figsize=(14, 6.4))
    radius = 0.62
    for parent, child, local in edges:
        (x0, y0), (x1, y1) = pos[parent], pos[child]
        length = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        ax.add_patch(patches.FancyArrowPatch((x0 + radius * ux, y0 + radius * uy), (x1 - radius * ux, y1 - radius * uy),
                                             arrowstyle="-|>", mutation_scale=16, color="black", linewidth=1.6))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, _fmt(local), ha="center", va="center", fontsize=10,
                bbox=dict(facecolor="white", edgecolor="black", pad=2), zorder=3)
    for name, (px, py) in pos.items():
        side = name in ("w", "x", "b", "v", "c")
        ax.add_patch(patches.Circle((px, py), radius, facecolor="#E8F1FA" if side else "white", edgecolor="black",
                                    linewidth=1.6, zorder=4))
        ax.text(px, py + 0.14, f"{name} = {_fmt(values[name])}", ha="center", va="center", fontsize=10, zorder=5)
        ax.text(px, py - 0.22, f"bar {_fmt(bar[name])}", ha="center", va="center", fontsize=10, color=RED, zorder=5)
        if not side:
            ax.text(px, py + radius + 0.12, ops[name], ha="center", va="bottom", fontsize=10, color=GREY)
    ax.annotate("", xy=(3.0, 5.6), xytext=(12.4, 5.6), arrowprops=dict(arrowstyle="->", color=RED, linewidth=2.5))
    ax.text(7.7, 5.72, "adjoints (second line in each node, 'bar') are filled from right to left: "
            "multiply by each boxed number on the way", ha="center", va="bottom", fontsize=10, color=RED)
    ax.text(0.2, 0.15, "shaded circles: the input x and the parameters w, b, v, c;  "
            "boxed numbers: local derivatives on each arrow", ha="left", va="center", fontsize=10)
    ax.set_xlim(0, 13.4)
    ax.set_ylim(-0.2, 6.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("One neuron: forward values (first line) and adjoints (second line); "
                 "each parameter's derivative is the product of the boxes on its path to L", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 046 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _chain_shapes(plt, outdir / "046_chain_shapes.png"),
        _push_forward_pull_back(plt, outdir / "046_push_forward_pull_back.png"),
        _graph_values_and_adjoints(plt, outdir / "046_graph_values_and_adjoints.png"),
        _five_paths(plt, outdir / "046_five_paths.png"),
        _topological_sweep(plt, outdir / "046_topological_sweep.png"),
        _cost_counts(plt, outdir / "046_cost_counts.png"),
        _dense_shapes(plt, outdir / "046_dense_shapes.png"),
        _neuron_graph(plt, outdir / "046_neuron_graph.png"),
    ]
