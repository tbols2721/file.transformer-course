"""f061.py -- figures for prereq lesson 061 (array storage, shapes, strides and indexing).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a thick border or a text label.
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#BBBBBB"
PALE = "#F4F4F4"


def _strides(shape):
    out, step = [0] * len(shape), 1
    for axis in range(len(shape) - 1, -1, -1):
        out[axis] = step
        step *= shape[axis]
    return tuple(out)


def _cell(ax, x, y, text, face=PALE, hatch=None, bold=False, size=11, edge="black", lw=1.0):
    ax.add_patch(__import__("matplotlib").patches.Rectangle((x, y), 1, 1, facecolor=face, edgecolor=edge,
                                                             hatch=hatch, linewidth=lw))
    ax.text(x + 0.5, y + 0.5, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2) if hatch else None)


def _clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _flat_and_grid(plt, path: Path, shape=(2, 3, 4), index=(1, 0, 2)) -> Path:
    """The grid view (one block per value of axis 0) above the flat buffer, one index highlighted."""
    d0, d1, d2 = shape
    s = _strides(shape)
    target = sum(i * k for i, k in zip(index, s))
    total = d0 * d1 * d2
    fig, ax = plt.subplots(figsize=(13, 6.4))
    gap = 2.0
    block_w = d2 + gap
    x_start = (total - (d0 * d2 + (d0 - 1) * gap)) / 2
    top = 5.0
    for i in range(d0):
        x0 = x_start + i * block_w
        ax.text(x0 + d2 / 2, top + d1 + 0.95, f"i = {i}: flat positions {i * s[0]} to {i * s[0] + s[0] - 1}",
                ha="center", fontsize=11)
        for k in range(d2):
            ax.text(x0 + k + 0.5, top + d1 + 0.25, f"k={k}", ha="center", fontsize=9)
        for j in range(d1):
            ax.text(x0 - 0.2, top + d1 - 1 - j + 0.5, f"j={j}", ha="right", va="center", fontsize=9)
            for k in range(d2):
                pos = i * s[0] + j * s[1] + k * s[2]
                hit = (i, j, k) == tuple(index)
                _cell(ax, x0 + k, top + d1 - 1 - j, str(pos), face=ORANGE if hit else PALE,
                      hatch="//" if hit else None, bold=hit, lw=2.5 if hit else 1.0)
    ax.text(total / 2, top - 0.75, "the grid view: each cell shows the flat position that its index (i, j, k) refers to",
            ha="center", fontsize=11)
    for t in range(total):
        hit = t == target
        blockstart = (t % s[0]) == 0
        _cell(ax, t, 1.6, str(t), face=ORANGE if hit else PALE, hatch="//" if hit else None, bold=hit, size=9,
              lw=2.5 if hit else 1.0)
        if blockstart:
            ax.plot([t, t], [1.3, 2.9], color="black", linewidth=2.5)
    ax.plot([total, total], [1.3, 2.9], color="black", linewidth=2.5)
    ax.text(total / 2, 3.15, "the flat buffer: one row of numbered positions (thick bars: where axis 0 moves on)",
            ha="center", fontsize=11)
    # stride arrows under the buffer
    y = 1.0
    ax.annotate("", xy=(s[0] + 0.5, y), xytext=(0.5, y), arrowprops=dict(arrowstyle="->", color=BLUE, lw=2))
    ax.text((s[0] + 1) / 2, y - 0.5, f"i + 1 moves {s[0]} positions (stride {s[0]})", ha="center", color=BLUE, fontsize=11)
    y2 = -0.3
    ax.annotate("", xy=(s[0] + s[1] + 0.5, y2), xytext=(s[0] + 0.5, y2),
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=2, linestyle="--"))
    ax.text(s[0] + s[1] / 2 + 0.5, y2 - 0.5, f"j + 1 moves {s[1]} (stride {s[1]})", ha="center", color=GREEN, fontsize=11)
    ax.annotate("", xy=(s[0] + s[1] + 1.5, y), xytext=(s[0] + s[1] + 0.5, y),
                arrowprops=dict(arrowstyle="->", color=RED, lw=2, linestyle=":"))
    ax.text(s[0] + s[1] + 3.6, y - 0.5, f"k + 1 moves {s[2]} (stride {s[2]})", ha="center", color=RED, fontsize=11)
    terms = " + ".join(f"{i}·{k}" for i, k in zip(index, s))
    ax.set_title(f"Shape {shape}: index {tuple(index)} is flat position {terms} = {target}", fontsize=13)
    ax.set_xlim(-1.2, total + 0.6)
    ax.set_ylim(-1.3, top + d1 + 1.6)
    ax.set_aspect("equal")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _slice_view(plt, path: Path, shape=(4, 6), rows=(1, None, 2), cols=(0, None, 3)) -> Path:
    """Which flat positions a stepped slice a[r0::rk, c0::ck] reads: the base offset and the new strides."""
    n, m = shape
    rsel = list(range(n))[slice(*rows)]
    csel = list(range(m))[slice(*cols)]
    picked = {(i, j) for i in rsel for j in csel}
    base = rsel[0] * m + csel[0]
    s0 = (rsel[1] - rsel[0]) * m if len(rsel) > 1 else rows[2] * m
    s1 = (csel[1] - csel[0]) if len(csel) > 1 else cols[2]
    fig, ax = plt.subplots(figsize=(13, 6.6))
    x0 = (n * m - m) / 2
    top = 3.6
    for j in range(m):
        ax.text(x0 + j + 0.5, top + n + 0.2, f"col {j}", ha="center", fontsize=9)
    for i in range(n):
        ax.text(x0 - 0.2, top + n - 1 - i + 0.5, f"row {i}", ha="right", va="center", fontsize=9)
        for j in range(m):
            hit = (i, j) in picked
            _cell(ax, x0 + j, top + n - 1 - i, str(i * m + j), face=ORANGE if hit else PALE,
                  hatch="//" if hit else None, bold=hit, lw=2.5 if hit else 1.0)
    for t in range(n * m):
        hit = divmod(t, m) in picked
        _cell(ax, t, 0.8, str(t), face=ORANGE if hit else PALE, hatch="//" if hit else None, bold=hit, size=9,
              lw=2.5 if hit else 1.0)
    ax.text(n * m / 2, 2.25, "the same buffer, flat: the view owns no numbers, it only knows where to start and how far to step",
            ha="center", fontsize=11)
    ax.annotate("", xy=(base + 0.5, 0.75), xytext=(0.5, 0.75) if base else (0.5, 0.2),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=2))
    ax.text(base / 2 + 0.5, 0.05, f"base offset {base}", ha="center", color=BLUE, fontsize=11)
    ax.annotate("", xy=(base + s1 + 0.5, -0.45), xytext=(base + 0.5, -0.45),
                arrowprops=dict(arrowstyle="->", color=RED, lw=2, linestyle=":"))
    ax.text(base + s1 / 2 + 0.5, -1.1, f"view axis 1: stride {s1}", ha="center", color=RED, fontsize=11)
    ax.annotate("", xy=(base + s0 + 0.5, -1.6), xytext=(base + 0.5, -1.6),
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=2, linestyle="--"))
    ax.text(base + s0 / 2 + 0.5, -2.25, f"view axis 0: stride {s0}", ha="center", color=GREEN, fontsize=11)

    def txt(t):
        a, b, c = t
        return f"{'' if a in (0, None) else a}:{'' if b is None else b}:{c}"
    ax.set_title(f"a = arange({n * m}).reshape({n}, {m});  the view a[{txt(rows)}, {txt(cols)}] has shape "
                 f"({len(rsel)}, {len(csel)}), base offset {base}, element strides ({s0}, {s1})", fontsize=12)
    ax.set_xlim(-1.5, n * m + 0.6)
    ax.set_ylim(-2.8, top + n + 0.9)
    ax.set_aspect("equal")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _transpose_walk(plt, path: Path, shape=(2, 3)) -> Path:
    """Reading order through the flat buffer: the array itself, its reshape, and its transpose."""
    from matplotlib.patches import FancyArrowPatch
    n, m = shape
    total = n * m
    orders = [
        (f"a, shape ({n}, {m}), strides ({m}, 1)", [i * m + j for i in range(n) for j in range(m)], BLUE, "-"),
        (f"a.reshape({m}, {n}), strides ({n}, 1)", list(range(total)), GREEN, "--"),
        (f"a.T, shape ({m}, {n}), strides (1, {m})", [i * m + j for j in range(m) for i in range(n)], RED, ":"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2))
    for ax, (label, order, colour, style) in zip(axes, orders):
        for t in range(total):
            _cell(ax, t * 1.6, 0, str(t), size=13)
            ax.text(t * 1.6 + 0.5, -0.35, f"read #{order.index(t) + 1}", ha="center", va="top", fontsize=10)
        for a, b in zip(order, order[1:]):
            xa, xb = a * 1.6 + 0.5, b * 1.6 + 0.5
            rad = -0.5 if xb > xa else 0.5
            if abs(b - a) == 1 and b > a:
                rad = -0.9
            ax.add_patch(FancyArrowPatch((xa, 1.05), (xb, 1.05), connectionstyle=f"arc3,rad={rad}",
                                         arrowstyle="->", mutation_scale=16, color=colour, linewidth=2,
                                         linestyle=style))
        jumps = [b - a for a, b in zip(order, order[1:])]
        contiguous = all(j == 1 for j in jumps)
        ax.set_title(f"{label}\nreads positions {order}; jumps {jumps}: "
                     f"{'contiguous' if contiguous else 'NOT contiguous'}", fontsize=11)
        ax.set_xlim(-0.4, total * 1.6)
        ax.set_ylim(-1.1, 3.4)
        ax.set_aspect("equal")
        _clean(ax)
    axes[-1].set_xlabel("flat position in the one shared buffer (the box) and the order in which the view reads it",
                        fontsize=11)
    fig.suptitle("Reshape keeps the walk through the buffer; transpose changes the walk", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _index_kinds(plt, path: Path) -> Path:
    """Basic slices give views; advanced indexing copies, even for regular flat positions."""
    n, m = 4, 5
    panels = [
        ("a[1:3, 1:4]\nbasic slice: VIEW", {(i, j) for i in (1, 2) for j in (1, 2, 3)},
         "offset 6, strides (5, 1)", GREEN, "//"),
        ("a[::2, ::-2]\nstepped slice: VIEW", {(i, j) for i in (0, 2) for j in (4, 2, 0)},
         "offset 4, strides (10, -2)", GREEN, "//"),
        ("a[a % 3 == 0]\nboolean mask: COPY", {(i, j) for i in range(n) for j in range(m) if (i * m + j) % 3 == 0},
         "flat positions step by 3; mask still copies", RED, "xx"),
        ("a[[0, 3, 3], [1, 4, 0]]\ninteger arrays: COPY", {(0, 1), (3, 4), (3, 0)},
         "positions 1, 19, 15: not evenly spaced", RED, "xx"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.9))
    for ax, (title, picked, note, colour, hatch) in zip(axes, panels):
        for i in range(n):
            for j in range(m):
                hit = (i, j) in picked
                _cell(ax, j, n - 1 - i, str(i * m + j), face=colour if hit else PALE, hatch=hatch if hit else None,
                      bold=hit, lw=2.5 if hit else 1.0)
        ax.set_title(title, fontsize=11)
        ax.text(m / 2, -0.35, note, ha="center", va="top", fontsize=10)
        ax.set_xlim(-0.2, m + 0.2)
        ax.set_ylim(-1.0, n + 0.2)
        ax.set_aspect("equal")
        _clean(ax)
    fig.suptitle("a = arange(20).reshape(4, 5): basic slices give views; masks and integer arrays copy on a read\n"
                 "(hatch // = view of a's buffer, hatch xx = values copied into a new buffer; numbers are flat positions)",
                 fontsize=12)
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
        _flat_and_grid(plt, outdir / "061_flat_and_grid.png"),
        _slice_view(plt, outdir / "061_slice_view.png"),
        _transpose_walk(plt, outdir / "061_transpose_walk.png"),
        _index_kinds(plt, outdir / "061_index_kinds.png"),
    ]
