"""f064.py -- figures for prereq lesson 064 (NumPy dtypes, ownership and numerical contracts).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a marker shape, a line style or a text label.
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


def _int8_wheel(plt, path: Path, start=120, factor=2) -> Path:
    """The 256 int8 values on a circle: counting past 127 continues at -128."""
    fig, ax = plt.subplots(figsize=(8.2, 8.2))

    def angle(value):                       # 0 at the top, values increase clockwise
        return math.pi / 2 - 2 * math.pi * (value % 256) / 256

    def point(value, radius=1.0):
        return radius * math.cos(angle(value)), radius * math.sin(angle(value))

    for value in range(-128, 128):
        x0, y0 = point(value, 0.97)
        x1, y1 = point(value, 1.03 if value % 16 else 1.07)
        ax.plot([x0, x1], [y0, y1], color=BLUE if value >= 0 else ORANGE, linewidth=0.8 if value % 16 else 1.8)
    for value in (0, 32, 64, 96, 127, -128, -96, -64, -32, -1):
        x, y = point(value, 1.19)
        x += {0: 0.07, -1: -0.07, 127: 0.11, -128: -0.11}.get(value, 0.0)     # keep neighbours' labels apart
        ax.text(x, y, str(value), ha="center", va="center", fontsize=11,
                color=BLUE if value >= 0 else RED, fontweight="bold")
    ax.text(0.52, 0.0, "0 to 127\n(first bit 0)", ha="center", va="center", fontsize=11, color=BLUE)
    ax.text(-0.52, 0.0, "-128 to -1\n(first bit 1)", ha="center", va="center", fontsize=11, color=RED)

    true_result = start * factor
    stored = (true_result + 128) % 256 - 128
    steps = [start + t * (true_result - start) / 120 for t in range(121)]
    xs = [point(v, 0.82)[0] for v in steps]
    ys = [point(v, 0.82)[1] for v in steps]
    ax.plot(xs, ys, color=GREEN, linewidth=2.5, linestyle="--")
    ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-4], ys[-4]),
                arrowprops=dict(arrowstyle="->", color=GREEN, linewidth=2.5))
    sx, sy = point(start, 0.82)
    ax.plot([sx], [sy], marker="o", color=GREEN, markersize=9)
    ax.text(sx + 0.05, sy + 0.12, f"start: {start}", ha="left", va="center", fontsize=11, color=GREEN)
    ex, ey = point(stored, 0.82)
    ax.plot([ex], [ey], marker="s", color=GREEN, markersize=9)
    ax.text(ex + 0.07, ey - 0.02, f"stored: {stored}", ha="left", va="center", fontsize=11, color=GREEN)
    bx, by = point(127.5, 1.0)
    ax.plot([0.9 * bx, 1.12 * bx], [0.9 * by, 1.12 * by], color="black", linewidth=2.5)
    ax.text(0, -1.36, "the jump: 127 is followed by -128", ha="center", va="center", fontsize=11)
    ax.set_title(f"int8 arithmetic goes around a circle of 256 values\n"
                 f"{start} x {factor} = {true_result} in whole numbers; go {true_result - start} more steps from {start} "
                 f"and you stop at {true_result} - 256 = {stored}", fontsize=12)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.5, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _promotion_table(plt, path: Path,
                     names=("bool", "int8", "uint8", "int16", "int32", "int64", "uint64", "float16", "float32",
                            "float64")) -> Path:
    """np.result_type for every pair of dtypes, asked of NumPy when the figure is drawn."""
    import numpy as np

    n = len(names)
    fig, ax = plt.subplots(figsize=(12.5, 7.6))
    style = {"b": ("#DDDDDD", ""), "i": (BLUE, ""), "u": (ORANGE, "//"), "f": (GREEN, "..")}
    for r, left in enumerate(names):
        for c, right in enumerate(names):
            result = np.result_type(left, right)
            colour, hatch = style[result.kind]
            third_dtype = result.name not in (left, right)       # the result is neither operand's dtype
            ax.add_patch(plt.Rectangle((c, n - 1 - r), 1, 1, facecolor=colour, alpha=0.35, hatch=hatch,
                                       edgecolor="black", linewidth=2.6 if third_dtype else 0.6))
            ax.text(c + 0.5, n - 1 - r + 0.5, result.name, ha="center", va="center", fontsize=9.5,
                    fontweight="bold" if third_dtype else "normal",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    for i, name in enumerate(names):
        ax.text(i + 0.5, n + 0.15, name, ha="center", va="bottom", fontsize=10.5, rotation=30)
        ax.text(-0.15, n - 1 - i + 0.5, name, ha="right", va="center", fontsize=10.5)
    ax.text(n / 2, -0.45, "plain: signed integer result    striped: unsigned integer result    dotted: float result"
            "\nthick border and bold: result dtype differs from BOTH operands (not necessarily more bytes)", ha="center", va="top", fontsize=10)
    ax.set_title("np.result_type(row dtype, column dtype): the dtype NumPy gives the result of row + column",
                 fontsize=12, pad=38)
    ax.set_xlim(-1.6, n + 0.2)
    ax.set_ylim(-1.0, n + 1.0)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _boxes(ax, plt, x0, y0, values, colour, hatch="", width=1.0, labels=None):
    for i, value in enumerate(values):
        ax.add_patch(plt.Rectangle((x0 + i * width, y0), width, 0.8, facecolor=colour, alpha=0.35, hatch=hatch,
                                   edgecolor="black"))
        ax.text(x0 + (i + 0.5) * width, y0 + 0.4, str(value), ha="center", va="center", fontsize=11)
        if labels:
            ax.text(x0 + (i + 0.5) * width, y0 - 0.12, labels[i], ha="center", va="top", fontsize=8.5, color=GREY)


def _view_copy(plt, path: Path) -> Path:
    """Names, array objects and buffers for alias, basic-slice view, advanced-index copy and .copy()."""
    fig, ax = plt.subplots(figsize=(13, 6.4))
    values = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    _boxes(ax, plt, 1.0, 3.0, values, BLUE, labels=[f"byte {8 * i}" for i in range(6)])
    ax.text(0.9, 3.4, "buffer 1\n(48 bytes)", ha="right", va="center", fontsize=10.5, color=BLUE)
    for i in (1, 4):                                         # the column a[:, 1]
        ax.add_patch(plt.Rectangle((1.0 + i, 3.0), 1.0, 0.8, fill=False, edgecolor=RED, linewidth=3))
    _boxes(ax, plt, 9.0, 3.0, [1.0, 4.0], ORANGE, hatch="//")
    ax.text(10.0, 2.7, "buffer 2 (16 bytes)", ha="center", va="top", fontsize=10.5, color="#8a5d00")
    _boxes(ax, plt, 1.0, 0.4, values, GREEN, hatch="..")
    ax.text(0.9, 0.8, "buffer 3\n(48 bytes)", ha="right", va="center", fontsize=10.5, color=GREEN)

    def name(x, y, text, target, colour, style="-"):
        ax.text(x, y, text, ha="center", va="center", fontsize=10.5, family="monospace",
                bbox=dict(boxstyle="round", facecolor="white", edgecolor=colour))
        ax.annotate("", xy=target, xytext=(x, y - 0.28 if target[1] < y else y + 0.28),
                    arrowprops=dict(arrowstyle="->", color=colour, linewidth=1.8, linestyle=style))

    name(1.6, 5.6, "a", (2.0, 3.85), BLUE)
    name(3.3, 5.6, "alias = a", (3.0, 3.85), BLUE)
    name(7.3, 5.6, "column = a[:, 1:2]\n(view: shape (2,1), strides (24,8), start byte 8)", (2.5, 3.85), RED, "--")
    name(11.9, 5.6, "selected = a[:, [1]]\n(copy)", (10.0, 3.85), "#8a5d00")
    name(5.0, 2.0, "snapshot = a.copy()", (4.0, 1.25), GREEN)
    ax.text(8.0, 1.25, "A write changes buffer 1.\n"
            "a and alias see every changed entry.\n"
            "column sees only original entries (0, 1) and (1, 1).\n"
            "selected and snapshot have independent buffers\n"
            "and do not observe these writes.", ha="left", va="center", fontsize=10)
    ax.text(4.0, 2.45, "red outline: the two entries column can reach", ha="center", va="center", fontsize=9.5,
            color=RED)
    ax.set_title("One buffer, several arrays: an alias and a view share storage; an advanced-index read and "
                 ".copy() do not", fontsize=12)
    ax.set_xlim(-0.8, 13.6)
    ax.set_ylim(-0.1, 6.5)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _strides(plt, path: Path) -> Path:
    """One 48-byte buffer and the order in which three views visit it."""
    fig, ax = plt.subplots(figsize=(13, 6.6))
    values = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    _boxes(ax, plt, 0.0, 4.6, values, BLUE, width=2.0, labels=[f"bytes {8 * i}-{8 * i + 7}" for i in range(6)])
    ax.text(6.0, 5.75, "the buffer: six float64 entries, eight bytes each", ha="center", va="center", fontsize=11)
    rows = [
        ("a            shape (2,3), strides (24, 8), start byte 0", [0, 8, 16, 24, 32, 40], BLUE, "-", "o"),
        ("a.T          shape (3,2), strides (8, 24), start byte 0", [0, 24, 8, 32, 16, 40], RED, "--", "s"),
        ("a[:, ::-1]   shape (2,3), strides (24, -8), start byte 16", [16, 8, 0, 40, 32, 24], GREEN, ":", "h"),
    ]
    for r, (label, offsets, colour, style, marker) in enumerate(rows):
        y = 3.3 - r * 1.35
        ax.text(-0.1, y + 0.42, label, ha="left", va="center", fontsize=10.5, family="monospace", color=colour)
        xs = [offset / 8 * 2.0 + 1.0 for offset in offsets]
        for step, x in enumerate(xs):
            ax.plot([x], [y], marker=marker, color=colour, markersize=17, markerfacecolor="white",
                    markeredgewidth=1.8)
            ax.text(x, y, str(step + 1), ha="center", va="center", fontsize=9.5, color=colour, fontweight="bold")
        ax.plot([0.0, 12.0], [y, y], color=colour, linestyle=style, linewidth=0.8, alpha=0.6, zorder=0)
        jumps = [offsets[i + 1] - offsets[i] for i in range(5)]
        ax.text(12.3, y, "byte jumps:\n" + ", ".join(f"{j:+d}" for j in jumps), ha="left", va="center", fontsize=9.5,
                color=colour)
    ax.text(6.0, -0.55, "Numbers 1 to 6 give the order in which each array's C-order traversal visits the buffer. "
            "Only the first row moves by a constant +8.", ha="center", va="center", fontsize=10.5)
    ax.set_title("Strides are byte steps: three arrays read the same 48 bytes in three orders", fontsize=12)
    ax.set_xlim(-0.3, 15.6)
    ax.set_ylim(-0.9, 6.1)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _broadcast_residual(plt, path: Path, target=(1.0, 2.0, 3.0)) -> Path:
    """prediction (N,1) minus target (N,): an N-by-N table instead of N residuals."""
    n = len(target)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]
    for i in range(n):
        ax.text(-0.75, n - 1 - i + 0.5, f"prediction[{i},0]\n= {target[i]:g}", ha="center", va="center", fontsize=10)
        for j in range(n):
            value = target[i] - target[j]
            intended = i == j
            ax.add_patch(plt.Rectangle((j, n - 1 - i), 1, 1, facecolor=GREEN if intended else RED,
                                       hatch="" if intended else "xx", alpha=0.3, edgecolor="black"))
            ax.text(j + 0.5, n - 1 - i + 0.5, f"{target[i]:g} - {target[j]:g}\n= {value:g}", ha="center", va="center",
                    fontsize=11)
    for j in range(n):
        ax.text(j + 0.5, n + 0.25, f"target[{j}]\n= {target[j]:g}", ha="center", va="center", fontsize=10)
    wrong = sum((a - b) ** 2 for a in target for b in target)
    ax.set_title(f"shape ({n},1) minus shape ({n},): a ({n},{n}) table\n"
                 f"crossed cells compare different examples; sum of squares {wrong:g}, mean {wrong:g}/{n * n}",
                 fontsize=11)
    ax.set_xlim(-1.5, n + 0.1)
    ax.set_ylim(-0.1, n + 0.7)
    ax.axis("off")
    ax = axes[1]
    for i in range(n):
        ax.add_patch(plt.Rectangle((0, n - 1 - i), 1, 1, facecolor=GREEN, alpha=0.3, edgecolor="black"))
        ax.text(0.5, n - 1 - i + 0.5, f"{target[i]:g} - {target[i]:g}\n= 0", ha="center", va="center", fontsize=11)
        ax.text(-0.75, n - 1 - i + 0.5, f"prediction[{i},0]\n= {target[i]:g}", ha="center", va="center", fontsize=10)
    ax.text(0.5, n + 0.25, "target[:, None]\nshape " + f"({n},1)", ha="center", va="center", fontsize=10)
    ax.set_title(f"shape ({n},1) minus shape ({n},1): {n} residuals\none per example; mean square 0", fontsize=11)
    ax.set_xlim(-1.5, 1.6)
    ax.set_ylim(-0.1, n + 0.7)
    ax.axis("off")
    fig.suptitle("Broadcasting succeeded, and the loss is wrong: perfect predictions, two computations", fontsize=12)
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
        _int8_wheel(plt, outdir / "064_int8_wheel.png"),
        _promotion_table(plt, outdir / "064_promotion_table.png"),
        _view_copy(plt, outdir / "064_view_copy.png"),
        _strides(plt, outdir / "064_strides.png"),
        _broadcast_residual(plt, outdir / "064_broadcast_residual.png"),
    ]
