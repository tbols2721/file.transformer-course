"""f062.py -- figures for prereq lesson 062 (broadcasting, reductions and matrix derivatives).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a line style, a marker shape or a text label.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#999999"
PALE = "#F4F4F4"


def _cell(ax, x, y, text, face=PALE, hatch=None, bold=False, size=11, lw=1.0, alpha=1.0, w=1.0):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x, y), w, 1, facecolor=face, edgecolor="black", hatch=hatch, linewidth=lw, alpha=alpha))
    ax.text(x + w / 2, y + 0.5, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal",
            bbox=dict(facecolor="white", edgecolor="none", pad=2.5) if hatch else None)


def _clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _grid(ax, x0, y0, rows, face=PALE, real=None, hatch_copy="..", size=11):
    """Draw a table with its top-left corner at (x0, y0). real(i, j) says whether the cell is stored or a reuse."""
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            stored = True if real is None else real(i, j)
            _cell(ax, x0 + j, y0 - 1 - i, str(value), face=face if stored else "white",
                  hatch=None if stored else hatch_copy, lw=2.0 if stored else 0.8, size=size)


def _broadcast_align(plt, path: Path, col=(10, 20, 30), row=(1, 2, 3, 4)) -> Path:
    """A (3,1) column plus a (1,4) row: each is reused along its length-1 axis to fill a (3,4) grid."""
    n, m = len(col), len(row)
    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    top = n + 0.2
    # stored operands
    _grid(ax, 0, top, [[c] for c in col], face=ORANGE)
    ax.text(0.5, top + 0.25, f"a: shape ({n}, 1)", ha="center", fontsize=11)
    _grid(ax, 2.2, top, [list(row)], face=BLUE)
    ax.text(2.2 + m / 2, top + 0.25, f"b: shape (1, {m})", ha="center", fontsize=11)
    ax.text(3.2 + m / 2 - 1, top - 2.1, "stored entries:\nthick border, solid fill", ha="center", fontsize=10)
    # a broadcast
    x1 = 2.2 + m + 1.6
    _grid(ax, x1, top, [[c] * m for c in col], face=ORANGE, real=lambda i, j: j == 0)
    ax.text(x1 + m / 2, top + 0.25, f"a used as shape ({n}, {m})", ha="center", fontsize=11)
    ax.annotate("", xy=(x1 + m - 0.1, top - n - 0.35), xytext=(x1 + 0.1, top - n - 0.35),
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2))
    ax.text(x1 + m / 2, top - n - 0.95, "axis 1 had length 1:\nthe one column is reused", ha="center", fontsize=10)
    ax.text(x1 + m + 0.5, top - n / 2, "+", fontsize=22, ha="center", va="center")
    # b broadcast
    x2 = x1 + m + 1.0
    _grid(ax, x2, top, [list(row)] * n, face=BLUE, real=lambda i, j: i == 0)
    ax.text(x2 + m / 2, top + 0.25, f"b used as shape ({n}, {m})", ha="center", fontsize=11)
    ax.annotate("", xy=(x2 - 0.35, top - n + 0.1), xytext=(x2 - 0.35, top - 0.1),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=2, linestyle="--"))
    ax.text(x2 + m / 2, top - n - 0.95, "axis 0 had length 1:\nthe one row is reused", ha="center", fontsize=10)
    ax.text(x2 + m + 0.5, top - n / 2, "=", fontsize=22, ha="center", va="center")
    # result
    x3 = x2 + m + 1.0
    _grid(ax, x3, top, [[c + r for r in row] for c in col], face=GREEN)
    ax.text(x3 + m / 2, top + 0.25, f"a + b: shape ({n}, {m})", ha="center", fontsize=11)
    ax.text(x3 + m / 2, top - n - 0.95, "entry (i, j) = a[i, 0] + b[0, j]", ha="center", fontsize=10)
    ax.set_title(f"Broadcasting ({n}, 1) with (1, {m}): dotted cells are reuses of a stored entry, not new storage",
                 fontsize=13)
    ax.set_xlim(-0.5, x3 + m + 0.5)
    ax.set_ylim(top - n - 1.6, top + 1.0)
    ax.set_aspect("equal")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _reductions(plt, path: Path, table=((1, 2, 3), (4, 5, 6))) -> Path:
    """Sum over axis 0 collapses the rows; sum over axis 1 collapses the columns; keepdims leaves a length-1 axis."""
    n, m = len(table), len(table[0])
    col_sums = [sum(table[i][j] for i in range(n)) for j in range(m)]
    row_sums = [sum(row) for row in table]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    # axis 0
    ax = axes[0]
    _grid(ax, 0, n + 2, table, face=PALE)
    for j in range(m):
        ax.annotate("", xy=(j + 0.5, 1.15), xytext=(j + 0.5, 1.95), arrowprops=dict(arrowstyle="->", color=BLUE, lw=2.2))
    _grid(ax, 0, 1, [col_sums], face=BLUE)
    for i in range(n):
        ax.text(-0.25, n + 2 - 1 - i + 0.5, f"row {i}", ha="right", va="center", fontsize=10)
    ax.text(m + 0.3, n + 2 - n / 2, f"X: shape ({n}, {m})", va="center", fontsize=11)
    ax.text(m + 0.3, 0.5, f"X.sum(axis=0)\nshape ({m},)\nkeepdims: (1, {m})", va="center", fontsize=11)
    ax.set_title("axis=0: the arrows run along axis 0 (down the rows);\naxis 0 disappears, one number per column", fontsize=11.5)
    ax.set_xlim(-1.3, m + 3.6)
    ax.set_ylim(-0.4, n + 2.4)
    ax.set_aspect("equal")
    _clean(ax)
    # axis 1
    ax = axes[1]
    _grid(ax, 0, n + 0.5, table, face=PALE)
    for i in range(n):
        ax.annotate("", xy=(m + 1.35, n + 0.5 - 1 - i + 0.5), xytext=(m + 0.1, n + 0.5 - 1 - i + 0.5),
                    arrowprops=dict(arrowstyle="->", color=RED, lw=2.2, linestyle="--"))
    _grid(ax, m + 1.4, n + 0.5, [[s] for s in row_sums], face=ORANGE)
    for j in range(m):
        ax.text(j + 0.5, n + 0.75, f"col {j}", ha="center", fontsize=10)
    ax.text(m / 2, -0.25, f"X: shape ({n}, {m})", ha="center", fontsize=11)
    ax.text(m + 2.7, n + 0.5 - n / 2, f"X.sum(axis=1)\nshape ({n},)\nkeepdims: ({n}, 1)", va="center", fontsize=11)
    ax.set_title("axis=1: the arrows run along axis 1 (across the columns);\naxis 1 disappears, one number per row", fontsize=11.5)
    ax.set_xlim(-0.4, m + 5.6)
    ax.set_ylim(-0.8, n + 1.4)
    ax.set_aspect("equal")
    _clean(ax)
    fig.suptitle("A reduction collapses the grid along the named axis: 'axis=k' names the axis that is summed away", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _outer_product(plt, path: Path, g=(10, -1), x=(1, 2, 3)) -> Path:
    """The weight gradient of one example: entry (j, k) is g_j times x_k."""
    h, d = len(g), len(x)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    top = h + 0.2
    _grid(ax, 0, top, [[v] for v in g], face=ORANGE)
    ax.text(0.5, top + 0.3, f"g = dL/dy\nshape ({h},)", ha="center", fontsize=11)
    ax.text(0.5, top - h - 0.45, "one number per\noutput unit j", ha="center", va="top", fontsize=10)
    _grid(ax, 2.6, top + 1.6, [list(x)], face=BLUE)
    ax.text(2.6 + d + 0.25, top + 1.1, f"x, shape ({d},): one number per input k", va="center", fontsize=11)
    for j in range(h):
        for k in range(d):
            _cell(ax, 2.6 + k * 2.2, top - 1 - j, f"{g[j]}·{x[k]} = {g[j] * x[k]}", face=GREEN, w=2.2, size=11, lw=2.0)
    for k in range(d):
        ax.annotate("", xy=(2.6 + k * 2.2 + 1.1, top + 0.05), xytext=(2.6 + k + 0.5, top + 0.55),
                    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6, linestyle="--"))
    for j in range(h):
        ax.annotate("", xy=(2.55, top - 1 - j + 0.5), xytext=(1.05, top - 1 - j + 0.5),
                    arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.6))
    ax.text(2.6 + d * 1.1, top - h - 0.45, f"dL/dW, shape ({h}, {d}): entry (j, k) = g[j] · x[k]   (the outer product of g and x)",
            ha="center", va="top", fontsize=11)
    ax.set_title("Weight gradient of a linear layer for one example: every weight W[j, k] gets (its output's g) × (its input's x)",
                 fontsize=12)
    ax.set_xlim(-0.8, 2.6 + d * 2.2 + 0.6)
    ax.set_ylim(top - h - 1.6, top + 2.4)
    ax.set_aspect("equal")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def _softmax_bars(plt, path: Path, z=(2.0, 1.0, 0.0), target=0) -> Path:
    """Three bar charts: the probabilities p, the one-hot target y, and the gradient p - y."""
    p = _softmax(z)
    y = [1.0 if k == target else 0.0 for k in range(len(z))]
    g = [a - b for a, b in zip(p, y)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, values, title, colour, hatch in [
        (axes[0], p, "p = softmax(z): the model's probabilities", BLUE, "//"),
        (axes[1], y, f"y: one-hot target (class {target})", GREEN, ".."),
        (axes[2], g, "p − y: the gradient dL/dz", RED, "xx"),
    ]:
        bars = ax.bar(range(len(z)), values, color=colour, hatch=hatch, edgecolor="black", alpha=0.8)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.04 if v >= 0 else -0.04), f"{v:+.4f}" if ax is axes[2] else f"{v:.4f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=11)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_xticks(range(len(z)))
        ax.set_xticklabels([f"class {k}\nz = {z[k]:g}" for k in range(len(z))])
        ax.set_title(title, fontsize=11.5)
        ax.set_ylim(-0.6, 1.2)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("value")
    fig.suptitle("Softmax with cross-entropy: the gradient with respect to the scores is p − y "
                 "(negative at the target, positive elsewhere, summing to 0)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def fd_errors(z=(2.0, 1.0, 0.0), target=0, exponents=range(1, 14)):
    """Largest absolute error of the central-difference gradient of -log softmax(z)[target], for h = 10**-e."""
    # Match lesson snippet 062-26, including its unshifted evaluation order.
    # Keep editable scores moderate: this demonstration does not guard overflow.
    def loss(v):
        return -v[target] + math.log(sum(math.exp(u) for u in v))
    total = sum(math.exp(u) for u in z)
    p = [math.exp(u) / total for u in z]
    exact = [p[k] - (1.0 if k == target else 0.0) for k in range(len(z))]
    hs, errs = [], []
    for e in exponents:
        h = 10.0 ** (-e)
        worst = 0.0
        for k in range(len(z)):
            up = list(z)
            dn = list(z)
            up[k] += h
            dn[k] -= h
            worst = max(worst, abs((loss(up) - loss(dn)) / (2 * h) - exact[k]))
        hs.append(h)
        errs.append(worst)
    return hs, errs


def _fd_error(plt, path: Path, z=(2.0, 1.0, 0.0), target=0) -> Path:
    """Error of the central difference against the step h, on log-log axes."""
    hs, errs = fd_errors(z, target)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    shown = [max(e, 1e-17) for e in errs]
    ax.loglog(hs, shown, marker="o", color=BLUE, label="measured: largest |central difference − (p − y)|")
    ref_h = [h for h in hs if h >= 1e-4]
    scale = errs[0] / hs[0] ** 2
    ax.loglog(ref_h, [scale * h ** 2 for h in ref_h], linestyle="--", color=RED, label="reference line: constant × h² (truncation error)")
    eps = 2.220446049250313e-16
    ax.loglog(hs, [eps / h for h in hs], linestyle=":", color=GREEN, label="reference line: 2.2e-16 / h (rounding error)")
    best = min(range(len(hs)), key=lambda i: errs[i])
    ax.annotate(f"smallest error {errs[best]:.1e}\nat h = {hs[best]:.0e}", xy=(hs[best], shown[best]),
                xytext=(hs[best] / 3000, shown[best] / 60),
                arrowprops=dict(arrowstyle="->"), fontsize=11)
    ax.set_xlabel("step h (log scale): large steps on the right, tiny steps on the left")
    ax.set_ylabel("error of the finite-difference gradient (log scale)")
    ax.set_title("Checking a gradient by finite differences: the error falls like h² until rounding takes over")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=10, loc="upper center")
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
        _broadcast_align(plt, outdir / "062_broadcast_align.png"),
        _reductions(plt, outdir / "062_reductions.png"),
        _outer_product(plt, outdir / "062_outer_product.png"),
        _softmax_bars(plt, outdir / "062_softmax_bars.png"),
        _fd_error(plt, outdir / "062_fd_error.png"),
    ]
