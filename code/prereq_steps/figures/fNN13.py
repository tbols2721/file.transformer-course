"""fNN13.py -- figures for prereq chapter NN13 (convolution, shared weights and pooling).

make(outdir) draws every figure of the chapter into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every coloured
element also carries a text label, a hatch or a line style, so no information is carried by colour alone.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"
YELLOW, SKY = "#F0E442", "#56B4E9"

X1 = [1, 2, 0, -1, 3, 1, 2]
K1 = [2, -1, 1]
X2 = [[1, 2, 0, 1, 3], [0, 1, 2, 3, 1], [2, 0, 1, 1, 0], [1, 3, 0, 2, 2], [0, 1, 1, 0, 1]]
K2 = [[1, 0, -1], [0, 2, 0], [-1, 1, 0]]
POOL = [[1, 3, 2, 0], [4, 2, 1, 1], [0, 1, 5, 2], [2, 1, 3, 4]]


def _minus(v):
    """A number as text with a proper minus sign."""
    s = f"{v:g}" if isinstance(v, float) else str(v)
    return s.replace("-", "−")


def _cells(ax, values, x0, y0, size=1.0, face="white", font=13, edge=BLACK, lw=1.2, hatch=None):
    import matplotlib.pyplot as plt
    for i, v in enumerate(values):
        ax.add_patch(plt.Rectangle((x0 + i * size, y0), size, size, facecolor=face, edgecolor=edge,
                                   linewidth=lw, hatch=hatch))
        ax.text(x0 + (i + 0.5) * size, y0 + 0.5 * size, _minus(v), ha="center", va="center", fontsize=font)


def conv1d(x=X1, k=K1):
    return [sum(k[a] * x[u + a] for a in range(len(k))) for u in range(len(x) - len(k) + 1)]


def conv2d(X=X2, K=K2):
    n = len(X) - len(K) + 1
    return [[sum(K[a][t] * X[u + a][v + t] for a in range(len(K)) for t in range(len(K[0])))
             for v in range(len(X[0]) - len(K[0]) + 1)] for u in range(n)]


def fig_conv1d_windows(plt, path, x=X1, k=K1):
    """Every position of a 3-number kernel on a 7-number input, with the products and the sum."""
    y = conv1d(x, k)
    n, M = len(y), len(k)
    fig, ax = plt.subplots(figsize=(11.5, 1.6 + 1.25 * n))
    ax.set_xlim(-3.2, len(x) + 9.5)
    ax.set_ylim(-1.6 * n - 0.6, 2.6)
    ax.axis("off")
    ax.set_title(f"A kernel of {M} numbers slides over {len(x)} numbers: {len(x)} − {M} + 1 = {n} windows, "
                 f"one output each", fontsize=13)
    ax.text(-0.3, 1.5, "input x", ha="right", va="center", fontsize=12)
    _cells(ax, x, 0, 1.0, face="#eeeeee")
    for i in range(len(x)):
        ax.text(i + 0.5, 2.2, f"i={i}", ha="center", fontsize=10, color=GREY)
    for u in range(n):
        y0 = -1.6 * u - 0.9
        ax.text(-0.3, y0 + 0.5, f"u={u}", ha="right", va="center", fontsize=12)
        for i in range(len(x)):
            ax.add_patch(plt.Rectangle((i, y0), 1, 1, facecolor="white", edgecolor="#cccccc", linewidth=0.8))
            ax.text(i + 0.5, y0 + 0.78, _minus(x[i]), ha="center", va="center", fontsize=9, color=GREY)
        for a in range(M):
            ax.add_patch(plt.Rectangle((u + a, y0), 1, 1, facecolor="#fde3cf", edgecolor=ORANGE, linewidth=2.0))
            ax.text(u + a + 0.5, y0 + 0.36, f"×{_minus(k[a])}", ha="center", va="center", fontsize=12,
                    color=BLACK)
        terms = " + ".join(f"({_minus(k[a])})({_minus(x[u + a])})" for a in range(M))
        ax.text(len(x) + 0.5, y0 + 0.5, f"{terms} = ", ha="left", va="center", fontsize=12)
        ax.add_patch(plt.Rectangle((len(x) + 7.6, y0), 1.3, 1, facecolor="#d6ebf7", edgecolor=BLUE, linewidth=2.0))
        ax.text(len(x) + 8.25, y0 + 0.5, _minus(y[u]), ha="center", va="center", fontsize=13)
    ax.text(len(x) + 8.25, 0.45, "output y[u]", ha="center", fontsize=11, color=BLUE)
    ax.text(len(x) / 2, 0.45, "orange cells: the window; × number: the kernel entry on that cell",
            ha="center", fontsize=10, color=ORANGE)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_conv2d_windows(plt, path, X=X2, K=K2):
    """Nine copies of the 5x5 image, one per output, each with its 3x3 window marked."""
    Y = conv2d(X, K)
    Ho, Wo = len(Y), len(Y[0])
    H, W = len(X), len(X[0])
    Kh, Kw = len(K), len(K[0])
    fig, axes = plt.subplots(Ho, Wo, figsize=(3.5 * Wo, 3.6 * Ho))
    for u in range(Ho):
        for v in range(Wo):
            ax = axes[u][v] if Ho > 1 else axes[v]
            ax.set_xlim(-0.1, W + 0.1)
            ax.set_ylim(H + 0.1, -0.1)
            ax.set_aspect("equal")
            ax.axis("off")
            for i in range(H):
                for j in range(W):
                    inside = u <= i < u + Kh and v <= j < v + Kw
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#fde3cf" if inside else "white",
                                               edgecolor="#bbbbbb", linewidth=0.8))
                    ax.text(j + 0.5, i + (0.36 if inside else 0.5), _minus(X[i][j]), ha="center", va="center",
                            fontsize=12 if inside else 11, color=BLACK if inside else GREY,
                            fontweight="bold" if inside else "normal")
                    if inside:
                        ax.text(j + 0.5, i + 0.76, f"×{_minus(K[i - u][j - v])}", ha="center", va="center",
                                fontsize=8.5, color=ORANGE)
            ax.add_patch(plt.Rectangle((v, u), Kw, Kh, fill=False, edgecolor=ORANGE, linewidth=2.6))
            ax.set_title(f"window at (u={u}, v={v})  →  Y[{u},{v}] = {_minus(Y[u][v])}", fontsize=11)
    fig.suptitle(f"A {Kh}×{Kw} kernel on a {H}×{W} image: {Ho} row starts × {Wo} column starts = "
                 f"{Ho * Wo} windows.\nBold: the pixel. Small orange × number: the kernel entry that multiplies it.",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_padding_stride(plt, path, L=7, M=3):
    """Window starts counted on a number line for three settings: plain, padding 1, padding 1 and stride 2."""
    settings = [(0, 1), (1, 1), (1, 2)]
    fig, axes = plt.subplots(len(settings), 1, figsize=(11, 2.9 * len(settings)))
    for ax, (p, s) in zip(axes, settings):
        starts = list(range(0, L + 2 * p - M + 1, s))
        ax.set_xlim(-2.6, L + 1.6)
        ax.set_ylim(-0.45 * len(starts) - 0.8, 1.9)
        ax.axis("off")
        for i in range(-p, L + p):
            pad = i < 0 or i >= L
            ax.add_patch(plt.Rectangle((i, 0.6), 1, 1, facecolor="#dddddd" if pad else "white", edgecolor=BLACK,
                                       linewidth=1.1, hatch="///" if pad else None))
            ax.text(i + 0.5, 1.1, "0" if pad else f"x{i}", ha="center", va="center", fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"))
        for n, st in enumerate(starts):
            y0 = -0.45 * n
            left = st - p
            ax.plot([left + 0.08, left + M - 0.08], [y0, y0], color=ORANGE, linewidth=5, solid_capstyle="butt")
            ax.plot([left + 0.08], [y0], marker="|", color=BLACK, markersize=12, markeredgewidth=2)
            ax.text(left - 0.15, y0, f"u={n}", ha="right", va="center", fontsize=9)
        formula = f"floor(({L} + 2·{p} − {M}) / {s}) + 1 = {len(starts)}"
        ax.set_title(f"padding {p}, stride {s}:  {len(starts)} windows   ({formula})", fontsize=12, loc="left")
    fig.suptitle("Count the window starts: each orange bar is one window, its black tick is the start.\n"
                 "Hatched cells are padded zeros. A larger stride skips starts.", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_weight_sharing(plt, path):
    """Seven inputs to five outputs: a dense layer's 35 separate weights against a kernel's 3 shared ones."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    styles = [(BLUE, "-", "k[0]"), (ORANGE, "--", "k[1]"), (GREEN, ":", "k[2]")]
    for ax, kind in zip(axes, ("dense", "conv")):
        ax.set_xlim(-0.8, 6.8)
        ax.set_ylim(-0.7, 3.3)
        ax.axis("off")
        for i in range(7):
            ax.add_patch(plt.Circle((i, 0), 0.24, facecolor="white", edgecolor=BLACK, linewidth=1.3, zorder=3))
            ax.text(i, 0, f"x{i}", ha="center", va="center", fontsize=9, zorder=4)
        for u in range(5):
            ax.add_patch(plt.Circle((u + 1, 2.6), 0.24, facecolor="#d6ebf7", edgecolor=BLACK, linewidth=1.3,
                                    zorder=3))
            ax.text(u + 1, 2.6, f"y{u}", ha="center", va="center", fontsize=9, zorder=4)
        if kind == "dense":
            for u in range(5):
                for i in range(7):
                    ax.plot([i, u + 1], [0.24, 2.36], color=GREY, linewidth=0.8)
            ax.set_title("Dense layer: every input to every output\n7 × 5 = 35 lines, 35 different weights",
                         fontsize=12)
        else:
            for u in range(5):
                for a in range(3):
                    c, ls, _ = styles[a]
                    ax.plot([u + a, u + 1], [0.24, 2.36], color=c, linestyle=ls, linewidth=2.2)
            for a, (c, ls, name) in enumerate(styles):
                ax.plot([], [], color=c, linestyle=ls, linewidth=2.2, label=f"{name}: used 5 times")
            ax.legend(loc="lower center", ncol=3, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.08))
            ax.set_title("Convolution layer: each output reads 3 neighbours\n5 × 3 = 15 lines, only 3 "
                         "different weights", fontsize=12)
    fig.suptitle("Weight sharing: lines with the same style are the SAME parameter", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_equivariance(plt, path):
    """Shift the input by one: the output shifts by one in the interior; a border case and stride 2 do not."""
    k = K1

    def slide(x, s=1):
        return [sum(k[a] * x[u + a] for a in range(3)) for u in range(0, len(x) - 2, s)]

    def shift(x, t):
        return [0] * t + list(x[:len(x) - t])

    x = [0, 0, 1, 3, 2, 0, 0, 0, 0, 0]
    xb = [1, 3, 2, 0, 0, 0, 0, 0, 0, 0]
    rows = [
        ("pattern in the interior, stride 1", [("x", x), ("x shifted by 1", shift(x, 1))],
         [("slide(x)", slide(x)), ("slide(shifted x)", slide(shift(x, 1)))], None),
        ("pattern on the left border, stride 1", [("x", xb), ("x shifted by 1", shift(xb, 1))],
         [("slide(x) shifted by 1", shift(slide(xb), 1)), ("slide(shifted x)", slide(shift(xb, 1)))], 0),
        ("pattern in the interior, stride 2", [("x", x), ("x shifted by 1", shift(x, 1))],
         [("slide(x)", slide(x, 2)), ("slide(shifted x)", slide(shift(x, 1), 2))], None),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.6))
    for ax, (title, ins, outs, bad) in zip(axes, rows):
        ax.set_xlim(-5.2, 22.5)
        ax.set_ylim(-0.4, 3.3)
        ax.axis("off")
        ax.set_title(title, fontsize=12, loc="left")
        for r, (name, vals) in enumerate(ins):
            y0 = 1.7 - 1.5 * r
            ax.text(-0.2, y0 + 0.5, name, ha="right", va="center", fontsize=10)
            for i, v in enumerate(vals):
                ax.add_patch(plt.Rectangle((i, y0), 1, 1, facecolor="#fde3cf" if v else "white", edgecolor=BLACK,
                                           linewidth=1.0))
                ax.text(i + 0.5, y0 + 0.5, _minus(v), ha="center", va="center", fontsize=11)
        for r, (name, vals) in enumerate(outs):
            y0 = 1.7 - 1.5 * r
            ax.text(11.2, y0 + 1.22, name, ha="left", va="center", fontsize=10, color=BLUE)
            for i, v in enumerate(vals):
                differs = bad is not None and i == bad
                ax.add_patch(plt.Rectangle((11.2 + i, y0), 1, 1, facecolor="#d6ebf7" if v else "white",
                                           edgecolor=PURPLE if differs else BLACK, linewidth=3.0 if differs else 1.0))
                ax.text(11.7 + i, y0 + 0.5, _minus(v), ha="center", va="center", fontsize=11)
        if bad is not None:
            ax.text(11.2 + bad + 0.5, -0.25, "these two differ", ha="center", va="center", fontsize=10, color=PURPLE)
    fig.suptitle("Shift the input one place to the right. Left: inputs. Right: outputs.\n"
                 "Row 1: the output is the same numbers, one place to the right. Row 2: it fails at the border. "
                 "Row 3: with stride 2 the numbers change.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_pooling(plt, path, P=POOL):
    """2x2 max and average pooling of a 4x4 table, and where the max-pool gradient goes."""
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.3), gridspec_kw=dict(width_ratios=[4, 2, 2, 4]))
    tints = [["#fde3cf", "#d6ebf7"], ["#e3f4ee", "#f3e1ec"]]
    hatches = [[None, "//"], ["\\\\", ".."]]
    winners = {}
    for u in range(2):
        for v in range(2):
            best = None
            for a in range(2):
                for t in range(2):
                    i, j = 2 * u + a, 2 * v + t
                    if best is None or P[i][j] > P[best[0]][best[1]]:
                        best = (i, j)
            winners[(u, v)] = best
    ax = axes[0]
    for i in range(4):
        for j in range(4):
            u, v = i // 2, j // 2
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=tints[u][v], edgecolor=BLACK, linewidth=1.0,
                                       hatch=hatches[u][v], alpha=0.9))
            win = winners[(u, v)] == (i, j)
            ax.text(j + 0.5, i + 0.5, _minus(P[i][j]), ha="center", va="center", fontsize=15,
                    fontweight="bold" if win else "normal",
                    bbox=dict(boxstyle="circle,pad=0.25", facecolor="white", edgecolor=BLACK if win else "none"))
    ax.set_title("input 4×4, four 2×2 windows\n(circled: the maximum of each window)", fontsize=11)
    for ax, name, fn in ((axes[1], "max pool", max), (axes[2], "average pool", lambda w: sum(w) / 4)):
        for u in range(2):
            for v in range(2):
                w = [P[2 * u + a][2 * v + t] for a in range(2) for t in range(2)]
                ax.add_patch(plt.Rectangle((v, u), 1, 1, facecolor=tints[u][v], edgecolor=BLACK, linewidth=1.0,
                                           hatch=hatches[u][v], alpha=0.9))
                ax.text(v + 0.5, u + 0.5, _minus(fn(w)), ha="center", va="center", fontsize=14,
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))
        ax.set_title(f"{name}\noutput 2×2", fontsize=11)
    ax = axes[3]
    seed = [[10, 20], [30, 40]]
    for i in range(4):
        for j in range(4):
            u, v = i // 2, j // 2
            win = winners[(u, v)] == (i, j)
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=tints[u][v] if win else "white", edgecolor=BLACK,
                                       linewidth=1.0, hatch=hatches[u][v] if win else None, alpha=0.9))
            ax.text(j + 0.5, i + 0.5, str(seed[u][v]) if win else "0", ha="center", va="center", fontsize=14,
                    color=BLACK if win else GREY,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))
    ax.set_title("max-pool reverse: seed (10, 20; 30, 40)\ngoes to each winner, 0 elsewhere", fontsize=11)
    for ax, n in zip(axes, (4, 2, 2, 4)):
        ax.set_xlim(-0.1, n + 0.1)
        ax.set_ylim(n + 0.1, -0.1)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("Pooling: the same window rule as convolution, a different local function (no trainable kernel)",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = [("NN13_conv1d_windows.png", fig_conv1d_windows), ("NN13_conv2d_windows.png", fig_conv2d_windows),
           ("NN13_padding_stride.png", fig_padding_stride), ("NN13_weight_sharing.png", fig_weight_sharing),
           ("NN13_equivariance.png", fig_equivariance), ("NN13_pooling.png", fig_pooling)]


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, draw in FIGURES:
        path = outdir / name
        draw(plt, path)
        paths.append(path)
    return paths
