"""fNN12.py -- figures for prereq chapter NN12 (residual connections: shapes, path sums and limits).

make(outdir) draws every figure of the chapter into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every curve, bar and
route also differs by line style, marker, hatching or a text label, so colour never carries information alone.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"


def _box(ax, x, y, text, w=1.5, h=0.7, face="white", edge=BLACK, fontsize=12):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04", facecolor=face,
                                edgecolor=edge, linewidth=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize)


def _arrow(ax, p, q, color=BLACK, style="-", width=2.0, rad=0.0):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, linewidth=width,
                                                    linestyle=style, connectionstyle=f"arc3,rad={rad}"))


def fig_block(plt, path):
    """One residual block: the copy route and the branch route meet at an addition."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, mode in zip(axes, ("forward", "backward")):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 5)
        ax.axis("off")
        _box(ax, 1.0, 1.5, "x = 3" if mode == "forward" else "dx = 14", w=1.6)
        _box(ax, 5.0, 3.6, "f(x) = x²\n= 9" if mode == "forward" else "times f′(x) = 6\n2·6 = 12", w=2.4, h=1.1,
             face="#fde8dc", edge=ORANGE)
        _box(ax, 8.0, 1.5, "+", w=0.8, h=0.8, fontsize=18)
        if mode == "forward":
            _arrow(ax, (1.8, 1.5), (7.6, 1.5), BLUE, "-", 3.0)
            _arrow(ax, (1.3, 1.9), (3.8, 3.5), ORANGE, "--")
            _arrow(ax, (6.2, 3.5), (7.9, 1.95), ORANGE, "--")
            _arrow(ax, (8.4, 1.5), (9.7, 1.5))
            ax.text(4.6, 1.05, "shortcut: a copy of x  (3)", ha="center", color=BLUE, fontsize=12)
            ax.text(9.1, 2.0, "y = 12", ha="center", fontsize=13)
            ax.set_title("Forward: y = x + f(x) = 3 + 9 = 12", fontsize=13)
        else:
            _arrow(ax, (7.6, 1.5), (1.8, 1.5), BLUE, "-", 3.0)
            _arrow(ax, (7.9, 1.95), (6.2, 3.5), ORANGE, "--")
            _arrow(ax, (3.8, 3.5), (1.3, 1.9), ORANGE, "--")
            _arrow(ax, (9.7, 1.5), (8.4, 1.5))
            ax.text(4.6, 1.05, "shortcut: dy times 1  (2)", ha="center", color=BLUE, fontsize=12)
            ax.text(9.1, 2.0, "dy = 2", ha="center", fontsize=13)
            ax.text(1.0, 0.7, "2 + 12 = 14", ha="center", fontsize=12)
            ax.set_title("Backward: dx = dy·1 + dy·f′(x) = 2 + 12 = 14", fontsize=13)
        ax.text(5.0, 4.55, "branch (dashed)", ha="center", color=ORANGE, fontsize=12)
    fig.suptitle("One residual block. Solid = shortcut (copy). Dashed = branch. The two routes add.", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def depth_curves(d=16, L=50, seed=0):
    """Gradient length after k layers for four stacks; the numbers of snippet NN12-08."""
    import numpy as np

    stacks = {"plain, 0.8 A": lambda A: 0.8 * A, "plain, 1.25 A": lambda A: 1.25 * A,
              "residual, I + 0.1 A": lambda A: np.eye(d) + 0.1 * A,
              "residual, I + 0.8 A": lambda A: np.eye(d) + 0.8 * A}
    out = {}
    for name, fn in stacks.items():
        rng = np.random.default_rng(seed)
        g = rng.standard_normal(d)
        g = g / np.linalg.norm(g)
        norms = [1.0]
        for _ in range(L):
            A = rng.standard_normal((d, d)) / np.sqrt(d)
            g = fn(A).T @ g
            norms.append(float(np.linalg.norm(g)))
        out[name] = norms
    return out


def fig_depth(plt, path):
    """Gradient length against the number of layers passed, plain and residual stacks, log axis."""
    curves = depth_curves()
    styles = {"plain, 0.8 A": (ORANGE, "--", "v"), "plain, 1.25 A": (PURPLE, ":", "^"),
              "residual, I + 0.1 A": (BLUE, "-", "o"), "residual, I + 0.8 A": (GREEN, "-.", "s")}
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for name, norms in curves.items():
        color, ls, marker = styles[name]
        ax.plot(range(len(norms)), norms, color=color, linestyle=ls, marker=marker, markevery=5, linewidth=2.2,
                markersize=7, label=name)
    ax.axhline(1.0, color=GREY, linewidth=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("number of layers the gradient has passed through (top of the stack = 0)")
    ax.set_ylabel("length of the gradient (logarithmic axis)")
    ax.set_title("Gradient length against depth: 50 layers, width 16, random Jacobians, seed 0\n"
                 "plain layer: multiply by cA.   residual block: multiply by I + cA.")
    ax.grid(True, which="major", color="#dddddd")
    ax.legend(loc="upper left", fontsize=11)
    ends = {name: norms[-1] for name, norms in curves.items()}
    for name, x_text, factor in (("plain, 0.8 A", 34.0, 1.0), ("residual, I + 0.1 A", 43.5, 3.0)):
        ax.text(x_text, ends[name] * factor, f"ends at {ends[name]:.1e}", fontsize=11, color=styles[name][0])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _paths_panel(ax, n):
    import itertools

    ax.axis("off")
    choices = sorted(itertools.product((0, 1), repeat=n), key=lambda c: (sum(c), c[::-1]))
    ax.set_xlim(-0.6, n + 2.2)
    ax.set_ylim(-0.8, len(choices) + 0.4)
    for row, choice in enumerate(choices):
        y = len(choices) - 1 - row
        for k, taken in enumerate(choice):
            if taken:
                ax.plot([k, k + 0.5, k + 1], [y, y + 0.33, y], color=ORANGE, linestyle="--", linewidth=2.4)
                ax.text(k + 0.5, y + 0.36, f"A{k + 1}", ha="center", va="bottom", fontsize=9, color=ORANGE)
            else:
                ax.plot([k, k + 1], [y, y], color=BLUE, linewidth=2.4)
            ax.plot([k, k + 1], [y, y], linestyle="none", marker="o", color=BLACK, markersize=4)
        name = " ".join(f"A{k + 1}" for k in reversed(range(n)) if choice[k]) or "I"
        ax.text(n + 0.15, y, f"{name}   (length {sum(choice)})", ha="left", va="center", fontsize=10)
    for k in range(n):
        ax.text(k + 0.5, -0.6, f"block {k + 1}", ha="center", fontsize=10)
    counts = ", ".join(str(math.comb(n, k)) for k in range(n + 1))
    ax.set_title(f"{n} blocks: {2 ** n} paths. By length 0..{n}: {counts}", fontsize=12)


def fig_paths(plt, path):
    """Every path through two blocks and through three blocks."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
    _paths_panel(axes[0], 2)
    _paths_panel(axes[1], 3)
    fig.suptitle("Each row is one path from the input (left) to the output (right).\n"
                 "Solid flat = shortcut (multiply by I). Dashed bump = branch (multiply by A).  "
                 "Product name reads right to left.", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def length_shares(n=54, a=0.1):
    weights = [math.comb(n, k) * a ** k for k in range(n + 1)]
    total = sum(weights)
    counts = [math.comb(n, k) / 2 ** n for k in range(n + 1)]
    return counts, [w / total for w in weights]


def fig_lengths(plt, path):
    """How many paths have each length, against how much of the gradient each length carries."""
    counts, shares = length_shares()
    n = len(counts) - 1
    fig, ax = plt.subplots(figsize=(10, 5.9))
    ks = list(range(n + 1))
    ax.bar(ks, counts, width=0.85, color=BLUE, alpha=0.55, hatch="//", edgecolor=BLUE,
           label="share of the PATHS that have this length (binomial count)")
    ax.bar(ks, shares, width=0.5, color=ORANGE, edgecolor=BLACK, linewidth=0.6,
           label="share of the GRADIENT carried by paths of this length (a = 0.1)")
    ax.axvline(n / 2, color=BLUE, linestyle=":", linewidth=1.6)
    ax.text(n / 2 + 0.6, 0.17, "mean path length 27", color=BLUE, fontsize=11)
    mean_w = n * 0.1 / 1.1
    ax.axvline(mean_w, color=ORANGE, linestyle="--", linewidth=1.6)
    ax.text(mean_w + 0.6, 0.2, f"mean length weighted by gradient {mean_w:.1f}", color=ORANGE, fontsize=11)
    ax.set_xlabel("path length k = number of branches the path goes through")
    ax.set_ylabel("share")
    ax.set_title("54 blocks, 2^54 paths: most paths are long, most of the gradient uses short paths\n"
                 "(scalar stack, every branch slope a = 0.1; a path of length k contributes a^k)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=10)
    ax.set_ylim(0, 0.215)
    ax.grid(True, axis="y", color="#dddddd")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_pre_post(plt, path):
    """Post-norm and pre-norm blocks side by side: where the normaliser sits relative to the addition."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for ax, mode in zip(axes, ("post", "pre")):
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 5.2)
        ax.axis("off")
        _box(ax, 0.9, 1.5, "x", w=0.9)
        _box(ax, 7.4, 1.5, "+", w=0.8, h=0.8, fontsize=18)
        if mode == "post":
            _box(ax, 4.2, 3.7, "F", w=1.4, face="#fde8dc", edge=ORANGE)
            _box(ax, 9.4, 1.5, "N", w=1.0, face="#e3f1e9", edge=GREEN)
            _arrow(ax, (1.4, 1.5), (7.0, 1.5), BLUE, "-", 3.0)
            _arrow(ax, (1.2, 1.9), (3.4, 3.6), ORANGE, "--")
            _arrow(ax, (5.0, 3.6), (7.3, 1.95), ORANGE, "--")
            _arrow(ax, (7.8, 1.5), (8.85, 1.5), BLUE, "-", 3.0)
            _arrow(ax, (9.95, 1.5), (11.6, 1.5))
            ax.text(10.9, 1.85, "y", ha="center", fontsize=13)
            ax.text(9.4, 0.55, "N is ON the main line:\nevery route passes through it", ha="center", fontsize=11,
                    color=GREEN)
            ax.set_title("Post-norm (the 2017 paper):  y = N(x + F(x))\nK_post = J_N · (I + J_F)", fontsize=12)
        else:
            _box(ax, 3.0, 3.7, "N", w=1.0, face="#e3f1e9", edge=GREEN)
            _box(ax, 5.4, 3.7, "F", w=1.4, face="#fde8dc", edge=ORANGE)
            _arrow(ax, (1.4, 1.5), (7.0, 1.5), BLUE, "-", 3.0)
            _arrow(ax, (1.2, 1.9), (2.5, 3.5), ORANGE, "--")
            _arrow(ax, (3.55, 3.7), (4.65, 3.7), ORANGE, "--")
            _arrow(ax, (6.15, 3.6), (7.3, 1.95), ORANGE, "--")
            _arrow(ax, (7.8, 1.5), (11.6, 1.5), BLUE, "-", 3.0)
            ax.text(10.9, 1.85, "y", ha="center", fontsize=13)
            ax.text(9.6, 0.55, "main line untouched:\nx reaches y as a plain copy", ha="center", fontsize=11,
                    color=BLUE)
            ax.set_title("Pre-norm (most later models):  y = x + F(N(x))\nK_pre = I + J_F · J_N", fontsize=12)
        ax.text(4.2, 1.05, "shortcut (solid)", ha="center", color=BLUE, fontsize=11)
        ax.text(4.3, 4.6, "branch (dashed)", ha="center", color=ORANGE, fontsize=11)
    fig.suptitle("Where is the normaliser N relative to the addition?", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [("NN12_block_routes.png", fig_block), ("NN12_gradient_vs_depth.png", fig_depth),
            ("NN12_paths.png", fig_paths), ("NN12_path_lengths.png", fig_lengths),
            ("NN12_pre_post.png", fig_pre_post)]
    paths = []
    for name, draw in jobs:
        path = outdir / name
        draw(plt, path)
        paths.append(path)
    return paths
