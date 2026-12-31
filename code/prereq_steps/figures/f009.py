"""f009.py -- figures for prereq lesson 009 (sets, intervals and logical claims).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing else.

Colours are the Okabe-Ito colour-blind-safe set. No figure relies on colour alone:
regions are hatched, endpoints are filled or hollow, and every cell carries its word.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILION = "#D55E00"
GREY = "#555555"


def _venn(plt, outdir: Path) -> Path:
    from matplotlib.patches import Circle, Rectangle

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    ax.add_patch(Rectangle((-3.6, -2.5), 7.2, 5.0, fill=False, edgecolor=GREY, linewidth=2))
    ax.text(-3.45, 2.2, "universe U = {1, 2, 3, 4, 5}", fontsize=13, color=GREY, va="top")
    ax.add_patch(Circle((-0.9, 0), 1.8, facecolor=BLUE, alpha=0.18, edgecolor=BLUE, linewidth=2, hatch="//"))
    ax.add_patch(Circle((0.9, 0), 1.8, facecolor=ORANGE, alpha=0.18, edgecolor=VERMILION, linewidth=2,
                        hatch="\\\\"))
    ax.text(-2.1, 1.75, "A = {1, 2, 4}", fontsize=14, color=BLUE, ha="center", weight="bold")
    ax.text(2.1, 1.75, "B = {2, 3, 4}", fontsize=14, color=VERMILION, ha="center", weight="bold")
    for (x, y, s) in [(-1.75, 0.0, "1"), (0.0, 0.55, "2"), (0.0, -0.55, "4"), (1.75, 0.0, "3"), (3.0, -1.9, "5")]:
        ax.text(x, y, s, fontsize=22, ha="center", va="center", weight="bold",
                bbox=dict(boxstyle="circle,pad=0.25", facecolor="white", edgecolor="black"))
    ax.annotate("A \\ B = {1}\nin A, not in B", (-1.75, -0.35), (-3.3, -1.75), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"), va="center")
    ax.annotate("A ∩ B = {2, 4}\nin both", (0.0, -0.95), (-0.75, -2.2), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"), va="center")
    ax.annotate("B \\ A = {3}\nin B, not in A", (1.75, -0.35), (1.2, -2.05), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"), va="center")
    ax.text(3.0, -1.35, "in neither", fontsize=11, ha="center")
    ax.set_xlim(-3.9, 3.9)
    ax.set_ylim(-2.8, 3.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Two sets cut the universe into four regions; A ∪ B is everything inside either circle",
                 fontsize=12.5)
    path = outdir / "009_venn_two_sets.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _intervals(plt, outdir: Path) -> Path:
    # each row: label, list of pieces (left, right, left_closed, right_closed); None = runs on forever
    rows = [
        ("[2, 5]      2 ≤ x ≤ 5", [(2, 5, True, True)]),
        ("(2, 5)      2 < x < 5", [(2, 5, False, False)]),
        ("[2, 5)      2 ≤ x < 5", [(2, 5, True, False)]),
        ("(-∞, 5]     x ≤ 5", [(None, 5, False, True)]),
        ("(-3, 3)     |x| < 3", [(-3, 3, False, False)]),
        ("(-∞, -1] ∪ (2, ∞)     x ≤ -1 or x > 2", [(None, -1, False, True), (2, None, False, False)]),
    ]
    lo, hi = -5.0, 8.0
    fig, ax = plt.subplots(figsize=(9.4, 6.6))
    for i, (label, pieces) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color="#BBBBBB", linewidth=1, zorder=1)
        for t in range(int(lo) + 1, int(hi)):
            ax.plot([t, t], [y - 0.06, y + 0.06], color="#999999", linewidth=1, zorder=1)
        ax.text(lo, y + 0.3, label, fontsize=12, family="monospace", va="center")
        for (a, b, a_closed, b_closed) in pieces:
            left = lo + 0.25 if a is None else a
            right = hi - 0.25 if b is None else b
            ax.plot([left, right], [y, y], color=BLUE, linewidth=6, solid_capstyle="butt", zorder=2)
            if a is None:
                ax.annotate("", (lo - 0.05, y), (left + 0.1, y), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=3))
            else:
                ax.plot(a, y, "o", markersize=13, markeredgewidth=2.5, markeredgecolor=BLUE,
                        markerfacecolor=BLUE if a_closed else "white", zorder=3)
            if b is None:
                ax.annotate("", (hi + 0.05, y), (right - 0.1, y), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=3))
            else:
                ax.plot(b, y, "o", markersize=13, markeredgewidth=2.5, markeredgecolor=BLUE,
                        markerfacecolor=BLUE if b_closed else "white", zorder=3)
    ax.set_xticks(range(int(lo) + 1, int(hi)))
    ax.set_yticks([])
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlabel("x (a real number on the number line)", fontsize=12)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title("Filled dot: endpoint included.  Hollow dot: endpoint excluded.  Arrow: no endpoint, it never stops",
                 fontsize=11.5)
    path = outdir / "009_intervals_number_line.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _truth_table(plt, outdir: Path) -> Path:
    from matplotlib.patches import Rectangle

    heads = ["P", "Q", "P and Q\nP ∧ Q", "P or Q\nP ∨ Q", "not P\n¬P", "if P then Q\nP ⇒ Q"]
    rows = []
    for p in (True, False):
        for q in (True, False):
            rows.append([p, q, p and q, p or q, not p, (not p) or q])
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    for j, h in enumerate(heads):
        ax.add_patch(Rectangle((j, 4), 1, 1, facecolor="#EEEEEE", edgecolor="black"))
        ax.text(j + 0.5, 4.5, h, ha="center", va="center", fontsize=12, weight="bold")
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            ax.add_patch(Rectangle((j, 3 - i), 1, 1, facecolor=BLUE if v else "white", alpha=0.30 if v else 1.0,
                                   edgecolor="black", hatch=None if v else "..."))
            ax.text(j + 0.5, 3.5 - i, "True" if v else "False", ha="center", va="center", fontsize=13,
                    weight="bold" if v else "normal",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.plot([2, 2], [0, 5], color="black", linewidth=3)
    ax.text(1.0, -0.3, "the four possible inputs", ha="center", fontsize=11)
    ax.text(4.0, -0.3, "the output of each connective for that row", ha="center", fontsize=11)
    ax.set_xlim(-0.05, 6.05)
    ax.set_ylim(-0.6, 5.05)
    ax.axis("off")
    ax.set_title("Each connective is a rule from a row of inputs to one truth value; "
                 "P ⇒ Q is False in exactly one row", fontsize=12)
    path = outdir / "009_truth_table.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _implication(plt, outdir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ns = list(range(0, 13))
    for n in ns:
        ax.plot([n, n], [-0.4, 2.4], color="#DDDDDD", linewidth=1, zorder=1)
        div4 = n % 4 == 0
        even = n % 2 == 0
        ax.plot(n, 2, "s", markersize=17, markeredgewidth=2, markeredgecolor=BLUE,
                markerfacecolor=BLUE if div4 else "white", zorder=3)
        ax.plot(n, 1, "o", markersize=17, markeredgewidth=2, markeredgecolor=GREEN,
                markerfacecolor=GREEN if even else "white", zorder=3)
        if div4:
            ax.annotate("", (n, 1.22), (n, 1.78), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.8))
    ax.annotate("6 is even but not divisible by 4:\nthe converse fails here", (6, 0.82), (6, -0.25),
                ha="center", va="top", fontsize=11,
                arrowprops=dict(arrowstyle="->", color=VERMILION, lw=2), color=VERMILION)
    ax.set_yticks([1, 2])
    ax.set_yticklabels(["Q: n is even\n(filled = true)", "P: n is divisible by 4\n(filled = true)"], fontsize=11)
    ax.set_xticks(ns)
    ax.set_xlabel("integer n", fontsize=12)
    ax.set_xlim(-0.7, 12.7)
    ax.set_ylim(-1.0, 2.6)
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title("P ⇒ Q: under every filled square there is a filled circle.\n"
                 "The converse fails: some filled circles have no filled square above", fontsize=11.5)
    path = outdir / "009_implication_divisible_by_four.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _quantifier_order(plt, outdir: Path) -> Path:
    import numpy as np

    xs = np.linspace(-4, 4, 200)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), sharey=True)
    for ax in axes:
        ax.fill_between(xs, xs, 6, color=BLUE, alpha=0.12, hatch="//", edgecolor=BLUE, linewidth=0)
        ax.plot(xs, xs, color="black", linewidth=1.5, linestyle="--")
        ax.text(-3.7, 4.3, "hatched region:\ny > x is true", fontsize=11, color=BLUE, va="center")
        ax.text(-2.4, -3.3, "y = x", fontsize=11, rotation=45)
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 5.2)
        ax.set_xlabel("x (chosen by the challenger)", fontsize=12)
        ax.grid(True, color="#DDDDDD", linewidth=0.7)
        ax.set_aspect("equal")
    ax = axes[0]
    ax.plot(xs, xs + 1, color=GREEN, linewidth=3)
    pts = np.array([-3.0, -1.0, 1.0, 3.0])
    ax.plot(pts, pts + 1, "o", color=GREEN, markersize=10, markeredgecolor="black")
    ax.text(-3.7, 2.2, "y = x + 1,\nchosen AFTER x", fontsize=11, color=GREEN, ha="left")
    ax.set_ylabel("y (chosen by the prover)", fontsize=12)
    ax.set_title("∀x ∃y, y > x  is TRUE:\nfor each x the reply y = x + 1 lands in the hatched region",
                 fontsize=11.5)
    ax = axes[1]
    ax.axhline(2, color=VERMILION, linewidth=3)
    ax.plot([3], [2], "X", color=VERMILION, markersize=16, markeredgecolor="black")
    ax.annotate("x = y + 1 = 3:\n2 > 3 is false", (3, 2), (0.3, -2.4), fontsize=11, color=VERMILION,
                arrowprops=dict(arrowstyle="->", color=VERMILION, lw=2))
    ax.text(-3.7, 2.25, "y = 2, chosen BEFORE x", fontsize=11, color=VERMILION)
    ax.set_title("∃y ∀x, y > x  is FALSE:\nany fixed y leaves the hatched region once x passes it",
                 fontsize=11.5)
    path = outdir / "009_quantifier_order.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 009 into outdir; return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [f(plt, outdir) for f in (_venn, _intervals, _truth_table, _implication, _quantifier_order)]
