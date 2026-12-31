"""f010.py -- figures for prereq lesson 010 (proofs, counterexamples and induction).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing else.

Colours are the Okabe-Ito colour-blind-safe set. No figure relies on colour alone:
regions are hatched, markers differ in shape, and every box carries its words.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILION = "#D55E00"
GREY = "#555555"


def _tiles(plt, outdir: Path) -> Path:
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(10.2, 4.0))

    def block(x0, cols, colour, hatch, label):
        for row in range(2):
            for c in range(cols):
                ax.add_patch(Rectangle((x0 + c, row), 0.92, 0.92, facecolor=colour, alpha=0.45,
                                       edgecolor="black", hatch=hatch))
        ax.text(x0 + cols / 2 - 0.04, 2.25, label, ha="center", fontsize=12)
        ax.annotate("", (x0 - 0.04, -0.28), (x0 + cols - 0.04, -0.28),
                    arrowprops=dict(arrowstyle="<->", color="black"))

    block(0, 3, BLUE, "//", "a = 6 = 2 × 3\n2 rows of r = 3")
    ax.text(1.46, -0.75, "r = 3 columns", ha="center", fontsize=11)
    ax.text(3.9, 0.95, "+", fontsize=26, ha="center", va="center")
    block(4.9, 2, ORANGE, "..", "b = 4 = 2 × 2\n2 rows of s = 2")
    ax.text(5.86, -0.75, "s = 2 columns", ha="center", fontsize=11)
    ax.text(7.8, 0.95, "=", fontsize=26, ha="center", va="center")
    x0 = 8.8
    for row in range(2):
        for c in range(5):
            first = c < 3
            ax.add_patch(Rectangle((x0 + c, row), 0.92, 0.92, facecolor=BLUE if first else ORANGE, alpha=0.45,
                                   edgecolor="black", hatch="//" if first else ".."))
    ax.text(x0 + 2.46, 2.25, "a + b = 10 = 2 × 5\n2 rows of r + s = 5", ha="center", fontsize=12)
    ax.annotate("", (x0 - 0.04, -0.28), (x0 + 4.96, -0.28), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(x0 + 2.46, -0.75, "r + s = 5 columns", ha="center", fontsize=11)
    ax.text(-1.0, 0.46, "row 1", fontsize=10, ha="center", va="center")
    ax.text(-1.0, 1.46, "row 2", fontsize=10, ha="center", va="center")
    ax.set_xlim(-1.6, 14.2)
    ax.set_ylim(-1.2, 3.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Even means 'two equal rows'. Two such blocks side by side still have two equal rows",
                 fontsize=12.5)
    path = outdir / "010_even_plus_even_tiles.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _square_vs_x(plt, outdir: Path) -> Path:
    import numpy as np

    xs = np.linspace(-1.5, 2.2, 400)
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    ax.plot(xs, xs**2, color=BLUE, linewidth=2.5, label="y = x²  (solid)")
    ax.plot(xs, xs, color=VERMILION, linewidth=2.5, linestyle="--", label="y = x  (dashed)")
    gap = np.linspace(0, 1, 100)
    ax.fill_between(gap, gap**2, gap, color=ORANGE, alpha=0.35, hatch="//", edgecolor=ORANGE,
                    label="0 < x < 1: here x² < x, the claim fails")
    ints = np.array([-1, 0, 1, 2])
    ax.plot(ints, ints**2, "s", color=BLUE, markersize=10, markeredgecolor="black",
            label="integer inputs: x² ≥ x at each one")
    ax.plot([0.5], [0.25], "X", color="black", markersize=14, label="counterexample x = 1/2: x² = 1/4 < 1/2")
    ax.plot([0.5, 0.5], [0.25, 0.5], color="black", linewidth=1.5)
    ax.plot([0.5], [0.5], "o", color=VERMILION, markersize=7, markeredgecolor="black")
    ax.annotate("x² = 1/4", (0.5, 0.25), (0.75, -0.55), fontsize=11, arrowprops=dict(arrowstyle="->"))
    ax.annotate("x = 1/2", (0.5, 0.5), (-0.6, 1.25), fontsize=11, arrowprops=dict(arrowstyle="->"))
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.axvline(0, color=GREY, linewidth=0.8)
    ax.set_xlabel("x (the input)", fontsize=12)
    ax.set_ylabel("y (the value of x² or of x)", fontsize=12)
    ax.set_xticks([-1, 0, 0.5, 1, 2])
    ax.set_xticklabels(["-1", "0", "1/2", "1", "2"])
    ax.set_ylim(-1.6, 4.6)
    ax.grid(True, color="#DDDDDD", linewidth=0.7)
    ax.legend(loc="upper center", fontsize=10)
    ax.set_title("'x² ≥ x' holds at every integer but fails for every real x strictly between 0 and 1",
                 fontsize=12)
    path = outdir / "010_square_versus_x.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _methods(plt, outdir: Path) -> Path:
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    rows = [
        ("Direct proof", "assume P", "unpack definitions,\nuse algebra and known results", "conclude Q", BLUE, "//"),
        ("Contrapositive", "assume not Q", "unpack definitions,\nuse algebra and known results", "conclude not P", GREEN, ".."),
        ("Contradiction", "assume P\nand not Q", "unpack definitions,\nuse algebra and known results",
         "reach an impossible\npair of statements", VERMILION, "xx"),
    ]
    for i, (name, start, middle, end, colour, hatch) in enumerate(rows):
        y = 4.2 - i * 1.9
        ax.text(0.0, y + 0.45, name, fontsize=13, weight="bold", va="center")
        for (x, w, text) in [(2.3, 2.0, start), (5.2, 3.6, middle), (9.7, 2.6, end)]:
            ax.add_patch(FancyBboxPatch((x, y), w, 0.9, boxstyle="round,pad=0.06", facecolor=colour, alpha=0.22,
                                        edgecolor=colour, linewidth=2, hatch=hatch))
            ax.text(x + w / 2, y + 0.45, text, ha="center", va="center", fontsize=11,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
        ax.annotate("", (5.1, y + 0.45), (4.4, y + 0.45), arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
        ax.annotate("", (9.6, y + 0.45), (8.9, y + 0.45), arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    ax.text(2.3, -0.25, "what you may use\nat the start", fontsize=10.5, color=GREY, va="top")
    ax.text(5.2, -0.25, "the chain of justified steps", fontsize=10.5, color=GREY, va="top")
    ax.text(9.7, -0.25, "where the chain must end", fontsize=10.5, color=GREY, va="top")
    ax.set_xlim(-0.2, 12.6)
    ax.set_ylim(-1.0, 5.6)
    ax.axis("off")
    ax.set_title("Three ways to prove 'if P then Q': they differ in what is assumed first and where the chain ends",
                 fontsize=12.5)
    path = outdir / "010_three_proof_methods.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _induction(plt, outdir: Path) -> Path:
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    rows = [
        ("Base case AND inductive step:\nevery P(n) is established", [True] * 6, True),
        ("Inductive step only, no base case:\nnothing is established", [False] * 6, True),
        ("Base case only, no step:\nonly P(1) is established", [True] + [False] * 5, False),
    ]
    for i, (label, proved, arrows) in enumerate(rows):
        y = 4.0 - i * 1.9
        ax.text(-0.2, y + 0.4, label, fontsize=11, va="center", ha="right")
        for j in range(6):
            x = j * 1.7
            ok = proved[j]
            ax.add_patch(Rectangle((x, y), 1.1, 0.8, facecolor=GREEN if ok else "white", alpha=0.35 if ok else 1.0,
                                   edgecolor="black", linewidth=1.5, hatch=None if ok else "..."))
            name = f"P({j + 1})" if j < 5 else "…"
            ax.text(x + 0.55, y + 0.52, name, ha="center", va="center", fontsize=12, weight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
            ax.text(x + 0.55, y + 0.17, "proved" if ok else "unknown", ha="center", va="center", fontsize=8.5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
            if j < 5:
                if arrows:
                    ax.annotate("", (x + 1.68, y + 0.4), (x + 1.12, y + 0.4),
                                arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
                else:
                    ax.text(x + 1.4, y + 0.4, "?", ha="center", va="center", fontsize=14, color=VERMILION)
    ax.text(0.55, 5.25, "base case", ha="center", fontsize=10.5, color=GREY)
    ax.annotate("", (0.55, 4.85), (0.55, 5.2), arrowprops=dict(arrowstyle="->", color=GREY))
    ax.text(5.9, 5.25, "each arrow is the same proved implication  P(k) ⇒ P(k+1)", ha="center", fontsize=10.5,
            color=GREY)
    ax.set_xlim(-5.4, 10.4)
    ax.set_ylim(-0.3, 5.7)
    ax.axis("off")
    ax.set_title("Induction needs both parts: a first true case and an implication that works for every k",
                 fontsize=12.5)
    path = outdir / "010_induction_chain.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _pairing(plt, outdir: Path) -> Path:
    from matplotlib.patches import Rectangle

    n = 6
    fig, ax = plt.subplots(figsize=(8.4, 6.4))
    for row in range(1, n + 1):
        y = n - row
        for col in range(n + 1):
            first = col < row
            ax.add_patch(Rectangle((col, y), 0.94, 0.94, facecolor=BLUE if first else ORANGE, alpha=0.45,
                                   edgecolor="black", hatch="//" if first else ".."))
        ax.text(-0.25, y + 0.47, f"{row}", ha="right", va="center", fontsize=12, color=BLUE, weight="bold")
        ax.text(n + 1.2, y + 0.47, f"{n + 1 - row}", ha="left", va="center", fontsize=12, color=VERMILION,
                weight="bold")
        ax.text(n + 2.3, y + 0.47, f"{row} + {n + 1 - row} = {n + 1}", ha="left", va="center", fontsize=11)
    ax.text(-0.25, n + 0.35, "forward\n(lined)", ha="right", fontsize=10, color=BLUE)
    ax.text(n + 1.2, n + 0.35, "backward\n(dotted)", ha="left", fontsize=10, color=VERMILION)
    ax.annotate("", (0, -0.3), (n + 0.94, -0.3), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text((n + 1) / 2, -0.75, f"n + 1 = {n + 1} squares in every row", ha="center", fontsize=11)
    ax.annotate("", (-1.3, 0), (-1.3, n - 0.06), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(-1.5, n / 2, f"n = {n} rows", ha="right", va="center", fontsize=11, rotation=90)
    ax.set_xlim(-2.6, n + 5.6)
    ax.set_ylim(-1.2, n + 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Two copies of 1 + 2 + … + {n} fill a {n} by {n + 1} rectangle: 2·S = {n}·{n + 1} = {n * (n + 1)}, "
                 f"so S = {n * (n + 1) // 2}", fontsize=12)
    path = outdir / "010_sum_pairing_rectangle.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _prime_formula(plt, outdir: Path) -> Path:
    def is_prime(m):
        if m < 2:
            return False
        d = 2
        while d * d <= m:
            if m % d == 0:
                return False
            d += 1
        return True

    ns = list(range(0, 45))
    ok = [is_prime(n * n + n + 41) for n in ns]
    fig, ax = plt.subplots(figsize=(11.0, 3.6))
    for n, good in zip(ns, ok):
        ax.plot(n, 0, "o" if good else "X", markersize=9 if good else 15,
                color=BLUE if good else VERMILION, markeredgecolor="black")
    first = ok.index(False)
    ax.annotate(f"n = {first}: {first}² + {first} + 41 = {first * first + first + 41} = 41 × 41\nnot prime",
                (first, 0), (first - 9, 0.62), fontsize=11, color=VERMILION,
                arrowprops=dict(arrowstyle="->", color=VERMILION, lw=2))
    ax.annotate("", (0, -0.42), (first - 1, -0.42), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.5))
    ax.text((first - 1) / 2, -0.72, f"{first} tests in a row pass (n = 0 to {first - 1}): circles",
            ha="center", fontsize=11, color=BLUE)
    ax.text(43.0, -0.72, "crosses: fail", ha="center", fontsize=11, color=VERMILION)
    ax.set_xlabel("n", fontsize=12)
    ax.set_xticks(range(0, 45, 5))
    ax.set_yticks([])
    ax.set_ylim(-1.0, 1.1)
    ax.set_xlim(-1.5, 45.5)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_title("Is n² + n + 41 prime for every n?  Forty passing tests did not make it true", fontsize=12.5)
    path = outdir / "010_forty_tests_then_failure.png"
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 010 into outdir; return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [f(plt, outdir) for f in (_tiles, _square_vs_x, _methods, _induction, _pairing, _prime_formula)]
