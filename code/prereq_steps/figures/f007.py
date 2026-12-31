"""f007.py -- figures for prereq lesson 007 (expressions, equations and inequalities).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set, and every
distinction made by colour is also made by a marker shape, a hatch or a text label.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#555555"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12})
    return plt


def substitution_table(outdir: Path) -> Path:
    """An equation as a search: the value of 3x + 2 for each x, with the one x that gives 11 marked."""
    plt = _plt()
    xs = list(range(-2, 7))
    left = [3 * x + 2 for x in xs]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    rows = [("input x", xs), ("left side 3x + 2", left), ("right side 11", [11] * len(xs))]
    for r, (name, values) in enumerate(rows):
        y = 2 - r
        ax.text(-0.25, y + 0.5, name, ha="right", va="center", fontsize=12)
        for c, v in enumerate(values):
            hit = left[c] == 11
            face = "#CDEBDD" if hit else "white"
            ax.add_patch(plt.Rectangle((c, y), 1, 1, facecolor=face, edgecolor=GREY,
                                       hatch="//" if hit else None, linewidth=1.2))
            ax.text(c + 0.5, y + 0.5, str(v), ha="center", va="center", fontsize=13,
                    fontweight="bold" if hit else "normal")
    hit_col = left.index(11)
    ax.annotate("only here are the two sides equal:\nx = 3 is the solution", xy=(hit_col + 0.5, 0),
                xytext=(hit_col + 0.5, -1.25), ha="center", va="center", fontsize=12,
                arrowprops={"arrowstyle": "->", "color": GREEN, "linewidth": 2})
    ax.set_xlim(-3.4, len(xs) + 0.2)
    ax.set_ylim(-1.8, 3.2)
    ax.axis("off")
    ax.set_title("Solving 3x + 2 = 11 is a search for the input that makes both sides equal")
    fig.tight_layout()
    path = outdir / "007_substitution_table.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def area_distribution(outdir: Path) -> Path:
    """Area models: 3(2x + 3) = 6x + 9, and why x and x^2 are not like terms."""
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = 2.0                                      # the drawn length of x; any positive length gives the same picture
    # left panel: one rectangle of height 3 and width 2x + 3, split into two parts
    a.add_patch(plt.Rectangle((0, 0), 2 * x, 3, facecolor="#CFE3F3", edgecolor=BLUE, hatch="..", linewidth=1.5))
    a.add_patch(plt.Rectangle((2 * x, 0), 3, 3, facecolor="#FBE6B8", edgecolor=ORANGE, hatch="xx", linewidth=1.5))
    a.text(x, 1.5, "area\n3 × 2x = 6x", ha="center", va="center", fontsize=12,
           bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    a.text(2 * x + 1.5, 1.5, "area\n3 × 3 = 9", ha="center", va="center", fontsize=12,
           bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    a.text(x, -0.35, "width 2x", ha="center", va="top")
    a.text(2 * x + 1.5, -0.35, "width 3", ha="center", va="top")
    a.text(-0.3, 1.5, "height 3", ha="right", va="center", rotation=90)
    a.text((2 * x + 3) / 2, 3.35, "whole width 2x + 3", ha="center", va="bottom")
    a.set_xlim(-1.2, 2 * x + 3.6)
    a.set_ylim(-1.2, 4.2)
    a.set_aspect("equal")
    a.axis("off")
    a.set_title("3(2x + 3) = 6x + 9: one rectangle, two parts")
    # right panel: a strip 1 by x and a square x by x are different shapes
    b.add_patch(plt.Rectangle((0, 0), x, 1, facecolor="#CFE3F3", edgecolor=BLUE, hatch="..", linewidth=1.5))
    b.text(x / 2, 0.5, "area x", ha="center", va="center", bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    b.text(x / 2, -0.25, "width x", ha="center", va="top")
    b.text(-0.2, 0.5, "height 1", ha="right", va="center")
    b.add_patch(plt.Rectangle((3.6, 0), x, x, facecolor="#F6D5C3", edgecolor=RED, hatch="//", linewidth=1.5))
    b.text(3.6 + x / 2, x / 2, "area x²", ha="center", va="center",
           bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    b.text(3.6 + x / 2, -0.25, "width x", ha="center", va="top")
    b.text(3.6 + x + 0.2, x / 2, "height x", ha="left", va="center")
    b.text(2.8, 2.9, "a strip and a square:\nnot like terms, so x + x² stays as it is", ha="center", va="center")
    b.set_xlim(-1.6, 7.4)
    b.set_ylim(-1.0, 3.6)
    b.set_aspect("equal")
    b.axis("off")
    b.set_title("x and x² measure different shapes")
    fig.tight_layout()
    path = outdir / "007_area_distribution.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _number_line(ax, lo, hi, title, top=1.0):
    ax.axhline(0, color=GREY, linewidth=1.2)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [-0.08, 0.08], color=GREY, linewidth=1)
        ax.text(t, -0.42, str(t).replace("-", "−"), ha="center", va="center", fontsize=11)
    ax.set_xlim(lo - 0.7, hi + 0.7)
    ax.set_ylim(-0.9, top)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12)


def inequality_number_lines(outdir: Path) -> Path:
    """Solution sets of two inequalities, and the order reversal under multiplication by -1."""
    plt = _plt()
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.0), gridspec_kw={"height_ratios": [1, 1, 1.5]})
    lo, hi = -7, 7
    ax = axes[0]
    _number_line(ax, lo, hi, "x < 3: every point left of 3; the open circle says 3 itself is NOT included")
    ax.annotate("", xy=(lo - 0.5, 0.3), xytext=(3, 0.3), arrowprops={"arrowstyle": "->", "color": BLUE, "linewidth": 4})
    ax.plot(3, 0.3, "o", markersize=13, markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=2.5)
    ax = axes[1]
    _number_line(ax, lo, hi, "x ≤ −4: every point left of −4; the filled circle says −4 itself IS included")
    ax.annotate("", xy=(lo - 0.5, 0.3), xytext=(-4, 0.3), arrowprops={"arrowstyle": "->", "color": RED, "linewidth": 4})
    ax.plot(-4, 0.3, "o", markersize=13, markerfacecolor=RED, markeredgecolor=RED, markeredgewidth=2.5)
    ax = axes[2]
    _number_line(ax, lo, hi, "Multiplying by −1 mirrors every point through 0, so left and right swap: 2 < 5 becomes −2 > −5",
                 top=1.9)
    for value, colour, marker, dy in ((2, GREEN, "s", 0.3), (5, ORANGE, "^", 0.3)):
        ax.plot(value, dy, marker, markersize=12, color=colour)
        ax.plot(-value, dy, marker, markersize=12, markerfacecolor="white", markeredgecolor=colour, markeredgewidth=2.5)
        ax.annotate("", xy=(-value + 0.25, dy + 0.28), xytext=(value - 0.25, dy + 0.28),
                    arrowprops={"arrowstyle": "->", "color": colour, "linewidth": 1.5,
                                "connectionstyle": "arc3,rad=0.25"})
    ax.text(6.9, -0.78, "filled = before, hollow = after", ha="right", va="center", fontsize=10.5)
    fig.tight_layout()
    path = outdir / "007_inequality_number_lines.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def solution_sets(outdir: Path) -> Path:
    """How three operations change a solution set: squaring adds, dividing by x removes, cancelling hides a hole."""
    plt = _plt()
    fig, axes = plt.subplots(3, 2, figsize=(12, 6.6))
    lo, hi = -4, 4
    cases = [
        ("x = −3", [-3], "after squaring both sides: x² = 9", [-3, 3], [3], [], "3 is an extra candidate"),
        ("x² = x", [0, 1], "after dividing both sides by x: x = 1", [1], [], [0], "the solution 0 was lost"),
        ("(x² − 1)/(x − 1) = 2   (x = 1 is not allowed)", [], "after cancelling: x + 1 = 2", [1], [1], [],
         "1 is outside the original domain"),
    ]
    for r, (t0, s0, t1, s1, extra, lost, note) in enumerate(cases):
        for c, (title, sols) in enumerate(((t0, s0), (t1, s1))):
            ax = axes[r][c]
            _number_line(ax, lo, hi, title)
            for s in sols:
                bad = c == 1 and s in extra
                ax.plot(s, 0.32, "X" if bad else "o", markersize=14, color=RED if bad else BLUE)
            if c == 1:
                for s in lost:
                    ax.plot(s, 0.32, "o", markersize=14, markerfacecolor="white", markeredgecolor=GREY,
                            markeredgewidth=2, linestyle="none")
                    ax.text(s, 0.75, "lost", ha="center", va="center", fontsize=10.5, color=GREY)
                ax.text(hi + 0.6, -0.8, note, ha="right", va="center", fontsize=10.5)
            if r == 2 and c == 0:
                ax.plot(1, 0.32, "o", markersize=14, markerfacecolor="white", markeredgecolor=GREY, markeredgewidth=2)
                ax.text(1, 0.78, "hole: undefined", ha="center", va="center", fontsize=10.5, color=GREY)
                ax.text(hi + 0.6, -0.8, "no solution at all", ha="right", va="center", fontsize=10.5)
    fig.suptitle("Left: the true solutions (filled circles). Right: what the changed equation offers "
                 "(X = false candidate)", fontsize=12.5)
    fig.tight_layout()
    path = outdir / "007_solution_sets.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def budget_counts(outdir: Path) -> Path:
    """Worked example: t = 6 + 2n seconds against a budget of 26 seconds, for whole record counts."""
    plt = _plt()
    ns = list(range(0, 14))
    ts = [6 + 2 * n for n in ns]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for n, t in zip(ns, ts):
        ok = t <= 26
        ax.bar(n, t, color="#CFE3F3" if ok else "#F6D5C3", edgecolor=BLUE if ok else RED,
               hatch=None if ok else "//", linewidth=1.3)
        ax.text(n, t + 0.5, str(t), ha="center", va="bottom", fontsize=10.5)
    ax.axhline(26, color=GREY, linestyle="--", linewidth=1.8)
    ax.text(-0.4, 26.4, "budget: 26 seconds (dashed line)", ha="left", va="bottom", fontsize=11)
    ax.bar([0], [6], color="none", edgecolor=GREEN, linewidth=2.5)
    ax.annotate("setup cost: 6 s\nbefore any record", xy=(-0.3, 6.3), xytext=(-0.4, 17.5), fontsize=11,
                arrowprops={"arrowstyle": "->", "color": GREEN})
    ax.set_xticks(ns)
    ax.set_xlabel("n, the number of records (a whole number, 0 or more)")
    ax.set_ylabel("t = 6 + 2n, total time in seconds")
    ax.set_ylim(0, 36)
    ax.set_title("6 + 2n ≤ 26 holds for n = 0 to 10 (plain bars); it fails from n = 11 (hatched bars)")
    fig.tight_layout()
    path = outdir / "007_budget_counts.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [substitution_table(outdir), area_distribution(outdir), inequality_number_lines(outdir),
            solution_sets(outdir), budget_counts(outdir)]
