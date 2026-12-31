"""f006.py -- figures for prereq lesson 006 (powers, roots and scientific notation).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a marker shape, a line style or a text label.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"


def _squares(plt, path: Path, sides=(1, 2, 3, 4)) -> Path:
    """Squares of side a drawn as grids of unit squares: a squared counts the cells."""
    fig, ax = plt.subplots(figsize=(10, 3.9))
    x0 = 0.0
    for a in sides:
        for r in range(a):
            for c in range(a):
                ax.add_patch(plt.Rectangle((x0 + c, r), 1, 1, facecolor=BLUE, edgecolor="black", alpha=0.55,
                                           hatch=".."))
        ax.text(x0 + a / 2, -0.35, f"side {a}", ha="center", va="top", fontsize=11)
        ax.text(x0 + a / 2, a + 0.25, f"{a}^2 = {a} x {a} = {a * a} unit square{'s' if a > 1 else ''}", ha="center", va="bottom",
                fontsize=10.5)
        x0 += a + 1.6
    ax.set_xlim(-1.4, x0 - 0.2)
    ax.set_ylim(-1.1, max(sides) + 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title('"a squared" is the number of unit squares in a square of side a', fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _factor_row(ax, x, y, n, colour, hatch, label="2", crossed=0):
    for k in range(n):
        ax.add_patch(plt_Rectangle((x + k * 0.62, y), 0.5, 0.5, facecolor=colour, edgecolor="black", hatch=hatch,
                                   alpha=0.7))
        ax.text(x + k * 0.62 + 0.25, y + 0.25, label, ha="center", va="center", fontsize=11,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
        if k < crossed:
            ax.plot([x + k * 0.62, x + k * 0.62 + 0.5], [y, y + 0.5], color="black", linewidth=2)
            ax.plot([x + k * 0.62, x + k * 0.62 + 0.5], [y + 0.5, y], color="black", linewidth=2)
    return x + n * 0.62


plt_Rectangle = None


def _exponent_rules(plt, path: Path) -> Path:
    """Each rule as a picture of boxes, one box per factor of 2."""
    global plt_Rectangle
    plt_Rectangle = plt.Rectangle
    fig, ax = plt.subplots(figsize=(10, 6.2))
    # product rule
    y = 5.2
    ax.text(0, y + 0.95, "Product rule: join the two groups of factors and count", fontsize=11.5, fontweight="bold")
    end = _factor_row(ax, 0, y, 3, BLUE, "//")
    ax.text(end + 0.1, y + 0.25, "x", fontsize=13, va="center")
    end2 = _factor_row(ax, end + 0.55, y, 2, ORANGE, "..")
    ax.text(end2 + 0.2, y + 0.25, "2^3 x 2^2 = 2^(3+2) = 2^5 = 32      (3 boxes and 2 boxes make 5 boxes)", fontsize=11,
            va="center")
    # power rule
    y = 2.9
    ax.text(0, y + 1.6, "Power rule: repeat the whole group; rows times boxes per row", fontsize=11.5,
            fontweight="bold")
    _factor_row(ax, 0, y + 0.65, 3, BLUE, "//")
    end = _factor_row(ax, 0, y, 3, BLUE, "//")
    ax.text(end + 0.55 + 2 * 0.62 + 0.2, y + 0.55,
            "(2^3)^2 = 2^(3x2) = 2^6 = 64      (2 rows of 3 boxes make 6 boxes)", fontsize=11, va="center")
    # quotient rule
    y = 0.4
    ax.text(0, y + 1.75, "Quotient rule: each box below cancels one box above (allowed because 2 is not 0)",
            fontsize=11.5, fontweight="bold")
    end = _factor_row(ax, 0, y + 0.75, 5, BLUE, "//", crossed=3)
    ax.plot([0, end - 0.12], [y + 0.625, y + 0.625], color="black", linewidth=1.5)
    _factor_row(ax, 0, y, 3, ORANGE, "..", crossed=3)
    ax.text(end + 0.2, y + 0.62, "2^5 / 2^3 = 2^(5-3) = 2^2 = 4      (5 boxes, 3 cancelled, 2 left)", fontsize=11,
            va="center")
    ax.set_xlim(-0.3, 12.5)
    ax.set_ylim(-0.2, 6.9)
    ax.axis("off")
    ax.set_title("The exponent rules are box counting: every box is one factor of 2", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _power_ladder(plt, path: Path, base: int = 2, low: int = -3, high: int = 4) -> Path:
    """Powers of the base in a row: one step right multiplies by the base, one step left divides."""
    exps = list(range(low, high + 1))
    base_text = f"({base})" if base < 0 else str(base)
    fig, ax = plt.subplots(figsize=(11, 4.0))
    for i, k in enumerate(exps):
        value = Fraction(base) ** k
        if k > 0:
            colour, hatch = BLUE, "//"
        elif k == 0:
            colour, hatch = ORANGE, ""
        else:
            colour, hatch = GREEN, ".."
        ax.add_patch(plt.Rectangle((i, 0), 0.86, 1.0, facecolor=colour, edgecolor="black", hatch=hatch, alpha=0.5))
        ax.text(i + 0.43, 1.2, f"{base_text}^{k}" if k >= 0 else f"{base_text}^({k})", ha="center", va="bottom", fontsize=12)
        ax.text(i + 0.43, 0.5, str(value), ha="center", va="center", fontsize=13,
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
        if i < len(exps) - 1:
            ax.annotate("", xy=(i + 1.02, -0.3), xytext=(i + 0.84, -0.3),
                        arrowprops=dict(arrowstyle="->", color="black"))
    n = len(exps)
    ax.annotate("", xy=(n - 0.14, -0.75), xytext=(0, -0.75), arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
    ax.text(n / 2, -0.85, f"one step right: multiply by {base} (the exponent goes up by 1)", ha="center", va="top",
            fontsize=11)
    ax.annotate("", xy=(0, -1.5), xytext=(n - 0.14, -1.5), arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
    ax.text(n / 2, -1.6, f"one step left: divide by {base} (the exponent goes down by 1)", ha="center", va="top",
            fontsize=11)
    ax.text(0, 1.95, "negative exponents (dotted): reciprocals", fontsize=10.5, ha="left")
    ax.text(n - 0.14, 1.95, "positive exponents (striped): repeated factors", fontsize=10.5, ha="right")
    ax.text(exps.index(0) + 0.43, 2.45, "exponent 0 (plain): the value 1", fontsize=10.5, ha="center")
    ax.set_xlim(-0.3, n + 0.2)
    ax.set_ylim(-2.2, 3.0)
    ax.axis("off")
    ax.set_title(f"Keep dividing by {base} past {base_text}^1 and the pattern itself gives {base_text}^0 = 1 and the fractions",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _sqrt_graph(plt, path: Path, level: float = 9.0) -> Path:
    """Left: y = x^2 meets a horizontal line twice. Right: sqrt(x^2) is |x|, not x."""
    import numpy as np

    root = math.sqrt(level)
    root_relation = "=" if root.is_integer() else "≈"
    xs = np.linspace(-4.5, 4.5, 400)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8))
    a.plot(xs, xs ** 2, color=BLUE, linewidth=2, label="y = x^2")
    a.axhline(level, color=GREY, linestyle="--", linewidth=1.5, label=f"y = {level:g}")
    a.plot([root], [level], marker="o", markersize=11, color=RED, label=f"x {root_relation} {root:g}: the one the symbol sqrt picks")
    if level > 0:
        a.plot([-root], [level], marker="s", markersize=10, color=ORANGE, markeredgecolor="black",
               label=f"x {root_relation} {-root:g}: also a solution of x^2 = {level:g}")
    a.vlines([root, -root], 0, level, color=GREY, linestyle=":", linewidth=1)
    a.axhline(0, color="black", linewidth=0.8)
    a.axvline(0, color="black", linewidth=0.8)
    a.set_xlabel("x (the number being squared)", fontsize=11)
    a.set_ylabel("y (the square)", fontsize=11)
    a.set_ylim(-1, 21)
    a.legend(fontsize=9, loc="upper center")
    title = f"x^2 = {level:g} has two solutions; sqrt({level:g}) names one" if level > 0 else "x^2 = 0 has one solution: sqrt(0) = 0"
    a.set_title(title, fontsize=11.5)
    b.plot(xs, np.sqrt(xs ** 2), color=BLUE, linewidth=2.5, label="y = sqrt(x^2), which is |x|")
    b.plot(xs, xs, color=RED, linestyle="--", linewidth=1.5, label="y = x")
    b.plot([-4], [4], marker="o", markersize=10, color=BLUE)
    b.annotate("x = -4: sqrt(16) = 4, not -4", xy=(-4, 4), xytext=(-0.3, 4.15), fontsize=10, va="center",
               arrowprops=dict(arrowstyle="->", color="black"))
    b.axhline(0, color="black", linewidth=0.8)
    b.axvline(0, color="black", linewidth=0.8)
    b.set_xlabel("x", fontsize=11)
    b.set_ylabel("y", fontsize=11)
    b.legend(fontsize=9.5, loc="lower right")
    b.set_title("sqrt(x^2) is |x|: it equals x only for x >= 0", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def bisect_sqrt(target, lo, hi, steps):
    """Exact bisection for the square root of target: the list of (lo, hi) intervals, start included."""
    lo, hi = Fraction(lo), Fraction(hi)
    out = [(lo, hi)]
    for _ in range(steps):
        mid = (lo + hi) / 2
        if mid * mid <= target:
            lo = mid
        else:
            hi = mid
        out.append((lo, hi))
    return out


def _sqrt_bisection(plt, path: Path, target: int = 2, steps: int = 12) -> Path:
    """Left: the interval that traps sqrt(target) at each step. Right: its width on a logarithmic axis."""
    intervals = bisect_sqrt(target, 1, 2, steps)
    true = math.sqrt(target)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    for k, (lo, hi) in enumerate(intervals[:8]):
        a.plot([float(lo), float(hi)], [k, k], color=BLUE, linewidth=5, solid_capstyle="butt")
        a.plot([float(lo), float(hi)], [k, k], linestyle="none", marker="|", markersize=14, color="black")
    a.axvline(true, color=RED, linestyle="--", linewidth=1.5, label=f"sqrt({target}) ≈ {true:.6f} (6 decimal places)")
    a.invert_yaxis()
    a.set_xlabel("value (each bar is the interval known to contain the root)", fontsize=10.5)
    a.set_ylabel("step number", fontsize=11)
    a.legend(fontsize=10, loc="lower right")
    a.set_title("Each step keeps the half that still contains the root", fontsize=11.5)
    widths = [float(hi - lo) for lo, hi in intervals]
    b.semilogy(range(len(widths)), widths, marker="o", color=BLUE, linewidth=1.5)
    b.set_xlabel("step number", fontsize=11)
    b.set_ylabel("width of the interval (logarithmic scale)", fontsize=11)
    b.grid(True, which="both", alpha=0.3)
    b.set_title(f"The width halves every step: after {steps} steps it is 1/{2 ** steps}", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _scientific_scale(plt, path: Path) -> Path:
    """Landmark quantities on a line where each tick is one factor of ten."""
    marks = [
        (1e-9, "Adam epsilon\n1e-9"),
        (7.2e-4, "0.00072\n= 7.2e-4"),
        (1.0, "1\n= 1e0"),
        (600.0, "600\n= 6e2"),
        (4.5e4, "45000\n= 4.5e4"),
        (2e7, "2e7 parameters\n(worked example)"),
        (1e9, "1 GB in bytes\n1e9"),
    ]
    fig, ax = plt.subplots(figsize=(11, 3.9))
    ax.hlines(0, -9.6, 9.6, color="black", linewidth=1.5)
    for k in range(-9, 10):
        ax.vlines(k, -0.12, 0.12, color="black", linewidth=1)
        ax.text(k, -0.2, f"{k}", ha="center", va="top", fontsize=9.5)
    for i, (value, label) in enumerate(marks):
        x = math.log10(value)
        up = 0.45 if i % 2 == 0 else 1.25
        ax.plot([x], [0], marker="o", markersize=9, color=RED, zorder=3)
        ax.plot([x, x], [0, up], color=GREY, linewidth=1)
        ax.text(x, up + 0.03, label, ha="center", va="bottom", fontsize=9.5)
    ax.annotate("", xy=(4, -0.95), xytext=(3, -0.95), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=2))
    ax.text(3.5, -1.05, "one tick = one order of magnitude\n(a factor of ten)", ha="center", va="top", fontsize=10,
            color=BLUE)
    ax.set_xlim(-10, 10)
    ax.set_ylim(-1.9, 2.2)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_xlabel("exponent k in 10^k (the position of a number is set by its power of ten)", fontsize=11)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("Scientific notation places a number by its power of ten: 18 orders of magnitude on one line",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _growth(plt, path: Path, n_max: int = 16) -> Path:
    """Linear, quadratic and exponential counts on an ordinary and on a logarithmic vertical axis."""
    ns = list(range(1, n_max + 1))
    series = [("linear: n", [n for n in ns], BLUE, "o", "-"),
              ("quadratic: n^2", [n * n for n in ns], ORANGE, "s", "--"),
              ("exponential: 2^n", [2 ** n for n in ns], RED, "^", ":")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.7))
    for label, ys, colour, marker, style in series:
        a.plot(ns, ys, marker=marker, linestyle=style, color=colour, label=label, markeredgecolor="black")
        b.semilogy(ns, ys, marker=marker, linestyle=style, color=colour, label=label, markeredgecolor="black")
    upper = 4 * n_max * n_max
    clipped = 2 ** n_max > upper
    a.set_ylim(0, upper)
    a.set_xlabel("n (rows, side length or number of choices)", fontsize=11)
    a.set_ylabel("count (ordinary scale, cut off at the top)" if clipped else "count (ordinary scale)", fontsize=11)
    a.legend(fontsize=10)
    a.set_title("Ordinary axis: 2^n leaves the picture" if clipped else "Ordinary axis: all three curves fit", fontsize=11.5)
    b.set_xlabel("n", fontsize=11)
    b.set_ylabel("count (logarithmic scale)", fontsize=11)
    b.grid(True, which="both", alpha=0.3)
    b.legend(fontsize=10)
    b.set_title("Logarithmic axis: 2^n is a straight line;\nn and n^2 bend over", fontsize=11.5)
    fig.suptitle("Three kinds of growth: add a constant, grow with the square, double at every step", fontsize=12.5)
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
        _squares(plt, outdir / "006_squares.png"),
        _exponent_rules(plt, outdir / "006_exponent_rules.png"),
        _power_ladder(plt, outdir / "006_power_ladder.png"),
        _sqrt_graph(plt, outdir / "006_sqrt_graph.png"),
        _sqrt_bisection(plt, outdir / "006_sqrt_bisection.png"),
        _scientific_scale(plt, outdir / "006_scientific_scale.png"),
        _growth(plt, outdir / "006_growth.png"),
    ]


if __name__ == "__main__":
    import sys

    for p in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("prereq/figures")):
        print(p)
