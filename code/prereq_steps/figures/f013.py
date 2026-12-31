"""f013.py -- figures for prereq lesson 013 (quadratics and completing the square).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#555555"


def _area_model(plt, outdir: Path) -> Path:
    from matplotlib.patches import Rectangle

    x, h = 5.0, 3.0   # the picture needs some length for x; any positive length shows the same thing
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    ax.add_patch(Rectangle((0, 0), x, x, facecolor=BLUE, alpha=0.45, edgecolor="black", linewidth=1.5))
    ax.add_patch(Rectangle((x, 0), h, x, facecolor=ORANGE, alpha=0.55, edgecolor="black", linewidth=1.5))
    ax.add_patch(Rectangle((0, x), x, h, facecolor=ORANGE, alpha=0.55, edgecolor="black", linewidth=1.5))
    ax.add_patch(Rectangle((x, x), h, h, facecolor="white", edgecolor=RED, linewidth=2.0, hatch="//",
                           linestyle="--"))
    ax.text(x / 2, x / 2, "square\nx by x\narea x²", ha="center", va="center", fontsize=14)
    ax.text(x + h / 2, x / 2, "strip\n3 by x\narea 3x", ha="center", va="center", fontsize=13)
    ax.text(x / 2, x + h / 2, "strip  x by 3  area 3x", ha="center", va="center", fontsize=13)
    ax.text(x + h / 2, x + h / 2, "missing\ncorner\n3 by 3\narea 9", ha="center", va="center", fontsize=12,
            color="black", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.annotate("", xy=(0, -0.45), xytext=(x, -0.45), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(x / 2, -0.95, "x", ha="center", fontsize=14)
    ax.annotate("", xy=(x, -0.45), xytext=(x + h, -0.45), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(x + h / 2, -0.95, "3", ha="center", fontsize=14)
    ax.annotate("", xy=(-0.45, 0), xytext=(-0.45, x), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(-0.95, x / 2, "x", va="center", fontsize=14)
    ax.annotate("", xy=(-0.45, x), xytext=(-0.45, x + h), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(-0.95, x + h / 2, "3", va="center", fontsize=14)
    ax.text((x + h) / 2, x + h + 0.45, "whole side: x + 3", ha="center", fontsize=13)
    ax.set_xlim(-1.5, x + h + 0.6)
    ax.set_ylim(-1.5, x + h + 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("x² + 6x is a square with a missing corner.\nAdding 9 completes it: x² + 6x + 9 = (x + 3)²",
                 fontsize=14)
    fig.tight_layout()
    path = outdir / "013_area_model.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _three_cases(plt, np, outdir: Path) -> Path:
    x = np.linspace(-2.0, 4.0, 400)
    cases = [
        (-2.0, BLUE, "-", "(x−1)² − 2:  Δ = 8 > 0, two real roots"),
        (0.0, GREEN, "--", "(x−1)²:  Δ = 0, one repeated root"),
        (1.5, RED, ":", "(x−1)² + 1.5:  Δ = −6 < 0, no real root"),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.axhline(0.0, color="black", linewidth=1.2)
    for k, colour, style, label in cases:
        ax.plot(x, (x - 1) ** 2 + k, color=colour, linestyle=style, linewidth=2.4, label=label)
        ax.plot([1], [k], marker="s", color=colour, markersize=8)
    r = np.sqrt(2.0)
    ax.plot([1 - r, 1 + r], [0, 0], linestyle="none", marker="o", color=BLUE, markersize=10)
    # open circle for the touching root, drawn large enough that the green vertex square shows inside it
    ax.plot([1], [0], linestyle="none", marker="o", color=GREEN, markersize=19, markerfacecolor="none",
            markeredgewidth=2.2, zorder=5)
    ax.annotate("1 − √2", xy=(1 - r, 0), xytext=(1 - r - 1.0, 1.6), fontsize=12,
                arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate("1 + √2", xy=(1 + r, 0), xytext=(1 + r + 0.25, 1.6), fontsize=12,
                arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate("lowest point is above the axis:\nthe curve never reaches 0", xy=(1, 1.5), xytext=(1.75, -2.6),
                fontsize=11, arrowprops=dict(arrowstyle="->", color=GREY))
    ax.set_xlabel("input x", fontsize=13)
    ax.set_ylabel("output q(x)", fontsize=13)
    ax.set_ylim(-3.0, 9.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", fontsize=11)
    ax.set_title("The same bowl at three heights: the sign of Δ counts the real roots\n"
                 "(circles: roots on the axis; squares: the vertex of each curve)", fontsize=13)
    fig.tight_layout()
    path = outdir / "013_three_cases.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _vertex(plt, np, outdir: Path) -> Path:
    x = np.linspace(-0.6, 4.6, 400)
    y = 2 * x**2 - 8 * x + 5
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    ax.axhline(0.0, color="black", linewidth=1.2)
    ax.plot(x, y, color=BLUE, linewidth=2.4, label="q(x) = 2x² − 8x + 5 = 2(x − 2)² − 3")
    ax.axvline(2.0, color=GREY, linestyle="--", linewidth=1.5, label="axis of symmetry x = 2")
    xs = np.array([0, 1, 2, 3, 4])
    ax.plot(xs, 2 * xs**2 - 8 * xs + 5, linestyle="none", marker="o", color="black", markersize=7,
            label="table points x = 0, 1, 2, 3, 4")
    ax.plot([2], [-3], marker="s", color=RED, markersize=13, linestyle="none", label="vertex (2, −3): the minimum")
    # the table point (2, -3) drawn again on top of the square, so all five black dots are visible
    ax.plot([2], [-3], marker="o", color="black", markersize=5, linestyle="none", zorder=5)
    r = np.sqrt(1.5)
    ax.plot([2 - r, 2 + r], [0, 0], linestyle="none", marker="D", color=GREEN, markersize=9,
            label="roots 2 − √(3/2) and 2 + √(3/2)")
    ax.annotate("", xy=(1, -1), xytext=(3, -1), arrowprops=dict(arrowstyle="<->", color=ORANGE, linewidth=2))
    ax.text(2.07, -0.75, "same height at 2 − 1 and 2 + 1", fontsize=10.5, color="black")
    ax.annotate("", xy=(0, 5), xytext=(4, 5), arrowprops=dict(arrowstyle="<->", color=ORANGE, linewidth=2))
    ax.text(2.07, 5.25, "same height at 2 − 2 and 2 + 2", fontsize=10.5, color="black")
    for xv, yv in zip(xs, 2 * xs**2 - 8 * xs + 5):
        if xv == 1:
            ax.text(xv - 0.12, yv - 0.8, f"({xv}, {yv})", fontsize=10, ha="right")
        elif xv <= 2:
            ax.text(xv - 0.1, yv + 0.45, f"({xv}, {yv})", fontsize=10, ha="right")
        else:
            ax.text(xv + 0.12, yv - 0.75, f"({xv}, {yv})", fontsize=10, ha="left")
    ax.set_xlabel("input x", fontsize=13)
    ax.set_ylabel("output q(x)", fontsize=13)
    ax.set_ylim(-4.5, 9.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", fontsize=10, ncol=1)
    ax.set_title("Vertex form reads the graph: lowest point (2, −3), mirror line x = 2", fontsize=13)
    fig.tight_layout()
    path = outdir / "013_vertex.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _sign_chart(plt, np, outdir: Path) -> Path:
    x = np.linspace(0.5, 4.5, 400)
    y = (x - 2) * (x - 3)
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.axhline(0.0, color="black", linewidth=1.2)
    ax.plot(x, y, color=BLUE, linewidth=2.4, label="(x − 2)(x − 3) = x² − 5x + 6")
    inside = (x >= 2) & (x <= 3)
    ax.fill_between(x[inside], y[inside], 0.0, facecolor=ORANGE, alpha=0.5, hatch="//", edgecolor=GREY,
                    label="product ≤ 0: the solution set [2, 3]")
    ax.plot([2, 3], [0, 0], linestyle="none", marker="o", color=RED, markersize=11,
            label="roots 2 and 3 (included, because 0 ≤ 0)")
    ax.plot([2, 3], [-0.9, -0.9], color=RED, linewidth=5, solid_capstyle="butt")
    ax.plot([2, 3], [-0.9, -0.9], linestyle="none", marker="o", color=RED, markersize=9)
    ax.text(2.5, -1.2, "[2, 3]", ha="center", fontsize=12)
    ax.text(1.2, 1.9, "x < 2\n(−)(−) = +", ha="center", fontsize=12)
    ax.text(2.5, 0.35, "2 < x < 3\n(+)(−) = −", ha="center", fontsize=12)
    ax.text(3.8, 1.9, "x > 3\n(+)(+) = +", ha="center", fontsize=12)
    ax.axvline(2.0, color=GREY, linestyle=":", linewidth=1.2)
    ax.axvline(3.0, color=GREY, linestyle=":", linewidth=1.2)
    ax.set_xlabel("input x", fontsize=13)
    ax.set_ylabel("value of the product", fontsize=13)
    ax.set_ylim(-1.5, 4.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", fontsize=10.5)
    ax.set_title("A quadratic inequality is a sign question on three intervals", fontsize=13)
    fig.tight_layout()
    path = outdir / "013_sign_chart.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _squared_error(plt, np, outdir: Path) -> Path:
    t = np.linspace(0.0, 8.0, 400)
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    ax.plot(t, (t - 2) ** 2, color=GREEN, linestyle="--", linewidth=2, label="(θ − 2)²: error on the observation 2")
    ax.plot(t, (t - 6) ** 2, color=PURPLE, linestyle=":", linewidth=2.6, label="(θ − 6)²: error on the observation 6")
    ax.plot(t, (t - 2) ** 2 + (t - 6) ** 2, color=BLUE, linewidth=2.6, label="L(θ) = sum = 2(θ − 4)² + 8")
    ax.plot([4], [8], marker="s", color=RED, markersize=11, linestyle="none",
            label="minimizer θ = 4, minimum value L = 8")
    ax.plot([2, 6], [0, 0], linestyle="none", marker="^", color="black", markersize=11, clip_on=False,
            label="the two observations, 2 and 6")
    ax.axvline(4.0, color=GREY, linestyle="--", linewidth=1.2)
    ax.annotate("each piece is 2² = 4 here;\n4 + 4 = 8", xy=(4, 4), xytext=(4.5, 14), fontsize=11,
                arrowprops=dict(arrowstyle="->", color=GREY))
    ax.plot([4], [4], marker="o", color="black", markersize=6)
    ax.set_xlabel("parameter θ (the single number we predict)", fontsize=13)
    ax.set_ylabel("squared error", fontsize=13)
    ax.set_ylim(0.0, 42.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", fontsize=10.5)
    ax.set_title("Two squared errors add up to one bowl; its lowest point is at the mean, 4", fontsize=13)
    fig.tight_layout()
    path = outdir / "013_squared_error.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def cancellation_errors():
    """Relative error of the small root of x**2 - b*x + 1 = 0 for b = 10, 100, ..., 1e9: (ks, naive, stable)."""
    import math
    from decimal import Decimal, localcontext

    ks, naive_err, stable_err = [], [], []
    with localcontext() as ctx:
        ctx.prec = 50
        for k in range(1, 10):
            b = 10.0**k
            root_delta = math.sqrt(b * b - 4.0)
            big = (b + root_delta) / 2.0
            naive = (b - root_delta) / 2.0
            stable = 1.0 / big
            big_b = Decimal(10) ** k
            exact = (big_b - (big_b * big_b - 4).sqrt()) / 2
            ks.append(k)
            naive_err.append(float(abs(Decimal(naive) - exact) / exact))
            stable_err.append(float(abs(Decimal(stable) - exact) / exact))
    return ks, naive_err, stable_err


def _cancellation(plt, np, outdir: Path) -> Path:
    ks, naive_err, stable_err = cancellation_errors()
    b = [10.0**k for k in ks]
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.loglog(b, naive_err, marker="o", color=RED, linewidth=2, markersize=8,
              label="textbook formula: (b − √Δ)/2")
    ax.loglog(b, stable_err, marker="s", color=BLUE, linestyle="--", linewidth=2, markersize=8,
              label="stable route: 1 / (large root)")
    ax.axhline(2.220446049250313e-16, color=GREY, linestyle=":", linewidth=1.5)
    ax.text(12, 3.5e-16, "2.2e-16: spacing of floats near 1", fontsize=10.5, color="black")
    ax.axhline(1.0, color=GREY, linestyle=":", linewidth=1.5)
    ax.text(12, 1.6, "relative error 1: every digit wrong", fontsize=10.5, color="black")
    ax.set_xlabel("coefficient b in x² − b·x + 1 = 0  (logarithmic axis)", fontsize=12)
    ax.set_ylabel("relative error of the small root (logarithmic axis)", fontsize=12)
    ax.set_ylim(1e-18, 1e3)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.14), fontsize=10.5)
    ax.set_title("Same mathematics, two programs: the subtraction loses the digits", fontsize=13)
    fig.tight_layout()
    path = outdir / "013_cancellation.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _area_model(plt, outdir),
        _three_cases(plt, np, outdir),
        _vertex(plt, np, outdir),
        _sign_chart(plt, np, outdir),
        _squared_error(plt, np, outdir),
        _cancellation(plt, np, outdir),
    ]
