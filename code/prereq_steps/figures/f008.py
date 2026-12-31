"""f008.py -- figures for prereq lesson 008 (functions, coordinates and straight lines).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set, and every
distinction made by colour is also made by a marker shape, a line style or a text label.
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


def _axes_through_origin(ax):
    ax.axhline(0, color=GREY, linewidth=1.3)
    ax.axvline(0, color=GREY, linewidth=1.3)
    ax.grid(True, color="#DDDDDD", linewidth=0.8)
    ax.set_axisbelow(True)


def mapping_diagram(outdir: Path) -> Path:
    """Left: squaring on {-2,...,2} is a function (two arrows may share a target). Right: 'both roots' is not."""
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.0))

    def column(ax, x, values, label, colour):
        for i, v in enumerate(values):
            y = len(values) - 1 - i
            ax.add_patch(plt.Circle((x, y), 0.3, facecolor="white", edgecolor=colour, linewidth=2))
            ax.text(x, y, str(v).replace("-", "−"), ha="center", va="center", fontsize=13)
        ax.text(x, len(values) - 0.25, label, ha="center", va="bottom", fontsize=12)

    ins = [-2, -1, 0, 1, 2]
    outs = [4, 1, 0]
    column(a, 0, ins, "inputs (domain)", BLUE)
    for i, v in enumerate(outs):
        y = 3.5 - 1.5 * i
        a.add_patch(plt.Rectangle((3.7, y - 0.3), 0.6, 0.6, facecolor="white", edgecolor=ORANGE, linewidth=2))
        a.text(4, y, str(v), ha="center", va="center", fontsize=13)
    a.text(4, 4.75, "outputs (range)", ha="center", va="bottom", fontsize=12)
    out_y = {4: 3.5, 1: 2.0, 0: 0.5}
    for i, v in enumerate(ins):
        a.annotate("", xy=(3.65, out_y[v * v]), xytext=(0.35, len(ins) - 1 - i),
                   arrowprops={"arrowstyle": "->", "color": GREY, "linewidth": 1.6})
    a.set_xlim(-1.2, 5.2)
    a.set_ylim(-0.9, 5.6)
    a.axis("off")
    a.set_title("x → x²: every input has exactly ONE arrow.\nA function (two inputs may share an output)")

    column(b, 0, [4, 1], "inputs", BLUE)
    for v, y in ((2, 1.6), (-2, 0.9), (1, 0.1), (-1, -0.6)):
        b.add_patch(plt.Rectangle((3.7, y - 0.27), 0.6, 0.54, facecolor="white", edgecolor=ORANGE, linewidth=2))
        b.text(4, y, str(v).replace("-", "−"), ha="center", va="center", fontsize=13)
    b.text(4, 2.2, "outputs", ha="center", va="bottom", fontsize=12)
    for (y0, targets) in ((1, (1.6, 0.9)), (0, (0.1, -0.6))):
        for k, t in enumerate(targets):
            b.annotate("", xy=(3.65, t), xytext=(0.35, y0),
                       arrowprops={"arrowstyle": "->", "color": RED, "linewidth": 1.6,
                                   "linestyle": "-" if k == 0 else "--"})
    b.set_xlim(-1.2, 5.2)
    b.set_ylim(-1.6, 3.0)
    b.axis("off")
    b.set_title("\"both square roots\": an input has TWO arrows.\nNot a function")
    fig.tight_layout()
    path = outdir / "008_mapping_diagram.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def points_and_line(outdir: Path) -> Path:
    """Left: plotting A(-2,-3) and B(2,-1) by moves from the origin. Right: the table of f(x) = 2x + 1 as points."""
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.6))
    _axes_through_origin(a)
    a.plot(0, 0, "o", color=GREY, markersize=7)
    a.annotate("origin (0, 0)", xy=(0, 0), xytext=(0.5, 2.3), fontsize=11,
               arrowprops={"arrowstyle": "->", "color": GREY})
    a.annotate("", xy=(-2, 0), xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": BLUE, "linewidth": 2.5})
    a.annotate("", xy=(-2, -3), xytext=(-2, 0), arrowprops={"arrowstyle": "->", "color": BLUE, "linewidth": 2.5})
    a.text(-1, 0.22, "2 left", ha="center", color=BLUE, fontsize=11)
    a.text(-2.15, -1.5, "3 down", ha="right", va="center", color=BLUE, fontsize=11)
    a.plot(-2, -3, "s", color=BLUE, markersize=11)
    a.text(-1.7, -3.2, "A (−2, −3)", ha="left", va="top", fontsize=12)
    a.annotate("", xy=(2, 0), xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": RED, "linewidth": 2.5,
                                                         "linestyle": "--"})
    a.annotate("", xy=(2, -1), xytext=(2, 0), arrowprops={"arrowstyle": "->", "color": RED, "linewidth": 2.5,
                                                          "linestyle": "--"})
    a.text(1, 0.22, "2 right", ha="center", color=RED, fontsize=11)
    a.text(2.15, -0.5, "1 down", ha="left", va="center", color=RED, fontsize=11)
    a.plot(2, -1, "^", color=RED, markersize=12)
    a.text(2.2, -1.25, "B (2, −1)", ha="left", va="top", fontsize=12)
    a.plot([2, 5], [5, 2], "D", color=GREEN, markersize=8, linestyle="none")
    a.text(2.2, 5.1, "(2, 5)", fontsize=11)
    a.text(5.2, 2.1, "(5, 2)", fontsize=11)
    a.set_xlim(-4, 6.5)
    a.set_ylim(-4.5, 6.5)
    a.set_xticks(range(-4, 7))
    a.set_yticks(range(-4, 7))
    a.set_aspect("equal")
    a.set_xlabel("x (horizontal: right is positive)")
    a.set_ylabel("y (vertical: up is positive)")
    a.set_title("A point is two moves from the origin:\nfirst along x, then along y")

    _axes_through_origin(b)
    xs = [-2, -1, 0, 1, 2]
    ys = [2 * x + 1 for x in xs]
    b.plot([-2.6, 2.6], [2 * -2.6 + 1, 2 * 2.6 + 1], color=BLUE, linewidth=1.8, label="every real x: the line")
    b.plot(xs, ys, "o", color=RED, markersize=9, linestyle="none", label="the five table rows")
    for x, y in zip(xs, ys):
        b.text(x + 0.18, y - 0.15, f"({x}, {y})".replace("-", "−"), fontsize=11, va="top")
    b.set_xlim(-3.2, 4)
    b.set_ylim(-5, 7)
    b.set_xticks(range(-3, 5))
    b.set_yticks(range(-5, 8))
    b.set_xlabel("x, the input")
    b.set_ylabel("f(x) = 2x + 1, the output")
    b.legend(loc="upper left", fontsize=10.5)
    b.set_title("The graph of f is the set of points (x, f(x)).\nA table gives a few of them")
    fig.tight_layout()
    path = outdir / "008_points_and_line.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def slope_triangle(outdir: Path) -> Path:
    """Left: rise 6 over run 3 between (1,3) and (4,9). Right: a wider vertical range compresses the same line into less height."""
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax in (a, b):
        ax.grid(True, color="#DDDDDD", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.plot([0, 5], [1, 11], color=BLUE, linewidth=2)
        ax.plot([1, 4], [3, 9], "o", color=RED, markersize=9, linestyle="none")
        ax.set_xlabel("x (records)")
        ax.set_ylabel("y (seconds)")
        ax.set_xlim(0, 5)
    a.plot([1, 4], [3, 3], color=GREEN, linewidth=2.5, linestyle="--")
    a.plot([4, 4], [3, 9], color=RED, linewidth=2.5, linestyle=":")
    a.text(2.5, 2.55, "run: 4 − 1 = 3 records", ha="center", va="top", color=GREEN, fontsize=11.5)
    a.text(4.1, 6, "rise:\n9 − 3 = 6\nseconds", ha="left", va="center", color=RED, fontsize=11.5)
    a.text(0.9, 3.3, "(1, 3)", ha="right", fontsize=11.5)
    a.text(3.9, 9.3, "(4, 9)", ha="right", fontsize=11.5)
    a.text(0.25, 10.2, "slope = rise / run = 6 / 3\n= 2 seconds per record", fontsize=12,
           bbox={"facecolor": "white", "edgecolor": GREY, "pad": 4})
    a.set_ylim(0, 12)
    a.set_title("Slope is rise divided by run")
    b.set_ylim(0, 60)
    b.text(0.25, 51, "same line, same slope 2;\nonly the vertical scale changed", fontsize=12,
           bbox={"facecolor": "white", "edgecolor": GREY, "pad": 4})
    b.set_title("Wider range (0–60), compressed vertical scale:\nthe same line looks flatter")
    fig.tight_layout()
    path = outdir / "008_slope_triangle.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def line_through_two_points(outdir: Path) -> Path:
    """The line through (2,7) and (5,13): intercept, interpolation at 4, extrapolation, and a curve through the same points."""
    plt = _plt()
    import numpy as np
    fig, ax = plt.subplots(figsize=(11, 6))
    xs = np.linspace(0, 9, 200)
    line = 2 * xs + 3
    curve = 2 * xs + 3 + (xs - 2) * (xs - 5) / 2
    ax.axvspan(2, 5, color="#E3F1E9", zorder=0)
    ax.text(3.5, 1.2, "between the two known inputs:\ninterpolation", ha="center", fontsize=11, color=GREEN)
    ax.text(7.2, 1.2, "outside them:\nextrapolation", ha="center", fontsize=11, color=GREY)
    ax.plot(xs, line, color=BLUE, linewidth=2.2, label="straight line y = 2x + 3")
    ax.plot(xs, curve, color=RED, linewidth=2.2, linestyle="--",
            label="a curve through the same two points:\ny = 2x + 3 + (x − 2)(x − 5)/2")
    ax.plot([2, 5], [7, 13], "o", color="black", markersize=10, linestyle="none", label="the two known points")
    ax.text(1.85, 7.6, "(2, 7)", ha="right", fontsize=11.5)
    ax.text(4.85, 13.8, "(5, 13)", ha="right", fontsize=11.5)
    ax.plot(0, 3, "s", color=BLUE, markersize=10)
    ax.annotate("intercept b = 3:\nthe value at x = 0", xy=(0, 3), xytext=(0.5, 9.5), fontsize=11,
                arrowprops={"arrowstyle": "->", "color": BLUE})
    ax.plot(4, 11, "^", color=BLUE, markersize=10)
    ax.plot(4, 10, "v", color=RED, markersize=10)
    ax.annotate("at x = 4:\nline 11, curve 10", xy=(4, 10.4), xytext=(2.3, 17), fontsize=11,
                arrowprops={"arrowstyle": "->", "color": GREY})
    ax.plot(8, 19, "^", color=BLUE, markersize=10)
    ax.plot(8, 28, "v", color=RED, markersize=10)
    ax.annotate("at x = 8:\nline 19, curve 28", xy=(8, 23.5), xytext=(5.6, 27), fontsize=11,
                arrowprops={"arrowstyle": "->", "color": GREY})
    ax.set_xlim(-0.4, 9)
    ax.set_ylim(0, 36)
    ax.set_xlabel("x, the input")
    ax.set_ylabel("y, the output")
    ax.grid(True, color="#DDDDDD", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=10.5)
    ax.set_title("Two points fix one straight line, but they do not show that the rule IS a line:\n"
                 "the two models differ by 1 at x = 4 and by 9 at x = 8")
    fig.tight_layout()
    path = outdir / "008_line_through_two_points.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def composition_piecewise(outdir: Path) -> Path:
    """Left: g(f(x)) = 2(x+1) and f(g(x)) = 2x+1 differ. Right: |x| and max(0, x) as piecewise rules."""
    plt = _plt()
    import numpy as np
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.4))
    xs = np.linspace(-3, 5, 100)
    _axes_through_origin(a)
    a.plot(xs, 2 * (xs + 1), color=BLUE, linewidth=2.2, label="g(f(x)) = 2(x + 1): add 1, then double")
    a.plot(xs, 2 * xs + 1, color=RED, linewidth=2.2, linestyle="--", label="f(g(x)) = 2x + 1: double, then add 1")
    a.plot(3, 8, "^", color=BLUE, markersize=11)
    a.plot(3, 7, "v", color=RED, markersize=11)
    a.plot([3, 3], [0, 7], color=GREY, linewidth=1, linestyle=":")
    a.text(1.0, -3.6, "at x = 3:  g(f(3)) = 8 (triangle up)\n               f(g(3)) = 7 (triangle down)", ha="left",
           fontsize=11, bbox={"facecolor": "white", "edgecolor": GREY, "pad": 4})
    a.set_xlim(-3, 5)
    a.set_ylim(-5, 13)
    a.set_xlabel("x, the input")
    a.set_ylabel("output of the composition")
    a.legend(loc="upper left", fontsize=10.5)
    a.set_title("Order matters: the two compositions\nare different functions (always 1 apart)")

    xs = np.linspace(-4, 4, 200)
    _axes_through_origin(b)
    left = xs[xs < 0]
    right = xs[xs >= 0]
    b.plot(left, -left, color=RED, linewidth=2.4, linestyle="--", label="|x| for x < 0: the rule −x")
    b.plot(right, right, color=BLUE, linewidth=2.4, label="|x| for x ≥ 0: the rule x")
    b.plot(xs, np.maximum(0, xs) - 0.0, color=GREEN, linewidth=5, alpha=0.45,
           label="max(0, x): 0 for x < 0, x for x ≥ 0")
    b.plot(0, 0, "o", color="black", markersize=9)
    b.annotate("boundary x = 0:\nit belongs to the 'x ≥ 0' piece", xy=(0, 0), xytext=(-1.6, -1.6), fontsize=11,
               ha="center", arrowprops={"arrowstyle": "->", "color": GREY})
    b.set_xlim(-4, 4)
    b.set_ylim(-2.4, 5.6)
    b.set_xlabel("x, the input")
    b.set_ylabel("output")
    b.legend(loc="upper center", fontsize=10.5)
    b.set_title("Piecewise rules: a different formula\non each region, still one output per input")
    fig.tight_layout()
    path = outdir / "008_composition_piecewise.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def time_model(outdir: Path) -> Path:
    """Worked example: the line through (2,7) and (5,13), its prediction at 4 and an observation of 12."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.grid(True, color="#DDDDDD", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.plot([0, 7], [3, 17], color=BLUE, linewidth=2, label="model through the first two timings: t = 2n + 3")
    ax.plot([2, 5], [7, 13], "o", color="black", markersize=10, linestyle="none", label="the two timings used for the model")
    ax.plot(4, 11, "^", color=BLUE, markersize=11, label="prediction for 4 records: 11 s")
    ax.plot(4, 12, "X", color=RED, markersize=12, linestyle="none", label="a later observation: 12 s")
    ax.plot([4, 4], [11, 12], color=RED, linewidth=3)
    ax.annotate("error = predicted − observed\n= 11 − 12 = −1 s", xy=(4, 11.5), xytext=(4.6, 8.2), fontsize=11.5,
                arrowprops={"arrowstyle": "->", "color": RED})
    ax.set_xticks(range(0, 8))
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 19)
    ax.set_yticks(range(0, 20, 2))
    ax.set_xlabel("n, number of records")
    ax.set_ylabel("t, time in seconds")
    ax.legend(loc="upper left", fontsize=10.5)
    ax.set_title("A model made from two points, tested on a third: the gap is the prediction error")
    fig.tight_layout()
    path = outdir / "008_time_model.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [mapping_diagram(outdir), points_and_line(outdir), slope_triangle(outdir),
            line_through_two_points(outdir), composition_piecewise(outdir), time_model(outdir)]
