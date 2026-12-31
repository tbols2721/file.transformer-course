"""f039.py -- figures for prereq lesson 039 (derivatives as local linear maps).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a marker shape, a hatch pattern or a text label.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#666666"


def _secant_to_tangent(plt, path: Path, a: float = 3.0, increments=(2.0, 1.0, 0.5)) -> Path:
    """y = x^2 with secant lines through (a, a^2) for several h, and the tangent line."""
    import numpy as np

    biggest = max(abs(h) for h in increments)
    lo, hi = a - 0.6 * biggest - 0.4, a + biggest + 0.4
    xs = np.linspace(lo, hi, 400)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(xs, xs ** 2, color=BLUE, linewidth=2.5, label="y = x²")
    styles = ["--", "-.", ":", (0, (5, 1)), (0, (1, 1))]
    markers = ["s", "^", "D", "v", "P"]
    colours = [GREEN, PURPLE, RED, GREY, GREEN]
    for i, h in enumerate(increments):
        slope = 2 * a + h
        ax.plot(xs, a * a + slope * (xs - a), linestyle=styles[i % 5], color=colours[i % 5], linewidth=1.6,
                label=f"secant, h = {h:g}: slope {slope:g}")
        ax.plot([a + h], [(a + h) ** 2], marker=markers[i % 5], color=colours[i % 5], markersize=9, zorder=4)
    ax.plot(xs, a * a + 2 * a * (xs - a), color=ORANGE, linewidth=2.5, label=f"tangent: slope {2 * a:g}")
    ax.plot([a], [a * a], "o", color="black", markersize=9, zorder=5)
    ax.annotate(f"base point ({a:g}, {a * a:g})", xy=(a, a * a), xytext=(a + 0.25, a * a - 0.22 * (hi ** 2 - lo ** 2) / 2),
                fontsize=11, arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_ylim(min(lo ** 2, a * a) - 0.35 * (hi ** 2 - lo ** 2), hi ** 2 + 1)
    ax.set_xlabel("input x", fontsize=12)
    ax.set_ylabel("output y", fontsize=12)
    ax.set_title("As h shrinks, the secant line turns toward the tangent line", fontsize=13)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _quotient_hole(plt, path: Path, a: float = 3.0) -> Path:
    """The difference quotient of x^2 at a as a function of h: the line 2a + h with a hole at h = 0."""
    import numpy as np

    hs_pos = [1, 0.5, 0.25, 0.125]
    hs_neg = [-1, -0.5, -0.25, -0.125]
    line = np.linspace(-1.15, 1.15, 200)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(line, 2 * a + line, color=GREY, linewidth=1.2, linestyle="--", label=f"the line {2 * a:g} + h")
    ax.plot(hs_pos, [2 * a + h for h in hs_pos], "o", color=BLUE, markersize=9, label="quotient for h > 0")
    ax.plot(hs_neg, [2 * a + h for h in hs_neg], "s", color=RED, markersize=9, label="quotient for h < 0")
    ax.plot([0], [2 * a], "o", markerfacecolor="white", markeredgecolor="black", markersize=13, markeredgewidth=2,
            zorder=5, label="h = 0: no value (0/0)")
    ax.axhline(2 * a, color=ORANGE, linewidth=1.5, linestyle=":")
    ax.text(-1.12, 2 * a + 0.06, f"the limit, f′({a:g}) = {2 * a:g}", color="black", fontsize=11, va="bottom")
    for h in hs_pos + hs_neg:
        ax.annotate(f"{2 * a + h:g}", (h, 2 * a + h), textcoords="offset points",
                    xytext=(14, -16) if h > 0 else (-14, 9), ha="center", fontsize=9)
    ax.set_xlabel("increment h", fontsize=12)
    ax.set_ylabel("difference quotient  [f(a+h) − f(a)] / h", fontsize=12)
    ax.set_title(f"The quotient of x² at a = {a:g} approaches {2 * a:g} from both sides and never equals it", fontsize=12)
    ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _square_area(plt, path: Path, a: float = 3.0, h: float = 0.5) -> Path:
    """(a+h)^2 as an area: a^2, two strips a*h, and a corner h^2."""
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.add_patch(plt.Rectangle((0, 0), a, a, facecolor=BLUE, alpha=0.45, edgecolor="black"))
    ax.add_patch(plt.Rectangle((a, 0), h, a, facecolor=ORANGE, alpha=0.6, edgecolor="black", hatch="//"))
    ax.add_patch(plt.Rectangle((0, a), a, h, facecolor=ORANGE, alpha=0.6, edgecolor="black", hatch="//"))
    ax.add_patch(plt.Rectangle((a, a), h, h, facecolor=RED, alpha=0.7, edgecolor="black", hatch=".."))
    ax.text(a / 2, a / 2, f"a² = {a * a:g}\n(old output)", ha="center", va="center", fontsize=14)
    ax.text(a / 2, a + h / 2, f"strip: a·h = {a * h:g}", ha="center", va="center", fontsize=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(a + h / 2, a / 2, f"strip: a·h = {a * h:g}", ha="center", va="center", fontsize=11, rotation=90,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.annotate(f"corner: h² = {h * h:g}", xy=(a + h / 2, a + h / 2), xytext=(a - 1.3, a + h + 0.35), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate("", xy=(0, -0.18), xytext=(a, -0.18), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(a / 2, -0.36, f"a = {a:g}", ha="center", fontsize=12)
    ax.annotate("", xy=(a, -0.18), xytext=(a + h, -0.18), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(a + h / 2, -0.36, f"h = {h:g}", ha="center", fontsize=12)
    ax.set_xlim(-0.3, a + h + 0.5)
    ax.set_ylim(-0.6, a + h + 0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("side length", fontsize=12)
    ax.set_ylabel("side length", fontsize=12)
    ax.set_title("(a+h)² = a² + 2ah + h²: two strips (the derivative part) and a corner (the error)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _remainder_loglog(plt, path: Path) -> Path:
    """Four remainders against h on log-log axes, with the slope-1 reference line."""
    import numpy as np

    h = np.array([10.0 ** -k for k in range(1, 7)])
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(h, h, color=GREY, linestyle="--", linewidth=1.5, label="reference r = h  (slope 1)")
    ax.loglog(h, h ** 2, "o-", color=BLUE, markersize=8, label="h²  (square at 3): slope 2")
    ax.loglog(h, 3 * h ** 2 + h ** 3, "^-", color=GREEN, markersize=8, label="3h² + h³  (cube at 1): slope → 2")
    ax.loglog(h, h ** 1.5, "s-", color=ORANGE, markersize=8, label="|h|^(3/2): slope 1.5")
    ax.loglog(h, h / 100, "x-", color=RED, markersize=9, markeredgewidth=2, label="h/100: slope 1, not o(h)")
    ax.set_xlabel("increment h  (logarithmic axis)", fontsize=12)
    ax.set_ylabel("size of the remainder |r(h)|  (logarithmic axis)", fontsize=12)
    ax.set_title("Power-law examples: compare remainder slopes with 1", fontsize=13)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _linear_vs_affine(plt, path: Path, a: float = 3.0) -> Path:
    """The derivative map in increment coordinates and the tangent line in input-output coordinates."""
    import numpy as np

    m = 2 * a
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.4))
    hs = np.linspace(-1, 1, 200)
    left.plot(hs, m * hs, color=ORANGE, linewidth=2.5, label=f"derivative map: h ↦ {m:g}h  (linear)")
    left.plot(hs, m * hs + hs ** 2, color=BLUE, linewidth=1.8, linestyle="--", label=f"actual change: {m:g}h + h²")
    left.plot([0], [0], "o", color="black", markersize=9, zorder=5)
    left.annotate("origin (0, 0):\nno input change,\nno output change", xy=(0, 0), xytext=(0.2, -4.6), fontsize=10,
                  arrowprops=dict(arrowstyle="->", color="black"))
    left.axhline(0, color="black", linewidth=0.8)
    left.axvline(0, color="black", linewidth=0.8)
    left.set_xlabel("increment h  (input change)", fontsize=12)
    left.set_ylabel("output change", fontsize=12)
    left.set_title("Increment coordinates: through the origin", fontsize=12)
    left.legend(fontsize=10, loc="upper left")
    left.grid(alpha=0.3)
    xs = np.linspace(-0.5, a + 1, 200)
    right.plot(xs, a * a + m * (xs - a), color=ORANGE, linewidth=2.5,
               label=f"tangent line: y = {a * a:g} + {m:g}(x − {a:g})  (affine)")
    right.plot(xs, xs ** 2, color=BLUE, linewidth=1.8, linestyle="--", label="y = x²")
    right.plot([a], [a * a], "o", color="black", markersize=9, zorder=5)
    right.annotate(f"base point ({a:g}, {a * a:g})", xy=(a, a * a), xytext=(a - 2.75, a * a - 1.2), fontsize=10,
                   arrowprops=dict(arrowstyle="->", color="black"))
    right.plot([0], [a * a - m * a], "x", color=RED, markersize=12, markeredgewidth=3, zorder=5)
    right.annotate(f"crosses the vertical axis at {a * a - m * a:g},\nnot at 0", xy=(0, a * a - m * a),
                   xytext=(0.5, a * a - m * a - 0.5), fontsize=10, arrowprops=dict(arrowstyle="->", color="black"))
    right.axhline(0, color="black", linewidth=0.8)
    right.axvline(0, color="black", linewidth=0.8)
    right.set_xlabel("input x", fontsize=12)
    right.set_ylabel("output y", fontsize=12)
    right.set_title("Input–output coordinates: through the base point", fontsize=12)
    right.legend(fontsize=10, loc="upper left")
    right.grid(alpha=0.3)
    fig.suptitle("One line, two coordinate systems: linear on increments, affine on inputs", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _continuity_wedge(plt, path: Path) -> Path:
    """x^2 near (3, 9) trapped between the lines of slope +7 and -7 for |h| < 1."""
    import numpy as np

    a, m = 3.0, 6.0
    k = abs(m) + 1
    xs = np.linspace(1.5, 4.6, 300)
    fig, ax = plt.subplots(figsize=(9, 6))
    upper = a * a + k * np.abs(xs - a)
    lower = a * a - k * np.abs(xs - a)
    ax.fill_between(xs, lower, upper, color=ORANGE, alpha=0.22, label="wedge: within 7|h| of 9")
    ax.plot(xs, a * a + k * (xs - a), color=GREY, linestyle="--", linewidth=1.5, label="lines of slope +7 and −7")
    ax.plot(xs, a * a - k * (xs - a), color=GREY, linestyle="--", linewidth=1.5)
    ax.plot(xs, xs ** 2, color=BLUE, linewidth=2.5, label="y = x²")
    ax.plot([a], [a * a], "o", color="black", markersize=9, zorder=5)
    for x in (a - 1, a + 1):
        ax.axvline(x, color="black", linestyle=":", linewidth=1.2)
    ax.text(a - 1 + 0.04, -1.2, "h = −1", fontsize=10)
    ax.text(a + 1 + 0.04, -1.2, "h = +1", fontsize=10)
    ax.annotate("outside |h| < 1 the curve\nleaves the wedge", xy=(4.45, 4.45 ** 2), xytext=(3.1, 20.5), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate("base point (3, 9)", xy=(a, a * a), xytext=(2.12, 13.6), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_ylim(-2, 23)
    ax.set_xlabel("input x = 3 + h", fontsize=12)
    ax.set_ylabel("output y", fontsize=12)
    ax.set_title("A bounded quotient traps the output: |f(3+h) − 9| ≤ 7|h| for |h| < 1", fontsize=13)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _cubic_tangents(plt, path: Path) -> Path:
    """y = x^3 with tangent lines at -1, 0 and 1."""
    import numpy as np

    xs = np.linspace(-1.7, 1.7, 300)
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    ax.plot(xs, xs ** 3, color=BLUE, linewidth=2.5, label="y = x³")
    spec = [(-1.0, ORANGE, "-", "tangent at −1: slope 3 (output −1 is negative)"),
            (0.0, GREY, "--", "tangent at 0: slope 0"),
            (1.0, GREEN, "-.", "tangent at 1: slope 3")]
    for a, colour, style, label in spec:
        seg = np.linspace(a - 0.7, a + 0.7, 50)
        ax.plot(seg, a ** 3 + 3 * a * a * (seg - a), color=colour, linestyle=style, linewidth=2.2, label=label)
        ax.plot([a], [a ** 3], "o", color="black", markersize=8, zorder=5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.annotate("below the axis,\nrising", xy=(-1, -1), xytext=(-1.65, 1.6), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_ylim(-4.2, 4.2)
    ax.set_xlabel("input x", fontsize=12)
    ax.set_ylabel("output y", fontsize=12)
    ax.set_title("The sign of the derivative is the direction of change, not the sign of the output", fontsize=12)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _zero_derivative(plt, path: Path) -> Path:
    """x^2, -x^2 and x^3 near 0: one horizontal tangent, three behaviours."""
    import numpy as np

    xs = np.linspace(-1, 1, 200)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    spec = [("x²", xs ** 2, "local minimum:\ncurve above the tangent\non both sides"),
            ("−x²", -xs ** 2, "local maximum:\ncurve below the tangent\non both sides"),
            ("x³", xs ** 3, "neither:\nbelow on the left,\nabove on the right")]
    for ax, (name, ys, note) in zip(axes, spec):
        ax.plot(xs, ys, color=BLUE, linewidth=2.5, label=f"y = {name}")
        ax.axhline(0, color=ORANGE, linestyle="--", linewidth=2, label="tangent: slope 0")
        ax.plot([0], [0], "o", color="black", markersize=8, zorder=5)
        ax.text(0, -0.92 if name != "−x²" else 0.62, note, ha="center", va="bottom", fontsize=10)
        ax.set_title(f"f(x) = {name},  f′(0) = 0", fontsize=12)
        ax.set_xlabel("input x", fontsize=11)
        ax.set_ylim(-1.1, 1.1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="upper center" if name != "−x²" else "lower center")
    axes[0].set_ylabel("output y", fontsize=11)
    fig.suptitle("The same zero derivative, three different outcomes", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _three_failures(plt, path: Path) -> Path:
    """A jump, a corner and a vertical tangent, each with its difference quotient at 0."""
    import numpy as np

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6))
    neg = np.linspace(-1, -0.001, 200)
    pos = np.linspace(0.0, 1, 200)
    # graphs
    ax = axes[0, 0]
    ax.plot(neg, np.zeros_like(neg), color=BLUE, linewidth=2.5)
    ax.plot(pos, np.ones_like(pos), color=BLUE, linewidth=2.5)
    ax.plot([0], [0], "o", markerfacecolor="white", markeredgecolor=BLUE, markersize=9, markeredgewidth=2)
    ax.plot([0], [1], "o", color="black", markersize=8, zorder=5)
    ax.set_title("jump: step function", fontsize=12)
    ax = axes[0, 1]
    xs = np.linspace(-1, 1, 201)
    ax.plot(xs, np.abs(xs), color=BLUE, linewidth=2.5)
    ax.plot([0], [0], "o", color="black", markersize=8, zorder=5)
    ax.set_title("corner: |x|", fontsize=12)
    ax = axes[0, 2]
    ax.plot(pos, np.sqrt(pos), color=BLUE, linewidth=2.5)
    ax.plot([0], [0], "o", color="black", markersize=8, zorder=5)
    ax.set_xlim(-1, 1)
    ax.set_title("vertical tangent: √x (domain x ≥ 0)", fontsize=12)
    for ax in axes[0]:
        ax.set_xlabel("input x", fontsize=11)
        ax.set_ylabel("output", fontsize=11)
        ax.set_ylim(-0.25, 1.35)
        ax.grid(alpha=0.3)
    # quotients
    hp = np.array([0.8, 0.4, 0.2, 0.1, 0.05, 0.025])
    hn = -hp
    ax = axes[1, 0]
    ax.plot(hp, np.zeros_like(hp), "o", color=BLUE, markersize=8, label="h > 0: quotient 0")
    ax.plot(hn, -1 / hn, "s", color=RED, markersize=8, label="h < 0: quotient 1/|h|, unbounded")
    ax.set_ylim(-3, 64)
    ax.legend(fontsize=9, loc="upper right")
    ax = axes[1, 1]
    ax.plot(hp, np.ones_like(hp), "o", color=BLUE, markersize=8, label="h > 0: quotient +1")
    ax.plot(hn, -np.ones_like(hn), "s", color=RED, markersize=8, label="h < 0: quotient −1")
    ax.set_ylim(-1.8, 1.8)
    ax.legend(fontsize=9, loc="center")
    ax = axes[1, 2]
    ax.plot(hp, 1 / np.sqrt(hp), "o", color=BLUE, markersize=8, label="h > 0: quotient 1/√h, unbounded")
    ax.set_xlim(-0.9, 0.9)
    ax.set_ylim(0, 7.5)
    ax.text(-0.45, 3.5, "h < 0:\nnot in the domain", ha="center", fontsize=10)
    ax.legend(fontsize=9, loc="upper right")
    for ax in axes[1]:
        ax.axvline(0, color="black", linewidth=0.8, linestyle=":")
        ax.set_xlabel("increment h", fontsize=11)
        ax.set_ylabel("difference quotient at 0", fontsize=11)
        ax.grid(alpha=0.3)
    fig.suptitle("Three ways the limit of the difference quotient fails to exist", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _float_failure(plt, path: Path, f=None, a: float = 1.0, true_derivative: float = 3.0,
                   label: str = "x³ at a = 1") -> Path:
    """Error of the forward and central difference quotients in floats against h."""
    if f is None:
        def f(x):
            return x ** 3
    ks = list(range(1, 18))
    hs = [10.0 ** -k for k in ks]
    forward = [abs((f(a + h) - f(a)) / h - true_derivative) for h in hs]
    central = [abs((f(a + h) - f(a - h)) / (2 * h) - true_derivative) for h in hs]
    floor = 1e-17
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.loglog(hs, [max(e, floor) for e in forward], "o-", color=BLUE, markersize=7, label="forward quotient  [f(a+h) − f(a)] / h")
    ax.loglog(hs, [max(e, floor) for e in central], "s-", color=ORANGE, markersize=7,
              label="central quotient  [f(a+h) − f(a−h)] / (2h)")
    guide = [2.2e-16 * max(abs(f(a)), 1.0) / h for h in hs]
    ax.loglog(hs, guide, color=GREY, linestyle="--", linewidth=1.3, label="guide: machine epsilon / h  (rounding)")
    ax.annotate("truncation error:\nshrinks with h", xy=(1e-3, forward[2]), xytext=(2e-5, 3e-1), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate("rounding error:\ngrows as h shrinks", xy=(1e-12, forward[11]), xytext=(1e-16, 1e-8), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlabel("increment h  (logarithmic axis; smaller to the left)", fontsize=12)
    ax.set_ylabel("|computed quotient − true derivative|", fontsize=12)
    ax.set_title(f"In floats there is a best increment, and it is not the smallest ({label})", fontsize=12)
    ax.legend(fontsize=10, loc="lower left")
    ax.grid(alpha=0.3, which="major")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


FIGURES = [
    ("039_secant_to_tangent.png", _secant_to_tangent),
    ("039_quotient_hole.png", _quotient_hole),
    ("039_square_area.png", _square_area),
    ("039_remainder_loglog.png", _remainder_loglog),
    ("039_linear_vs_affine.png", _linear_vs_affine),
    ("039_continuity_wedge.png", _continuity_wedge),
    ("039_cubic_tangents.png", _cubic_tangents),
    ("039_zero_derivative.png", _zero_derivative),
    ("039_three_failures.png", _three_failures),
    ("039_float_failure.png", _float_failure),
]


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 039 into outdir and return the paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [draw(plt, outdir / name) for name, draw in FIGURES]
