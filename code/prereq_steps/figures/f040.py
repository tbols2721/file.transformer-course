"""f040.py -- figures for prereq lesson 040 (product, quotient and chain rules).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a marker shape, a hatch pattern or a text label.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#666666"


def _slopes_add(plt, path: Path, c: float = 2.0) -> Path:
    """4x^2, -3x + 7 and their sum, each with its tangent at x = c."""
    import numpy as np

    xs = np.linspace(c - 1.5, c + 1.5, 200)
    parts = [("4x²", lambda x: 4 * x * x, 8 * c, BLUE),
             ("−3x + 7", lambda x: -3 * x + 7, -3.0, GREEN),
             ("4x² − 3x + 7  (the sum)", lambda x: 4 * x * x - 3 * x + 7, 8 * c - 3, PURPLE)]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 9), sharex=True)
    for ax, (name, fn, slope, colour) in zip(axes, parts):
        ax.plot(xs, fn(xs), color=colour, linewidth=2.5, label=f"y = {name}")
        seg = np.linspace(c - 0.8, c + 0.8, 20)
        ax.plot(seg, fn(c) + slope * (seg - c), color=ORANGE, linestyle="--", linewidth=2.2,
                label=f"tangent at x = {c:g}: slope {slope:g}")
        ax.plot([c], [fn(c)], "o", color="black", markersize=8, zorder=5)
        ax.set_ylabel("output", fontsize=11)
        ax.legend(fontsize=10, loc="upper left")
        ax.grid(alpha=0.3)
    axes[2].set_xlabel("input x", fontsize=12)
    fig.suptitle(f"At x = {c:g} the slopes add: {8 * c:g} + (−3) = {8 * c - 3:g}; the constant 7 adds no slope", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _product_rectangle(plt, path: Path, c: float = 2.0, h: float = 0.5) -> Path:
    """A rectangle f by g growing to (f + df) by (g + dg): two strips and a corner."""
    f0, g0 = c * c + 1, 3 * c - 2
    f1, g1 = (c + h) ** 2 + 1, 3 * (c + h) - 2
    df, dg = f1 - f0, g1 - g0
    fig, ax = plt.subplots(figsize=(8.8, 6.6))
    ax.add_patch(plt.Rectangle((0, 0), f0, g0, facecolor=BLUE, alpha=0.45, edgecolor="black"))
    ax.add_patch(plt.Rectangle((0, g0), f0, dg, facecolor=ORANGE, alpha=0.6, edgecolor="black", hatch="//"))
    ax.add_patch(plt.Rectangle((f0, 0), df, g0, facecolor=GREEN, alpha=0.55, edgecolor="black", hatch=".."))
    ax.add_patch(plt.Rectangle((f0, g0), df, dg, facecolor=RED, alpha=0.7, edgecolor="black", hatch="xx"))
    box = dict(facecolor="white", edgecolor="none", pad=2)
    ax.text(f0 / 2, g0 / 2, f"old product\nf(c)·g(c) = {f0:g} × {g0:g} = {f0 * g0:g}", ha="center", va="center", fontsize=12, bbox=box)
    ax.text(f0 / 2, g0 + dg / 2, f"f(c)·Δg = {f0:g} × {dg:g} = {f0 * dg:g}", ha="center", va="center", fontsize=11, bbox=box)
    ax.text(f0 + df / 2, g0 / 2, f"g(c)·Δf\n= {g0:g} × {df:g}\n= {g0 * df:g}", ha="center", va="center", fontsize=11, bbox=box)
    ax.text(f0 + df / 2, g0 + dg / 2, f"Δf·Δg\n= {df * dg:g}", ha="center", va="center", fontsize=10.5, bbox=box)
    ax.annotate("", xy=(0, -0.3), xytext=(f0, -0.3), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(f0 / 2, -0.62, f"f(c) = {f0:g}", ha="center", fontsize=11)
    ax.annotate("", xy=(f0, -0.3), xytext=(f1, -0.3), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(f0 + df / 2, -0.62, f"Δf = {df:g}", ha="center", fontsize=11)
    ax.annotate("", xy=(-0.3, 0), xytext=(-0.3, g0), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(-0.5, g0 / 2, f"g(c) = {g0:g}", ha="right", va="center", fontsize=11)
    ax.annotate("", xy=(-0.3, g0), xytext=(-0.3, g1), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(-0.5, g0 + dg / 2, f"Δg = {dg:g}", ha="right", va="center", fontsize=11)
    ax.set_xlim(-2.0, f1 + 0.4)
    ax.set_ylim(-1.0, g1 + 0.4)
    ax.set_aspect("equal")
    ax.set_xlabel("width: the factor f", fontsize=12)
    ax.set_ylabel("height: the factor g", fontsize=12)
    ax.set_title(f"Change of a product = two strips + a corner  (c = {c:g}, h = {h:g})", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _node(ax, x, y, text, width=1.9, height=1.0, colour="#E8F1FA"):
    ax.add_patch(plt_rect(x - width / 2, y - height / 2, width, height, colour))
    ax.text(x, y, text, ha="center", va="center", fontsize=10.5)


def plt_rect(x, y, w, h, colour):
    from matplotlib.patches import FancyBboxPatch

    return FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", facecolor=colour, edgecolor="black", linewidth=1.3)


def _arrow(ax, start, end, label, offset=(0, 0.28), colour="black", style="-"):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=1.8, linestyle=style,
                                                          shrinkA=0, shrinkB=0, mutation_scale=18))
    mx, my = (start[0] + end[0]) / 2 + offset[0], (start[1] + end[1]) / 2 + offset[1]
    ax.text(mx, my, label, ha="center", va="center", fontsize=10.5, color=colour,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))


def _product_two_paths(plt, path: Path) -> Path:
    """x feeds f and g; both feed p = f * g. Local derivatives on the arrows; two path products add."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    _node(ax, 1.0, 2.5, "x\nvalue 2")
    _node(ax, 4.6, 4.0, "f = x² + 1\nvalue 5", width=2.3)
    _node(ax, 4.6, 1.0, "g = 3x − 2\nvalue 4", width=2.3)
    _node(ax, 8.4, 2.5, "p = f · g\nvalue 20", width=2.1)
    _arrow(ax, (1.95, 2.8), (3.45, 3.8), "df/dx = 2x = 4", offset=(-0.55, 0.35), colour=BLUE)
    _arrow(ax, (1.95, 2.2), (3.45, 1.2), "dg/dx = 3", offset=(-0.45, -0.35), colour=RED, style="--")
    _arrow(ax, (5.75, 3.8), (7.35, 2.8), "p per unit of f:\ng = 4", offset=(0.55, 0.35), colour=BLUE)
    _arrow(ax, (5.75, 1.2), (7.35, 2.2), "p per unit of g:\nf = 5", offset=(0.55, -0.35), colour=RED, style="--")
    ax.text(5.0, 5.15, "upper path (solid arrows):  4 × 4 = 16", ha="center", fontsize=11, color=BLUE)
    ax.text(5.0, -0.2, "lower path (dashed arrows):  3 × 5 = 15", ha="center", fontsize=11, color=RED)
    ax.text(8.4, 0.9, "add the paths:\n16 + 15 = 31\n= p′(2)", ha="center", va="center", fontsize=11.5,
            bbox=dict(facecolor="#FFF4D6", edgecolor="black", pad=4))
    ax.set_xlim(-0.2, 10)
    ax.set_ylim(-0.7, 5.7)
    ax.axis("off")
    ax.set_title("The product rule on a graph: multiply along each path, add over the paths", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _quotient_domain(plt, path: Path) -> Path:
    """r(x) = (x^2+1)/(x-1) with its excluded input, and (x^2-1)/(x-1) with its hole."""
    import numpy as np

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.6))
    for lo, hi in ((-3.0, 0.93), (1.07, 5.0)):
        xs = np.linspace(lo, hi, 300)
        left.plot(xs, (xs * xs + 1) / (xs - 1), color=BLUE, linewidth=2.5, label="r(x) = (x² + 1)/(x − 1)" if lo < 0 else None)
    left.axvline(1, color=RED, linestyle="--", linewidth=1.8, label="x = 1: not in the domain")
    for a, style, colour in ((3.0, "-", ORANGE), (0.0, "-.", GREEN)):
        value = (a * a + 1) / (a - 1)
        slope = (a * a - 2 * a - 1) / (a - 1) ** 2
        seg = np.linspace(a - 0.9, a + 0.9, 20)
        left.plot(seg, value + slope * (seg - a), color=colour, linestyle=style, linewidth=2.3,
                  label=f"tangent at x = {a:g}: slope {slope:g}")
        left.plot([a], [value], "o", color="black", markersize=8, zorder=5)
    left.set_ylim(-12, 16)
    left.set_xlabel("input x", fontsize=12)
    left.set_ylabel("output", fontsize=12)
    left.set_title("The excluded input stays excluded for the derivative", fontsize=12)
    left.legend(fontsize=9.5, loc="lower right")
    left.grid(alpha=0.3)
    xs = np.linspace(-1.5, 3.5, 100)
    right.plot(xs, xs + 1, color=BLUE, linewidth=2.5, label="q(x) = (x² − 1)/(x − 1) = x + 1 for x ≠ 1")
    right.plot([1], [2], "o", markerfacecolor="white", markeredgecolor=RED, markersize=13, markeredgewidth=2.5, zorder=5,
               label="hole at (1, 2): q(1) has no value")
    right.annotate("slope 1 at every other input", xy=(2.5, 3.5), xytext=(0.2, 4.2), fontsize=10,
                   arrowprops=dict(arrowstyle="->", color="black"))
    right.set_xlabel("input x", fontsize=12)
    right.set_ylabel("output", fontsize=12)
    right.set_title("Cancelling does not put the missing input back", fontsize=12)
    right.legend(fontsize=9.5, loc="lower right")
    right.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _chain_stretch(plt, path: Path, c: float = 1.0, h: float = 0.01) -> Path:
    """Three number lines: an interval of x, its image under u = 3x^2 - 1, and under y = u^2."""
    u0, u1 = 3 * c * c - 1, 3 * (c + h) ** 2 - 1
    y0, y1 = u0 * u0, u1 * u1
    rows = [("input x", c, c + h, BLUE), ("inner output u = 3x² − 1", u0, u1, GREEN), ("final output y = u²", y0, y1, PURPLE)]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.8))
    for ax, (name, lo, hi, colour) in zip(axes, rows):
        width = hi - lo
        ax.hlines(0, lo - 0.6 * width, hi + 0.6 * width, color="black", linewidth=1.2)
        ax.hlines(0, lo, hi, color=colour, linewidth=9, alpha=0.8)
        for v in (lo, hi):
            ax.vlines(v, -0.3, 0.3, color="black", linewidth=1.5)
            ax.text(v, -0.55, f"{v:.9g}", ha="center", va="top", fontsize=11)
        ax.text((lo + hi) / 2, 0.45, f"length {width:.8g}", ha="center", va="bottom", fontsize=11, color="black")
        ax.set_xlim(lo - 0.6 * width, hi + 0.6 * width)
        ax.set_ylim(-1.5, 1.6)
        ax.set_yticks([])
        ax.set_xticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(name + "  (drawn at its own scale)", fontsize=11.5, loc="left")
    f1 = (u1 - u0) / h
    f2 = (y1 - y0) / (u1 - u0)
    fig.text(0.83, 0.66, f"stretch × {f1:.4g}\n(limit: u′({c:g}) = {6 * c:g})", fontsize=11, ha="left", va="center",
             bbox=dict(facecolor="#FFF4D6", edgecolor="black", pad=3))
    fig.text(0.83, 0.36, f"stretch × {f2:.5g}\n(limit: f′({u0:g}) = {2 * u0:g})", fontsize=11, ha="left", va="center",
             bbox=dict(facecolor="#FFF4D6", edgecolor="black", pad=3))
    shown1, shown2, shown_product = f"{f1:.4g}", f"{f2:.5g}", f"{f1 * f2:.8g}"
    # "=" only when the printed product is exactly the product of the printed factors; otherwise "≈"
    sign = "=" if Fraction(shown1) * Fraction(shown2) == Fraction(shown_product) else "≈"
    fig.suptitle(f"Stretch factors multiply: {shown1} × {shown2} {sign} {shown_product}, with limit {6 * c:g} × {2 * u0:g} = {12 * c * u0:g}",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _zero_inner_increment(plt, path: Path) -> Path:
    """u(x) = x^2 for x < 0 and 0 for x >= 0, and its composition with squaring."""
    import numpy as np

    neg = np.linspace(-1, 0, 100)
    pos = np.linspace(0, 1, 100)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    left.plot(neg, neg ** 2, color=BLUE, linewidth=2.5, label="u(x) = x² for x < 0")
    left.plot(pos, 0 * pos, color=ORANGE, linewidth=5, label="u(x) = 0 for x ≥ 0  (flat)")
    left.plot([0], [0], "o", color="black", markersize=9, zorder=5)
    left.annotate("any step to the right:\ninner change exactly 0", xy=(0.5, 0), xytext=(0.12, 0.45), fontsize=10,
                  arrowprops=dict(arrowstyle="->", color="black"))
    left.set_title("inner function u", fontsize=12)
    right.plot(neg, neg ** 4, color=BLUE, linewidth=2.5, label="f(u(x)) = x⁴ for x < 0")
    right.plot(pos, 0 * pos, color=ORANGE, linewidth=5, label="f(u(x)) = 0 for x ≥ 0")
    right.plot([0], [0], "o", color="black", markersize=9, zorder=5)
    right.annotate("derivative at 0 is 0,\nas the chain rule says: 0 × 0", xy=(0, 0), xytext=(-0.55, 0.5), fontsize=10,
                   arrowprops=dict(arrowstyle="->", color="black"))
    right.set_title("composition f(u(x)) with f(v) = v²", fontsize=12)
    for ax in (left, right):
        ax.set_xlabel("input x", fontsize=12)
        ax.set_ylabel("output", fontsize=12)
        ax.set_ylim(-0.15, 1.1)
        ax.legend(fontsize=10, loc="upper center")
        ax.grid(alpha=0.3)
    fig.suptitle("An inner function that stands still on one side: dividing by its change is impossible", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _chain_row(ax, y, nodes, edges, result, title):
    """One horizontal computation graph. nodes: texts; edges: labels (one fewer than nodes)."""
    n = len(nodes)
    xs = [1.2 + i * (10.4 / (n - 1)) for i in range(n)]
    width = min(2.0, 10.4 / (n - 1) * 0.62)
    for x, text in zip(xs, nodes):
        _node(ax, x, y, text, width=width, height=1.15)
    for i, label in enumerate(edges):
        _arrow(ax, (xs[i] + width / 2 + 0.05, y), (xs[i + 1] - width / 2 - 0.05, y), label, offset=(0, 0.62))
    ax.text(0.2, y + 1.25, title, ha="left", va="center", fontsize=11.5, fontweight="bold")
    ax.text(xs[-1] + width / 2 + 0.25, y, result, ha="left", va="center", fontsize=11.5,
            bbox=dict(facecolor="#FFF4D6", edgecolor="black", pad=4))


def _chain_graph(plt, path: Path) -> Path:
    """F = (3x^2 - 1)^4 at x = 1 as a two-step graph and as a four-step graph."""
    fig, ax = plt.subplots(figsize=(13, 6.4))
    _chain_row(ax, 4.6, ["x\n1", "u = 3x² − 1\n2", "F = u⁴\n16"], ["du/dx = 6x\n= 6", "dF/du = 4u³\n= 32"],
               "6 × 32\n= 192", "Two steps")
    _chain_row(ax, 1.3, ["x\n1", "s = x²\n1", "t = 3s\n3", "u = t − 1\n2", "F = u⁴\n16"],
               ["2x\n= 2", "3", "1", "4u³\n= 32"], "2 × 3 × 1 × 32\n= 192", "Four smaller steps")
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0.2, 6.4)
    ax.axis("off")
    ax.set_title("Values travel left to right; one local derivative sits on each arrow; multiply along the path", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _chain_three_steps(plt, path: Path) -> Path:
    """K = 1/(2x + 1)^3 at x = 1/2 as a three-step graph."""
    fig, ax = plt.subplots(figsize=(13, 4.6))
    _chain_row(ax, 2.6, ["x\n1/2", "u = 2x + 1\n2", "v = u³\n8", "y = 1/v\n1/8"],
               ["du/dx = 2", "dv/du = 3u²\n= 12", "dy/dv = −1/v²\n= −1/64"], "product\n= −3/8", "Three steps")
    rules = ["affine function", "power rule", "reciprocal rule"]
    n = 4
    xs = [1.2 + i * (10.4 / (n - 1)) for i in range(n)]
    for i, rule in enumerate(rules):
        ax.text((xs[i] + xs[i + 1]) / 2, 1.75, rule, ha="center", va="center", fontsize=10, style="italic", color=GREY)
    ax.text(7.0, 0.7, "2 × 12 × (−1/64) = −24/64 = −3/8", ha="center", va="center", fontsize=13,
            bbox=dict(facecolor="#FFF4D6", edgecolor="black", pad=5))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0.1, 4.4)
    ax.axis("off")
    ax.set_title("K(x) = 1/(2x + 1)³ at x = 1/2: three local derivatives, one product", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _central_error(plt, path: Path, center: float = 2.0) -> Path:
    """Error of the central difference of p(x) = (x^2+1)(3x-2) at 2 against the step, in floats."""
    def p(v):
        return (v ** 2 + 1) * (3 * v - 2)

    true = 9 * center ** 2 - 4 * center + 3
    steps = [10.0 ** -(k / 2) for k in range(1, 25)]
    errors = [max(abs((p(center + s) - p(center - s)) / (2 * s) - true), 1e-17) for s in steps]
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.loglog(steps, [3 * s * s for s in steps], color=GREY, linestyle="--", linewidth=1.6, label="predicted truncation error 3·step²  (slope 2)")
    ax.loglog(steps, errors, "o-", color=BLUE, markersize=6, label="measured error in floats")
    lesson = [0.25, 0.125]
    ax.loglog(lesson, [abs((p(center + s) - p(center - s)) / (2 * s) - true) for s in lesson], "s", color=ORANGE,
              markersize=11, markeredgecolor="black", label="the lesson's steps 0.25 and 0.125", zorder=5)
    ax.annotate("rounding error\ntakes over", xy=(1e-9, errors[17]), xytext=(1e-11, 1e-11), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_ylim(1e-13, 10)
    ax.set_xlabel("step  (logarithmic axis; smaller to the left)", fontsize=12)
    ax.set_ylabel("|central difference − 31|", fontsize=12)
    ax.set_title("The check misses by a known amount for larger steps, and by rounding for tiny ones", fontsize=12.5)
    ax.legend(fontsize=10, loc="upper center")
    ax.grid(alpha=0.3, which="major")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


FIGURES = [
    ("040_slopes_add.png", _slopes_add),
    ("040_product_rectangle.png", _product_rectangle),
    ("040_product_two_paths.png", _product_two_paths),
    ("040_quotient_domain.png", _quotient_domain),
    ("040_chain_stretch.png", _chain_stretch),
    ("040_zero_inner_increment.png", _zero_inner_increment),
    ("040_chain_graph.png", _chain_graph),
    ("040_chain_three_steps.png", _chain_three_steps),
    ("040_central_error.png", _central_error),
]


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 040 into outdir and return the paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [draw(plt, outdir / name) for name, draw in FIGURES]
