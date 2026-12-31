"""f011.py -- figures for prereq lesson 011 (polynomials, factoring, and rational domains).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set, and every
series also differs by line style, marker or hatch, so no information is carried by colour alone.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, GREEN, RED, BLACK, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#000000", "#666666"


def _like_terms(plt, np, outdir: Path) -> Path:
    """Coefficients of p, q and p + q, one group of bars per power of x."""
    p = [2, -5, 3]      # constant, x, x^2 coefficients of 3x^2 - 5x + 2
    q = [-7, 2, 1]      # x^2 + 2x - 7
    s = [a + b for a, b in zip(p, q)]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    pos = np.arange(3)
    width = 0.26
    series = [(p, "p(x) = 3x² − 5x + 2", BLUE, "//"), (q, "q(x) = x² + 2x − 7", ORANGE, ".."),
              (s, "p(x) + q(x) = 4x² − 3x − 5", GREEN, "")]
    for k, (vals, label, colour, hatch) in enumerate(series):
        bars = ax.bar(pos + (k - 1) * width, vals, width, label=label, color=colour, hatch=hatch,
                      edgecolor=BLACK, linewidth=0.8)
        for rect, v in zip(bars, vals):
            y = v + 0.25 if v >= 0 else v - 0.25
            ax.text(rect.get_x() + rect.get_width() / 2, y, str(v), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=12)
    ax.axhline(0, color=BLACK, linewidth=1)
    ax.set_xticks(pos)
    ax.set_xticklabels(["constant term (x⁰)", "x term (x¹)", "x² term"], fontsize=12)
    ax.set_ylabel("coefficient", fontsize=12)
    ax.set_xlabel("which power of x the term carries", fontsize=12)
    ax.set_ylim(-9, 6.5)
    ax.set_title("Adding polynomials adds coefficients inside each power, never across powers", fontsize=12)
    ax.legend(fontsize=11, loc="lower right")
    fig.tight_layout()
    path = outdir / "011_like_terms.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _area_model(plt, np, outdir: Path) -> Path:
    """Left: (x+3)^2 as a square cut into four pieces. Right: the four products of (2x-3)(x+4) as a table."""
    from matplotlib.patches import Rectangle

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.2))
    x = 5.0  # drawn length of the side called x
    pieces = [(0, 3, x, x, "x · x = x²", BLUE, ""), (x, 3, 3, x, "3 · x\n= 3x", ORANGE, "//"),
              (0, 0, x, 3, "x · 3 = 3x", ORANGE, "//"), (x, 0, 3, 3, "3 · 3\n= 9", GREEN, "..")]
    for (x0, y0, w, h, label, colour, hatch) in pieces:
        ax1.add_patch(Rectangle((x0, y0), w, h, facecolor=colour, alpha=0.45, edgecolor=BLACK, hatch=hatch, linewidth=1.5))
        ax1.text(x0 + w / 2, y0 + h / 2, label, ha="center", va="center", fontsize=13,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    ax1.text(x / 2, 8.35, "x", ha="center", fontsize=14)
    ax1.text(x + 1.5, 8.35, "3", ha="center", fontsize=14)
    ax1.text(-0.45, 3 + x / 2, "x", va="center", fontsize=14)
    ax1.text(-0.45, 1.5, "3", va="center", fontsize=14)
    ax1.set_xlim(-1, 9)
    ax1.set_ylim(-1.6, 9.2)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("(x + 3)² is the area of a square with side x + 3", fontsize=12)
    ax1.text(4, -1.0, "total area = x² + 3x + 3x + 9 = x² + 6x + 9\n(the two striped pieces are the 6x that x² + 9 forgets)",
             ha="center", va="center", fontsize=11)

    cols, rows = ["x", "+4"], ["2x", "−3"]
    cells = [["2x · x = 2x²", "2x · 4 = 8x"], ["−3 · x = −3x", "−3 · 4 = −12"]]
    colours = [[BLUE, ORANGE], [ORANGE, GREEN]]
    hatches = [["", "//"], ["//", ".."]]
    for i in range(2):
        for j in range(2):
            ax2.add_patch(Rectangle((j * 3, (1 - i) * 2), 3, 2, facecolor=colours[i][j], alpha=0.45,
                                    edgecolor=BLACK, hatch=hatches[i][j], linewidth=1.5))
            ax2.text(j * 3 + 1.5, (1 - i) * 2 + 1, cells[i][j], ha="center", va="center", fontsize=13,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    for j, c in enumerate(cols):
        ax2.text(j * 3 + 1.5, 4.3, c, ha="center", fontsize=14)
    for i, r in enumerate(rows):
        ax2.text(-0.25, (1 - i) * 2 + 1, r, ha="right", va="center", fontsize=14)
    ax2.text(3, 4.85, "terms of the second factor (x + 4)", ha="center", fontsize=11)
    ax2.text(-1.15, 2, "terms of the first factor (2x − 3)", va="center", rotation=90, fontsize=11)
    ax2.text(3, -0.75, "sum of the four cells = 2x² + 8x − 3x − 12 = 2x² + 5x − 12\n(the two striped cells are like terms: 8x − 3x = 5x)",
             ha="center", va="center", fontsize=11)
    ax2.set_xlim(-1.6, 6.4)
    ax2.set_ylim(-1.4, 5.3)
    ax2.axis("off")
    ax2.set_title("(2x − 3)(x + 4): every term times every term, one cell each", fontsize=12)
    fig.tight_layout()
    path = outdir / "011_area_model.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _roots_graph(plt, np, outdir: Path) -> Path:
    """The parabola y = (x+2)(x+3) with its two factor lines; the product is zero where a factor is zero."""
    xs = np.linspace(-5.2, 0.4, 400)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(xs, (xs + 2) * (xs + 3), color=BLUE, linewidth=2.5, label="product: y = (x + 2)(x + 3) = x² + 5x + 6")
    ax.plot(xs, xs + 2, color=ORANGE, linestyle="--", linewidth=2, label="factor: y = x + 2 (zero at x = −2)")
    ax.plot(xs, xs + 3, color=GREEN, linestyle=":", linewidth=2.5, label="factor: y = x + 3 (zero at x = −3)")
    ax.axhline(0, color=BLACK, linewidth=1)
    ax.plot([-3, -2], [0, 0], "o", color=RED, markersize=11, markeredgecolor=BLACK, zorder=5, label="roots: the output is 0")
    ax.annotate("x = −3:\n(−1)(0) = 0", (-3, 0), xytext=(-4.7, 2.6), fontsize=12,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2), arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.annotate("x = −2:\n(0)(1) = 0", (-2, 0), xytext=(-1.6, 3.0), fontsize=12, arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.annotate("x = −2.5: (−0.5)(0.5) = −0.25\nboth factors nonzero, product nonzero", (-2.5, -0.25), xytext=(-2.75, -2.7),
                fontsize=11, bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2), arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.set_xlabel("input x", fontsize=12)
    ax.set_ylabel("output y", fontsize=12)
    ax.set_ylim(-3.4, 6.5)
    ax.grid(True, alpha=0.3)
    ax.set_title("A product is zero exactly where one of its factors is zero", fontsize=12)
    ax.legend(fontsize=10, loc="upper center")
    fig.tight_layout()
    path = outdir / "011_roots_graph.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _hole_and_asymptote(plt, np, outdir: Path) -> Path:
    """Graph of (x^2-9)/(x^2-x-6): a missing point at x = 3 and a vertical asymptote at x = -2."""
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    first = True
    for lo, hi in [(-7, -2.06), (-1.94, 2.999), (3.001, 7)]:
        xs = np.linspace(lo, hi, 400)
        ax.plot(xs, (xs**2 - 9) / (xs**2 - xs - 6), color=BLUE, linewidth=2.5,
                label="y = (x² − 9)/(x² − x − 6)" if first else None)
        first = False
    ax.axvline(-2, color=RED, linestyle="--", linewidth=1.8, label="x = −2: denominator 0, outputs grow without bound")
    ax.plot([3], [6 / 5], "o", markersize=12, markerfacecolor="white", markeredgecolor=RED, markeredgewidth=2.5,
            zorder=5, label="x = 3: denominator 0, no point (open circle)")
    ax.axhline(0, color=BLACK, linewidth=1)
    ax.annotate("the simplified formula (x + 3)/(x + 2)\nwould give 6/5 here; the original\ngives nothing: 0/0 is undefined",
                (3, 6 / 5), xytext=(2.6, 5.2), fontsize=11, arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.annotate("x = −3: output 0\n(the only root)", (-3, 0), xytext=(-6.8, -4.6), fontsize=11,
                arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.plot([-3], [0], "s", color=GREEN, markersize=10, markeredgecolor=BLACK, zorder=5)
    ax.set_ylim(-8, 10)
    ax.set_xlim(-7, 7)
    ax.set_xlabel("input x", fontsize=12)
    ax.set_ylabel("output y", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_title("Two excluded inputs of one rational expression: a missing point and a blow-up", fontsize=12)
    ax.legend(fontsize=10, loc="lower right")
    fig.tight_layout()
    path = outdir / "011_hole_and_asymptote.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def cancellation_errors(n_steps: int = 15):
    """(h, error of the original quotient in floats, error of the simplified quotient in floats) at x = 3 + h.

    The exact value is computed with fractions; h = 10**-k for k = 1 .. n_steps.
    """
    from fractions import Fraction

    rows = []
    for k in range(1, n_steps + 1):
        h_exact = Fraction(1, 10**k)
        x_exact = 3 + h_exact
        exact = (x_exact + 3) / (x_exact + 2)
        x = 3.0 + 10.0**-k
        x_as_stored = Fraction(x)                      # the float that really went into the formula
        exact_at_stored = (x_as_stored + 3) / (x_as_stored + 2)
        original = (x * x - 9.0) / (x * x - x - 6.0)
        simplified = (x + 3.0) / (x + 2.0)
        rows.append((float(h_exact), abs(float(Fraction(original) - exact_at_stored)),
                     abs(float(Fraction(simplified) - exact_at_stored)), float(exact)))
    return rows


def _cancellation_error(plt, np, outdir: Path) -> Path:
    rows = cancellation_errors()
    hs = [r[0] for r in rows]
    floor = 1e-17
    e_orig = [max(r[1], floor) for r in rows]
    e_simp = [max(r[2], floor) for r in rows]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.loglog(hs, e_orig, "o-", color=RED, linewidth=2, markersize=7, label="original form (x² − 9)/(x² − x − 6)")
    ax.loglog(hs, e_simp, "s--", color=BLUE, linewidth=2, markersize=7, label="simplified form (x + 3)/(x + 2)")
    ax.axhline(2.2e-16, color=GREY, linestyle=":", linewidth=1.5)
    ax.text(hs[0], 3.2e-16, "one unit of float rounding at size 1 (2.2e-16)", fontsize=10, color=GREY, ha="left")
    ax.invert_xaxis()
    ax.set_xlabel("distance h from the excluded input 3 (input x = 3 + h); h shrinks to the right", fontsize=11)
    ax.set_ylabel("absolute error of the float result", fontsize=11)
    ax.set_title("Near the cancelled zero, the uncancelled formula loses digits in floats", fontsize=12)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    path = outdir / "011_cancellation_error.png"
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
    return [f(plt, np, outdir) for f in (_like_terms, _area_model, _roots_graph, _hole_and_asymptote, _cancellation_error)]
