"""f022.py -- figures for prereq lesson 022 (dot products, norms and projections).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; arrows also differ
by line style and carry text labels, so no information is carried by colour alone.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"


def _arrow(ax, tail, tip, color, style="-", width=2.6):
    ax.annotate("", xy=tip, xytext=tail,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=18))


def _plane(ax, xlim, ylim, title, xlabel="first component (x)", ylabel="second component (y)", size=12):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks(range(int(xlim[0]), int(xlim[1]) + 1))
    ax.set_yticks(range(int(ylim[0]), int(ylim[1]) + 1))
    ax.grid(True, color="#dddddd", linewidth=0.8)
    ax.axhline(0, color=BLACK, linewidth=1.0)
    ax.axvline(0, color=BLACK, linewidth=1.0)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=size)


def _label(ax, xy, text, color=BLACK, size=11, ha="center", va="center"):
    ax.text(xy[0], xy[1], text, color=color, fontsize=size, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))


def _right_angle(ax, corner, d1, d2, size=0.28, color=BLACK):
    """A small square at corner, between the unit directions d1 and d2."""
    a = (corner[0] + size * d1[0], corner[1] + size * d1[1])
    b = (a[0] + size * d2[0], a[1] + size * d2[1])
    c = (corner[0] + size * d2[0], corner[1] + size * d2[1])
    ax.plot([a[0], b[0], c[0]], [a[1], b[1], c[1]], color=color, linewidth=1.4)


def fig_dot_terms(plt, path):
    """The dot product as a table: multiply matching slots, then add the products."""
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("u · v: multiply matching components, then add. Three numbers in, one number out",
                 fontsize=12)
    rows = [("u", ["1", "2", "−1"], "#e8f1f8", 6.0), ("v", ["3", "0", "4"], "#fdebd9", 4.4),
            ("products  uₖvₖ", ["1·3 = 3", "2·0 = 0", "(−1)·4 = −4"], "#e3f4ee", 2.4)]
    for name, values, face, y in rows:
        ax.text(3.6, y + 0.6, name, fontsize=13, ha="right", va="center")
        for k, value in enumerate(values):
            x = 4.0 + 2.6 * k
            ax.add_patch(plt.Rectangle((x, y), 2.4, 1.2, facecolor=face, edgecolor=BLACK, linewidth=1.4))
            ax.text(x + 1.2, y + 0.6, value, fontsize=13, ha="center", va="center")
    for k in range(3):
        x = 4.0 + 2.6 * k + 1.2
        ax.text(x, 7.55, f"k = {k + 1}", fontsize=11, ha="center", color=GREY)
        ax.annotate("", xy=(x, 3.65), xytext=(x, 4.35),
                    arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=1.4, mutation_scale=14))
    ax.text(2.2, 3.95, "multiply down\neach column", fontsize=10, ha="center", va="center", color=GREY)
    ax.annotate("", xy=(12.6, 3.0), xytext=(11.9, 3.0),
                arrowprops=dict(arrowstyle="-|>", color=BLACK, lw=1.4, mutation_scale=14))
    ax.add_patch(plt.Rectangle((12.7, 2.4), 2.0, 1.2, facecolor="#f6e6ef", edgecolor=BLACK, linewidth=2.2))
    ax.text(13.7, 3.0, "−1", fontsize=16, ha="center", va="center")
    ax.text(13.7, 1.9, "u · v", fontsize=12, ha="center", va="center")
    ax.text(8.0, 1.2, "add along the row:  3 + 0 + (−4) = −1", fontsize=12, ha="center", va="center")
    ax.text(8.0, 0.45, "the row of products is an intermediate list; the dot product is the single number at the right",
            fontsize=10, ha="center", va="center", color=GREY)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_dot_sign(plt, path):
    """Three pairs of arrows: positive, zero and negative dot product."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.0))
    cases = [((3, 1), (1, 2), "u · v = 3·1 + 1·2 = 5 > 0\nangle 45°, less than 90°"),
             ((1, 2), (2, -1), "u · v = 1·2 + 2·(−1) = 0\nangle exactly 90°"),
             ((3, 1), (-2, 1), "u · v = 3·(−2) + 1·1 = −5 < 0\nangle 135°, more than 90°")]
    for ax, (u, v, title) in zip(axes, cases):
        _plane(ax, (-3, 4), (-2, 3), title, size=11)
        _arrow(ax, (0, 0), u, BLUE)
        _arrow(ax, (0, 0), v, ORANGE, style="--")
        _label(ax, (u[0] + 0.1, u[1] + 0.4), f"u = {u}".replace("-", "−"), BLUE, 10)
        _label(ax, (v[0] - 0.1, v[1] + (0.45 if v[1] > 0 else -0.45)), f"v = {v}".replace("-", "−"), ORANGE, 10)
        a1 = math.degrees(math.atan2(u[1], u[0]))
        a2 = math.degrees(math.atan2(v[1], v[0]))
        lo, hi = sorted((a1, a2))
        from matplotlib.patches import Arc
        ax.add_patch(Arc((0, 0), 1.3, 1.3, theta1=lo, theta2=hi, color=BLACK, linewidth=1.4))
    lu = math.hypot(1, 2)
    lv = math.hypot(2, -1)
    _right_angle(axes[1], (0, 0), (1 / lu, 2 / lu), (2 / lv, -1 / lv), size=0.33)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_norm(plt, path):
    """Distance as a right triangle (3, 4, 5), and a vector with its unit vector."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5.6))
    _plane(a, (0, 6), (-3, 3), "Distance from P to Q: ‖Q − P‖ = √(3² + 4²) = 5")
    P, Q = (1, -2), (4, 2)
    a.plot([1, 4], [-2, -2], color=ORANGE, linestyle="--", linewidth=2.2)
    a.plot([4, 4], [-2, 2], color=GREEN, linestyle="-.", linewidth=2.2)
    _arrow(a, P, Q, BLUE)
    _right_angle(a, (4, -2), (-1, 0), (0, 1))
    for point, name, dx, dy in ((P, "P = (1, −2)", -0.1, -0.45), (Q, "Q = (4, 2)", 0.2, 0.45)):
        a.plot(*point, "o", color=BLACK, markersize=7)
        _label(a, (point[0] + dx, point[1] + dy), name)
    _label(a, (2.5, -2.4), "3 (change in x)", ORANGE, 10)
    _label(a, (5.0, 0.7), "4 (change\nin y)", GREEN, 10)
    _label(a, (1.9, 0.4), "length 5", BLUE, 11)

    _plane(b, (-1, 4), (-1, 5), "v = (3, 4) has norm 5; v/‖v‖ = (0.6, 0.8) has norm 1")
    circle = plt.Circle((0, 0), 1.0, fill=False, color=GREY, linestyle=":", linewidth=1.6)
    b.add_patch(circle)
    _arrow(b, (0, 0), (3, 4), BLUE)
    _arrow(b, (0, 0), (0.6, 0.8), ORANGE, width=4.0)
    _label(b, (3.0, 4.45), "v = (3, 4)", BLUE)
    _label(b, (1.75, 0.7), "unit vector\n(0.6, 0.8)", ORANGE, 10)
    _label(b, (-0.2, -0.6), "dotted circle: all points\nat distance 1 from the origin", GREY, 9.5, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_cauchy_schwarz(plt, path):
    """|u . v| against ||u|| ||v|| for 600 random pairs: no point above the diagonal."""
    import numpy as np
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    for d, marker, color in ((2, "o", BLUE), (8, "^", ORANGE), (64, "s", GREEN)):
        u = rng.standard_normal((200, d))
        v = rng.standard_normal((200, d))
        dots = np.abs((u * v).sum(axis=1))
        prods = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        scale = prods.max()
        ax.scatter(prods / scale, dots / scale, s=18, marker=marker, color=color, alpha=0.7,
                   label=f"d = {d} components (200 pairs)")
    ax.plot([0, 1], [0, 1], color=BLACK, linewidth=1.6, label="equality line: |u · v| = ‖u‖ ‖v‖")
    ax.fill_between([0, 1], [0, 1], [1, 1], color="#eeeeee", label="region the inequality forbids")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("‖u‖ ‖v‖  (each group divided by its largest value)", fontsize=11)
    ax.set_ylabel("|u · v|  (same scaling)", fontsize=11)
    ax.set_title("Cauchy–Schwarz: every random pair lies on or below the line", fontsize=12)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.grid(True, color="#dddddd", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_triangle(plt, path):
    """u, then v, against the direct arrow u + v, with the three lengths."""
    fig, ax = plt.subplots(figsize=(8.4, 6.6))
    _plane(ax, (-1, 6), (-1, 5), "Triangle inequality: ‖u + v‖ ≤ ‖u‖ + ‖v‖   (5 ≤ 3.162 + 2.236 = 5.398)")
    _arrow(ax, (0, 0), (3, 1), BLUE)
    _arrow(ax, (3, 1), (4, 3), ORANGE, style="--")
    _arrow(ax, (0, 0), (4, 3), GREEN, style="-.", width=3.0)
    _label(ax, (1.9, 0.15), "u = (3, 1)\nlength √10 ≈ 3.162", BLUE, 10)
    _label(ax, (4.75, 1.9), "v = (1, 2)\nlength √5 ≈ 2.236", ORANGE, 10)
    _label(ax, (1.3, 2.2), "u + v = (4, 3)\nlength 5", GREEN, 10)
    for point in ((0, 0), (3, 1), (4, 3)):
        ax.plot(*point, "o", color=BLACK, markersize=6)
    _label(ax, (2.5, 4.4), "the direct route (dash-dot) is never longer\nthan the route through the corner", BLACK, 10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_projection(plt, path):
    """u, the direction v, the projection p, the residual r, and two worse candidates."""
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    _plane(ax, (-1, 5), (-1, 6), "Projection of u = (3, 1) onto the line through v = (1, 2)")
    ax.plot([-0.5, 3.0], [-1.0, 6.0], color=GREY, linestyle=":", linewidth=1.6)
    _label(ax, (2.2, 5.5), "the line of all\nmultiples t·v", GREY, 10)
    _arrow(ax, (0, 0), (3, 1), BLUE)
    _arrow(ax, (0, 0), (1, 2), ORANGE, width=4.0)
    _arrow(ax, (1, 2), (3, 1), GREEN, style="-.")
    for t, text, dx in ((0.25, "t = 1/4", -0.75), (2.0, "t = 2", -0.6)):
        cand = (t * 1, t * 2)
        ax.plot(*cand, "s", color=PURPLE, markersize=8, markeredgecolor=BLACK)
        ax.plot([cand[0], 3], [cand[1], 1], color=PURPLE, linestyle="--", linewidth=1.3)
        _label(ax, (cand[0] + dx, cand[1] + 0.1), text, PURPLE, 10)
    lv = math.sqrt(5)
    _right_angle(ax, (1, 2), (-1 / lv, -2 / lv), (2 / lv, -1 / lv), size=0.3)
    _label(ax, (3.55, 0.75), "u = (3, 1)", BLUE)
    _label(ax, (0.05, 1.45), "p = 1·v\n= (1, 2)", ORANGE, 10)
    _label(ax, (2.55, 1.85), "r = u − p = (2, −1)", GREEN, 10)
    _label(ax, (3.4, 3.6), "dashed: errors for other t\n(longer than r)", PURPLE, 10)
    _label(ax, (2.6, -0.55), "small square: r meets the line at a right angle (r · v = 0)", BLACK, 9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_error_curve(plt, path):
    """E(t) = ||u - t v||^2 = 5 (t - 1)^2 + 5 with its minimum marked."""
    import numpy as np
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    t = np.linspace(-1.0, 3.0, 201)
    E = 5 * (t - 1) ** 2 + 5
    ax.plot(t, E, color=BLUE, linewidth=2.4, label="E(t) = ‖u − t·v‖² = 5(t − 1)² + 5")
    ax.axhline(5, color=GREY, linestyle=":", linewidth=1.4)
    ax.plot(1, 5, "o", color=ORANGE, markersize=11, markeredgecolor=BLACK, label="minimum: t = α = 1, E = ‖r‖² = 5")
    for tt, offset in ((0, (10, 4)), (0.25, (10, 4)), (2, (12, -24))):
        e = 5 * (tt - 1) ** 2 + 5
        ax.plot(tt, e, "s", color=PURPLE, markersize=8, markeredgecolor=BLACK)
        ax.annotate(f"t = {tt:g}\nE = {e:g}", (tt, e), textcoords="offset points", xytext=offset, fontsize=10)
    ax.annotate("extra error 5(t − 1)² ≥ 0\nabove the dotted line", (2.45, 15.5), textcoords="offset points",
                xytext=(-150, 10), fontsize=10, arrowprops=dict(arrowstyle="->", color=BLACK))
    ax.set_xlabel("coefficient t (a real number)", fontsize=11)
    ax.set_ylabel("squared error E(t)", fontsize=11)
    ax.set_title("Squared error of approximating u = (3, 1) by t·v, with v = (1, 2)", fontsize=12)
    ax.set_ylim(0, 27)
    ax.grid(True, color="#dddddd", linewidth=0.8)
    ax.legend(loc="upper center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_attention_scores(plt, path):
    """Chapter 6's queries and keys as arrows, and the table of all nine dot products."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 5.6), gridspec_kw=dict(width_ratios=[1, 1.05]))
    Q = [(2, 0), (0, 1), (1, 1)]
    K = [(0, 1), (2, 0), (1, 1)]
    _plane(a, (-1, 3), (-1, 3), "Query 1 against the three keys (Chapter 6, section 6.3)")
    _arrow(a, (0, -0.07), (2, -0.07), BLUE, width=3.2)
    _label(a, (1.2, -0.45), "query q₁ = (2, 0)", BLUE, 10)
    for j, (k, off) in enumerate(zip(K, ((-0.55, 0.1), (0.2, 0.3), (0.5, 0.25)))):
        _arrow(a, (0, 0.07 if j == 1 else 0), (k[0], k[1] + (0.07 if j == 1 else 0)), ORANGE, style="--", width=2.0)
        score = Q[0][0] * k[0] + Q[0][1] * k[1]
        _label(a, (k[0] + off[0], k[1] + off[1]), f"k{'₁₂₃'[j]} = {k}\nq₁·k{'₁₂₃'[j]} = {score}", ORANGE, 10)

    b.set_xlim(0, 8)
    b.set_ylim(0, 7)
    b.set_aspect("equal")
    b.axis("off")
    b.set_title("Scores S: entry (i, j) is the dot product qᵢ · kⱼ", fontsize=12)
    shades = {0: "#ffffff", 1: "#dbe9f4", 2: "#a9cbe6", 4: "#5a9bd0"}
    for i in range(3):
        b.text(2.2, 4.6 - 1.4 * i + 0.7, f"q{'₁₂₃'[i]} = {Q[i]}", fontsize=11, ha="right", va="center", color=BLUE)
        for j in range(3):
            s = Q[i][0] * K[j][0] + Q[i][1] * K[j][1]
            x, y = 2.5 + 1.6 * j, 4.6 - 1.4 * i
            b.add_patch(plt.Rectangle((x, y), 1.6, 1.4, facecolor=shades[s], edgecolor=BLACK, linewidth=1.4))
            b.text(x + 0.8, y + 0.7, str(s), fontsize=16, ha="center", va="center")
    for j in range(3):
        b.text(2.5 + 1.6 * j + 0.8, 6.35, f"k{'₁₂₃'[j]} = {K[j]}", fontsize=11, ha="center", va="center", color=ORANGE)
    b.text(4.9, 1.2, "row = which query asks; column = which key answers\n"
           "a darker cell (also a larger printed number) is a larger score", fontsize=10, ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


FIGURES = {
    "022_dot_terms.png": fig_dot_terms,
    "022_dot_sign.png": fig_dot_sign,
    "022_norm.png": fig_norm,
    "022_cauchy_schwarz.png": fig_cauchy_schwarz,
    "022_triangle.png": fig_triangle,
    "022_projection.png": fig_projection,
    "022_error_curve.png": fig_error_curve,
    "022_attention_scores.png": fig_attention_scores,
}


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 022 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for name, draw in FIGURES.items():
        path = outdir / name
        draw(plt, path)
        made.append(path)
    return made


if __name__ == "__main__":
    import sys
    for p in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")):
        print(p.name)
