"""f029.py -- figures for prereq lesson 029 (PCA, conditioning and numerical rank).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are the Okabe-Ito colour-blind-safe set; every mark also
differs by shape or line style and carries a text label, so no information is carried by colour alone.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE, ORANGE, GREEN, PURPLE, BLACK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#777777"


def _arrow(ax, tail, tip, color, style="-", width=2.2):
    ax.annotate("", xy=tip, xytext=tail,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=width, linestyle=style,
                                shrinkA=0, shrinkB=0, mutation_scale=16))


def _plane(ax, xlim, ylim, title, xlabel, ylabel, step=1):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks(range(int(math.ceil(xlim[0])), int(xlim[1]) + 1, step))
    ax.set_yticks(range(int(math.ceil(ylim[0])), int(ylim[1]) + 1, step))
    ax.grid(True, color="#dddddd", linewidth=0.8)
    ax.axhline(0, color=BLACK, linewidth=1.0)
    ax.axvline(0, color=BLACK, linewidth=1.0)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)


def _label(ax, xy, text, color=BLACK, size=10, ha="center", va="center"):
    ax.text(xy[0], xy[1], text, color=color, fontsize=size, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))


X3 = [(2.0, 1.0), (4.0, 5.0), (6.0, 3.0)]          # the three-row dataset of the lesson
C3 = [(-2.0, -2.0), (0.0, 2.0), (2.0, 0.0)]        # centered


def fig_centering(plt, path):
    """Raw points with the mean and deviation arrows; the same points after centering."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.0, 5.6))
    _plane(a, (-1, 8), (-1, 7), "Raw data X: the mean observation is (4, 3)", "feature 0", "feature 1")
    mu = (4.0, 3.0)
    for i, p in enumerate(X3):
        _arrow(a, mu, p, ORANGE, style="--", width=1.8)
        a.plot(*p, "o", color=BLUE, markersize=10, zorder=3)
        _label(a, (p[0] + 0.15, p[1] + 0.45), f"row {i}: ({p[0]:g}, {p[1]:g})", BLUE)
    a.plot(*mu, "x", color=BLACK, markersize=13, markeredgewidth=3, zorder=4)
    _label(a, (mu[0] + 1.25, mu[1] - 0.45), "mean μ = (4, 3)", BLACK)
    _label(a, (2.2, 6.3), "dashed arrows: deviations (rows of C)", ORANGE)

    _plane(b, (-4, 5), (-4, 4), "Centered data C = X − μ: the mean is now (0, 0)",
           "feature 0 minus its mean", "feature 1 minus its mean")
    for i, p in enumerate(C3):
        _arrow(b, (0, 0), p, ORANGE, style="--", width=1.8)
        b.plot(*p, "o", color=BLUE, markersize=10, zorder=3)
        dx = 0.2 if p[0] >= 0 else -0.2
        _label(b, (p[0] + dx, p[1] + 0.5), f"row {i}: ({p[0]:g}, {p[1]:g})", BLUE)
    b.plot(0, 0, "x", color=BLACK, markersize=13, markeredgewidth=3, zorder=4)
    _label(b, (2.4, -3.3), "same arrows, same distances;\nonly the origin has moved", BLACK)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_projected_variance(plt, path, C=None, angle_deg=20.0):
    """Projection of the centered points on a direction, and projected variance against the angle."""
    C = C3 if C is None else [tuple(map(float, r)) for r in C]
    m = len(C)
    s00 = sum(r[0] * r[0] for r in C) / (m - 1)
    s01 = sum(r[0] * r[1] for r in C) / (m - 1)
    s11 = sum(r[1] * r[1] for r in C) / (m - 1)

    def variance(deg):
        t = math.radians(deg)
        c, s = math.cos(t), math.sin(t)
        return c * c * s00 + 2 * c * s * s01 + s * s * s11

    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.6), gridspec_kw=dict(width_ratios=[1, 1.2]))
    reach = max(max(abs(v) for r in C for v in r), 1.0) + 1.5
    lim = int(math.ceil(reach))
    _plane(a, (-lim, lim), (-lim, lim), f"Scores: shadows of the rows of C on a line at {angle_deg:g}°",
           "feature 0 (centered)", "feature 1 (centered)")
    t = math.radians(angle_deg)
    v = (math.cos(t), math.sin(t))
    a.plot([-lim * v[0] * 1.3, lim * v[0] * 1.3], [-lim * v[1] * 1.3, lim * v[1] * 1.3], color=BLACK, linewidth=1.6)
    _arrow(a, (0, 0), v, BLACK, width=2.6)
    _label(a, (0.55 * v[0] - 0.75 * v[1], 0.55 * v[1] + 0.75 * v[0]), "unit v", BLACK)
    for i, r in enumerate(C):
        z = r[0] * v[0] + r[1] * v[1]
        foot = (z * v[0], z * v[1])
        off = (r[0] - foot[0], r[1] - foot[1])
        size = math.hypot(*off)
        unit = (off[0] / size, off[1] / size) if size > 1e-9 else (-v[1], v[0])
        a.plot([r[0], foot[0]], [r[1], foot[1]], color=GREY, linestyle=":", linewidth=1.8)
        a.plot(*r, "o", color=BLUE, markersize=10, zorder=3)
        a.plot(*foot, "s", color=ORANGE, markersize=8, zorder=3)
        _label(a, (r[0] + 0.55 * unit[0], r[1] + 0.55 * unit[1]), f"row {i}", BLUE)
        _label(a, (foot[0] - 0.6 * unit[0], foot[1] - 0.6 * unit[1]), f"score {z:+.2f}", ORANGE)
    _label(a, (0, -lim + 0.45), "dots: observations   squares: projected points", BLACK, 9)

    degs = [d * 0.5 for d in range(0, 361)]
    vals = [variance(d) for d in degs]
    b.plot(degs, vals, color=BLUE, linewidth=2.4)
    i_max = max(range(len(vals)), key=lambda i: vals[i])
    i_min = min(range(len(vals)), key=lambda i: vals[i])
    b.plot(degs[i_max], vals[i_max], "^", color=ORANGE, markersize=12, zorder=3)
    b.plot(degs[i_min], vals[i_min], "s", color=GREEN, markersize=10, zorder=3)
    top = max(vals) * 1.25 + 0.2
    _label(b, (degs[i_max], vals[i_max] + 0.07 * top), f"maximum λ₁ = {vals[i_max]:.2f} at {degs[i_max]:g}°", ORANGE)
    _label(b, (degs[i_min], vals[i_min] - 0.07 * top), f"minimum λ₂ = {vals[i_min]:.2f} at {degs[i_min]:g}°", GREEN)
    b.axvline(angle_deg, color=BLACK, linestyle="--", linewidth=1.4)
    _label(b, (angle_deg + 2, 0.06 * top), f"the line on the left:\n{variance(angle_deg):.2f} at {angle_deg:g}°", BLACK, 9, ha="left")
    b.set_xlim(0, 180)
    b.set_ylim(0, top)
    b.set_xticks(range(0, 181, 45))
    b.grid(True, color="#dddddd", linewidth=0.8)
    b.set_xlabel("angle of the unit direction v, in degrees", fontsize=11)
    b.set_ylabel("projected variance  vᵀSv", fontsize=11)
    b.set_title("The projected variance is largest along the top eigenvector", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_four_rows(plt, path):
    """The four-row example: first direction, reconstructions, and the split 20 = 16 + 4."""
    rows = [(2, 2), (-2, -2), (1, -1), (-1, 1)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 5.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
    _plane(a, (-4, 4), (-4, 4), "Keep the first direction: rows off the line lose their off-line part",
           "feature 0", "feature 1")
    a.plot([-3.6, 3.6], [-3.6, 3.6], color=BLACK, linewidth=1.8)
    _label(a, (2.75, 3.65), "v₁ = (1, 1)/√2", BLACK, ha="right")
    recon = [((x + y) / 2, (x + y) / 2) for x, y in rows]
    offsets = [(0.2, -0.55), (-0.2, 0.55), (0.25, -0.5), (-0.25, 0.5)]
    for i, (p, q) in enumerate(zip(rows, recon)):
        err = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
        a.plot([p[0], q[0]], [p[1], q[1]], color=ORANGE, linestyle=":", linewidth=2.2)
        a.plot(*p, "o", color=BLUE, markersize=11, zorder=3)
        a.plot(*q, "s", markerfacecolor="none", markeredgecolor=ORANGE, markersize=16, markeredgewidth=2.2, zorder=4)
        ha = "left" if offsets[i][0] > 0 else "right"
        _label(a, (p[0] + offsets[i][0], p[1] + offsets[i][1]),
               f"row {i}: ({p[0]}, {p[1]})\nsquared error {err:g}", BLUE, 9.5, ha=ha)
    _label(a, (-1.9, 3.3), "dots: observations\nhollow squares: reconstructions", BLACK, 9.5)

    b.set_title("Total squared magnitude 20", fontsize=12)
    b.bar([0], [16], width=0.6, color=BLUE, edgecolor=BLACK, hatch="//", label="kept: 16")
    b.bar([0], [4], width=0.6, bottom=[16], color=ORANGE, edgecolor=BLACK, hatch="..", label="discarded: 4")
    b.text(0, 8, "kept\nσ₁² = 16\n(80%)", ha="center", va="center", fontsize=12,
           bbox=dict(facecolor="white", edgecolor="none", alpha=0.9))
    b.text(0, 18, "discarded  σ₂² = 4  (20%)", ha="center", va="center", fontsize=10.5,
           bbox=dict(facecolor="white", edgecolor="none", alpha=0.9))
    b.set_xlim(-0.8, 0.8)
    b.set_ylim(0, 22)
    b.set_xticks([])
    b.set_ylabel("squared centered magnitude", fontsize=11)
    b.set_yticks([0, 4, 8, 12, 16, 20])
    b.grid(True, axis="y", color="#dddddd", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _first_direction(C):
    m = len(C)
    s00 = sum(r[0] * r[0] for r in C) / (m - 1)
    s01 = sum(r[0] * r[1] for r in C) / (m - 1)
    s11 = sum(r[1] * r[1] for r in C) / (m - 1)
    mean, diff = (s00 + s11) / 2, (s00 - s11) / 2
    root = math.hypot(diff, s01)
    lam1, lam2 = mean + root, mean - root
    angle = 0.5 * math.atan2(2 * s01, s00 - s11)
    return (math.cos(angle), math.sin(angle)), lam1, lam2


def fig_feature_scale(plt, path, factor=3.0):
    """The first principal direction before and after one feature is multiplied by a constant."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4))
    for ax, f, title in [(axes[0], 1.0, "Original units"), (axes[1], factor, f"Feature 0 multiplied by {factor:g}")]:
        C = [(r[0] * f, r[1]) for r in C3]
        v, lam1, lam2 = _first_direction(C)
        _plane(ax, (-8, 8), (-5, 5), title, "feature 0 (centered)", "feature 1 (centered)", step=2)
        for r in C:
            ax.plot(*r, "o", color=BLUE, markersize=10, zorder=3)
        ax.plot([-9 * v[0], 9 * v[0]], [-9 * v[1], 9 * v[1]], color=GREY, linestyle="--", linewidth=1.4)
        _arrow(ax, (0, 0), (3.2 * v[0], 3.2 * v[1]), ORANGE, width=3.0)
        _label(ax, (0, -4.2),
               f"v₁ = ({v[0]:.3f}, {v[1]:.3f}),  angle {math.degrees(math.atan2(v[1], v[0])):.1f}°\n"
               f"explained variance ratio {lam1 / (lam1 + lam2):.3f}", BLACK, 10.5)
        _label(ax, (-5.2, 4.2), "arrow: first principal direction", ORANGE, 9.5)
    fig.suptitle("A change of units turns the first principal direction", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_conditioning(plt, path, d=(1.0, 0.25), radius=0.1):
    """A circle of perturbed right sides and the ellipse of solutions for A = diag(d)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 5.8))
    ts = [2 * math.pi * k / 200 for k in range(201)]
    bx, by = 1.0, 0.0
    x0 = (bx / d[0], by / d[1])
    for ax, centre, title, xl, yl in [
        (a, (bx, by), "Right sides b + δb: all perturbations have length 0.1", "first coordinate of b", "second coordinate of b"),
        (b, x0, f"Solutions x + δx for A = diag({d[0]:g}, {d[1]:g}): κ₂ = {max(d) / min(d):g}",
         "first coordinate of x", "second coordinate of x"),
    ]:
        ax.set_xlim(centre[0] - 0.6, centre[0] + 0.6)
        ax.set_ylim(centre[1] - 0.6, centre[1] + 0.6)
        ax.set_aspect("equal")
        ax.grid(True, color="#dddddd", linewidth=0.8)
        ax.set_xlabel(xl, fontsize=11)
        ax.set_ylabel(yl, fontsize=11)
        ax.set_title(title, fontsize=11.5)
    a.plot([bx + radius * math.cos(t) for t in ts], [by + radius * math.sin(t) for t in ts], color=BLUE, linewidth=2.2)
    a.plot(bx, by, "o", color=BLACK, markersize=8)
    a.plot(bx, by + radius, "^", color=ORANGE, markersize=12, zorder=3)
    a.plot(bx + radius, by, "s", color=GREEN, markersize=10, zorder=3)
    _label(a, (bx, by - 0.06), "b = (1, 0)", BLACK)
    _label(a, (bx, by + radius + 0.07), "δb = (0, 0.1)", ORANGE)
    _label(a, (bx + radius + 0.17, by), "δb = (0.1, 0)", GREEN)
    b.plot([x0[0] + radius * math.cos(t) / d[0] for t in ts], [x0[1] + radius * math.sin(t) / d[1] for t in ts],
           color=BLUE, linewidth=2.2)
    b.plot(*x0, "o", color=BLACK, markersize=8)
    b.plot(x0[0], x0[1] + radius / d[1], "^", color=ORANGE, markersize=12, zorder=3)
    b.plot(x0[0] + radius / d[0], x0[1], "s", color=GREEN, markersize=10, zorder=3)
    _label(b, (x0[0], x0[1] - 0.06), "x = (1, 0)", BLACK)
    _label(b, (x0[0], x0[1] + radius / d[1] + 0.07), f"δx = (0, {radius / d[1]:g}): amplified {1 / d[1]:g} times", ORANGE)
    _label(b, (x0[0] + radius / d[0] + 0.02, x0[1] - 0.14), f"δx = ({radius / d[0]:g}, 0):\nnot amplified", GREEN, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_numerical_rank(plt, path, sigma=None, rtols=(1e-12, 1e-2)):
    """Singular values on a log axis with two relative thresholds."""
    sigma = [3.0, 1.2, 2e-4, 1e-4, 5e-5, 4e-15, 2e-15, 1e-15] if sigma is None else sorted(sigma, reverse=True)
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    idx = list(range(1, len(sigma) + 1))
    ax.semilogy(idx, sigma, "o", color=BLUE, markersize=11, zorder=3)
    for i, s in zip(idx, sigma):
        ax.plot([i, i], [min(sigma) / 30, s], color=BLUE, linewidth=1.2, alpha=0.6)
    styles = [("--", ORANGE), (":", GREEN)]
    for (style, color), rtol in zip(styles, rtols):
        threshold = rtol * max(sigma)
        count = sum(1 for s in sigma if s > threshold)
        ax.axhline(threshold, color=color, linestyle=style, linewidth=2.4)
        _label(ax, (len(sigma) + 0.35, threshold * 4),
               f"rtol = {rtol:g}: threshold {threshold:.0e}, numerical rank {count}", color, 10, ha="right")
    ax.set_xlim(0.5, len(sigma) + 0.5)
    ax.set_ylim(min(sigma) / 30, max(sigma) * 30)
    ax.set_xticks(idx)
    ax.grid(True, which="major", color="#dddddd", linewidth=0.8)
    ax.set_xlabel("index i of the singular value (largest first)", fontsize=11)
    ax.set_ylabel("singular value σᵢ (logarithmic scale)", fontsize=11)
    ax.set_title("Numerical rank counts the singular values above a stated threshold", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 029 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("029_centering.png", fig_centering),
        ("029_projected_variance.png", fig_projected_variance),
        ("029_four_rows.png", fig_four_rows),
        ("029_feature_scale.png", fig_feature_scale),
        ("029_conditioning.png", fig_conditioning),
        ("029_numerical_rank.png", fig_numerical_rank),
    ]
    paths = []
    for name, draw in jobs:
        path = outdir / name
        draw(plt, path)
        paths.append(path)
    return paths
