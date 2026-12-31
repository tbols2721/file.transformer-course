"""f057.py -- figures for prereq lesson 057 (continuous laws, densities and transformations).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a line style, a marker or a text label.
Each drawing function takes (plt, path, **settings) so the lesson's notebook can redraw it with
the reader's own numbers.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"


def _normal_pdf(x, mean=0.0, std=1.0):
    import numpy as np
    z = (np.asarray(x, dtype=float) - mean) / std
    return np.exp(-z * z / 2) / (std * math.sqrt(2 * math.pi))


def _normal_cdf(x, mean=0.0, std=1.0):
    return 0.5 * (1 + math.erf((x - mean) / (std * math.sqrt(2))))


def _density_above_one(plt, path: Path, upper: float = 0.25, a: float = 1 / 16, b: float = 3 / 16) -> Path:
    """Uniform(0, upper): the height 1/upper can exceed 1 while every area stays at most 1."""
    height = 1 / upper
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot([-0.1, 0, 0, upper, upper, upper + 0.25], [0, 0, height, height, 0, 0], color=BLUE, linewidth=2.5,
            label=f"density p(x): height {height:g} on (0, {upper:g})")
    ax.fill_between([a, b], [height, height], color=ORANGE, alpha=0.6, hatch="//", edgecolor="black",
                    label=f"area = height × width = {height:g} × {b - a:g} = {height * (b - a):g}")
    ax.axhline(1.0, color=RED, linestyle="--", linewidth=1.8)
    ax.text(upper + 0.02, 1.07, "height 1: a probability can never be above this line,\na density can", color=RED,
            fontsize=11, va="bottom")
    ax.annotate("", xy=(a, height * 0.45), xytext=(b, height * 0.45), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text((a + b) / 2, height * 0.48, f"width {b - a:g}", ha="center", va="bottom", fontsize=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.annotate("", xy=(upper + 0.012, 0), xytext=(upper + 0.012, height), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(upper + 0.02, height * 0.72, f"height {height:g}\n(probability per unit of x)", fontsize=11, va="center")
    ax.set_xlim(-0.05, upper + 0.3)
    ax.set_ylim(0, height * 1.25)
    ax.set_xlabel("x (the value of the random variable)", fontsize=12)
    ax.set_ylabel("density p(x), in probability per unit of x", fontsize=12)
    ax.set_title(f"A density of {height:g} is not a probability of {height:g}: the probability is the shaded area",
                 fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _rectangles(plt, path: Path, pieces: tuple = (4, 16, 64), a: float = 1.0, b: float = 2.0) -> Path:
    """Probability as area: lower and upper rectangles under p(x) = x/2 between a and b."""
    import numpy as np
    fig, axes = plt.subplots(1, len(pieces), figsize=(4.2 * len(pieces), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    xs = np.linspace(0, 2, 200)
    exact = b * b / 4 - a * a / 4
    for ax, n in zip(axes, pieces):
        width = (b - a) / n
        lower = upper = 0.0
        for k in range(n):
            left = a + k * width
            right = left + width
            ax.add_patch(plt.Rectangle((left, 0), width, right / 2, facecolor="white", edgecolor=RED, linewidth=0.8,
                                       linestyle="--"))
            ax.add_patch(plt.Rectangle((left, 0), width, left / 2, facecolor=ORANGE, edgecolor="black", linewidth=0.6,
                                       alpha=0.75, hatch="//" if n <= 16 else None))
            lower += left / 2 * width
            upper += right / 2 * width
        ax.plot(xs, xs / 2, color=BLUE, linewidth=2.5)
        ax.set_title(f"{n} rectangles\nlower sum {lower:.4f}, upper sum {upper:.4f}", fontsize=11)
        ax.set_xlabel("x", fontsize=12)
        ax.set_xlim(0, 2.1)
        ax.set_ylim(0, 1.15)
    axes[0].set_ylabel("density p(x) = x/2", fontsize=12)
    axes[0].text(0.08, 1.02, "solid line: the density\nhatched: lower rectangles\ndashed outline: upper rectangles",
                 fontsize=9.5, va="top")
    fig.suptitle(f"P({a:g} < X ≤ {b:g}) is the area under the density: the two sums close in on {exact:g}", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _density_and_cdf(plt, path: Path, t: float = 1.0) -> Path:
    """Top: density x/2 with the area up to t shaded. Bottom: the CDF, whose height at t is that area."""
    import numpy as np
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7.2), sharex=True)
    xs = np.linspace(0, 2, 300)
    top.plot([-0.5, 0], [0, 0], color=BLUE, linewidth=2.5)
    top.plot(xs, xs / 2, color=BLUE, linewidth=2.5, label="density p(x) = x/2 on (0, 2)")
    top.plot([2, 2, 2.6], [1, 0, 0], color=BLUE, linewidth=2.5)
    shade = np.linspace(0, t, 100)
    top.fill_between(shade, shade / 2, color=ORANGE, alpha=0.6, hatch="//", edgecolor="black",
                     label=f"area from 0 to {t:g} = {t * t / 4:g}")
    top.plot([t], [t / 2], marker="o", color=RED, markersize=9, zorder=3)
    top.annotate(f"height p({t:g}) = {t / 2:g}\n(a rate, not a probability)", xy=(t, t / 2), xytext=(t - 0.95, 0.78),
                 fontsize=10.5, arrowprops=dict(arrowstyle="->", color=RED), color=RED)
    top.set_ylabel("density p(x)", fontsize=12)
    top.set_ylim(0, 1.15)
    top.legend(loc="upper left", fontsize=10, bbox_to_anchor=(0.0, 0.62))
    top.set_title("The CDF at t is the area under the density to the left of t", fontsize=12.5)
    ts = np.linspace(-0.5, 2.6, 400)
    cdf = np.clip(ts, 0, 2) ** 2 / 4
    bottom.plot(ts, cdf, color=GREEN, linewidth=2.5, label="CDF F(t) = t²/4 on (0, 2)")
    bottom.plot([t], [t * t / 4], marker="s", color=RED, markersize=9, zorder=3)
    bottom.vlines(t, 0, t * t / 4, color=ORANGE, linewidth=5, alpha=0.8)
    bottom.annotate(f"F({t:g}) = {t * t / 4:g}: the shaded area above", xy=(t, t * t / 4), xytext=(t + 0.25, t * t / 4 - 0.14),
                    fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    slope = t / 2
    seg = np.array([t - 0.45, t + 0.45])
    bottom.plot(seg, t * t / 4 + slope * (seg - t), color=RED, linestyle="--", linewidth=1.8,
                label=f"tangent at t = {t:g}: slope {slope:g} = p({t:g})")
    bottom.set_xlabel("x for the density, t for the CDF (same axis)", fontsize=12)
    bottom.set_ylabel("F(t) = P(X ≤ t)", fontsize=12)
    bottom.set_ylim(-0.03, 1.1)
    bottom.legend(loc="upper left", fontsize=10)
    for ax in (top, bottom):
        ax.axvline(t, color=GREY, linestyle=":", linewidth=1)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _three_laws(plt, path: Path, rate: float = 2.0) -> Path:
    """Uniform, exponential and normal densities, each with one interval's area shaded and stated."""
    import numpy as np
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    ax = axes[0]
    ax.plot([-2, -1, -1, 2, 2, 3], [0, 0, 1 / 3, 1 / 3, 0, 0], color=BLUE, linewidth=2.5)
    ax.fill_between([0, 1], [1 / 3, 1 / 3], color=ORANGE, alpha=0.6, hatch="//", edgecolor="black")
    ax.text(0.5, 0.36, "P(0 < X ≤ 1)\n= (1/3) × 1 = 1/3", ha="center", va="bottom", fontsize=10.5)
    ax.set_title("Uniform(−1, 2): flat height 1/3", fontsize=11.5)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("density", fontsize=12)

    ax = axes[1]
    xs = np.linspace(0, 3, 300)
    ax.plot([-0.5, 0, 0], [0, 0, rate], color=BLUE, linewidth=2.5)
    ax.plot(xs, rate * np.exp(-rate * xs), color=BLUE, linewidth=2.5)
    shade = np.linspace(0.5, 3, 200)
    ax.fill_between(shade, rate * np.exp(-rate * shade), color=ORANGE, alpha=0.6, hatch="//", edgecolor="black")
    ax.annotate(f"P(X > 0.5) = exp(−{rate:g} × 0.5)\n= {math.exp(-rate * 0.5):.4f}", xy=(0.8, rate * math.exp(-rate * 0.8) * 0.5),
                xytext=(1.1, rate * 0.55), fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    ax.text(0.05, rate * 1.02, f"height {rate:g} at x = 0\n(above 1)", fontsize=10, va="bottom")
    ax.set_title(f"Exponential, rate {rate:g}: height {rate:g}·exp(−{rate:g}x)", fontsize=11.5)
    ax.set_ylim(0, rate * 1.3)
    ax.set_xlabel("x (a waiting time)", fontsize=12)

    ax = axes[2]
    xs = np.linspace(-4, 4, 400)
    ax.plot(xs, _normal_pdf(xs), color=BLUE, linewidth=2.5)
    shade = np.linspace(-1, 1, 200)
    ax.fill_between(shade, _normal_pdf(shade), color=ORANGE, alpha=0.6, hatch="//", edgecolor="black")
    ax.text(0, 0.42, f"P(−1 < Z ≤ 1) = {math.erf(1 / math.sqrt(2)):.4f}", ha="center", va="bottom", fontsize=10.5)
    ax.text(-3.9, 0.3, "peak height\n1/√(2π) ≈ 0.3989", fontsize=10)
    ax.set_title("Standard normal: mean 0, standard deviation 1", fontsize=11.5)
    ax.set_ylim(0, 0.52)
    ax.set_xlabel("z", fontsize=12)
    fig.suptitle("Three density laws. In each, the hatched area is the probability of the marked interval; total area is 1",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _affine(plt, path: Path, c: float = -2.0, d: float = 3.0) -> Path:
    """X ~ Uniform(-1, 2) and Y = cX + d: the support stretches by |c| and the height divides by |c|."""
    lo, hi = sorted([c * -1 + d, c * 2 + d])
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.6), sharex=True)
    left_edge, right_edge = min(-1, lo) - 1, max(2, hi) + 1
    ax = axes[0]
    ax.plot([left_edge, -1, -1, 2, 2, right_edge], [0, 0, 1 / 3, 1 / 3, 0, 0], color=BLUE, linewidth=2.5)
    ax.fill_between([-1, 2], [1 / 3, 1 / 3], color=BLUE, alpha=0.25, hatch="//", edgecolor="black")
    ax.text(0.5, 1 / 6, "width 3 × height 1/3 = area 1", ha="center", va="center", fontsize=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.plot([0.5], [0], marker="^", color=RED, markersize=11, clip_on=False, zorder=4)
    ax.text(0.5, 0.39, "mean 1/2", ha="center", fontsize=10, color=RED)
    ax.set_ylabel("density of X", fontsize=12)
    ax.set_ylim(0, 0.5)
    ax.set_title("X ~ Uniform(−1, 2)", fontsize=11.5, loc="left")
    ax = axes[1]
    height = 1 / (3 * abs(c))
    ax.plot([left_edge, lo, lo, hi, hi, right_edge], [0, 0, height, height, 0, 0], color=GREEN, linewidth=2.5)
    ax.fill_between([lo, hi], [height, height], color=GREEN, alpha=0.25, hatch="..", edgecolor="black")
    ax.text((lo + hi) / 2, height / 2, f"width {hi - lo:g} × height {height:.4g} = area 1", ha="center", va="center",
            fontsize=11, bbox=dict(facecolor="white", edgecolor="none", pad=2))
    mean_y = c * 0.5 + d
    ax.plot([mean_y], [0], marker="^", color=RED, markersize=11, clip_on=False, zorder=4)
    ax.text(mean_y, height + 0.06, f"mean {mean_y:g}", ha="center", fontsize=10, color=RED)
    ax.set_ylabel("density of Y", fontsize=12)
    ax.set_ylim(0, 0.5)
    ax.set_xlabel("value", fontsize=12)
    ax.set_title(f"Y = {c:g}·X + {d:g}: support ({lo:g}, {hi:g}), height (1/3) / |{c:g}| = {height:.4g}", fontsize=11.5,
                 loc="left")
    fig.suptitle("Stretching the axis by |c| divides the height by |c|, so the area stays 1", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _normal_scale(plt, path: Path, stds: tuple = (1.0, 0.5, 0.2), mean: float = 0.0) -> Path:
    """Normal densities with one mean and several standard deviations; a small std gives a peak above 1."""
    import numpy as np
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    styles = ["-", "--", "-."]
    colours = [BLUE, GREEN, PURPLE]
    widest = max(stds)
    xs = np.linspace(mean - 3.6 * widest, mean + 3.6 * widest, 1200)
    for k, std in enumerate(stds):
        peak = 1 / (std * math.sqrt(2 * math.pi))
        ax.plot(xs, _normal_pdf(xs, mean, std), color=colours[k % 3], linestyle=styles[k % 3], linewidth=2.5,
                label=f"std {std:g}: peak height {peak:.3f}, area within one std 0.6827")
        ax.plot([mean - std, mean + std], [_normal_pdf(mean - std, mean, std)] * 2, color=colours[k % 3],
                marker="|", markersize=14, linewidth=1.2, linestyle=":")
    ax.axhline(1.0, color=RED, linestyle="--", linewidth=1.5)
    ax.text(mean - 3.5 * widest, 1.03, "height 1", color=RED, fontsize=10.5, va="bottom")
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("density", fontsize=12)
    ax.set_title("x = mean + std × z: a smaller std squeezes the curve and raises it; every curve has area 1\n"
                 "(the dotted bar on each curve spans mean − std to mean + std)", fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _change_of_variables(plt, path: Path, rate: float = 2.0, n: int = 200_000, seed: int = 57) -> Path:
    """Equal strips of u map to unequal strips of y = -ln(1-u)/rate; the histogram of y matches the density."""
    import numpy as np
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    y = -np.log(1 - u) / rate
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    ax = axes[0]
    ax.hist(u, bins=20, range=(0, 1), density=True, color=BLUE, alpha=0.55, edgecolor="black")
    ax.axhline(1.0, color=RED, linestyle="--", linewidth=2, label="Uniform(0, 1) density: height 1")
    ax.set_xlabel("u", fontsize=12)
    ax.set_ylabel("histogram height (share / bin width)", fontsize=11)
    ax.set_title(f"1. {n:,} draws of U", fontsize=11.5)
    ax.set_ylim(0, 1.5)
    ax.legend(loc="upper center", fontsize=9.5)

    ax = axes[1]
    us = np.linspace(0, 0.985, 400)
    ax.plot(us, -np.log(1 - us) / rate, color="black", linewidth=2.2)
    strips = [(0.1, 0.2, ORANGE, "//"), (0.8, 0.9, GREEN, "..")]
    for lo, hi, colour, hatch in strips:
        ylo, yhi = -math.log(1 - lo) / rate, -math.log(1 - hi) / rate
        ax.fill_between([lo, hi], [0, 0], [ylo, yhi], color=colour, alpha=0.35, hatch=hatch, edgecolor="black")
        ax.fill_betweenx([ylo, yhi], [0, 0], [lo, hi], color=colour, alpha=0.35, hatch=hatch, edgecolor="black")
        ax.text(0.03, max((ylo + yhi) / 2, 0.2), f"y width {yhi - ylo:.3f}", fontsize=10, va="center", color="black",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.text((lo + hi) / 2, -0.11, "0.1", ha="center", fontsize=10)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.17, 2.2)
    ax.set_xlabel("u (both strips have width 0.1, so probability 0.1)", fontsize=11)
    ax.set_ylabel(f"y = −ln(1 − u) / {rate:g}", fontsize=11)
    ax.set_title("2. The map: equal probability,\nunequal widths in y", fontsize=11.5)

    ax = axes[2]
    top = 2.0 / rate * 2
    ax.hist(y, bins=40, range=(0, top), weights=np.full(n, 1 / n / (top / 40)), color=BLUE, alpha=0.55, edgecolor="black",
            label="histogram of Y")
    ys = np.linspace(0, top, 300)
    ax.plot(ys, rate * np.exp(-rate * ys), color=RED, linestyle="--", linewidth=2.5,
            label=f"predicted density {rate:g}·exp(−{rate:g}y)")
    ax.set_xlabel("y", fontsize=12)
    ax.set_ylabel("histogram height (share / bin width)", fontsize=11)
    ax.set_title("3. Narrow strip, same probability: tall.\nWide strip: low", fontsize=11.5)
    ax.legend(loc="upper right", fontsize=9.5)
    fig.suptitle("Change of variables: probability is kept, width changes, so height = probability / width changes",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _two_branches(plt, path: Path, n: int = 200_000, seed: int = 57, level: float = 0.36) -> Path:
    """Y = X^2 for X ~ Uniform(-1, 1): two x-intervals feed one y-interval; one branch gives half the height."""
    import numpy as np
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    y = x ** 2
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    xs = np.linspace(-1, 1, 300)
    ax.plot(xs, xs ** 2, color="black", linewidth=2.2)
    dy = 0.1
    r1, r2 = math.sqrt(level), math.sqrt(level + dy)
    ax.axhspan(level, level + dy, color=GREY, alpha=0.25)
    ax.fill_between([r1, r2], [0, 0], [level, level + dy], color=ORANGE, alpha=0.6, hatch="//", edgecolor="black")
    ax.fill_between([-r2, -r1], [0, 0], [level + dy, level], color=GREEN, alpha=0.6, hatch="..", edgecolor="black")
    ax.text(r1 + 0.02, -0.07, "positive\nbranch", fontsize=10, va="top", ha="center")
    ax.text(-r1 - 0.04, -0.07, "negative\nbranch", fontsize=10, va="top", ha="center")
    ax.text(-0.98, level + dy + 0.02, f"one strip of y: ({level:g}, {level + dy:g}]", fontsize=10.5)
    ax.set_ylim(-0.22, 1.05)
    ax.set_xlabel("x (uniform on (−1, 1), density 1/2)", fontsize=12)
    ax.set_ylabel("y = x²", fontsize=12)
    ax.set_title("Two separate intervals of x land in the same strip of y", fontsize=11.5)

    ax = axes[1]
    bins = 50
    ax.hist(y, bins=bins, range=(0, 1), weights=np.full(n, bins / n), color=BLUE, alpha=0.55, edgecolor="black",
            label="histogram of Y = X²")
    ys = np.linspace(0.004, 1, 500)
    ax.plot(ys, 1 / (2 * np.sqrt(ys)), color=RED, linestyle="--", linewidth=2.5, label="both branches: 1/(2√y), area 1")
    ax.plot(ys, 1 / (4 * np.sqrt(ys)), color=PURPLE, linestyle=":", linewidth=2.8,
            label="one branch only: 1/(4√y), area 1/2 (wrong)")
    ax.set_ylim(0, 5)
    ax.set_xlabel("y", fontsize=12)
    ax.set_ylabel("histogram height (share / bin width)", fontsize=11)
    ax.set_title("The histogram follows the two-branch curve", fontsize=11.5)
    ax.legend(loc="upper right", fontsize=10)
    fig.suptitle("A many-to-one map: add the contribution of every branch", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _atom_cdf(plt, path: Path, w: float = 1 / 3) -> Path:
    """A mixed law: an atom of mass w at 0 plus a uniform part. Left: the CDF with its jump. Right: atom and density."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    ax.plot([-0.6, 0], [0, 0], color=GREEN, linewidth=2.5)
    ax.plot([0, 1], [w, 1], color=GREEN, linewidth=2.5)
    ax.plot([1, 1.6], [1, 1], color=GREEN, linewidth=2.5)
    ax.plot([0], [0], marker="o", markerfacecolor="white", markeredgecolor=GREEN, markersize=10, zorder=3)
    ax.plot([0], [w], marker="o", color=GREEN, markersize=10, zorder=3)
    ax.annotate("", xy=(-0.07, w), xytext=(-0.07, 0), arrowprops=dict(arrowstyle="<->", color=RED, linewidth=1.8))
    ax.text(-0.12, w / 2, f"jump = {w:.4g}\n= P(Z = 0)", color=RED, fontsize=11, ha="right", va="center")
    ax.text(0.45, w + (1 - w) * 0.45 - 0.11, f"slope {1 - w:.4g}\n(the density height)", fontsize=10.5)
    ax.set_xlabel("z", fontsize=12)
    ax.set_ylabel("F(z) = P(Z ≤ z)", fontsize=12)
    ax.set_title("CDF: filled dot = value at 0, open dot = limit from the left", fontsize=11.5)
    ax.set_ylim(-0.05, 1.1)
    ax = axes[1]
    ax.plot([-0.9, 0, 0, 1, 1, 1.6], [0, 0, 1 - w, 1 - w, 0, 0], color=BLUE, linewidth=2.5)
    ax.set_xlim(-1.0, 1.7)
    ax.fill_between([0, 1], [1 - w, 1 - w], color=BLUE, alpha=0.25, hatch="//", edgecolor="black")
    ax.text(0.5, (1 - w) / 2, f"density part\narea {1 - w:.4g}", ha="center", va="center", fontsize=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.annotate("", xy=(0, 1.02), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=RED, linewidth=3))
    ax.text(-0.05, 0.95, f"atom at 0\nmass {w:.4g}\n(an arrow, not\na height: it\nhas no width)", color=RED, fontsize=10.5,
            ha="right", va="top")
    ax.set_xlabel("z", fontsize=12)
    ax.set_ylabel("density height (hatched part only)", fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.set_title(f"The same law in two pieces: {w:.4g} + {1 - w:.4g} = 1", fontsize=11.5)
    fig.suptitle("An atom plus a density: the density's area is less than 1, and the CDF jumps by the missing mass",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _heavy_tail(plt, path: Path, seeds: int = 8, n: int = 100_000) -> Path:
    """Running means over n draws for several seeds: exponential (finite mean) against 1/(1+x)^2 (infinite mean)."""
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    counts = np.arange(1, n + 1)
    keep = np.unique(np.round(np.logspace(0, math.log10(n), 400)).astype(int)) - 1
    styles = ["-", "--", "-.", ":"]
    colours = [BLUE, ORANGE, GREEN, RED, PURPLE, GREY, "black", "#56B4E9"]
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        light = rng.exponential(1.0, n)
        u = np.random.default_rng(seed).random(n)
        heavy = u / (1 - u)
        axes[0].plot(counts[keep], (np.cumsum(light) / counts)[keep], linewidth=1.4, linestyle=styles[seed % 4],
                     color=colours[seed % 8])
        axes[1].plot(counts[keep], (np.cumsum(heavy) / counts)[keep], linewidth=1.4, linestyle=styles[seed % 4],
                     color=colours[seed % 8])
    axes[0].axhline(1.0, color="black", linewidth=2, linestyle="--", label="model mean 1")
    axes[0].set_ylim(0, 2.5)
    axes[0].set_title("Exponential, rate 1: finite mean.\nEvery seed's running mean settles at 1", fontsize=11.5)
    axes[0].legend(loc="upper right", fontsize=10)
    axes[1].set_yscale("log")
    axes[1].set_title("Density 1/(1+x)²: infinite mean.\nRunning means jump at each huge draw and do not settle", fontsize=11.5)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("number of draws averaged so far (log scale)", fontsize=11.5)
    axes[0].set_ylabel("running mean", fontsize=12)
    axes[1].set_ylabel("running mean (log scale)", fontsize=12)
    fig.suptitle(f"Running means for {seeds} seeds (one line per seed): a normalised density does not promise a finite mean",
                 fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _init_and_reparam(plt, path: Path, d_model: int = 512, mean: float = 1.0, spread: float = 2.0, n: int = 100_000,
                      seed: int = 57) -> Path:
    """Left: Gaussian initialisation with std d_model^-0.5. Right: noise and mean + spread * noise."""
    import numpy as np
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    std = d_model ** -0.5
    weights = std * noise
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    ax = axes[0]
    ax.hist(weights, bins=60, range=(-4 * std, 4 * std), density=True, color=BLUE, alpha=0.55, edgecolor="black",
            label=f"{n:,} weights = {std:.4f} × noise")
    xs = np.linspace(-4 * std, 4 * std, 400)
    ax.plot(xs, _normal_pdf(xs, 0.0, std), color=RED, linestyle="--", linewidth=2.5, label="normal density, mean 0")
    ax.axhline(1.0, color=GREY, linestyle=":", linewidth=1.5)
    ax.text(-4 * std, 1.15, "height 1", fontsize=10, color=GREY)
    for edge in (-std, std):
        ax.axvline(edge, color="black", linestyle="-.", linewidth=1.2)
    observed_percent = 100 * float(np.mean(np.abs(weights) < std))
    model_percent = 100 * math.erf(1 / math.sqrt(2))
    ax.text(0, 0.8, f"Within ±1 model std:\nmodel probability: {model_percent:.2f}%\n"
            f"observed share: {observed_percent:.3f}%", ha="center", va="bottom", fontsize=9.5,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.set_ylim(0, 1.32 / (std * math.sqrt(2 * math.pi)))
    ax.set_xlabel("weight value", fontsize=12)
    ax.set_ylabel("density (histogram height)", fontsize=12)
    ax.set_title(f"Gaussian initialisation, std = {d_model}^(−1/2) = {std:.4f}:\npeak density {1 / (std * math.sqrt(2 * math.pi)):.2f}, far above 1",
                 fontsize=11.5)
    ax.legend(loc="upper right", fontsize=9.5)
    ax = axes[1]
    z = mean + spread * noise
    lo, hi = min(-4, mean - 4 * spread), max(4, mean + 4 * spread)
    ax.hist(noise, bins=80, range=(lo, hi), density=True, color=ORANGE, alpha=0.6, edgecolor="black", hatch="//",
            label="noise: standard normal")
    ax.hist(z, bins=80, range=(lo, hi), density=True, color=GREEN, alpha=0.55, edgecolor="black",
            label=f"{mean:g} + {spread:g} × noise")
    xs = np.linspace(lo, hi, 500)
    ax.plot(xs, _normal_pdf(xs), color="black", linewidth=1.8)
    ax.plot(xs, _normal_pdf(xs, mean, spread), color="black", linewidth=1.8, linestyle="--",
            label=f"predicted: normal, mean {mean:g}, std {spread:g}")
    ax.set_xlabel("value", fontsize=12)
    ax.set_ylabel("density (histogram height)", fontsize=12)
    ax.set_title("Reparameterisation: shift by the mean, stretch by the std.\nThe same noise values make both histograms", fontsize=11.5)
    ax.legend(loc="upper right", fontsize=9.5)
    fig.suptitle("The normal law in machine learning: one standard-normal draw, then an affine map", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _sigmoid_of_gaussian(plt, path: Path, scales: tuple = (0.5, 1.0, 2.0, 4.0), n: int = 400_000, seed: int = 57) -> Path:
    """Histogram of sigmoid(s * Z) against the change-of-variables prediction, for several scales s."""
    import numpy as np
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    fig, axes = plt.subplots(1, len(scales), figsize=(4.1 * len(scales), 4.7))
    axes = np.atleast_1d(axes)
    ys = np.linspace(0.004, 0.996, 600)
    for ax, s in zip(axes, scales):
        y = 1 / (1 + np.exp(-s * noise))
        ax.hist(y, bins=40, range=(0, 1), density=True, color=BLUE, alpha=0.55, edgecolor="black", label="histogram")
        logit = np.log(ys / (1 - ys))
        ax.plot(ys, _normal_pdf(logit, 0.0, s) / (ys * (1 - ys)), color=RED, linestyle="--", linewidth=2.3,
                label="predicted density")
        kind = "one peak at 1/2" if s < math.sqrt(2) else "dip at 1/2, peaks near the ends"
        ax.set_title(f"s = {s:g}: {kind}", fontsize=10.5)
        ax.set_xlabel("y = sigmoid(s·z)", fontsize=11)
        ax.set_ylim(0, 3.6)
    axes[0].set_ylabel("density (histogram height)", fontsize=12)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Sigmoid of a Gaussian input: the shape flips when the input's std s passes √2 ≈ 1.414", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


FIGURES = [
    ("057_density_above_one.png", _density_above_one),
    ("057_rectangles.png", _rectangles),
    ("057_density_and_cdf.png", _density_and_cdf),
    ("057_three_laws.png", _three_laws),
    ("057_affine.png", _affine),
    ("057_normal_scale.png", _normal_scale),
    ("057_change_of_variables.png", _change_of_variables),
    ("057_two_branches.png", _two_branches),
    ("057_atom_cdf.png", _atom_cdf),
    ("057_heavy_tail.png", _heavy_tail),
    ("057_init_and_reparam.png", _init_and_reparam),
    ("057_sigmoid_of_gaussian.png", _sigmoid_of_gaussian),
]


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 057 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [draw(plt, outdir / name) for name, draw in FIGURES]


if __name__ == "__main__":
    import sys

    for made in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(made.name)
