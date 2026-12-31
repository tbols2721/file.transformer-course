"""f055.py -- figures for prereq lesson 055 (variance, covariance and correlation).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a marker shape, a line style, a hatch pattern or a text label.
All random draws use numpy.random.default_rng with a fixed seed.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"


def _variance_squares(plt, path: Path, values=(1, 2, 4), probs=(Fraction(1, 4), Fraction(1, 2), Fraction(1, 4))) -> Path:
    """Left: the probability table as sticks with the mean and each deviation. Right: each term p*(x-mu)^2."""
    values = [Fraction(v) for v in values]
    probs = [Fraction(p) for p in probs]
    mu = sum(p * x for x, p in zip(values, probs))
    terms = [p * (x - mu) ** 2 for x, p in zip(values, probs)]
    var = sum(terms)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4))
    for x, p in zip(values, probs):
        ax.vlines(float(x), 0, float(p), color=BLUE, linewidth=5)
        ax.text(float(x), float(p) + 0.02, f"P(X={x}) = {p}", ha="center", fontsize=10)
        y = -0.06 - 0.05 * values.index(x)
        ax.annotate("", xy=(float(x), y), xytext=(float(mu), y),
                    arrowprops=dict(arrowstyle="->", color=RED, linewidth=1.8))
        ax.text((float(x) + float(mu)) / 2, y + 0.008, f"x - mean = {x - mu}", ha="center", fontsize=9, color=RED)
    ax.axvline(float(mu), color="black", linestyle="--", linewidth=1.5)
    ax.text(float(mu) + 0.05, float(max(probs)) + 0.12, f"mean = {mu}", fontsize=11)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlim(float(min(values)) - 0.8, float(max(values)) + 0.8)
    ax.set_ylim(-0.24, float(max(probs)) + 0.2)
    ax.set_xlabel("value x of the random variable X")
    ax.set_ylabel("probability P(X = x)")
    ax.set_title("Deviations: arrows from the mean to each value", fontsize=11)
    hatches = ["//", "..", "xx", "\\\\", "++"]
    left = 0.0
    for i, (x, t) in enumerate(zip(values, terms)):
        bx.barh(0, float(t), left=left, height=0.5, color=[BLUE, ORANGE, GREEN, PURPLE, GREY][i % 5],
                edgecolor="black", hatch=hatches[i % 5], alpha=0.8)
        bx.text(left + float(t) / 2, 0.42 + 0.22 * (i % 2), f"x={x}:\n{probs[i]} x ({x - mu})^2\n= {t}",
                ha="center", va="bottom", fontsize=9)
        left += float(t)
    bx.annotate("", xy=(0, -0.42), xytext=(float(var), -0.42), arrowprops=dict(arrowstyle="<->", color="black"))
    bx.text(float(var) / 2, -0.5, f"the pieces add to Var(X) = {var}", ha="center", va="top", fontsize=11)
    bx.set_ylim(-0.9, 1.5)
    bx.set_yticks([])
    bx.set_xlabel("probability x squared deviation (squared units of X)")
    bx.set_title("Each value adds probability x (deviation squared)", fontsize=11)
    fig.suptitle("Variance = the probability-weighted average of squared deviations from the mean", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _joint_quadrants(plt, path: Path, table=None) -> Path:
    """The joint table as circles; the mean lines cut the plane into quadrants with a + or - product."""
    if table is None:
        table = {(0, 1): Fraction(3, 10), (0, 3): Fraction(1, 10), (1, 1): Fraction(1, 10),
                 (1, 3): Fraction(1, 10), (2, 1): Fraction(1, 10), (2, 3): Fraction(3, 10)}
    ex = sum(p * x for (x, y), p in table.items())
    ey = sum(p * y for (x, y), p in table.items())
    cov = sum(p * (x - ex) * (y - ey) for (x, y), p in table.items())
    xs = sorted({x for x, _ in table})
    ys = sorted({y for _, y in table})
    x0, x1 = min(xs) - 0.7, max(xs) + 0.7
    y0, y1 = min(ys) - 0.9, max(ys) + 0.9
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for (qx0, qx1, qy0, qy1, sign) in [(float(ex), x1, float(ey), y1, "+"), (x0, float(ex), y0, float(ey), "+"),
                                       (x0, float(ex), float(ey), y1, "-"), (float(ex), x1, y0, float(ey), "-")]:
        ax.fill_between([qx0, qx1], qy0, qy1, color=GREEN if sign == "+" else RED, alpha=0.10,
                        hatch="++" if sign == "+" else "--", edgecolor=GREY, linewidth=0)
        ax.text(qx0 + 0.06 * (x1 - x0) if qx0 == x0 else qx1 - 0.06 * (x1 - x0),
                qy0 + 0.08 * (y1 - y0) if qy0 == y0 else qy1 - 0.08 * (y1 - y0),
                f"product {sign}", ha="center", va="center", fontsize=11, color="black")
    ax.axvline(float(ex), color="black", linestyle="--")
    ax.axhline(float(ey), color="black", linestyle="--")
    ax.text(float(ex) + 0.03, y1 - 0.05, f"E[X] = {ex}", va="top", fontsize=10)
    ax.text(x1 - 0.03, float(ey) + 0.04, f"E[Y] = {ey}", ha="right", fontsize=10)
    for (x, y), p in table.items():
        prod = (x - ex) * (y - ey)
        colour = GREEN if prod > 0 else RED if prod < 0 else GREY
        marker = "o" if prod > 0 else "s" if prod < 0 else "D"
        ax.scatter([x], [y], s=4200 * float(p), color=colour, marker=marker, alpha=0.75, edgecolor="black", zorder=3)
        ax.text(x, y - 0.42, f"p = {p}\nproduct = {prod}", ha="center", va="top", fontsize=9)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks(xs)
    ax.set_yticks(ys)
    ax.set_xlabel("value x of X")
    ax.set_ylabel("value y of Y")
    ax.set_title(f"Covariance adds p x (x - E[X]) x (y - E[Y]) over the cells: here {cov}\n"
                 "circle = positive product, square = negative, diamond = zero; area = probability", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _sum_grows(plt, path: Path, widths=(1, 4, 16, 64, 256), draws: int = 20000, seed: int = 0) -> Path:
    """Variance of a dot product of independent unit-variance coordinates against its width, before and after scaling."""
    import numpy as np
    rng = np.random.default_rng(seed)
    var, scaled = [], []
    for d in widths:
        q = rng.standard_normal((draws, d))
        k = rng.standard_normal((draws, d))
        s = (q * k).sum(axis=1)
        var.append(s.var())
        scaled.append((s / np.sqrt(d)).var())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4))
    ax.plot(widths, widths, color="black", linestyle="--", label="theory: variance = n")
    ax.plot(widths, var, "o", color=BLUE, markersize=9, label="measured variance of the sum")
    ax.plot(widths, np.sqrt(widths), color=GREY, linestyle=":", label="theory: standard deviation = sqrt(n)")
    ax.plot(widths, np.sqrt(var), "s", color=ORANGE, markersize=8, label="measured standard deviation")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("number of independent terms n (the key width d_k)")
    ax.set_ylabel("spread of the sum q.k")
    ax.set_title("Sum of n independent terms: variance n, standard deviation sqrt(n)", fontsize=11)
    ax.legend(fontsize=9)
    bx.axhline(1.0, color="black", linestyle="--", label="theory: 1 for every n")
    bx.plot(widths, scaled, "D", color=GREEN, markersize=9, label="measured variance of q.k / sqrt(n)")
    bx.set_xscale("log", base=2)
    bx.set_ylim(0, 2)
    bx.set_xlabel("number of independent terms n (the key width d_k)")
    bx.set_ylabel("variance after dividing by sqrt(n)")
    bx.set_title("Dividing the sum by sqrt(n) holds the variance at 1", fontsize=11)
    bx.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _depth_signal(plt, path: Path, width: int = 256, layers: int = 6, seed: int = 2) -> Path:
    """Variance of the signal after each linear layer for two weight scales."""
    import numpy as np
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    styles = [("weights with standard deviation 1", 1.0, RED, "o", "-"),
              ("weights with standard deviation 1/sqrt(fan-in)", 1 / np.sqrt(width), BLUE, "s", "--")]
    for label, scale, colour, marker, line in styles:
        h = rng.standard_normal((1000, width))
        seen = [h.var()]
        for _ in range(layers):
            h = h @ (rng.standard_normal((width, width)) * scale)
            seen.append(h.var())
        ax.plot(range(layers + 1), seen, marker=marker, linestyle=line, color=colour, markersize=8, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("number of linear layers the signal has passed through")
    ax.set_ylabel("variance of one coordinate of the signal (log scale)")
    ax.set_title(f"Each layer sums fan-in = {width} terms: unscaled weights multiply the variance by {width} per layer",
                 fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _mean_shrinks(plt, path: Path, sizes=(1, 4, 16, 64), draws: int = 20000, seed: int = 3) -> Path:
    """Left: 150 means of n die rolls per row. Right: variance of the mean against n on log-log axes."""
    import numpy as np
    rng = np.random.default_rng(seed)
    sigma2 = 35 / 12
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6))
    markers = ["o", "s", "D", "^", "v", "P"]
    colours = [GREY, BLUE, ORANGE, RED, GREEN, PURPLE]
    measured, copied = [], []
    for i, n in enumerate(sizes):
        rolls = rng.integers(1, 7, size=(draws, n))
        means = rolls.mean(axis=1)
        measured.append(means.var())
        copied.append(np.repeat(rolls[:, :1], n, axis=1).mean(axis=1).var())
        jitter = rng.uniform(-0.28, 0.28, 150)
        ax.scatter(means[:150], i + jitter, s=14, marker=markers[i % 6], color=colours[i % 6], alpha=0.6)
        sd = means.std()
        ax.hlines(i + 0.4, 3.5 - sd, 3.5 + sd, color="black", linewidth=3)
        ax.text(6.35, i, f"std {sd:.2f}", va="center", fontsize=10)
    ax.axvline(3.5, color="black", linewidth=1, linestyle="--")
    ax.set_yticks(range(len(sizes)))
    ax.set_yticklabels([f"n = {n}" for n in sizes])
    ax.set_xlim(0.7, 7.3)
    ax.set_ylim(-0.6, len(sizes) - 0.2)
    ax.set_xlabel("mean of n rolls of a fair die (150 repeated experiments per row)")
    ax.set_ylabel("number of rolls averaged")
    ax.set_title("The centre stays at 3.5 (dashed); the spread narrows as n grows\n"
                 "black bar = one standard deviation each side of 3.5", fontsize=10)
    bx.plot(sizes, [sigma2 / n for n in sizes], color="black", linestyle="--", label="theory: (35/12)/n")
    bx.plot(sizes, measured, "o", color=BLUE, markersize=9, label="measured, independent rolls")
    bx.plot(sizes, copied, "s", color=RED, markersize=8, label="measured, one roll copied n times")
    bx.set_xscale("log", base=2)
    bx.set_yscale("log", base=2)
    bx.set_xlabel("number of rolls averaged n")
    bx.set_ylabel("variance of the mean")
    bx.set_title("Independent: variance falls like 1/n. Copies: no fall", fontsize=11)
    bx.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _correlation_panels(plt, path: Path, rhos=(-1.0, -0.6, 0.0, 0.6, 1.0), points: int = 300, seed: int = 6) -> Path:
    """Scatter plots for several correlations, and the dependent pair Y = X^2 with correlation near zero."""
    import numpy as np
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, rho in zip(axes.flat, rhos):
        x = rng.standard_normal(points)
        y = rho * x + np.sqrt(max(0.0, 1 - rho * rho)) * rng.standard_normal(points)
        ax.scatter(x, y, s=10, color=BLUE, alpha=0.6)
        ax.set_title(f"model correlation {rho:+.1f}, sample {np.corrcoef(x, y)[0, 1]:+.2f}", fontsize=10)
    ax = axes.flat[len(rhos)]
    x = rng.uniform(-1.7, 1.7, points)
    y = x * x - 1
    ax.scatter(x, y, s=10, color=RED, marker="s", alpha=0.6)
    ax.set_title(f"Y = X^2 - 1: sample correlation {np.corrcoef(x, y)[0, 1]:+.2f},\nyet Y is a function of X", fontsize=10)
    for ax in axes.flat:
        ax.axhline(0, color=GREY, linewidth=0.8)
        ax.axvline(0, color=GREY, linewidth=0.8)
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle("Correlation measures how close the cloud is to one straight line, and the line's direction", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _direction_variance(plt, path: Path) -> Path:
    """The quadratic form c^T S c for unit vectors c at every angle, for three symmetric matrices."""
    import numpy as np
    theta = np.linspace(0, np.pi, 361)
    c = np.stack([np.cos(theta), np.sin(theta)])
    mats = [("[[2, 0.5], [0.5, 1]]: positive definite", np.array([[2, 0.5], [0.5, 1.0]]), BLUE, "-"),
            ("[[1, 2], [2, 4]]: semidefinite, touches 0", np.array([[1, 2], [2, 4.0]]), GREEN, "--"),
            ("[[1, 2], [2, 1]]: goes below 0, not a covariance", np.array([[1, 2], [2, 1.0]]), RED, ":")]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for label, m, colour, line in mats:
        ax.plot(np.degrees(theta), np.einsum("it,ij,jt->t", c, m, c), color=colour, linestyle=line, linewidth=2.5,
                label=label)
    ax.axhline(0, color="black", linewidth=1)
    ax.fill_between(np.degrees(theta), -1.6, 0, color=GREY, alpha=0.15)
    ax.text(90, -0.9, "a variance cannot be here", ha="center", fontsize=10)
    ax.set_xlabel("angle of the unit coefficient vector c = (cos angle, sin angle), in degrees")
    ax.set_ylabel("c^T S c = variance of c1 X1 + c2 X2")
    ax.set_ylim(-1.6, 5.6)
    ax.set_title("A covariance matrix gives a variance >= 0 in every direction", fontsize=11)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _bessel(plt, path: Path, sizes=(2, 3, 4, 6, 8, 12, 16), draws: int = 40000, seed: int = 7) -> Path:
    """Average of the divide-by-m and divide-by-(m-1) variance summaries over many samples of die rolls."""
    import numpy as np
    rng = np.random.default_rng(seed)
    sigma2 = 35 / 12
    by_m, by_m1 = [], []
    for m in sizes:
        rolls = rng.integers(1, 7, size=(draws, m))
        by_m.append(rolls.var(axis=1, ddof=0).mean())
        by_m1.append(rolls.var(axis=1, ddof=1).mean())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axhline(sigma2, color="black", linestyle="--", label="model variance 35/12")
    ax.plot(sizes, [(m - 1) / m * sigma2 for m in sizes], color=GREY, linestyle=":", label="theory: (m-1)/m x 35/12")
    ax.plot(sizes, by_m, "s", color=RED, markersize=9, label="average of (sum of squares)/m")
    ax.plot(sizes, by_m1, "o", color=BLUE, markersize=9, label="average of (sum of squares)/(m-1)")
    ax.set_xlabel("sample size m (number of die rolls in one sample)")
    ax.set_ylabel("average over 40000 samples")
    ax.set_ylim(1.2, 3.3)
    ax.set_title("Dividing by m falls short on average by the factor (m-1)/m; dividing by m-1 does not", fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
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
        _variance_squares(plt, outdir / "055_variance_squares.png"),
        _joint_quadrants(plt, outdir / "055_joint_quadrants.png"),
        _sum_grows(plt, outdir / "055_sum_grows.png"),
        _depth_signal(plt, outdir / "055_depth_signal.png"),
        _mean_shrinks(plt, outdir / "055_mean_shrinks.png"),
        _correlation_panels(plt, outdir / "055_correlation_panels.png"),
        _direction_variance(plt, outdir / "055_direction_variance.png"),
        _bessel(plt, outdir / "055_bessel.png"),
    ]
