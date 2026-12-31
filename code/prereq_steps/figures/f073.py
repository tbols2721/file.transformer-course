"""f073.py -- figures for prereq lesson 073 (stable log-sum-exp, softmax and log loss).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a marker shape, a line style or a text label.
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
HATCHES = ["//", "..", "xx", "\\\\", "++"]


def softmax(scores):
    m = max(scores)
    weights = [math.exp(z - m) for z in scores]
    total = sum(weights)
    return [w / total for w in weights]


def _softmax_by_hand(plt, path: Path, scores=(2.0, 1.0, 0.0)) -> Path:
    """Three panels: the scores, their exponentials, and the exponentials divided by their sum."""
    scores = list(scores)
    weights = [math.exp(z) for z in scores]
    total = sum(weights)
    probs = [w / total for w in weights]
    names = [f"class {i + 1}" for i in range(len(scores))]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    panels = [(scores, "step 0: scores z (any real numbers)", "score", BLUE, "//", "{:.2f}"),
              (weights, f"step 1: exp(z), all positive; sum = {total:.4f}", "exp(score)", ORANGE, "..", "{:.4f}"),
              (probs, "step 2: divide by the sum; total is 1", "probability", GREEN, "xx", "{:.4f}")]
    for ax, (values, title, ylabel, colour, hatch, fmt) in zip(axes, panels):
        bars = ax.bar(names, values, color=colour, edgecolor="black", hatch=hatch, alpha=0.8)
        top = max(max(values), 0.0)
        low = min(min(values), 0.0)
        span = (top - low) or 1.0
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, max(value, 0.0) + 0.03 * span, fmt.format(value),
                    ha="center", va="bottom", fontsize=11)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_ylim(low - 0.1 * span, top + 0.18 * span)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.tick_params(labelsize=10)
    fig.suptitle("Softmax in two operations: exponentiate each score, then divide by the sum", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _temperature(plt, path: Path, scores=(2.0, 1.0, 0.0), temperatures=(0.25, 0.5, 1.0, 2.0, 10.0)) -> Path:
    """Grouped bars: the distribution softmax(z / T) for several temperatures T."""
    scores = list(scores)
    k = len(scores)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    colours = [BLUE, ORANGE, GREEN, RED, PURPLE]
    width = 0.8 / k
    for g, T in enumerate(temperatures):
        probs = softmax([z / T for z in scores])
        for i, p in enumerate(probs):
            x = g + (i - (k - 1) / 2) * width
            ax.bar(x, p, width=width * 0.92, color=colours[i % 5], edgecolor="black", hatch=HATCHES[i % 5],
                   alpha=0.8, label=f"class {i + 1} (score {scores[i]:g})" if g == 0 else None)
            ax.text(x, p + 0.015, f"{p:.2f}", ha="center", va="bottom", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.axhline(1.0 / k, color="black", linestyle="--", linewidth=1.2, label=f"dashed line: uniform, 1/{k} each")
    ax.set_xticks(range(len(temperatures)))
    ax.set_xticklabels([f"T = {T:g}" for T in temperatures], fontsize=11)
    ax.set_xlabel("temperature T (the scores are divided by T before the softmax)", fontsize=11)
    ax.set_ylabel("probability", fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_title("Low temperature sharpens the distribution; high temperature flattens it toward uniform", fontsize=12)
    ax.legend(fontsize=10, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _exp_range(plt, path: Path, shift_example=(1000.0, 1001.0, 1002.0)) -> Path:
    """log10 of exp(z), approximate rounded float64 range, and example centered scores."""
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ceiling = math.log10(1.7976931348623157e308)
    zero_boundary = -1075 * math.log10(2.0)  # log of half the smallest subnormal; do not form that float
    zs = [-1200 + i for i in range(2401)]
    ax.plot(zs, [z / math.log(10) for z in zs], color=BLUE, linewidth=2, label="log10 of exp(z) in real arithmetic")
    ax.axhline(ceiling, color=RED, linestyle="--", linewidth=1.5)
    ax.axhline(zero_boundary, color=RED, linestyle=":", linewidth=1.8)
    ax.text(-1180, ceiling + 18, "largest finite float64, about 1.8e308 (approximate overflow edge)", color=RED, fontsize=10)
    ax.text(-380, zero_boundary - 42, "half the smallest subnormal: at or below this, round-to-nearest gives 0.0", color=RED,
            fontsize=10)
    ax.axvspan(-1075 * math.log(2.0), math.log(1.7976931348623157e308), color=GREEN, alpha=0.12)
    ax.text(-18, -210, "nonzero finite rounded exp(z)\napproximate score range: -745.13 to 709.78", ha="center", fontsize=10,
            color="black", bbox=dict(facecolor="white", edgecolor=GREEN, pad=3))
    raw = list(shift_example)
    m = max(raw)
    ax.plot(raw, [z / math.log(10) for z in raw], linestyle="none", marker="X", markersize=11, color=RED,
            label=f"raw scores {tuple(int(z) for z in raw)}: exp overflows")
    shifted = [z - m for z in raw]
    ax.plot(shifted, [z / math.log(10) for z in shifted], linestyle="none", marker="o", markersize=10,
            color=GREEN, markeredgecolor="black", label="the same scores minus their maximum: exp is at most 1")
    ax.annotate("", xy=(8, 12), xytext=(m - 8, m / math.log(10) - 4),
                arrowprops=dict(arrowstyle="->", color="black", linewidth=1.3, connectionstyle="arc3,rad=-0.25"))
    ax.text(640, 40, "subtract the maximum", fontsize=10, ha="center")
    ax.set_xlabel("score z", fontsize=11)
    ax.set_ylabel("log10 of exp(z)  (number of decimal digits of size)", fontsize=11)
    ax.set_xlim(-1200, 1200)
    ax.set_ylim(-560, 560)
    ax.set_title("Subtracting the maximum prevents exponential overflow;\nindividual exponentials can still underflow",
                 fontsize=11.5)
    ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _gradient(plt, path: Path, scores=(2.0, 1.0, 0.0), true_class: int = 1) -> Path:
    """Left: p, y and p - y as bars. Right: finite-difference error against the step h on log axes."""
    scores = list(scores)
    k = len(scores)
    p = softmax(scores)
    y = [1.0 if i == true_class else 0.0 for i in range(k)]
    g = [a - b for a, b in zip(p, y)]

    def loss(zs):
        m = max(zs)
        d = [z - m for z in zs]
        return math.log(sum(math.exp(x) for x in d)) - sum(t * x for t, x in zip(y, d))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    width = 0.27
    for offset, values, name, colour, hatch in [(-width, p, "p (prediction)", BLUE, "//"),
                                                (0.0, y, "y (target)", ORANGE, ".."),
                                                (width, g, "p - y (gradient)", RED, "xx")]:
        xs = [i + offset for i in range(k)]
        ax.bar(xs, values, width=width * 0.94, color=colour, edgecolor="black", hatch=hatch, alpha=0.8, label=name)
        for x, value in zip(xs, values):
            ax.text(x, value + (0.03 if value >= 0 else -0.03), f"{value:.3f}", ha="center",
                    va="bottom" if value >= 0 else "top", fontsize=9)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(range(k))
    ax.set_xticklabels([f"class {i + 1}" + (" (true)" if i == true_class else "") for i in range(k)], fontsize=10)
    ax.set_ylim(-1.0, 1.25)
    ax.set_ylabel("value", fontsize=11)
    ax.set_title("The gradient of the log loss is prediction minus target;\nits entries add to zero", fontsize=11)
    ax.legend(fontsize=9.5, loc="upper right")

    ax = axes[1]
    hs = [10.0 ** (-e / 2) for e in range(2, 27)]
    errors = []
    for h in hs:
        up = list(scores)
        up[0] += h
        down = list(scores)
        down[0] -= h
        errors.append(max(abs((loss(up) - loss(down)) / (2 * h) - g[0]), 1e-17))
    ax.loglog(hs, errors, marker="o", color=BLUE, linewidth=1.5, markersize=5, label="|central difference - (p_1 - y_1)|")
    ax.loglog(hs[:9], [0.012 * h * h for h in hs[:9]], color=GREY, linestyle="--", label="slope 2 guide: error shrinks like h squared")
    ax.set_xlabel("step size h (smaller to the right)", fontsize=11)
    ax.set_ylabel("absolute error of the finite difference", fontsize=11)
    ax.invert_xaxis()
    ax.set_title("Finite-difference check: the error falls as h shrinks,\nthen rounding error makes it rise again",
                 fontsize=11)
    ax.legend(fontsize=9.5, loc="upper center")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _curvature(plt, path: Path) -> Path:
    """Binary case: curvature 2 p (1 - p) on the gauge direction against the score difference."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ds = [-12 + 0.05 * i for i in range(481)]
    curv = []
    for d in ds:
        p = 1.0 / (1.0 + math.exp(-d))
        curv.append(2 * p * (1 - p))
    ax.plot(ds, curv, color=BLUE, linewidth=2, label="curvature along (1, -1)/sqrt(2):  2 p (1 - p)")
    ax.axhline(0.5, color=RED, linestyle="--", linewidth=1.5, label="upper bound 1/2 (reached only at p = 1/2)")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.plot([0], [0.5], marker="o", markersize=10, color=RED, markeredgecolor="black")
    ax.annotate("score difference 0:\np = (1/2, 1/2), curvature 1/2", xy=(0, 0.5), xytext=(2.2, 0.40), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"))
    for d in (-8, 8):
        p = 1.0 / (1.0 + math.exp(-d))
        ax.plot([d], [2 * p * (1 - p)], marker="s", markersize=8, color=ORANGE, markeredgecolor="black")
    ax.annotate("score difference 8:\ncurvature about 0.00067,\npositive but nearly flat", xy=(8, 0.00067), xytext=(6.2, 0.16),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlabel("score difference z_1 - z_2 (two classes)", fontsize=11)
    ax.set_ylabel("second derivative of the loss\nalong the direction", fontsize=11)
    ax.set_ylim(-0.04, 0.6)
    ax.set_title("Curvature of the log loss is at most 1/2 everywhere, and has no positive lower bound", fontsize=12)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _infimum(plt, path: Path) -> Path:
    """Loss log(2 + exp(-a)) approaching log 2, and the gap on a log axis by two formulas."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    xs = [0.1 * i for i in range(0, 121)]
    ax = axes[0]
    ax.plot(xs, [math.log(2 + math.exp(-a)) for a in xs], color=BLUE, linewidth=2, label="loss at scores (0, 0, -a)")
    ax.axhline(math.log(2), color=RED, linestyle="--", linewidth=1.5, label="infimum log 2 = 0.6931 (never reached)")
    ax.set_xlabel("a (how far the third score is pushed down)", fontsize=11)
    ax.set_ylabel("log loss for target (1/2, 1/2, 0)", fontsize=11)
    ax.set_title("The loss keeps falling toward log 2\nbut stays above it for every finite a", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax = axes[1]
    grid = list(range(0, 61, 2))
    stable = [math.log1p(math.exp(-a) / 2) for a in grid]
    naive = [math.log(2 + math.exp(-a)) - math.log(2) for a in grid]
    ax.semilogy(grid, stable, color=GREEN, marker="o", markersize=5, linewidth=1.5, label="log1p(exp(-a)/2): positive on this grid")
    shown = [(a, g) for a, g in zip(grid, naive) if g > 0]
    ax.semilogy([a for a, _ in shown], [g for _, g in shown], color=RED, marker="x", markersize=8, linestyle="none",
                label="log(2 + exp(-a)) - log 2: rounding noise, then 0")
    zero_from = min(a for a, g in zip(grid, naive) if g == 0)
    ax.axvline(zero_from, color=GREY, linestyle=":", linewidth=1.5)
    ax.text(1, 3e-26, f"dotted line: from a = {zero_from} the subtraction\nreturns exactly 0.0, which a log axis\ncannot show",
            fontsize=9.5, color="black")
    ax.set_xlabel("a", fontsize=11)
    ax.set_ylabel("gap above the infimum (log scale)", fontsize=11)
    ax.set_title("The exact gap is always positive;\nthe subtracted version loses it to rounding", fontsize=11)
    ax.legend(fontsize=9.5, loc="upper right")
    ax.grid(alpha=0.3, which="both")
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
        _softmax_by_hand(plt, outdir / "073_softmax_by_hand.png"),
        _temperature(plt, outdir / "073_temperature.png"),
        _exp_range(plt, outdir / "073_exp_range.png"),
        _gradient(plt, outdir / "073_gradient.png"),
        _curvature(plt, outdir / "073_curvature.png"),
        _infimum(plt, outdir / "073_infimum.png"),
    ]
