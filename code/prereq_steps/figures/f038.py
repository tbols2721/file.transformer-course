"""f038.py -- figures for prereq lesson 038 (limits and continuity).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a marker shape, a hatch pattern, a line style or a text label.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"


def _epsilon_delta(plt, path: Path, eps_list=(2.0, 0.5), a: float = 3.0) -> Path:
    """f(x) = x^2 near a = 3: the eps band around L = 9 and the delta window min(1, eps/7) around a."""
    import numpy as np

    L = a * a
    fig, axes = plt.subplots(1, len(eps_list), figsize=(5.8 * len(eps_list), 4.8), squeeze=False)
    for ax, eps in zip(axes[0], eps_list):
        delta = min(1.0, eps / 7.0)
        xs = np.linspace(a - 0.6, a + 0.6, 400)
        ax.axhspan(L - eps, L + eps, facecolor=ORANGE, alpha=0.3, hatch="..", edgecolor=ORANGE)
        ax.axvspan(a - delta, a + delta, facecolor=BLUE, alpha=0.18, hatch="//", edgecolor=BLUE)
        ax.plot(xs, xs * xs, color="black", linewidth=2, label="f(x) = x²")
        inside = np.linspace(a - delta, a + delta, 200)
        ax.plot(inside, inside * inside, color=RED, linewidth=4.5, alpha=0.9,
                label="graph over the δ window")
        ax.plot([a], [L], marker="o", markersize=9, markerfacecolor="white", markeredgecolor="black",
                markeredgewidth=2, zorder=5)
        ax.axhline(L + eps, color=ORANGE, linestyle="--", linewidth=1.2)
        ax.axhline(L - eps, color=ORANGE, linestyle="--", linewidth=1.2)
        ax.axvline(a - delta, color=BLUE, linestyle=":", linewidth=1.4)
        ax.axvline(a + delta, color=BLUE, linestyle=":", linewidth=1.4)
        ax.text(a - 0.58, L + eps, f"L + ε = {L + eps:g}", va="bottom", fontsize=10)
        ax.text(a - 0.58, L - eps, f"L − ε = {L - eps:g}", va="top", fontsize=10)
        ax.text(a, 5.75, f"δ window\n({a - delta:.3g}, {a + delta:.3g})", ha="center", va="bottom", fontsize=10,
                color=BLUE, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.set_title(f"challenge ε = {eps:g}  →  reply δ = min(1, ε/7) = {delta:.3g}", fontsize=11.5)
        ax.set_xlabel("input x", fontsize=11)
        ax.set_xlim(a - 0.6, a + 0.6)
        ax.set_ylim(5.6, 13.2)
        ax.legend(loc="upper left", fontsize=9.5)
    axes[0][0].set_ylabel("output f(x)", fontsize=11)
    fig.suptitle("The ε band is horizontal, the δ window is vertical: over the window, the graph stays in the band",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _limit_vs_value(plt, path: Path) -> Path:
    """Three relations between a limit and a value: equal, different (or missing), and no limit at all."""
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    ax = axes[0]
    xs = np.linspace(-0.2, 2.2, 200)
    ax.plot(xs, xs + 1, color="black", linewidth=2)
    ax.plot([1], [2], marker="o", markersize=9, color="black")
    ax.annotate("value f(1) = 2\n= limit", xy=(1, 2), xytext=(1.25, 1.1), fontsize=10.5,
                arrowprops=dict(arrowstyle="->"))
    ax.set_title("continuous at 1:\nlimit 2, value 2", fontsize=11.5)
    ax = axes[1]
    ax.plot(xs, xs + 1, color="black", linewidth=2)
    ax.plot([1], [2], marker="o", markersize=10, markerfacecolor="white", markeredgecolor="black",
            markeredgewidth=2, zorder=5)
    ax.plot([1], [7], marker="s", markersize=9, color=RED, zorder=5)
    ax.annotate("limit 2\n(hollow: not a value)", xy=(1, 2), xytext=(1.2, 0.7), fontsize=10.5,
                arrowprops=dict(arrowstyle="->"))
    ax.annotate("assigned value f(1) = 7", xy=(1, 7), xytext=(-0.15, 6.2), fontsize=10.5, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_title("(x² − 1)/(x − 1) with f(1) = 7:\nlimit 2, value 7: not continuous", fontsize=11.5)
    for ax in axes[:2]:
        ax.set_xlim(-0.2, 2.2)
        ax.set_ylim(0, 8)
        ax.set_xlabel("input x", fontsize=11)
    ax = axes[2]
    ax.hlines(1, 0, 1.2, color="black", linewidth=2)
    ax.hlines(-1, -1.2, 0, color="black", linewidth=2)
    for y in (1, -1):
        ax.plot([0], [y], marker="o", markersize=10, markerfacecolor="white", markeredgecolor="black",
                markeredgewidth=2, zorder=5)
    ax.axhspan(0, 2, facecolor=ORANGE, alpha=0.3, hatch="..", edgecolor=ORANGE)
    ax.axvspan(-0.3, 0.3, facecolor=BLUE, alpha=0.18, hatch="//", edgecolor=BLUE)
    ax.hlines(-1, -0.3, 0, color=RED, linewidth=5)
    ax.text(0.36, 1.45, "band for L = 1, ε = 1", fontsize=10)
    ax.annotate("inside every δ window,\nthese outputs are outside the band", xy=(-0.15, -1), xytext=(-1.15, -2.3),
                fontsize=10, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-2.7, 2.7)
    ax.set_xlabel("input x", fontsize=11)
    ax.set_title("|x|/x at 0: right limit 1, left limit −1:\nno two-sided limit", fontsize=11.5)
    axes[0].set_ylabel("output", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _squeeze(plt, path: Path, x_max: float = 0.3) -> Path:
    """x^2 sin(1/x) trapped between -x^2 and x^2 near 0."""
    import numpy as np

    xs = np.concatenate([np.linspace(-x_max, -1e-4, 6000), np.linspace(1e-4, x_max, 6000)])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.fill_between(xs, -xs * xs, xs * xs, color=ORANGE, alpha=0.25)
    ax.plot(xs, xs * xs, color=RED, linestyle="--", linewidth=1.8, label="upper bound q(x) = x²")
    ax.plot(xs, -xs * xs, color=BLUE, linestyle="-.", linewidth=1.8, label="lower bound p(x) = −x²")
    left = xs < 0
    ax.plot(xs[left], xs[left] ** 2 * np.sin(1 / xs[left]), color="black", linewidth=1)
    ax.plot(xs[~left], xs[~left] ** 2 * np.sin(1 / xs[~left]), color="black", linewidth=1,
            label="f(x) = x² sin(1/x), x ≠ 0")
    ax.plot([0], [0], marker="o", markersize=9, markerfacecolor="white", markeredgecolor="black",
            markeredgewidth=2, zorder=5)
    ax.annotate("both bounds tend to 0,\nso f(x) → 0 (f is not defined at 0)", xy=(0, 0), xytext=(0.03, -0.062),
                fontsize=10.5, arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("input x", fontsize=11)
    ax.set_ylabel("output", fontsize=11)
    ax.legend(loc="upper center", fontsize=10)
    ax.set_title("Squeeze: an oscillating function trapped between two bounds with the same limit", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _ivt_bisection(plt, path: Path, steps: int = 5) -> Path:
    """f(x) = x^3 - x - 1 on [1, 2]: the sign change, and the brackets kept by bisection."""
    import numpy as np
    from fractions import Fraction

    f = lambda x: x ** 3 - x - 1
    left, right = Fraction(1), Fraction(2)
    brackets = [(left, right)]
    for _ in range(steps):
        middle = (left + right) / 2
        if f(middle) <= 0:
            left = middle
        else:
            right = middle
        brackets.append((left, right))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1]))
    xs = np.linspace(1, 2, 300)
    top.plot(xs, f(xs), color="black", linewidth=2, label="f(x) = x³ − x − 1")
    top.axhline(0, color=GREY, linewidth=1)
    top.plot([1], [-1], marker="v", markersize=11, color=BLUE, label="f(1) = −1 < 0")
    top.plot([2], [5], marker="^", markersize=11, color=RED, label="f(2) = 5 > 0")
    root = float(brackets[-1][0] + brackets[-1][1]) / 2
    top.axvline(root, color=GREEN, linestyle="--", linewidth=1.4)
    top.text(root + 0.015, 3.2, "a point c with f(c) = 0\nexists (IVT)", fontsize=10.5, color=GREEN)
    top.set_ylabel("output f(x)", fontsize=11)
    top.legend(loc="upper left", fontsize=10)
    top.set_title("Continuous, negative at one end, positive at the other: a zero in between", fontsize=12)
    for k, (lo, hi) in enumerate(brackets):
        bottom.hlines(-k, float(lo), float(hi), color=BLUE, linewidth=6, alpha=0.75)
        bottom.plot([float(lo), float(hi)], [-k, -k], linestyle="none", marker="|", markersize=14, color="black")
        bottom.text(2.02, -k, f"[{lo}, {hi}]", va="center", fontsize=10)
    bottom.axvline(root, color=GREEN, linestyle="--", linewidth=1.4)
    bottom.set_yticks([-k for k in range(len(brackets))])
    bottom.set_yticklabels([f"step {k}" for k in range(len(brackets))])
    bottom.set_xlim(0.97, 2.32)
    bottom.set_xlabel("input x (each bar is the bracket kept after that step; f ≤ 0 at its left end, f > 0 at its right end)",
                      fontsize=10.5)
    bottom.set_title("Bisection halves the bracket; the sign change stays inside", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _evt(plt, path: Path) -> Path:
    """Extreme value theorem: one case where it applies and two where a hypothesis is missing."""
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    xs = np.linspace(0, 1, 200)
    ax = axes[0]
    ax.plot(xs, 4 * xs * (1 - xs), color="black", linewidth=2)
    ax.plot([0, 1], [0, 0], linestyle="none", marker="o", markersize=8, color="black")
    ax.plot([0.5], [1], marker="*", markersize=16, color=RED)
    ax.annotate("maximum attained\nat x = 1/2", xy=(0.5, 1), xytext=(0.5, 0.5), ha="center", fontsize=10.5,
                arrowprops=dict(arrowstyle="->"))
    ax.set_title("continuous on closed [0, 1]:\nmaximum and minimum attained", fontsize=11.5)
    ax = axes[1]
    ax.plot(xs, xs, color="black", linewidth=2)
    for p in ((0, 0), (1, 1)):
        ax.plot([p[0]], [p[1]], marker="o", markersize=10, markerfacecolor="white", markeredgecolor="black",
                markeredgewidth=2, zorder=5)
    ax.axhline(1, color=ORANGE, linestyle="--", linewidth=1.3)
    ax.text(0.03, 1.03, "supremum 1, never attained", fontsize=10.5)
    ax.set_title("f(x) = x on open (0, 1):\nendpoints missing, no maximum, no minimum", fontsize=11.5)
    ax = axes[2]
    ax.plot(xs[:-1], xs[:-1], color="black", linewidth=2)
    ax.plot([1], [1], marker="o", markersize=10, markerfacecolor="white", markeredgecolor="black",
            markeredgewidth=2, zorder=5)
    ax.plot([0, 1], [0, 0], linestyle="none", marker="o", markersize=8, color="black")
    ax.axhline(1, color=ORANGE, linestyle="--", linewidth=1.3)
    ax.text(0.03, 1.03, "supremum 1, never attained", fontsize=10.5)
    ax.annotate("f(1) = 0", xy=(1, 0), xytext=(0.62, 0.12), fontsize=10.5, arrowprops=dict(arrowstyle="->"))
    ax.set_title("f(x) = x for x < 1, f(1) = 0, on [0, 1]:\nnot continuous at 1, no maximum", fontsize=11.5)
    for ax in axes:
        ax.set_xlabel("input x", fontsize=11)
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.1, 1.2)
    axes[0].set_ylabel("output f(x)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _uniform(plt, path: Path, eps: float = 0.5) -> Path:
    """Best windows for 1/x; larger-domain square windows suffice on [0,3]."""
    import numpy as np

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.7))
    xs = np.linspace(0.06, 1, 400)
    left.plot(xs, 1 / xs, color="black", linewidth=2, label="f(x) = 1/x on (0, 1)")
    for a, colour, hatch in ((0.5, BLUE, "//"), (0.125, RED, "\\\\")):
        d = eps * a * a / (1 + eps * a)
        left.axvspan(a - d, a + d, facecolor=colour, alpha=0.3, hatch=hatch, edgecolor=colour)
        left.hlines([1 / a - eps, 1 / a + eps], 0, 1, color=colour, linestyle="--", linewidth=1)
        left.plot([a], [1 / a], marker="o", color=colour, markersize=7)
        left.text(a + d + 0.02, 1 / a + 1.1, f"at a = {a:g}:\nlargest δ = {d:.3g}", fontsize=10, color=colour)
    left.set_xlim(0, 1)
    left.set_ylim(0, 12)
    left.set_xlabel("input x", fontsize=11)
    left.set_ylabel("output 1/x", fontsize=11)
    left.legend(loc="upper right", fontsize=10)
    left.set_title(f"Same ε = {eps:g} at two locations:\nthe δ window must shrink where the graph is steep", fontsize=11.5)
    a1 = np.linspace(0.01, 0.99, 300)
    right.plot(a1, eps * a1 * a1 / (1 + eps * a1), color=RED, linestyle="--", linewidth=2,
               label="1/x on (0, 1): largest δ → 0 as a → 0")
    a2 = np.linspace(0, 3, 300)
    right.plot(a2, np.sqrt(a2 * a2 + eps) - a2, color=BLUE, linewidth=2, label="x² on [0, ∞): best δ, sampled at a ∈ [0, 3]")
    floor = math.sqrt(9 + eps) - 3
    right.axhline(floor, color=BLUE, linestyle=":", linewidth=1.4)
    right.text(1.2, floor * 0.55, f"floor {floor:.4f} > 0: one δ works on [0, 3]", fontsize=10, color=BLUE)
    right.set_yscale("log")
    right.set_xlabel("location a", fontsize=11)
    right.set_ylabel(f"δ at location a, for ε = {eps:g} (log axis)", fontsize=11)
    right.legend(loc="lower right", fontsize=9.5)
    right.set_title("A positive floor gives one window for every location", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _inverse(plt, path: Path, x0: float = 3.0, eta: float = 0.5) -> Path:
    """Strictly increasing f(x) = x^2 on [0, inf): input brackets x0 +- eta and the output gaps they produce."""
    import numpy as np

    f = lambda x: x * x
    xs = np.linspace(1.8, 4.1, 300)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    ax.plot(xs, f(xs), color="black", linewidth=2, label="f(x) = x², strictly increasing for x ≥ 0")
    lo, hi = x0 - eta, x0 + eta
    gap_low, gap_high = f(x0) - f(lo), f(hi) - f(x0)
    delta = min(gap_low, gap_high)
    ax.axvspan(lo, hi, facecolor=BLUE, alpha=0.15, hatch="//", edgecolor=BLUE)
    ax.axhspan(f(x0) - delta, f(x0) + delta, facecolor=ORANGE, alpha=0.3, hatch="..", edgecolor=ORANGE)
    for x in (lo, x0, hi):
        ax.plot([x, x], [0, f(x)], color=GREY, linestyle=":", linewidth=1)
        ax.plot([1.8, x], [f(x), f(x)], color=GREY, linestyle=":", linewidth=1)
        ax.plot([x], [f(x)], marker="o", color="black", markersize=6)
    ax.text(lo, 3.4, f"x₀ − η\n= {lo:g}", ha="center", fontsize=10)
    ax.text(x0, 3.4, f"x₀ = {x0:g}", ha="center", fontsize=10)
    ax.text(hi, 3.4, f"x₀ + η\n= {hi:g}", ha="center", fontsize=10)
    ax.text(1.83, f(lo) + 0.15, f"f(x₀ − η) = {f(lo):g}", fontsize=10)
    ax.text(1.83, f(x0) + 0.15, f"f(x₀) = {f(x0):g}", fontsize=10)
    ax.text(1.83, f(hi) + 0.15, f"f(x₀ + η) = {f(hi):g}", fontsize=10)
    ax.text(3.62, f(x0) - 0.3, f"output window\nδ = {delta:g}\n(smaller gap)", fontsize=10, va="center")
    ax.set_xlim(1.8, 4.1)
    ax.set_ylim(3, 15)
    ax.set_xlabel("x: input of f, output of the inverse (tolerance η on this axis)", fontsize=11)
    ax.set_ylabel("y: output of f, input of the inverse (tolerance δ on this axis)", fontsize=11)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("Outputs inside the horizontal band come only from inputs inside the vertical band", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _float_limit(plt, path: Path, a: float = 3.0) -> Path:
    """Error of the float value of (x^2 - a^2)/(x - a) at x = a + h against the limit 2a, for h = 10^-1 .. 10^-17."""
    ks = list(range(1, 18))
    hs, errors, zeros, undefined = [], [], [], []
    for k in ks:
        h = 10.0 ** -k
        x = a + h
        try:
            e = abs((x * x - a * a) / (x - a) - 2 * a)
        except ZeroDivisionError:
            undefined.append(h)
            continue
        if e == 0:
            zeros.append(h)
        else:
            hs.append(h)
            errors.append(e)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    floor = 1e-18
    ax.plot(hs, errors, linestyle="none", marker="o", markersize=8, color=BLUE, label="nonzero error")
    ax.plot(zeros, [floor] * len(zeros), linestyle="none", marker="s", markersize=8, markerfacecolor="none",
            markeredgecolor=GREEN, markeredgewidth=2, label="computed value is exactly 2a (drawn at the bottom)")
    ax.plot(undefined, [floor] * len(undefined), linestyle="none", marker="x", markersize=10, color=RED,
            markeredgewidth=2.5, label="a + h is stored as a: division by zero, no value")
    ref = [10.0 ** -k for k in ks]
    ax.plot(ref, ref, color=GREY, linestyle="--", linewidth=1.2, label="exact arithmetic: error = h")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_ylim(floor / 5, 3)
    ax.set_xlabel("distance h = x − a (logarithmic axis; closer to a to the right)", fontsize=11)
    ax.set_ylabel("|computed quotient − limit| (logarithmic axis)", fontsize=11)
    ax.legend(loc="center right", fontsize=9.5)
    ax.set_title(f"Floats, a = {a:g}: moving x closer to a does not keep making the error smaller", fontsize=12)
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 038 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _epsilon_delta(plt, outdir / "038_epsilon_delta.png"),
        _limit_vs_value(plt, outdir / "038_limit_vs_value.png"),
        _squeeze(plt, outdir / "038_squeeze.png"),
        _ivt_bisection(plt, outdir / "038_ivt_bisection.png"),
        _evt(plt, outdir / "038_evt.png"),
        _uniform(plt, outdir / "038_uniform.png"),
        _inverse(plt, outdir / "038_inverse.png"),
        _float_limit(plt, outdir / "038_float_limit.png"),
    ]
