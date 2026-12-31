"""f037.py -- figures for prereq lesson 037 (real numbers, sequences and completeness).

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


def _supremum(plt, path: Path, claimed: float = 0.9) -> Path:
    """The set (0, 1) on a number line, its upper bounds, and a member that beats a claimed smaller bound."""
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.hlines(0, -0.35, 1.75, color="black", linewidth=1.2)
    ax.hlines(0, 0, 1, color=BLUE, linewidth=7, alpha=0.8)
    for x in (0, 1):
        ax.plot([x], [0], marker="o", markersize=12, markerfacecolor="white", markeredgecolor=BLUE,
                markeredgewidth=2.2, zorder=4)
    ax.text(0.45, 0.2, "the set S = (0, 1)", ha="center", va="bottom", fontsize=12, color=BLUE)
    ax.text(0, -0.2, "0\nnot in S", ha="center", va="top", fontsize=10)
    ax.add_patch(plt.Rectangle((1, -0.1), 0.75, 0.2, facecolor=ORANGE, alpha=0.45, hatch="//", edgecolor=ORANGE))
    ax.text(1.4, 0.2, "upper bounds of S:\nevery U with U ≥ 1", ha="center", va="bottom", fontsize=11)
    ax.annotate("sup S = 1\nleast upper bound,\nnot in S, so no maximum", xy=(1, -0.03), xytext=(1.2, -0.62),
                ha="center", va="top", fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    start = max(claimed, 0.5)
    member = (start + 1) / 2
    ax.plot([claimed], [0], marker="v", markersize=12, color=RED, zorder=5)
    ax.annotate(f"claimed bound U = {claimed:g}", xy=(claimed, 0.04), xytext=(0.52, 0.72), ha="center",
                fontsize=10.5, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
    ax.plot([member], [0], marker="s", markersize=9, color=GREEN, zorder=6)
    ax.annotate(f"member s = {member:g} > U,\nso U is not an upper bound", xy=(member, -0.04), xytext=(0.62, -0.62),
                ha="center", va="top", fontsize=10.5, color=GREEN, arrowprops=dict(arrowstyle="->", color=GREEN))
    ax.set_xlim(-0.35, 1.8)
    ax.set_ylim(-1.25, 1.1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5])
    ax.set_xlabel("position on the real number line", fontsize=11)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title("A supremum is the smallest upper bound; it need not belong to the set", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _epsilon_band(plt, path: Path, eps_list=(0.25, 0.1), n_max: int = 30) -> Path:
    """Terms of a_n = 1/n with the band (-eps, eps) and the threshold N = floor(1/eps) + 1, one panel per eps."""
    fig, axes = plt.subplots(1, len(eps_list), figsize=(5.6 * len(eps_list), 4.3), sharey=True, squeeze=False)
    for ax, eps in zip(axes[0], eps_list):
        N = math.floor(1 / eps) + 1
        ns = list(range(1, n_max + 1))
        inside = [n for n in ns if 1 / n < eps]
        outside = [n for n in ns if not 1 / n < eps]
        ax.axhspan(-eps, eps, facecolor=ORANGE, alpha=0.3, hatch="..", edgecolor=ORANGE)
        ax.axhline(eps, color=ORANGE, linestyle="--", linewidth=1.2)
        ax.axhline(-eps, color=ORANGE, linestyle="--", linewidth=1.2)
        ax.axhline(0, color="black", linewidth=1)
        ax.plot(outside, [1 / n for n in outside], linestyle="none", marker="x", markersize=9, color=RED,
                markeredgewidth=2, label="term outside the band")
        ax.plot(inside, [1 / n for n in inside], linestyle="none", marker="o", markersize=6, color=BLUE,
                label="term inside the band")
        ax.axvline(N - 0.5, color="black", linestyle=":", linewidth=1.6)
        ax.text(N - 0.2, 0.86, f"threshold N = {N}\nevery n ≥ N is inside", fontsize=10.5, va="top")
        ax.text(n_max, eps + 0.02, f"L + ε = {eps:g}", ha="right", va="bottom", fontsize=10)
        ax.text(n_max, -eps - 0.02, f"L − ε = {-eps:g}", ha="right", va="top", fontsize=10)
        ax.set_title(f"challenge ε = {eps:g}  →  reply N = {N}", fontsize=11.5)
        ax.set_xlabel("index n", fontsize=11)
        ax.set_xlim(0, n_max + 1)
        ax.set_ylim(-0.4, 1.08)
    axes[0][0].set_ylabel("term a_n = 1/n   (limit L = 0)", fontsize=11)
    axes[0][0].legend(loc="upper right", fontsize=9.5)
    fig.suptitle("The ε band: a smaller ε gives a narrower band and a later threshold N", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _not_convergent(plt, path: Path, candidates=(0.0, 1.0), eps: float = 1.0, n_max: int = 24) -> Path:
    """b_n = (-1)^n with the open band (L - eps, L + eps) for each candidate limit L: terms keep escaping."""
    fig, axes = plt.subplots(1, len(candidates), figsize=(5.6 * len(candidates), 4.3), sharey=True, squeeze=False)
    ns = list(range(1, n_max + 1))
    for ax, L in zip(axes[0], candidates):
        vals = [(-1) ** n for n in ns]
        inside = [(n, v) for n, v in zip(ns, vals) if abs(v - L) < eps]
        outside = [(n, v) for n, v in zip(ns, vals) if not abs(v - L) < eps]
        ax.axhspan(L - eps, L + eps, facecolor=ORANGE, alpha=0.3, hatch="..", edgecolor=ORANGE)
        ax.axhline(L + eps, color=ORANGE, linestyle="--", linewidth=1.2)
        ax.axhline(L - eps, color=ORANGE, linestyle="--", linewidth=1.2)
        ax.axhline(L, color="black", linewidth=1)
        if outside:
            ax.plot([n for n, _ in outside], [v for _, v in outside], linestyle="none", marker="x", markersize=9,
                    color=RED, markeredgewidth=2, label="|b_n − L| ≥ ε: outside")
        if inside:
            ax.plot([n for n, _ in inside], [v for _, v in inside], linestyle="none", marker="o", markersize=6,
                    color=BLUE, label="|b_n − L| < ε: inside")
        ax.set_title(f"candidate L = {L:g}, ε = {eps:g}: open band ({L - eps:g}, {L + eps:g})", fontsize=11)
        ax.set_xlabel("index n", fontsize=11)
        ax.set_xlim(0, n_max + 1)
        ax.set_ylim(-2.6, 2.9)
        ax.legend(loc="upper right", fontsize=9.5)
        ax.text(0.5, -2.45, "the dashed edges are not part of the band", fontsize=9.5)
    axes[0][0].set_ylabel("term b_n = (−1)^n", fontsize=11)
    fig.suptitle("No threshold works: after every N there is another term outside the band", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _monotone(plt, path: Path, eps: float = 0.1, n_max: int = 30) -> Path:
    """a_n = 1 - 1/n climbing under its supremum 1, with the band (1 - eps, 1] and the first term inside it."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ns = list(range(1, n_max + 1))
    vals = [1 - 1 / n for n in ns]
    N = next(n for n in ns if 1 - 1 / n > 1 - eps)
    ax.axhspan(1 - eps, 1, facecolor=ORANGE, alpha=0.3, hatch="..", edgecolor=ORANGE)
    ax.axhline(1, color="black", linewidth=1.6)
    ax.axhline(1 - eps, color=ORANGE, linestyle="--", linewidth=1.2)
    before = [(n, v) for n, v in zip(ns, vals) if n < N]
    after = [(n, v) for n, v in zip(ns, vals) if n >= N]
    ax.plot([n for n, _ in before], [v for _, v in before], linestyle="none", marker="x", markersize=9, color=RED,
            markeredgewidth=2, label="terms before a_N")
    ax.plot([n for n, _ in after], [v for _, v in after], linestyle="none", marker="o", markersize=6, color=BLUE,
            label="a_N and later terms")
    ax.annotate(f"a_N with N = {N}: the first term above L − ε.\nLater terms cannot be lower (nondecreasing)\n"
                "and cannot pass L (upper bound).", xy=(N, 1 - 1 / N), xytext=(N + 2.5, 0.42), fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.text(n_max + 0.5, 1.01, "L = sup = 1", ha="right", va="bottom", fontsize=10.5)
    ax.text(n_max + 0.5, 1 - eps - 0.015, f"L − ε = {1 - eps:g}", ha="right", va="top", fontsize=10.5)
    ax.set_xlabel("index n", fontsize=11)
    ax.set_ylabel("term a_n = 1 − 1/n", fontsize=11)
    ax.set_xlim(0, n_max + 1)
    ax.set_ylim(-0.05, 1.12)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_title("A nondecreasing sequence under a ceiling is trapped between a_N and its supremum", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _bisection(plt, path: Path, steps: int = 6, n_show: int = 40, window: int = 10000) -> Path:
    """Bolzano-Weierstrass halving for a_n = (-1)^n (1 + 1/n): the terms, and the kept intervals."""
    from fractions import Fraction

    def a(n):
        return (-1) ** n * (1 + Fraction(1, n))

    terms = {n: a(n) for n in range(1, window + 1)}
    left, right = Fraction(-2), Fraction(2)
    intervals = [(left, right)]
    picks = []
    chosen = 0
    for _ in range(steps):
        middle = (left + right) / 2
        in_left = sum(1 for t in terms.values() if left <= t <= middle)
        in_right = sum(1 for t in terms.values() if middle <= t <= right)
        if in_left >= in_right:
            right = middle
        else:
            left = middle
        chosen = min(n for n, t in terms.items() if n > chosen and left <= t <= right)
        intervals.append((left, right))
        picks.append(chosen)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.5, 7.2), gridspec_kw=dict(height_ratios=[1, 1.15]))
    ns = list(range(1, n_show + 1))
    top.plot(ns, [float(a(n)) for n in ns], linestyle="none", marker="o", markersize=5, color=GREY,
             label="every term a_n")
    shown = [n for n in picks if n <= n_show]
    top.plot(shown, [float(a(n)) for n in shown], linestyle="none", marker="s", markersize=10,
             markerfacecolor="none", markeredgecolor=RED, markeredgewidth=2, label="selected terms a_(n_k)")
    top.axhline(-1, color=BLUE, linestyle="--", linewidth=1.2)
    top.axhline(1, color=GREY, linestyle=":", linewidth=1.2)
    top.text(n_show + 0.5, -0.93, "c = −1", ha="right", va="bottom", fontsize=10.5, color=BLUE)
    top.set_xlabel("index n", fontsize=11)
    top.set_ylabel("term a_n", fontsize=11)
    top.set_xlim(0, n_show + 1)
    top.set_ylim(-2.3, 2.3)
    top.legend(loc="upper right", fontsize=9.5, ncol=2)
    top.set_title("The sequence a_n = (−1)^n (1 + 1/n) does not converge, but the selected terms do", fontsize=11.5)
    for k, (lo, hi) in enumerate(intervals):
        y = -k
        bottom.hlines(y, float(lo), float(hi), color=BLUE, linewidth=6, alpha=0.75)
        bottom.plot([float(lo), float(hi)], [y, y], linestyle="none", marker="|", markersize=14, color="black")
        bottom.text(2.12, y, f"I_{k} = [{lo}, {hi}],  length {hi - lo}", va="center", fontsize=10)
    bottom.axvline(-1, color=BLUE, linestyle="--", linewidth=1.2)
    bottom.text(-1, 0.75, "c = −1 lies in every interval", ha="center", fontsize=10.5, color=BLUE)
    bottom.set_xlim(-2.2, 4.6)
    bottom.set_ylim(-len(intervals) + 0.4, 1.3)
    bottom.set_yticks([-k for k in range(len(intervals))])
    bottom.set_yticklabels([f"k = {k}" for k in range(len(intervals))])
    bottom.set_xticks([-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2])
    bottom.set_xlabel("value on the number line (each bar is the closed interval kept at step k)", fontsize=11)
    bottom.set_ylabel("halving step", fontsize=11)
    bottom.set_title("Each step keeps a closed half that still holds terms at infinitely many indices", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _harmonic(plt, path: Path, n_terms: int = 3_000_000) -> Path:
    """Harmonic partial sums: steps shrink but blocks do not; and the float32 running sum stalls."""
    import numpy as np

    k = np.arange(1, n_terms + 1, dtype=np.float64)
    partial64 = np.cumsum(1.0 / k)
    partial32 = np.cumsum((1.0 / k).astype(np.float32), dtype=np.float32)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ns = np.unique(np.round(np.logspace(0, math.log10(n_terms), 400)).astype(int))
    left.plot(ns, partial64[ns - 1], color=BLUE, linewidth=2, label="64-bit floats: keeps growing")
    left.plot(ns, partial32[ns - 1], color=RED, linewidth=2, linestyle="--", label="32-bit floats: stalls")
    left.axvline(2**21, color="black", linestyle=":", linewidth=1.3)
    left.text(2**21 * 0.8, 3.0, "n = 2^21", rotation=90, va="bottom", ha="right", fontsize=10)
    left.set_xscale("log")
    left.set_xlabel("index n (logarithmic axis)", fontsize=11)
    left.set_ylabel("partial sum H_n = 1 + 1/2 + … + 1/n", fontsize=11)
    left.legend(loc="upper left", fontsize=10)
    left.set_title("The real sequence has no ceiling;\nthe 32-bit computed sequence becomes constant", fontsize=11)
    m = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    step = 1.0 / (m + 1)
    block = partial64[2 * m - 1] - partial64[m - 1]
    right.plot(m, step, marker="o", color=BLUE, linewidth=1.5, label="one step: H_(n+1) − H_n = 1/(n+1)")
    right.plot(m, block, marker="s", color=RED, linewidth=1.5, linestyle="--", label="one block: H_(2n) − H_n")
    right.axhline(0.5, color="black", linestyle=":", linewidth=1.3)
    right.text(1.1, 0.515, "1/2", fontsize=10, va="bottom")
    right.set_xscale("log")
    right.set_xlabel("index n (logarithmic axis)", fontsize=11)
    right.set_ylabel("difference of two partial sums", fontsize=11)
    right.set_ylim(0, 0.85)
    right.legend(loc="center right", fontsize=9.5)
    right.set_title("Steps shrink to 0, but blocks stay at or above 1/2:\nsmall steps are not the Cauchy property", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _rates(plt, path: Path, powers=(1, 2, 3, 4, 5, 6)) -> Path:
    """Smallest threshold N against the tolerance eps for four sequences that all converge to 0."""
    eps = [10.0 ** -p for p in powers]
    series = [
        ("a_n = 1/√n   (N ≈ 1/ε²)", [math.floor(10 ** (2 * p)) + 1 for p in powers], RED, "s", "--"),
        ("a_n = 1/n    (N ≈ 1/ε)", [10 ** p + 1 for p in powers], BLUE, "o", "-"),
        ("a_n = 1/n²   (N ≈ 1/√ε)", [math.isqrt(10 ** p) + 1 for p in powers], GREEN, "^", "-."),
        ("a_n = 2^(−n)  (N ≈ log₂(1/ε))", [math.floor(p * math.log2(10)) + 1 for p in powers], "black", "D", ":"),
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, values, colour, marker, style in series:
        ax.plot(eps, values, marker=marker, color=colour, linestyle=style, linewidth=1.8, markersize=7, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("tolerance ε (logarithmic axis; smaller to the right)", fontsize=11)
    ax.set_ylabel("smallest threshold N (logarithmic axis)", fontsize=11)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, which="major", alpha=0.3)
    ax.set_title("All four sequences converge to 0; the cost of one more digit differs enormously", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 037 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _supremum(plt, outdir / "037_supremum.png"),
        _epsilon_band(plt, outdir / "037_epsilon_band.png"),
        _not_convergent(plt, outdir / "037_not_convergent.png"),
        _monotone(plt, outdir / "037_monotone.png"),
        _bisection(plt, outdir / "037_bisection.png"),
        _harmonic(plt, outdir / "037_harmonic.png"),
        _rates(plt, outdir / "037_rates.png"),
    ]
