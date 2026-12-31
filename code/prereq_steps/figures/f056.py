"""f056.py -- figures for prereq lesson 056 (Bernoulli, binomial, geometric, Poisson and hypergeometric laws).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a marker shape, a line style or a text label.
All random draws use numpy.random.default_rng with a fixed seed.
"""
from __future__ import annotations

from itertools import product
from math import comb, exp, factorial
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"


def binomial_pmf(n: int, p: float) -> list[float]:
    return [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def poisson_pmf(lam: float, upto: int) -> list[float]:
    return [exp(-lam) * lam**k / factorial(k) for k in range(upto + 1)]


def hypergeometric_pmf(N: int, K: int, n: int) -> list[float]:
    return [comb(K, k) * comb(N - K, n - k) / comb(N, n) for k in range(n + 1)]


def _bernoulli(plt, path: Path, p: float = 0.4) -> Path:
    """Left: the two bars of one Bernoulli table with its mean. Right: the variance p(1-p) for every p."""
    import numpy as np
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax.bar([0, 1], [1 - p, p], width=0.45, color=[GREY, BLUE], edgecolor="black", hatch="//")
    ax.text(0, 1 - p + 0.02, f"P(X=0) = 1 - p = {1 - p:.2f}", ha="center", fontsize=10)
    ax.text(1, p + 0.02, f"P(X=1) = p = {p:.2f}", ha="center", fontsize=10)
    ax.axvline(p, color=RED, linestyle="--", linewidth=2)
    ax.text(p + 0.03, 0.93, f"mean = p = {p:.2f}", color=RED, fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("value of X (0 = failure, 1 = success)")
    ax.set_ylabel("probability")
    ax.set_title("One Bernoulli variable: two bars that add to 1", fontsize=11)
    ps = np.linspace(0, 1, 201)
    bx.plot(ps, ps * (1 - ps), color=BLUE, linewidth=2.5)
    bx.plot([p], [p * (1 - p)], "o", color=RED, markersize=10)
    bx.annotate(f"p = {p:.2f}: variance {p * (1 - p):.2f}", xy=(p, p * (1 - p)), xytext=(p - 0.02, 0.07),
                ha="center", fontsize=10, arrowprops=dict(arrowstyle="->", color="black"))
    bx.plot([0.5], [0.25], "s", color="black", markersize=8)
    bx.text(0.5, 0.262, "largest: 1/4 at p = 1/2", ha="center", fontsize=10)
    bx.set_xlabel("success probability p")
    bx.set_ylabel("variance p(1 - p)")
    bx.set_ylim(0, 0.3)
    bx.set_title("Variance is 0 at p = 0 and p = 1, largest at p = 1/2", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _binomial_sequences(plt, path: Path, n: int = 4, p: float = 1 / 3) -> Path:
    """Left: every 0/1 sequence of length n grouped by its number of ones. Right: the resulting bars."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 5), gridspec_kw=dict(width_ratios=[1.5, 1]))
    groups: dict[int, list[tuple[int, ...]]] = {k: [] for k in range(n + 1)}
    for seq in product([0, 1], repeat=n):
        groups[sum(seq)].append(seq)
    tallest = max(len(g) for g in groups.values())
    for k, seqs in groups.items():
        x0 = k * (n + 1.2)
        for row, seq in enumerate(seqs):
            for j, bit in enumerate(seq):
                ax.add_patch(plt.Rectangle((x0 + j, row), 0.92, 0.8, facecolor=BLUE if bit else "white",
                                           edgecolor="black", hatch="//" if bit else None))
                ax.text(x0 + j + 0.46, row + 0.4, "S" if bit else "F", ha="center", va="center", fontsize=8,
                        color="white" if bit else "black", fontweight="bold")
        ax.text(x0 + n / 2, -0.5, f"k = {k}\n{len(seqs)} sequence{'s' if len(seqs) != 1 else ''}", ha="center",
                va="top", fontsize=10)
    ax.set_xlim(-0.4, (n + 1) * (n + 1.2))
    ax.set_ylim(-2.2, tallest + 0.4)
    ax.axis("off")
    ax.set_title(f"All {2**n} success/failure sequences of {n} trials, grouped by the number of successes k\n"
                 "(S, hatched = success; F = failure)", fontsize=11)
    masses = binomial_pmf(n, p)
    bx.bar(range(n + 1), masses, color=BLUE, edgecolor="black", hatch="//", width=0.6)
    for k, m in enumerate(masses):
        bx.text(k, m + 0.008, f"{comb(n, k)} x {p**k * (1 - p)**(n - k):.4f}\n= {m:.4f}", ha="center", fontsize=8.5)
    bx.axvline(n * p, color=RED, linestyle="--", linewidth=2)
    bx.text(n * p + 0.06, max(masses) * 1.2, f"mean np = {n * p:.3f}", color=RED, fontsize=10)
    bx.set_ylim(0, max(masses) * 1.3)
    bx.set_xlabel("number of successes k")
    bx.set_ylabel("P(S = k)")
    bx.set_title(f"P(S = k) = (count of sequences) x (probability of one)\nBinomial({n}, {p:.3f})", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _binomial_bars(plt, path: Path, n: int = 20, ps=(0.1, 0.5, 0.8), draws: int = 20000, seed: int = 1) -> Path:
    """Exact binomial bars for several p with the simulated frequencies marked on top."""
    import numpy as np
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, len(ps), figsize=(4 * len(ps), 4.3), sharey=True)
    for ax, p in zip(np.atleast_1d(axes), ps):
        masses = binomial_pmf(n, p)
        counts = np.bincount(rng.binomial(n, p, size=draws), minlength=n + 1) / draws
        ax.bar(range(n + 1), masses, color=BLUE, edgecolor="black", width=0.7, label="exact formula")
        ax.plot(range(n + 1), counts, "D", color=ORANGE, markersize=5, markeredgecolor="black", label="simulated share")
        mean, sd = n * p, (n * p * (1 - p)) ** 0.5
        ax.axvline(mean, color=RED, linestyle="--")
        ax.hlines(-0.012, mean - sd, mean + sd, color=RED, linewidth=4, clip_on=False)
        ax.set_title(f"p = {p}: mean {mean:.1f}, std {sd:.2f}", fontsize=10)
        ax.set_xlabel("number of successes k")
        ax.set_xticks(range(0, n + 1, 4))
    np.atleast_1d(axes)[0].set_ylabel("P(S = k)")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Binomial({n}, p): dashed line = mean np, thick bar under the axis = one standard deviation each side",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _accuracy_spread(plt, path: Path, p: float = 0.9, sizes=(100, 1000, 10000), draws: int = 20000, seed: int = 2) -> Path:
    """Measured accuracy of a model with true accuracy p on test sets of several sizes."""
    import numpy as np
    rng = np.random.default_rng(seed)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    markers = ["o", "s", "D", "^"]
    colours = [GREY, BLUE, ORANGE, GREEN]
    for i, n in enumerate(sizes):
        acc = rng.binomial(n, p, size=draws) / n
        jitter = rng.uniform(-0.28, 0.28, 150)
        ax.scatter(acc[:150], i + jitter, s=14, marker=markers[i % 4], color=colours[i % 4], alpha=0.6)
        se = (p * (1 - p) / n) ** 0.5
        ax.hlines(i + 0.4, p - 2 * se, p + 2 * se, color="black", linewidth=3)
        ax.text(p - 0.115, i + 0.36, f"std error {se:.4f}", va="center", ha="left", fontsize=10)
    ax.axvline(p, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(sizes)))
    ax.set_yticklabels([f"n = {n}" for n in sizes])
    ax.set_ylim(-0.6, len(sizes) - 0.2)
    ax.set_xlim(p - 0.12, p + 0.105)
    ax.set_xlabel("measured accuracy = (number correct) / n   (150 simulated test sets per row)")
    ax.set_ylabel("test-set size")
    ax.set_title(f"Same model (true accuracy {p}), different test sets\nblack bar = two standard errors each side", fontsize=10)
    ns = np.array([30, 100, 300, 1000, 3000, 10000, 30000])
    bx.plot(ns, np.sqrt(p * (1 - p) / ns), color="black", linestyle="--", label="sqrt(p(1-p)/n)")
    measured = [np.std(rng.binomial(n, p, size=draws) / n) for n in ns]
    bx.plot(ns, measured, "o", color=BLUE, markersize=8, label="measured over 20000 test sets")
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlabel("test-set size n")
    bx.set_ylabel("standard deviation of the measured accuracy")
    bx.set_title("The standard error falls like 1/sqrt(n):\n100 times the items for one more digit", fontsize=10)
    bx.grid(True, which="both", alpha=0.3)
    bx.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _geometric(plt, path: Path, p: float = 0.25, upto: int = 16) -> Path:
    """Left: the masses p q^(t-1) with the mean. Right: the tail q^s on a logarithmic axis."""
    q = 1 - p
    ts = list(range(1, upto + 1))
    masses = [p * q ** (t - 1) for t in ts]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax.bar(ts, masses, color=BLUE, edgecolor="black", width=0.7)
    for t in ts[:3]:
        ax.text(t, masses[t - 1] + 0.005, f"{masses[t - 1]:.3f}", ha="center", fontsize=8.5)
    ax.axvline(1 / p, color=RED, linestyle="--", linewidth=2)
    ax.text(1 / p + 0.2, masses[0] * 0.9, f"mean 1/p = {1 / p:.0f}", color=RED, fontsize=10)
    ax.annotate(f"each bar is q = {q:.2f} times the bar before it", xy=(3, masses[2]), xytext=(6, masses[0] * 0.65),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlabel("trial t on which the first success happens")
    ax.set_ylabel("P(T = t) = p q^(t-1)")
    ax.set_xticks(ts[::2])
    ax.set_title(f"Geometric({p}): the most likely wait is 1, the mean wait is {1 / p:.0f}", fontsize=11)
    ss = list(range(0, upto + 1))
    bx.plot(ss, [q**s for s in ss], "o-", color=BLUE, markersize=6)
    bx.set_yscale("log")
    for s0 in (0, 3):
        bx.annotate("", xy=(s0 + 4, q ** (s0 + 4)), xytext=(s0, q**s0),
                    arrowprops=dict(arrowstyle="->", color=RED, linewidth=2, linestyle="--"))
        bx.text(s0 + 2.3, q ** (s0 + 1.2), f"4 more trials:\ntimes q^4 = {q**4:.3f}", color=RED, fontsize=9)
    bx.set_xlabel("number of trials s already failed")
    bx.set_ylabel("P(T > s) = q^s   (log scale)")
    bx.set_title("Memoryless: the same drop for the next 4 trials,\nwherever you start (a straight line on a log axis)", fontsize=10)
    bx.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _poisson(plt, path: Path, lams=(0.5, 2.0, 6.0), upto: int = 14) -> Path:
    """Poisson bars for several rates, each with its mean marked."""
    import numpy as np
    fig, axes = plt.subplots(1, len(lams), figsize=(4 * len(lams), 4.2), sharey=True)
    for ax, lam in zip(np.atleast_1d(axes), lams):
        masses = poisson_pmf(lam, upto)
        ax.bar(range(upto + 1), masses, color=GREEN, edgecolor="black", width=0.7, hatch="..")
        ax.axvline(lam, color=RED, linestyle="--", linewidth=2)
        ax.hlines(-0.015, lam - lam**0.5, lam + lam**0.5, color=RED, linewidth=4, clip_on=False)
        ax.set_title(f"lambda = {lam}: mean {lam}, variance {lam}\nP(K=0) = exp(-{lam}) = {masses[0]:.3f}", fontsize=10)
        ax.set_xlabel("count k")
        ax.set_xticks(range(0, upto + 1, 2))
    np.atleast_1d(axes)[0].set_ylabel("P(K = k) = exp(-lambda) lambda^k / k!")
    fig.suptitle("Poisson(lambda): dashed line = mean, thick bar under the axis = one standard deviation sqrt(lambda) each side",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _poisson_limit(plt, path: Path, lam: float = 2.0, ns=(5, 20, 100), upto: int = 8) -> Path:
    """Left: Binomial(n, lam/n) bars beside the Poisson(lam) masses. Right: the largest gap against n."""
    import numpy as np
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.5))
    width = 0.8 / len(ns)
    hatches = ["//", "..", "xx", "\\\\"]
    colours = [ORANGE, BLUE, PURPLE, GREY]
    ks = np.arange(upto + 1)
    for i, n in enumerate(ns):
        masses = (binomial_pmf(n, lam / n) + [0.0] * (upto + 1))[: upto + 1]
        ax.bar(ks + (i - (len(ns) - 1) / 2) * width, masses, width=width, color=colours[i % 4], edgecolor="black",
               hatch=hatches[i % 4], label=f"Binomial({n}, {lam:g}/{n})")
    ax.plot(ks, poisson_pmf(lam, upto), "D", color="black", markersize=8, label=f"Poisson({lam:g})", zorder=4)
    ax.set_xlabel("count k")
    ax.set_ylabel("probability of the count k")
    ax.set_xticks(ks)
    ax.set_title(f"More trials, smaller p, same mean np = {lam:g}:\nthe bars move onto the black diamonds", fontsize=10)
    ax.legend(fontsize=9)
    grid = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    gaps = []
    for n in grid:
        if n < lam:
            continue
        b = binomial_pmf(n, lam / n) if n <= 1000 else None
        top = 60
        pois = poisson_pmf(lam, top)
        if b is None:
            b, term = [], (1 - lam / n) ** n
            for k in range(top + 1):
                b.append(term)
                term = term * (n - k) / (k + 1) * (lam / n) / (1 - lam / n)
        b = (b + [0.0] * (top + 1))[: top + 1]
        gaps.append(0.5 * sum(abs(x - y) for x, y in zip(b, pois)))
    bx.plot(grid[: len(gaps)], gaps, "o", color=BLUE, markersize=8, label="total variation distance (measured exactly)")
    bx.plot(grid, [lam**2 / n for n in grid], color="black", linestyle="--", label="bound lambda^2 / n")
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlabel("number of trials n")
    bx.set_ylabel("half the sum over k of |binomial - Poisson|")
    bx.set_title("The gap shrinks in proportion to 1/n\n(ten times the trials, one tenth of the gap)", fontsize=10)
    bx.grid(True, which="both", alpha=0.3)
    bx.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _hypergeometric(plt, path: Path, N: int = 10, K: int = 4, n: int = 3) -> Path:
    """Left: hypergeometric bars beside binomial bars with the same n and p. Right: the variance factor."""
    import numpy as np
    p = K / N
    hyper = hypergeometric_pmf(N, K, n)
    binom = binomial_pmf(n, p)
    ks = np.arange(n + 1)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax.bar(ks - 0.2, hyper, width=0.38, color=BLUE, edgecolor="black", hatch="//",
           label=f"without replacement: Hypergeometric(N={N}, K={K}, n={n})")
    ax.bar(ks + 0.2, binom, width=0.38, color=ORANGE, edgecolor="black", hatch="..",
           label=f"with replacement: Binomial({n}, {p:g})")
    for k in ks:
        ax.text(k - 0.2, hyper[k] + 0.008, f"{hyper[k]:.3f}", ha="center", fontsize=8.5)
        ax.text(k + 0.2, binom[k] + 0.008, f"{binom[k]:.3f}", ha="center", fontsize=8.5)
    var_h = n * p * (1 - p) * (N - n) / (N - 1) if N > 1 else 0.0
    ax.set_ylim(0, max(max(hyper), max(binom)) * 1.38)
    ax.set_xticks(ks)
    ax.set_xlabel("number of marked items in the sample k")
    ax.set_ylabel("probability")
    ax.set_title(f"Same mean np = {n * p:g}; variance {var_h:.3f} without replacement, {n * p * (1 - p):.3f} with",
                 fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right")
    sizes = np.arange(1, N + 1)
    bx.plot(sizes, (N - sizes) / (N - 1), "o-", color=BLUE, markersize=7)
    bx.plot([n], [(N - n) / (N - 1)], "s", color=RED, markersize=11)
    bx.annotate(f"n = {n}: factor {(N - n) / (N - 1):.3f}", xy=(n, (N - n) / (N - 1)), xytext=(n + 1.2, (N - n) / (N - 1) + 0.12),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="black"))
    bx.set_xlabel(f"sample size n out of a population of N = {N}")
    bx.set_ylabel("variance factor (N - n)/(N - 1)")
    bx.set_ylim(-0.05, 1.3)
    bx.set_title("Finite-population correction: 1 for one draw,\n0 when the whole population is sampled", fontsize=10)
    bx.grid(True, alpha=0.3)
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
        _bernoulli(plt, outdir / "056_bernoulli.png"),
        _binomial_sequences(plt, outdir / "056_binomial_sequences.png"),
        _binomial_bars(plt, outdir / "056_binomial_bars.png"),
        _accuracy_spread(plt, outdir / "056_accuracy_spread.png"),
        _geometric(plt, outdir / "056_geometric.png"),
        _poisson(plt, outdir / "056_poisson.png"),
        _poisson_limit(plt, outdir / "056_poisson_limit.png"),
        _hypergeometric(plt, outdir / "056_hypergeometric.png"),
    ]
