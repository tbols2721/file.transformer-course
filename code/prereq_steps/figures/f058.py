"""f058.py -- figures for prereq lesson 058 (concentration and laws of large numbers).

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
SKY = "#56B4E9"
GREY = "#777777"


def _binomial_pmf(n: int, p: float):
    import numpy as np
    k = np.arange(n + 1)
    logs = np.array([math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) for j in k])
    if 0 < p < 1:
        logs = logs + k * math.log(p) + (n - k) * math.log(1 - p)
    return k, np.exp(logs)


def _exact_tail(n: int, p: float, eps: float) -> float:
    k, pmf = _binomial_pmf(n, p)
    return float(pmf[abs(k / n - p) >= eps - 1e-12].sum())


def _sampling_distribution(plt, path: Path, p: float = 0.3, sizes=(1, 4, 16, 64)) -> Path:
    """The law of the average of n Bernoulli(p) observations, for several n."""
    fig, axes = plt.subplots(1, len(sizes), figsize=(12, 4.2), sharey=False)
    sigma = math.sqrt(p * (1 - p))
    for ax, n in zip(axes, sizes):
        k, pmf = _binomial_pmf(n, p)
        ax.bar(k / n, pmf, width=0.8 / n, color=BLUE, edgecolor="black", linewidth=0.5)
        ax.axvline(p, color=RED, linestyle="--", linewidth=1.6)
        sd = sigma / math.sqrt(n)
        top = pmf.max()
        ax.annotate("", xy=(p - sd, top * 1.12), xytext=(p + sd, top * 1.12),
                    arrowprops=dict(arrowstyle="<->", color="black"))
        ax.text(0.98, 0.97, f"n = {n}\nsd = {sd:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=11,
                bbox=dict(facecolor="white", edgecolor=GREY, pad=3))
        ax.set_ylim(0, top * 1.6)
        ax.set_xlim(-0.2, 1.08)
        ax.set_xlabel("value of the average")
    axes[0].set_ylabel("probability")
    fig.suptitle(f"The average of n observations is a random variable: its law narrows around {p:g} (dashed) as n grows.\n"
                 "The arrow spans one standard deviation each side: σ/√n.", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _markov(plt, path: Path, values=(0, 1, 2, 10), probs=(0.25, 0.30, 0.35, 0.10), a: float = 10.0) -> Path:
    """Left: z lies on or above the step a*1{z>=a}. Right: exact tail and the bound E[Z]/a against a."""
    import numpy as np
    mean = sum(z * q for z, q in zip(values, probs))
    top = max(values) * 1.25
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    z = np.linspace(0, top, 400)
    left.plot(z, z, color=BLUE, linewidth=2.2, label="the value z itself")
    left.plot([0, a, a, top], [0, 0, a, a], color=RED, linestyle="--", linewidth=2.2,
              label=f"a × indicator(z ≥ a), with a = {a:g}")
    left.fill_between(z, np.where(z >= a, a, 0.0), z, color=SKY, alpha=0.35, hatch="..", edgecolor=GREY,
                      label="the gap: z is never below the step")
    for v, q in zip(values, probs):
        left.plot([v], [v], marker="o", markersize=6 + 40 * q, color=ORANGE, markeredgecolor="black", linestyle="none")
        left.annotate(f"P = {q:g}", (v, v), textcoords="offset points", xytext=(14, -16), ha="left", fontsize=10,
                      bbox=dict(facecolor="white", edgecolor="none", pad=1))
    left.set_xlabel("possible value z (nonnegative)")
    left.set_ylabel("height")
    left.set_title("Why Markov holds: compare two functions of z,\nthen take the expectation of both", fontsize=12)
    left.legend(loc="upper left", fontsize=10)
    left.set_xlim(-0.3, top)
    left.set_ylim(-1.7, top * 1.25)

    grid = np.linspace(0.25, top * 1.6, 500)
    exact = [sum(q for v, q in zip(values, probs) if v >= g) for g in grid]
    right.step(grid, exact, where="post", color=BLUE, linewidth=2.2, label="exact P(Z ≥ a) for this law")
    right.plot(grid, np.minimum(1.0, mean / grid), color=RED, linestyle="--", linewidth=2.2,
               label=f"Markov bound min(1, E[Z]/a), E[Z] = {mean:g}")
    right.set_xlabel("threshold a")
    right.set_ylabel("probability")
    right.set_title("The bound sits on or above the exact tail at every threshold", fontsize=12)
    right.legend(loc="upper right", fontsize=10)
    right.set_ylim(-0.03, 1.1)
    right.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _chebyshev(plt, path: Path, eps: float = 2.0) -> Path:
    """A fair die: the far faces, and the parabola ((x-mu)/eps)^2 that sits above their indicator."""
    import numpy as np
    faces = np.arange(1, 7)
    mu, var = 3.5, 35 / 12
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    far = np.abs(faces - mu) >= eps
    left.bar(faces[~far], [1 / 6] * int((~far).sum()), color=BLUE, edgecolor="black", label="faces within ε of the mean")
    left.bar(faces[far], [1 / 6] * int(far.sum()), color=ORANGE, edgecolor="black", hatch="//",
             label=f"faces at distance ≥ ε = {eps:g}: probability {far.sum()}/6")
    left.axvline(mu, color=RED, linestyle="--", linewidth=1.8)
    left.text(mu + 0.08, 0.222, "mean 3.5", color=RED, ha="left", fontsize=11)
    left.annotate("", xy=(mu - eps, 0.19), xytext=(mu + eps, 0.19), arrowprops=dict(arrowstyle="<->", color="black"))
    left.text(mu, 0.193, f"ε = {eps:g} each side", ha="center", va="bottom", fontsize=10)
    left.set_ylim(0, 0.3)
    left.set_xlabel("face x")
    left.set_ylabel("probability")
    left.set_title("The event |X − μ| ≥ ε for one roll of a fair die", fontsize=12)
    left.legend(loc="upper center", fontsize=10)

    x = np.linspace(0.5, 6.5, 400)
    right.plot(x, ((x - mu) / eps) ** 2, color=RED, linestyle="--", linewidth=2.2, label="(x − μ)² / ε²")
    right.step(x, (np.abs(x - mu) >= eps).astype(float), where="mid", color=BLUE, linewidth=2.2,
               label="indicator of |x − μ| ≥ ε (1 on the event, 0 off it)")
    right.plot(faces, ((faces - mu) / eps) ** 2, "o", color=ORANGE, markeredgecolor="black", markersize=8,
               label="the parabola at the six faces")
    right.set_xlabel("face x")
    right.set_ylabel("height")
    right.set_ylim(-0.1, max(2.6, ((6.5 - mu) / eps) ** 2 * 1.05))
    right.set_title(f"The parabola is never below the indicator, so\nP(|X − μ| ≥ ε) ≤ E[(X − μ)²]/ε² = {var / eps ** 2:.3f}"
                    f"   (exact: {far.sum() / 6:.3f})", fontsize=12)
    right.legend(loc="upper center", fontsize=10)
    right.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _bounds_vs_truth(plt, path: Path, eps: float = 0.1, p: float = 0.5, seed: int = 58, repeats: int = 20_000,
                     sizes=(10, 20, 50, 100, 200, 500, 1000)) -> Path:
    """Markov, Chebyshev and Hoeffding bounds against the exact and the simulated tail, on one plot."""
    import numpy as np
    rng = np.random.default_rng(seed)
    exact, simulated, markov, chebyshev, hoeffding = [], [], [], [], []
    for n in sizes:
        k, pmf = _binomial_pmf(n, p)
        exact.append(_exact_tail(n, p, eps))
        markov.append(min(1.0, float((pmf * np.abs(k / n - p)).sum()) / eps))
        chebyshev.append(min(1.0, p * (1 - p) / (n * eps ** 2)))
        hoeffding.append(min(1.0, 2 * math.exp(-2 * n * eps ** 2)))
        counts = rng.binomial(n, p, size=repeats)
        simulated.append(float(np.mean(np.abs(counts / n - p) >= eps - 1e-12)))
    fig, ax = plt.subplots(figsize=(10.5, 6))
    floor = 1e-11
    ax.plot(sizes, markov, color=PURPLE, linestyle=":", marker="^", linewidth=2.2, markersize=8, label="Markov bound: E|average − μ| / ε")
    ax.plot(sizes, chebyshev, color=ORANGE, linestyle="--", marker="s", linewidth=2.2, markersize=8, label="Chebyshev bound: σ² / (n ε²)")
    ax.plot(sizes, hoeffding, color=RED, linestyle="-.", marker="D", linewidth=2.2, markersize=8, label="Hoeffding bound: 2 exp(−2 n ε²)")
    ax.plot(sizes, np.maximum(exact, floor), color=BLUE, linestyle="-", marker="o", linewidth=2.6, markersize=8, label="exact tail (binomial sum)")
    shown = [(n, s) for n, s in zip(sizes, simulated) if s > 0]
    ax.plot([n for n, _ in shown], [s for _, s in shown], linestyle="none", marker="x", color="black", markersize=11,
            markeredgewidth=2, label=f"simulated share of {repeats:,} records (shown where above zero)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(floor, 3)
    ax.set_xlabel("number of observations n (log scale)")
    ax.set_ylabel(f"probability of an error of at least {eps:g} (log scale)")
    ax.set_title(f"Three upper bounds and the truth for the average of n fair-coin flips (p = {p:g})\n"
                 "Every bound is on or above the exact tail; none of them equals it.", fontsize=12)
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _running_means_fan(plt, path: Path, p: float = 0.3, seeds: int = 200, length: int = 10_000, seed: int = 58,
                       eps: float = 0.05) -> Path:
    """Running averages of many seeds: a fan that narrows like sigma/sqrt(n)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    flips = rng.random((seeds, length)) < p
    n = np.arange(1, length + 1)
    running = np.cumsum(flips, axis=1) / n
    sigma = math.sqrt(p * (1 - p))
    fig, ax = plt.subplots(figsize=(11, 6))
    for row in running[1:]:
        ax.plot(n, row, color=GREY, linewidth=0.5, alpha=0.35)
    ax.plot(n, running[0], color=BLUE, linewidth=2.0, label="one seed, drawn thick: it wobbles, and does not improve at every step")
    ax.plot(n, np.minimum(1, p + 2 * sigma / np.sqrt(n)), color=RED, linestyle="--", linewidth=2.0, label="p ± 2σ/√n")
    ax.plot(n, np.maximum(0, p - 2 * sigma / np.sqrt(n)), color=RED, linestyle="--", linewidth=2.0)
    ax.axhline(p, color="black", linewidth=1.2)
    ax.axhline(p + eps, color=GREEN, linestyle=":", linewidth=1.8, label=f"fixed band p ± {eps:g}")
    ax.axhline(p - eps, color=GREEN, linestyle=":", linewidth=1.8)
    ax.plot([], [], color=GREY, linewidth=0.8, label=f"the other {seeds - 1} seeds (thin grey)")
    ax.set_xscale("log")
    ax.set_xlabel("number of observations n so far (log scale)")
    ax.set_ylabel("running average of the first n observations")
    ax.set_ylim(max(-0.02, p - 0.45), min(1.02, p + 0.45))
    ax.set_title(f"Running averages of {seeds} independent seeds, each observation 1 with probability {p:g}\n"
                 "The fan narrows around the mean; the dashed curves show the rate.", fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _sqrt_law_loglog(plt, path: Path, p: float = 0.3, seed: int = 58, repeats: int = 5000,
                     sizes=(10, 100, 1000, 10_000, 100_000, 1_000_000)) -> Path:
    """Root-mean-square error of the average against n on log-log axes, with the fitted slope."""
    import numpy as np
    rng = np.random.default_rng(seed)
    sigma = math.sqrt(p * (1 - p))
    rms = []
    for n in sizes:
        averages = rng.binomial(n, p, size=repeats) / n
        rms.append(math.sqrt(float(np.mean((averages - p) ** 2))))
    slope, intercept = np.polyfit(np.log10(sizes), np.log10(rms), 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    grid = np.array([sizes[0], sizes[-1]], dtype=float)
    ax.plot(grid, sigma / np.sqrt(grid), color=RED, linestyle="--", linewidth=2.2, label="theory: σ/√n (slope exactly −1/2)")
    ax.plot(sizes, rms, linestyle="none", marker="o", color=BLUE, markeredgecolor="black", markersize=10,
            label=f"measured root-mean-square error over {repeats:,} seeds")
    ax.plot(grid, 10 ** intercept * grid ** slope, color=BLUE, linewidth=1.2, label=f"line fitted to the points: slope {slope:.4f}")
    x0, x1 = 1000.0, 100_000.0
    y0 = sigma / math.sqrt(x0) * 2.2
    y1 = y0 / 10
    ax.plot([x0, x1, x1], [y0, y0, y1], color="black", linewidth=1.4)
    ax.text(math.sqrt(x0 * x1), y0 * 1.12, "n × 100  (two decades right)", ha="center", va="bottom", fontsize=10)
    ax.text(x1 * 1.15, math.sqrt(y0 * y1), "error ÷ 10\n(one decade down)", ha="left", va="center", fontsize=10)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of observations n (log scale)")
    ax.set_ylabel("typical size of the error of the average (log scale)")
    ax.set_title("The square-root law: on log–log axes the error falls on a straight line of slope −1/2", fontsize=12)
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _copies(plt, path: Path, seeds: int = 30, length: int = 1000, seed: int = 58) -> Path:
    """Independent flips against n copies of one flip: only the first averages down."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n = np.arange(1, length + 1)
    independent = np.cumsum(rng.random((seeds, length)) < 0.5, axis=1) / n
    one = (rng.random(seeds) < 0.5).astype(float)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for row in independent:
        left.plot(n, row, color=BLUE, linewidth=0.7, alpha=0.6)
    left.axhline(0.5, color="black", linewidth=1.2)
    left.set_title(f"{seeds} records of independent flips:\nthe running averages close in on 1/2", fontsize=12)
    for i, value in enumerate(one):
        right.plot(n, np.full(length, value) + (i - seeds / 2) * 0.0015, color=ORANGE, linewidth=0.9,
                   linestyle="-" if value else "--")
    right.axhline(0.5, color="black", linewidth=1.2)
    right.text(30, 0.9, f"{int(one.sum())} records stay at 1 (solid)", fontsize=11)
    right.text(30, 0.1, f"{int(seeds - one.sum())} records stay at 0 (dashed)", fontsize=11, va="top")
    right.text(30, 0.53, "mean 1/2: no record gets near it", fontsize=11)
    right.set_title(f"{seeds} records where every observation is a copy of the first flip:\nthe running average never moves",
                    fontsize=12)
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xlabel("number of observations n so far (log scale)")
        ax.grid(alpha=0.3, which="both")
        ax.set_ylim(-0.05, 1.05)
    left.set_ylabel("running average")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _variance_bound(plt, path: Path, a: float = 2.0, b: float = 5.0) -> Path:
    """Variance of a two-point law on {a, b} against the weight on b: the largest value is (b-a)^2/4."""
    import numpy as np
    w = np.linspace(0, 1, 201)
    var = w * (1 - w) * (b - a) ** 2
    bound = (b - a) ** 2 / 4
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(w, var, color=BLUE, linewidth=2.5, label=f"variance when all weight is on the ends {a:g} and {b:g}")
    ax.axhline(bound, color=RED, linestyle="--", linewidth=2, label=f"bound (b − a)²/4 = {bound:g}")
    others = [("equal on 2, 3, 4, 5", 0.5, 1.25, "s"), ("half at 3, half at 4", 0.5, 0.25, "D"), ("all at 3", 1 / 3, 0.0, "^")]
    if (a, b) == (2.0, 5.0):
        for name, x, v, marker in others:
            ax.plot([x], [v], marker=marker, color=ORANGE, markeredgecolor="black", markersize=10, linestyle="none")
            ax.annotate(f"{name}: variance {v:g}", (x, v), textcoords="offset points", xytext=(12, 4), fontsize=10)
    ax.plot([0.5], [bound], marker="o", color=BLUE, markeredgecolor="black", markersize=10)
    ax.annotate("the bound is reached only here:\nhalf the weight on each end", (0.5, bound), textcoords="offset points",
                xytext=(60, -45), fontsize=11, arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("horizontal position: (mean − a)/(b − a), where the mean sits between the two ends")
    ax.set_ylabel("variance")
    ax.set_ylim(-0.15, bound * 1.4)
    ax.set_title(f"Every law on the interval from {a:g} to {b:g} has variance at most (b − a)²/4", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _hoeffding_lemma(plt, path: Path, xs=(0.0, 1.0, 3.0), ps=(1 / 2, 1 / 3, 1 / 6)) -> Path:
    """psi(t) = ln E[exp(tZ)] under its parabola, its curvature under the flat bound, and the tilted weights."""
    import numpy as np
    xs = np.array(xs, dtype=float)
    ps = np.array(ps, dtype=float)
    zs = xs - float(xs @ ps)
    width = float(xs.max() - xs.min())
    t = np.linspace(-3, 3, 301)
    weights = ps * np.exp(np.outer(t, zs))
    M = weights.sum(axis=1)
    q = weights / M[:, None]
    m1 = q @ zs
    curvature = q @ zs ** 2 - m1 ** 2
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    ax = axes[0]
    ax.plot(t, np.log(M), color=BLUE, linewidth=2.5, label="ψ(t) = ln E[exp(tZ)]")
    ax.plot(t, t ** 2 * width ** 2 / 8, color=RED, linestyle="--", linewidth=2.2, label="t²(b − a)²/8")
    ax.set_title("ψ stays on or below the parabola", fontsize=12)
    ax.set_xlabel("t")
    ax.set_ylim(-0.2, 6)
    ax.legend(loc="upper center", fontsize=10)
    ax = axes[1]
    ax.plot(t, curvature, color=BLUE, linewidth=2.5, label="ψ″(t): variance under the tilted weights")
    ax.axhline(width ** 2 / 4, color=RED, linestyle="--", linewidth=2.2, label=f"(b − a)²/4 = {width ** 2 / 4:g}")
    ax.set_title("The curvature never passes the variance bound", fontsize=12)
    ax.set_xlabel("t")
    ax.set_ylim(0, width ** 2 / 4 * 1.45)
    ax.legend(loc="upper center", fontsize=10)
    ax = axes[2]
    shown = [-1.0, 0.0, 1.0]
    hatches = ["\\\\", "", "//"]
    colours = [ORANGE, BLUE, GREEN]
    for j, (tt, hatch, colour) in enumerate(zip(shown, hatches, colours)):
        w = ps * np.exp(tt * zs)
        w = w / w.sum()
        ax.bar(np.arange(len(xs)) + (j - 1) * 0.27, w, width=0.25, color=colour, hatch=hatch, edgecolor="black", label=f"t = {tt:g}")
    ax.set_xticks(np.arange(len(xs)))
    ax.set_xticklabels([f"x = {x:g}" for x in xs])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("tilted weight q_t")
    ax.set_title("Tilting moves weight between the\nsame values; no new values appear", fontsize=12)
    ax.legend(loc="upper center", fontsize=10, ncol=3)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _tail_optimise(plt, path: Path, n: int = 100, eps: float = 0.1, width: float = 1.0) -> Path:
    """The Markov-on-exponential bound exp(-ts + t^2 V/8) for every t: the best t is 4s/V."""
    import numpy as np
    s, V = n * eps, n * width ** 2
    best = 4 * s / V
    t = np.linspace(0, 2 * best, 300)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(t, np.exp(-t * s + t * t * V / 8), color=BLUE, linewidth=2.5, label="bound for each choice of t: exp(−t s + t² V/8)")
    ax.axhline(1.0, color=GREY, linestyle=":", linewidth=1.5)
    ax.text(0.02 * best, 1.02, "1: a bound above this line says nothing", color=GREY, fontsize=10, va="bottom")
    ax.plot([best], [math.exp(-2 * s * s / V)], marker="o", markersize=11, color=RED, markeredgecolor="black", linestyle="none",
            label=f"smallest bound, at t = 4s/V = {best:g}: exp(−2s²/V) = {math.exp(-2 * s * s / V):.4f}")
    ax.axvline(best, color=RED, linestyle="--", linewidth=1.5)
    ax.set_xlabel("t (a free positive number; every value gives a true bound)")
    ax.set_ylabel("upper bound on P(sum of centred variables ≥ s)")
    ax.set_title(f"Every t > 0 gives a valid bound, so use the smallest one   (n = {n}, ε = {eps:g}: s = {s:g}, V = {V:g})", fontsize=12)
    ax.set_ylim(0, 1.2)
    ax.legend(loc="upper center", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _sample_size(plt, path: Path, delta: float = 0.05, mark: float = 0.05) -> Path:
    """Sufficient n against the tolerance eps (log-log): Chebyshev, Hoeffding, and Hoeffding for 10 and 1,000,000 models."""
    import numpy as np
    eps = np.logspace(-2.3, -0.7, 100)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(eps, 0.25 / (delta * eps ** 2), color=ORANGE, linestyle="--", linewidth=2.2, label="Chebyshev: 1/(4 δ ε²)")
    ax.plot(eps, np.log(2_000_000 / delta) / (2 * eps ** 2), color=PURPLE, linestyle=":", linewidth=2.2,
            label="Hoeffding, 1,000,000 fixed models: ln(2,000,000/δ)/(2ε²)")
    ax.plot(eps, np.log(20 / delta) / (2 * eps ** 2), color=GREEN, linestyle="-.", linewidth=2.2,
            label="Hoeffding, 10 fixed models: ln(20/δ)/(2ε²)")
    ax.plot(eps, np.log(2 / delta) / (2 * eps ** 2), color=BLUE, linewidth=2.5, label="Hoeffding, one fixed model: ln(2/δ)/(2ε²)")
    n_mark = math.ceil(math.log(2 / delta) / (2 * mark ** 2))
    ax.plot([mark], [n_mark], marker="o", color=RED, markeredgecolor="black", markersize=11, linestyle="none")
    ax.annotate(f"ε = {mark:g}, δ = {delta:g}: n = {n_mark}", (mark, n_mark), textcoords="offset points", xytext=(-150, -38),
                fontsize=11, arrowprops=dict(arrowstyle="->"))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("tolerance ε on the accuracy (log scale); 0.01 is one accuracy point")
    ax.set_ylabel("sufficient number of test examples n (log scale)")
    ax.set_title(f"Sufficient test-set size for failure probability at most δ = {delta:g}\n"
                 "All lines have slope −2: halving ε multiplies n by 4. More models only shifts the line up a little.", fontsize=12)
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _last_failure(plt, path: Path, eps: float = 0.1, records: int = 300, length: int = 5000, seed: int = 58) -> Path:
    """Paths are on or outside the band p +/- eps only finitely often: the last failure time of every record."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n = np.arange(1, length + 1)
    running = np.cumsum(rng.random((records, length)) < 0.5, axis=1) / n
    failure = np.abs(running - 0.5) >= eps - 1e-12
    last = np.array([(np.nonzero(row)[0][-1] + 1) if row.any() else 0 for row in failure])
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5))
    styles = ["-", "--", "-.", ":"]
    colours = [BLUE, ORANGE, GREEN, PURPLE]
    for i in range(4):
        left.plot(n, running[i], color=colours[i], linestyle=styles[i], linewidth=1.5)
        if last[i] > 0:
            left.plot([last[i]], [running[i, last[i] - 1]], marker="v", color=colours[i], markeredgecolor="black", markersize=10)
    left.axhline(0.5 + eps, color=RED, linestyle="--", linewidth=1.6)
    left.axhline(0.5 - eps, color=RED, linestyle="--", linewidth=1.6)
    left.axhline(0.5, color="black", linewidth=1)
    left.text(length * 0.9, 0.5 + eps + 0.012, f"band 1/2 ± {eps:g}", color=RED, ha="right", fontsize=11)
    left.set_xscale("log")
    left.set_ylim(0.1, 0.9)
    left.set_xlabel("number of observations n so far (log scale)")
    left.set_ylabel("running average")
    left.set_title("Four records. A triangle marks the last time\neach one is on or outside the band", fontsize=12)
    left.grid(alpha=0.3, which="both")
    bins = np.logspace(0, math.log10(length), 30)
    right.hist(np.maximum(last, 1), bins=bins, color=BLUE, edgecolor="black")
    right.axvline(last.max(), color=RED, linestyle="--", linewidth=1.8)
    right.text(last.max() * 1.15, right.get_ylim()[1] * 0.85, f"latest last failure\namong {records} records:\nn = {int(last.max())}", color=RED, fontsize=11)
    right.set_xscale("log")
    right.set_xlabel("last n at which the record is on or outside the band (log scale)")
    right.set_ylabel("number of records")
    right.set_title(f"Every one of the {records} records has a last failure;\nafter it, each stays strictly inside the band up to n = {length}", fontsize=12)
    right.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _best_of_many(plt, path: Path, true_accuracy: float = 0.70, n: int = 200, models: int = 50, repeats: int = 4000,
                  seed: int = 58) -> Path:
    """Scores of one prespecified model against the best of many equally good models."""
    import numpy as np
    rng = np.random.default_rng(seed)
    scores = rng.binomial(n, true_accuracy, size=(repeats, models)) / n
    first, best = scores[:, 0], scores.max(axis=1)
    edges = (np.arange(int(n * (true_accuracy - 0.16)), int(n * (true_accuracy + 0.18)) + 1) - 0.5) / n
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    ax.hist(first, bins=edges, color=BLUE, alpha=0.75, edgecolor="black", linewidth=0.4,
            label=f"one model chosen before the test: mean score {first.mean():.3f}")
    ax.hist(best, bins=edges, color=ORANGE, alpha=0.75, edgecolor="black", linewidth=0.4, hatch="//",
            label=f"highest score among {models} models: mean {best.mean():.3f}")
    ax.axvline(true_accuracy, color="black", linestyle="--", linewidth=2)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.3)
    ax.text(true_accuracy - 0.004, top * 1.08, f"true accuracy of every model: {true_accuracy:g}", ha="right", fontsize=11)
    ax.set_xlabel(f"observed accuracy on {n} test examples")
    ax.set_ylabel(f"number of repeats (of {repeats:,})")
    ax.set_title("Selecting the best score is a different experiment from testing one model:\n"
                 "the winner's score is biased upward even though no model is better", fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _how_many(plt, path: Path, p1: float = 0.80, d: float = 0.02, sigma: float = 1.0, gap: float = 1.0, seed: int = 58,
              repeats: int = 20_000) -> Path:
    """Detection rate against test-set size (left) and against the number of seeds (right)."""
    import numpy as np
    from matplotlib.ticker import NullFormatter
    rng = np.random.default_rng(seed)
    p2 = p1 + d
    sizes = [250, 500, 1000, 2000, 4000, 8000, 16000, 32000]
    detect, wrong = [], []
    for n in sizes:
        diff = rng.binomial(n, p2, size=repeats) / n - rng.binomial(n, p1, size=repeats) / n
        se = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
        detect.append(float(np.mean(diff > 2 * se)))
        wrong.append(float(np.mean(diff <= 0)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    left.plot(sizes, detect, color=BLUE, marker="o", linewidth=2.2, markersize=8, label="detected: difference above 2 standard errors")
    left.plot(sizes, wrong, color=RED, marker="s", linestyle="--", linewidth=2.2, markersize=8, label="wrong or tied direction")
    n2 = 4 * (p1 * (1 - p1) + p2 * (1 - p2)) / d ** 2
    left.axvline(n2, color=GREY, linestyle=":", linewidth=1.8)
    left.text(n2 * 1.08, 0.22, f"difference = 2 SE\nat n ≈ {n2:,.0f}", fontsize=10, color="black")
    left.set_xscale("log")
    left.set_xlabel("test examples per model (log scale)")
    left.set_ylabel("share of repeats")
    left.set_title(f"Two models, true accuracies {p1:g} and {p2:g}\n(a difference of {100 * d:g} accuracy points)", fontsize=12)

    seeds = [2, 3, 5, 8, 12, 16, 24, 40]
    detect, wrong = [], []
    for n in seeds:
        a = rng.normal(0.0, sigma, size=(repeats, n)).mean(axis=1)
        b = rng.normal(gap, sigma, size=(repeats, n)).mean(axis=1)
        se = sigma * math.sqrt(2 / n)
        detect.append(float(np.mean(b - a > 2 * se)))
        wrong.append(float(np.mean(b - a <= 0)))
    right.plot(seeds, detect, color=BLUE, marker="o", linewidth=2.2, markersize=8, label="detected: difference above 2 standard errors")
    right.plot(seeds, wrong, color=RED, marker="s", linestyle="--", linewidth=2.2, markersize=8, label="wrong direction")
    s2 = 8 * sigma ** 2 / gap ** 2
    right.axvline(s2, color=GREY, linestyle=":", linewidth=1.8)
    right.text(s2 * 1.08, 0.22, f"difference = 2 SE\nat {s2:g} seeds", fontsize=10)
    right.set_xscale("log")
    right.set_xticks(seeds)
    right.set_xticklabels([str(v) for v in seeds])
    right.xaxis.set_minor_formatter(NullFormatter())
    right.set_xlabel("seeds per method (log scale)")
    right.set_title(f"Two methods, seed-to-seed sd {sigma:g}, true difference {gap:g}\n(the difference is {gap / sigma:g} × the standard deviation)", fontsize=12)
    for ax in (left, right):
        ax.set_ylim(-0.03, 1.05)
        ax.axhline(0.8, color=GREEN, linestyle="-.", linewidth=1.3)
        ax.grid(alpha=0.3, which="both")
    left.text(sizes[0], 0.815, "80% detection", color=GREEN, fontsize=10)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, ["detected: observed difference above 2 standard errors", "wrong direction (or a tie): the worse one scores at least as high"],
               loc="lower center", ncol=2, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _normal_cdf(values):
    """Evaluate the scalar math.erf formula at each plotting coordinate."""
    return [(1 + math.erf(float(z) / math.sqrt(2))) / 2 for z in values]


def _clt_standardized(plt, path: Path) -> Path:
    """Exact masses before/after standardization, then exact CDFs."""
    from fractions import Fraction
    import numpy as np

    fig = plt.figure(figsize=(12, 8), layout="constrained")
    grid = fig.add_gridspec(2, 6)
    top = [fig.add_subplot(grid[0, :3]), fig.add_subplot(grid[0, 3:])]
    k = np.arange(5)
    masses = [math.comb(4, int(j)) / 16 for j in k]
    for ax, values, width, label in zip(top, [k / 4, k - 2], [0.16, 0.65],
                                       ["average k/4", "standardized value (k/4 − 1/2)/(1/4)"]):
        bars = ax.bar(values, masses, width=width, color=BLUE, edgecolor="black")
        bars[3].set_facecolor(ORANGE)
        bars[3].set_hatch("///")
        ax.set_xticks(values)
        ax.set_xlabel(label)
        ax.set_ylabel("probability mass")
        ax.set_ylim(0, 0.46)
        ax.set_title("Four fair marks: same masses, changed coordinates")
        ax.text(0.98, 0.93, "hatched: 3 successes", transform=ax.transAxes, ha="right", fontsize=10)
    for i, n in enumerate((5, 30, 200)):
        ax = fig.add_subplot(grid[1, 2*i:2*i+2])
        z = [(j - n / 2) / math.sqrt(n / 4) for j in range(n + 1)]
        cumulative = Fraction(0)
        cdf = []
        for j in range(n + 1):
            cumulative += Fraction(math.comb(n, j), 2 ** n)
            cdf.append(float(cumulative))
        ax.step([min(-10, z[0]-1)] + z + [max(10, z[-1]+1)], [0] + cdf + [1], where="post", color=BLUE,
                label="exact binomial CDF")
        x = np.linspace(-3.5, 3.5, 401)
        ax.plot(x, _normal_cdf(x), "k--", label="standard normal CDF")
        ax.set(xlim=(-3.5, 3.5), ylim=(-0.02, 1.02), xlabel="standardized threshold z",
               ylabel="P(Zₙ ≤ z)", title=f"Fair marks, n = {n}")
        ax.grid(alpha=0.2)
        if i == 0:
            ax.legend(fontsize=9, loc="lower right")
    fig.suptitle("Standardizing keeps mean 0 and variance 1; the CDF changes with n", fontsize=14)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _clt_normal_areas(plt, path: Path, central: float = 1.96, quantile: float = 0.84) -> Path:
    import numpy as np

    x = np.linspace(-4, 4, 1601)
    density = np.exp(-x*x/2) / math.sqrt(2*math.pi)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    areas = [math.erf(central/math.sqrt(2)), _normal_cdf([quantile])[0]]
    masks = [abs(x) <= central, x <= quantile]
    titles = [f"Central area: P(−{central:g} ≤ Z ≤ {central:g}) = {areas[0]:.6f}",
              f"CDF area: P(Z ≤ {quantile:g}) = {areas[1]:.6f}"]
    for ax, mask, title in zip(axes, masks, titles):
        ax.plot(x, density, color="black", linewidth=2)
        ax.fill_between(x, 0, density, where=mask, color=SKY, alpha=0.65,
                        edgecolor=BLUE, hatch="///")
        ax.set(xlabel="standardized value z", ylabel="standard normal density",
               ylim=(0, 0.45), title=title)
    for z in (-central, central):
        axes[0].axvline(z, color=RED, linestyle="--")
    axes[0].set_xticks([-3, -central, 0, central, 3])
    axes[1].axvline(quantile, color=RED, linestyle="--")
    axes[1].set_xticks([-3, -1, 0, quantile, 3])
    fig.suptitle("1.96 and 0.84 are locations chosen by areas under the normal density", fontsize=13)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _clt_three_laws(plt, path: Path, sizes=(5, 30, 200), repeats: int = 20_003) -> Path:
    import numpy as np

    rng = np.random.default_rng(580)
    laws = [("Uniform(0,1)", 0.5, 1/12), ("Exponential(rate 1)", 1.0, 1.0),
            ("Bernoulli(0.3)", 0.3, 0.21)]
    fig, axes = plt.subplots(3, len(sizes), figsize=(12, 10), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    x = np.linspace(-3.5, 3.5, 401)
    for row, (name, mu, variance) in enumerate(laws):
        for column, n in enumerate(sizes):
            if row == 0:
                draws = rng.uniform(0.0, 1.0, size=(repeats, n))
            elif row == 1:
                draws = rng.exponential(scale=1.0, size=(repeats, n))
            else:
                draws = rng.binomial(1, 0.3, size=(repeats, n))
            z = np.sort((draws.mean(axis=1) - mu) / math.sqrt(variance/n))
            # Unique positions retain jumps at discrete values without repeated x coordinates.
            positions, counts = np.unique(z, return_counts=True)
            empirical = np.cumsum(counts)/repeats
            ax = axes[row, column]
            ax.step(np.r_[min(-10, positions[0]-1), positions, max(10, positions[-1]+1)], np.r_[0, empirical, 1], where="post",
                    color=(BLUE, ORANGE, GREEN)[row], linewidth=1.7, label="empirical CDF")
            ax.plot(x, _normal_cdf(x), "k--", linewidth=1.4, label="standard normal CDF")
            ax.set(xlim=(-3.5, 3.5), ylim=(-0.02, 1.02), title=f"{name}; n = {n}",
                   xlabel="standardized threshold z", ylabel="cumulative probability")
            ax.grid(alpha=0.2)
            if row == column == 0:
                ax.legend(fontsize=9, loc="lower right")
    fig.suptitle(f"Different input laws; compare standardized means ({repeats:,} records per panel)", fontsize=14)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _clt_cauchy(plt, path: Path, repeats: int = 5003) -> Path:
    import numpy as np

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    sizes = (1, 5, 30, 200, 2000)
    rng = np.random.default_rng(581)
    shares = []
    for n in sizes:
        averages = rng.standard_cauchy(size=(repeats, n)).mean(axis=1)
        shares.append(float(np.mean(abs(averages) <= 1)))
    steps = np.arange(1, 10_001)
    for seed, color, style in [(58, BLUE, "-"), (59, ORANGE, "--"), (60, GREEN, "-.")]:
        running = np.cumsum(np.random.default_rng(seed).standard_cauchy(len(steps)))/steps
        left.plot(steps, running, color=color, linestyle=style, linewidth=1, label=f"seed {seed}")
    left.axhline(0, color="black", linewidth=0.8)
    left.set_xscale("log")
    left.set_yscale("symlog", linthresh=1)
    left.set(xlabel="observations n (log scale)", ylabel="running average (symlog; linear between −1 and 1)",
             title="Cauchy records can move away again")
    left.legend(fontsize=9)
    left.grid(alpha=0.2)
    right.plot(sizes, shares, color=BLUE, marker="o", label="simulated share inside [−1, 1]")
    right.axhline(0.5, color="black", linestyle="--", label="same-law fact: probability 1/2")
    right.set_xscale("log")
    right.set(ylim=(0, 1), xlabel="observations per average n (log scale)",
              ylabel="share of independent records", title=f"No concentration as n grows ({repeats:,} repeats)")
    for n, share in zip(sizes, shares):
        right.annotate(f"{share:.3f}", (n, share), xytext=(0, 9), textcoords="offset points",
                       ha="center", fontsize=9)
    right.legend(fontsize=9, loc="upper right")
    right.grid(alpha=0.2)
    fig.suptitle("Cauchy averages have no finite population mean or variance to standardize", fontsize=14)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


FIGURES = [
    ("058_sampling_distribution.png", _sampling_distribution),
    ("058_markov.png", _markov),
    ("058_chebyshev.png", _chebyshev),
    ("058_copies.png", _copies),
    ("058_variance_bound.png", _variance_bound),
    ("058_hoeffding_lemma.png", _hoeffding_lemma),
    ("058_tail_optimise.png", _tail_optimise),
    ("058_bounds_vs_truth.png", _bounds_vs_truth),
    ("058_sample_size.png", _sample_size),
    ("058_best_of_many.png", _best_of_many),
    ("058_running_means_fan.png", _running_means_fan),
    ("058_sqrt_law_loglog.png", _sqrt_law_loglog),
    ("058_last_failure.png", _last_failure),
    ("058_how_many.png", _how_many),
    ("058_clt_standardized.png", _clt_standardized),
    ("058_clt_normal_areas.png", _clt_normal_areas),
    ("058_clt_three_laws.png", _clt_three_laws),
    ("058_clt_cauchy.png", _clt_cauchy),
]


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 058 into outdir and return the paths."""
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
