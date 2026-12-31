"""f074.py -- figures for prereq lesson 074 (finite hypothesis classes, uniform convergence, ERM).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a marker shape, a line style or a text label.

The "threshold world" used by most figures: a feature x in {1, 2, 3, 4}, uniform; the clean label is 1
when x >= 3; the recorded label y is flipped with probability 1/4. The class has five rules
h_theta(x) = 1 if x >= theta, for theta = 1..5. Their true risks are 1/2, 3/8, 1/4, 3/8, 1/2.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"

OUTCOMES = [(x, y) for x in (1, 2, 3, 4) for y in (0, 1)]
SIXTEENTHS = [3 if y == (1 if x >= 3 else 0) else 1 for x, y in OUTCOMES]
THRESHOLDS = (1, 2, 3, 4, 5)
LOSS = {t: [0 if (1 if x >= t else 0) == y else 1 for x, y in OUTCOMES] for t in THRESHOLDS}
RISK = {t: Fraction(sum(s for s, l in zip(SIXTEENTHS, LOSS[t]) if l), 16) for t in THRESHOLDS}


def _count_tables(n, parts):
    if parts == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in _count_tables(n - first, parts - 1):
            yield (first,) + rest


def _hypothesis_class(plt, path: Path) -> Path:
    """The five threshold rules as a grid of predictions, with the world's label probabilities and the risks."""
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for col, x in enumerate((1, 2, 3, 4)):
        prob = "3/4" if x >= 3 else "1/4"
        ax.add_patch(plt.Rectangle((col, 5.2), 1, 1.3, facecolor="white", edgecolor="black"))
        ax.text(col + 0.5, 5.85, f"x = {x}\nP(y = 1)\n= {prob}", ha="center", va="center", fontsize=10)
    for row, t in enumerate(THRESHOLDS):
        ypos = 4 - row
        for col, x in enumerate((1, 2, 3, 4)):
            pred = 1 if x >= t else 0
            ax.add_patch(plt.Rectangle((col, ypos), 1, 1, facecolor=ORANGE if pred else "white", edgecolor="black",
                                       hatch="//" if pred else None, alpha=0.85))
            ax.text(col + 0.5, ypos + 0.5, str(pred), ha="center", va="center", fontsize=15, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.text(-0.15, ypos + 0.5, f"h_{t}: predict 1 when x >= {t}", ha="right", va="center", fontsize=11)
        best = RISK[t] == min(RISK.values())
        ax.text(4.2, ypos + 0.5, f"true risk {RISK[t]}" + ("   <- best in the class (h*)" if best else ""),
                ha="left", va="center", fontsize=11, fontweight="bold" if best else "normal")
    ax.text(2.0, -0.45, "each cell: the rule's prediction for that x (hatched = predicts 1)", ha="center", fontsize=10)
    ax.set_xlim(-3.3, 7.6)
    ax.set_ylim(-0.8, 6.7)
    ax.axis("off")
    ax.set_title("A hypothesis class listed in full: five threshold rules on four feature values", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _empirical_vs_true(plt, path: Path, seed: int = 7, n: int = 8) -> Path:
    """True risk beside empirical risk of each rule on one sample drawn with random.Random(seed)."""
    import random
    rng = random.Random(seed)
    law = {}
    for x in (1, 2, 3, 4):
        clean = 1 if x >= 3 else 0
        law[(x, clean)] = Fraction(3, 16)
        law[(x, 1 - clean)] = Fraction(1, 16)
    outcomes = sorted(law)
    sample = rng.choices(outcomes, weights=[float(law[z]) for z in outcomes], k=n)

    def loss(t, z):
        return 0 if (1 if z[0] >= t else 0) == z[1] else 1

    emp = [sum(loss(t, z) for z in sample) / n for t in THRESHOLDS]
    true = [float(RISK[t]) for t in THRESHOLDS]
    winner = min(range(5), key=lambda i: (emp[i], i))
    star = min(range(5), key=lambda i: (true[i], i))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.38
    xs = list(range(5))
    ax.bar([x - width / 2 for x in xs], true, width=width, color=BLUE, edgecolor="black", hatch="//", alpha=0.85,
           label="true risk R(h): fixed by the world")
    ax.bar([x + width / 2 for x in xs], emp, width=width, color=ORANGE, edgecolor="black", hatch="..", alpha=0.85,
           label=f"empirical risk on this sample of {n}")
    for x, a, b in zip(xs, true, emp):
        ax.text(x - width / 2, a + 0.015, f"{a:.3f}", ha="center", va="bottom", fontsize=9.5)
        ax.text(x + width / 2, b + 0.015, f"{b:.3f}", ha="center", va="bottom", fontsize=9.5)
    ax.annotate("ERM winner:\nsmallest empirical risk\n(first of a tie)", xy=(winner + width / 2, emp[winner] + 0.06),
                xytext=(winner - 0.1, 0.78), fontsize=10, ha="center", arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate("h*: smallest\ntrue risk", xy=(star - width / 2, true[star] + 0.06), xytext=(star - 0.55, 0.66),
                fontsize=10, ha="center", arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"h_{t}" for t in THRESHOLDS], fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("risk (fraction of errors)", fontsize=11)
    ax.set_xlabel("rule in the class", fontsize=11)
    ax.set_title("One sample: each rule's empirical risk misses its true risk by a different amount", fontsize=12)
    ax.legend(fontsize=10, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _hoeffding_tail(plt, path: Path, eps: float = 0.1) -> Path:
    """Exact binomial two-sided tail for one fixed rule against the Hoeffding bound, as n grows."""
    def exact(n, r):
        return sum(math.comb(n, k) * r ** k * (1 - r) ** (n - k) for k in range(n + 1)
                   if abs(k / n - r) >= eps - 1e-12)

    ns = list(range(10, 501, 10))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.semilogy(ns, [min(1.0, 2 * math.exp(-2 * n * eps ** 2)) for n in ns], color=RED, linewidth=2.2,
                label="Hoeffding bound 2 exp(-2 n eps^2), capped at 1")
    ax.semilogy(ns, [exact(n, 0.5) for n in ns], color=BLUE, linestyle="--", marker="o", markevery=5, markersize=5,
                label="exact probability, rule with true risk 1/2")
    ax.semilogy(ns, [exact(n, 0.25) for n in ns], color=GREEN, linestyle=":", marker="s", markevery=5, markersize=5,
                linewidth=2, label="exact probability, rule with true risk 1/4")
    ax.set_xlabel("sample size n", fontsize=11)
    ax.set_ylabel(f"P(|empirical risk - true risk| >= {eps})   (log scale)", fontsize=10.5)
    ax.set_title("One fixed rule: the exact tail lies below the Hoeffding bound for every n", fontsize=12)
    ax.legend(fontsize=10, loc="lower left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _union_bound(plt, path: Path, n: int = 8, eps: Fraction = Fraction(1, 4)) -> Path:
    """Exact P(B_h) for each rule, and the chain union <= sum <= M x Hoeffding, by enumeration."""
    bad = {t: 0 for t in THRESHOLDS}
    any_bad = 0
    for counts in _count_tables(n, 8):
        weight = math.factorial(n)
        for c, s in zip(counts, SIXTEENTHS):
            weight = weight // math.factorial(c) * s ** c
        some = False
        for t in THRESHOLDS:
            if abs(Fraction(sum(c for c, l in zip(counts, LOSS[t]) if l), n) - RISK[t]) > eps:
                bad[t] += weight
                some = True
        any_bad += weight if some else 0
    scale = 16 ** n
    each = [bad[t] / scale for t in THRESHOLDS]
    union = any_bad / scale
    total = sum(each)
    hoeff = 5 * 2 * math.exp(-2 * n * float(eps) ** 2)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    bars = ax.bar([f"B(h_{t})" for t in THRESHOLDS], each, color=BLUE, edgecolor="black", hatch="//", alpha=0.85)
    for bar, v in zip(bars, each):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=9.5)
    ax.set_ylabel("exact probability", fontsize=11)
    ax.set_ylim(0, max(each) * 1.25)
    ax.set_title(f"Each rule's bad event (n = {n}, eps = {eps}):\nits empirical risk misses by more than eps", fontsize=11)
    ax = axes[1]
    labels = ["P(some rule\nis bad)\n(exact union)", "sum of the\nfive P(B_h)", "5 x Hoeffding\n(not capped)"]
    values = [union, total, hoeff]
    colours = [GREEN, ORANGE, RED]
    hatches = ["xx", "..", "\\\\"]
    for i, (lab, v, c, h) in enumerate(zip(labels, values, colours, hatches)):
        ax.bar(i, v, color=c, edgecolor="black", hatch=h, alpha=0.85)
        ax.text(i, v * 1.12, f"{v:.4f}", ha="center", va="bottom", fontsize=10.5)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2)
    ax.text(-0.45, 1.12, "probability 1: a bound above this line says nothing", fontsize=9.5, va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.05, 12)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("probability or bound (log scale)", fontsize=11)
    ax.set_title("Two steps of over-counting:\nunion <= sum of parts <= sum of Hoeffding bounds", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _erm_chain(plt, path: Path, r_hat_w: float = 0.275, r_w: float = 0.375, r_hat_s: float = 0.30,
               r_s: float = 0.25, eps: float = 0.1) -> Path:
    """The three inequalities of the ERM argument on a number line, with the values of snippet 074-18."""
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.hlines(0, 0.18, 0.52, color="black", linewidth=1.2)
    for tick in [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        ax.vlines(tick, -0.05, 0.05, color="black", linewidth=1)
        ax.text(tick, -0.14, f"{tick:.2f}", ha="center", va="top", fontsize=10)
    points = [(r_s, "R(h*) = %.3f\ntrue risk of the\nbest rule" % r_s, BLUE, "o", 1.25),
              (r_hat_w, "empirical risk of\nthe winner = %.3f" % r_hat_w, ORANGE, "s", 0.62),
              (r_hat_s, "empirical risk\nof h* = %.3f" % r_hat_s, ORANGE, "^", 1.25),
              (r_w, "R(winner) = %.3f\ntrue risk of\nthe ERM winner" % r_w, RED, "D", 0.62)]
    for xval, text, colour, marker, height in points:
        ax.plot([xval], [0], marker=marker, markersize=13, color=colour, markeredgecolor="black", zorder=3)
        ax.annotate(text, xy=(xval, 0.04), xytext=(xval, height), ha="center", va="bottom", fontsize=9.5,
                    arrowprops=dict(arrowstyle="-", color=GREY, linewidth=0.8))
    steps = [(r_w, r_hat_w + eps, -0.45, "step 1: R(winner) <= empirical(winner) + eps = %.3f   (uniform event, used for the winner)" % (r_hat_w + eps)),
             (r_hat_w + eps, r_hat_s + eps, -0.75, "step 2: <= empirical(h*) + eps = %.3f   (the winner has the smallest empirical risk)" % (r_hat_s + eps)),
             (r_hat_s + eps, r_s + 2 * eps, -1.05, "step 3: <= R(h*) + 2 eps = %.3f   (uniform event again, used for h*)" % (r_s + 2 * eps))]
    for left, right, ypos, text in steps:
        ax.plot([left, right], [ypos, ypos], color="black", linewidth=2, marker="|", markersize=12)
        ax.text(0.185, ypos - 0.07, text, ha="left", va="top", fontsize=9.5)
    ax.vlines(r_s + 2 * eps, -1.05, 0.0, color=GREEN, linestyle="--", linewidth=1.5)
    ax.text(r_s + 2 * eps + 0.004, 0.25, "R(h*) + 2 eps\n= %.3f:\nthe guarantee" % (r_s + 2 * eps), color="black", fontsize=10, ha="left")
    ax.set_xlim(0.18, 0.53)
    ax.set_ylim(-1.35, 2.0)
    ax.axis("off")
    ax.set_title("The ERM chain on one sample that lies in the good event (n = 40, eps = 0.1)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def simulate_uniform(ns=(25, 50, 75, 100, 125, 150, 200, 265, 400), eps: float = 0.1, trials: int = 40000,
                     seed: int = 0):
    """Simulated P(not G_eps) and P(excess > 2 eps) in the threshold world; the same code as snippet 074-13."""
    import numpy as np
    rng = np.random.default_rng(seed)
    p = np.array([3, 1, 3, 1, 1, 3, 1, 3]) / 16.0
    xs = np.repeat(np.arange(1, 5), 2)
    ys = np.tile(np.arange(2), 4)
    thresholds = np.arange(1, 6)
    loss = (np.where(xs[None, :] >= thresholds[:, None], 1, 0) != ys[None, :]).astype(float)
    risk = loss @ p
    rows = []
    for n in ns:
        counts = rng.multinomial(n, p, size=trials)
        empirical = counts @ loss.T / n
        deviation = np.abs(empirical - risk[None, :]).max(axis=1)
        winner = empirical.argmin(axis=1)
        excess = risk[winner] - risk.min()
        rows.append((n, float((deviation > eps + 1e-12).mean()), float((excess > 2 * eps + 1e-12).mean())))
    return rows


def _bound_vs_simulation(plt, path: Path, eps: float = 0.1, trials: int = 40000) -> Path:
    """The uniform bound 2 M exp(-2 n eps^2) against the simulated probability that some rule is off by more than eps."""
    rows = simulate_uniform(eps=eps, trials=trials)
    ns = [r[0] for r in rows]
    sim = [r[1] for r in rows]
    grid = list(range(20, 421, 5))
    fig, ax = plt.subplots(figsize=(10.5, 5))
    ax.semilogy(grid, [min(1.0, 10 * math.exp(-2 * n * eps ** 2)) for n in grid], color=RED, linewidth=2.2,
                label="bound: min(1, 2 M exp(-2 n eps^2)), M = 5")
    ax.semilogy(ns, sim, color=BLUE, marker="o", linestyle="--", markersize=7,
                label=f"simulated P(some rule misses by more than eps), {trials} samples per point")
    ax.axhline(0.05, color="black", linestyle=":", linewidth=1.4)
    ax.text(22, 0.056, "delta = 0.05", fontsize=10, va="bottom")
    need = math.ceil(math.log(200) / (2 * eps ** 2))
    ax.axvline(need, color=GREY, linestyle="-.", linewidth=1.2)
    ax.text(need + 4, 0.4, f"n = {need}: where the bound\nfirst falls to 0.05", fontsize=10)
    ax.set_xlabel("sample size n", fontsize=11)
    ax.set_ylabel("probability (log scale)", fontsize=11)
    ax.set_title(f"How loose is the uniform bound? Threshold world, eps = {eps}", fontsize=12.5)
    ax.legend(fontsize=10, loc="lower left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _counts_triangle(plt, path: Path, n: int = 4, eps: Fraction = Fraction(1, 4)) -> Path:
    """All count triples (c1, c2, c3) with total n for the three-outcome law: winner, probability, in G or not."""
    p = (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6))
    risks = tuple(1 - x for x in p)
    markers = {0: "o", 1: "s", 2: "^"}
    colours = {0: BLUE, 1: ORANGE, 2: GREEN}
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    for c1 in range(n + 1):
        for c2 in range(n - c1 + 1):
            c3 = n - c1 - c2
            weight = Fraction(math.factorial(n), math.factorial(c1) * math.factorial(c2) * math.factorial(c3))
            weight *= p[0] ** c1 * p[1] ** c2 * p[2] ** c3
            emp = tuple(1 - Fraction(c, n) for c in (c1, c2, c3))
            winner = min(range(3), key=lambda i: (emp[i], i))
            good = max(abs(a - b) for a, b in zip(emp, risks)) <= eps
            x = c2 + 0.5 * c3
            y = c3 * math.sqrt(3) / 2
            ax.plot([x], [y], marker=markers[winner], markersize=30, markerfacecolor=colours[winner] if good else "white",
                    markeredgecolor=colours[winner], markeredgewidth=2.5, zorder=3)
            ax.text(x, y - 0.33, f"({c1},{c2},{c3})\nP = {weight}", ha="center", va="top", fontsize=9)
    handles = []
    for i in range(3):
        handles.append(plt.Line2D([], [], marker=markers[i], linestyle="none", markersize=12, markerfacecolor=colours[i],
                                  markeredgecolor=colours[i], label=f"ERM picks h_{i + 1}"))
    handles.append(plt.Line2D([], [], marker="o", linestyle="none", markersize=12, markerfacecolor="black",
                              markeredgecolor="black", label="filled: sample is in the good event G (eps = 1/4)"))
    handles.append(plt.Line2D([], [], marker="o", linestyle="none", markersize=12, markerfacecolor="white",
                              markeredgecolor="black", markeredgewidth=2, label="hollow: some rule misses by more than 1/4"))
    ax.legend(handles=handles, fontsize=10, loc="upper right")
    ax.text(0, -0.95, "all 4 draws\nare z1", ha="center", fontsize=10)
    ax.text(n, -0.95, "all 4 draws\nare z2", ha="center", fontsize=10)
    ax.text(n / 2, n * math.sqrt(3) / 2 + 0.3, "all 4 draws are z3", ha="center", fontsize=10)
    ax.set_xlim(-0.8, n + 2.6)
    ax.set_ylim(-1.3, n * math.sqrt(3) / 2 + 0.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Every possible sample of 4, grouped by counts (c1, c2, c3): who wins, and is the sample good?",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _sample_size(plt, path: Path, delta: float = 0.05) -> Path:
    """Sufficient n against class size M (log axis) for three accuracies alpha."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    exps = [i / 4 for i in range(0, 37)]
    styles = [(0.2, BLUE, "-", "o"), (0.1, ORANGE, "--", "s"), (0.05, GREEN, ":", "^")]
    for alpha, colour, style, marker in styles:
        ns = [math.ceil((2 / alpha ** 2) * (math.log(2 / delta) + e * math.log(10))) for e in exps]
        ax.plot(exps, ns, color=colour, linestyle=style, marker=marker, markevery=4, linewidth=2,
                label=f"excess at most alpha = {alpha}")
    ax.set_xlabel("class size M, as a power of ten (0 means M = 1, 9 means M = one billion)", fontsize=11)
    ax.set_ylabel("sufficient sample size n", fontsize=11)
    ax.set_title("Sufficient n grows like log M (straight lines here) and like 1 / alpha^2 (the gaps between lines)",
                 fontsize=11.5)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _memorizer(plt, path: Path, values: int = 8) -> Path:
    """Memorizing learner: actual P(true risk - training risk > 1/2) against the misapplied one-rule bound."""
    from itertools import product
    ns = list(range(1, 8))
    actual = []
    for n in ns:
        bad = sum(1 for sample in product(range(values), repeat=n) if 2 * (values - len(set(sample))) > values)
        actual.append(bad / values ** n)
    wrong = [min(1.0, 2 * math.exp(-2 * n * 0.25)) for n in ns]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(ns, actual, color=BLUE, marker="o", linewidth=2, markersize=8, label="actual probability (exact enumeration)")
    ax.plot(ns, wrong, color=RED, marker="x", linestyle="--", linewidth=2, markersize=9,
            label="one-rule Hoeffding bound, misapplied (M = 1)")
    ax.plot(ns, [1.0] * len(ns), color=GREEN, marker="s", linestyle=":", linewidth=2, markersize=7,
            label=f"valid bound for the whole class (M = 2^{values} = {2 ** values}), capped at 1")
    for n, a, w in zip(ns, actual, wrong):
        if a > w:
            ax.annotate("", xy=(n, a), xytext=(n, w), arrowprops=dict(arrowstyle="<->", color="black", linewidth=1))
    ax.text(4.15, 0.43, "arrows: the actual\nprobability exceeds\nthe misapplied bound", fontsize=10)
    ax.set_xlabel("training sample size n (8 feature values, every true label is 0)", fontsize=11)
    ax.set_ylabel("P(true risk - training risk > 1/2)", fontsize=11)
    ax.set_ylim(-0.03, 1.12)
    ax.set_title("A rule chosen from the sample is not one fixed rule: the M = 1 bound is violated", fontsize=12)
    ax.legend(fontsize=10, loc="lower left")
    ax.grid(alpha=0.3)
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
        _hypothesis_class(plt, outdir / "074_hypothesis_class.png"),
        _empirical_vs_true(plt, outdir / "074_empirical_vs_true.png"),
        _hoeffding_tail(plt, outdir / "074_hoeffding_tail.png"),
        _union_bound(plt, outdir / "074_union_bound.png"),
        _erm_chain(plt, outdir / "074_erm_chain.png"),
        _bound_vs_simulation(plt, outdir / "074_bound_vs_simulation.png"),
        _counts_triangle(plt, outdir / "074_counts_triangle.png"),
        _sample_size(plt, outdir / "074_sample_size.png"),
        _memorizer(plt, outdir / "074_memorizer.png"),
    ]
