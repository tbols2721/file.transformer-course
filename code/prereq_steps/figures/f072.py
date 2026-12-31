"""f072.py -- figures for prereq lesson 072 (finite entropy, cross-entropy and KL divergence).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a hatch pattern, a line style, a marker shape or a text label.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"


def _entropy_bits(p):
    return sum(x * math.log2(1 / x) for x in p if x > 0)


def _surprise(plt, path: Path, marks=(0.5, 0.25, 0.125)) -> Path:
    """Surprise -log2(p) against probability p, with a second axis in nats."""
    xs = [k / 1000 for k in range(20, 1001)]
    ys = [math.log2(1 / x) for x in xs]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.plot(xs, ys, color=BLUE, linewidth=2.5, label="surprise = log2(1/p)")
    for m in marks:
        s = math.log2(1 / m)
        ax.plot([m], [s], marker="o", markersize=9, color=RED, zorder=3)
        ax.vlines(m, 0, s, color=GREY, linestyle=":", linewidth=1)
        ax.hlines(s, 0, m, color=GREY, linestyle=":", linewidth=1)
        ax.annotate(f"p = {m:g}: {s:.3g} bit{'' if s == 1 else 's'}", xy=(m, s), xytext=(m + 0.06, s + 0.45), fontsize=11,
                    arrowprops=dict(arrowstyle="->", color="black"))
    ax.plot([1.0], [0.0], marker="s", markersize=9, color=GREEN, zorder=3)
    ax.annotate("p = 1: a certain outcome,\n0 bits", xy=(1.0, 0.0), xytext=(0.7, 2.3), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 6)
    ax.set_xlabel("probability p of the outcome that happened", fontsize=12)
    ax.set_ylabel("surprise in bits (yes/no questions)", fontsize=12)
    right = ax.twinx()
    right.set_ylim(0, 6 * math.log(2))
    right.set_ylabel("the same surprise in nats (bits × ln 2)", fontsize=12)
    ax.set_title("Halve the probability, add one bit: surprise grows without limit as p falls to 0", fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _log_tangent(plt, path: Path, x_mark: float = 0.5) -> Path:
    """ln x lies below the line x - 1 and touches it only at x = 1."""
    xs = [k / 200 for k in range(10, 601)]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.plot(xs, [x - 1 for x in xs], color=ORANGE, linewidth=2.5, linestyle="--", label="the line x − 1")
    ax.plot(xs, [math.log(x) for x in xs], color=BLUE, linewidth=2.5, label="the curve ln x")
    ax.fill_between(xs, [math.log(x) for x in xs], [x - 1 for x in xs], color=GREY, alpha=0.2,
                    label="gap (x − 1) − ln x, never negative")
    ax.plot([1], [0], marker="o", markersize=10, color=RED, zorder=3)
    ax.annotate("they touch only at x = 1\n(both are 0, both have slope 1)", xy=(1, 0), xytext=(1.45, -1.6),
                fontsize=11, arrowprops=dict(arrowstyle="->", color="black"))
    gap = (x_mark - 1) - math.log(x_mark)
    ax.vlines(x_mark, math.log(x_mark), x_mark - 1, color=RED, linewidth=2)
    ax.annotate(f"at x = {x_mark:g} the gap is {gap:.3f}", xy=(x_mark, (math.log(x_mark) + x_mark - 1) / 2),
                xytext=(0.12, 0.9), fontsize=11, arrowprops=dict(arrowstyle="->", color="black"))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlim(0, 3)
    ax.set_ylim(-3, 2.2)
    ax.set_xlabel("x (a positive number; in Gibbs' proof x = q_i / p_i)", fontsize=12)
    ax.set_ylabel("value", fontsize=12)
    ax.set_title("ln x ≤ x − 1 for every x > 0, with equality only at x = 1", fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _coin_entropy(plt, path: Path, b1: float = 0.5, b2: float = 1.0, lam: float = 0.5, mark: float = 0.9) -> Path:
    """Entropy of a coin against its bias, with one chord that shows concavity."""
    xs = [k / 1000 for k in range(0, 1001)]
    ys = [_entropy_bits([x, 1 - x]) for x in xs]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.plot(xs, ys, color=BLUE, linewidth=2.5, label="H(b) = b log2(1/b) + (1 − b) log2(1/(1 − b))")
    h1, h2 = _entropy_bits([b1, 1 - b1]), _entropy_bits([b2, 1 - b2])
    bm = lam * b1 + (1 - lam) * b2
    hm = _entropy_bits([bm, 1 - bm])
    chord = lam * h1 + (1 - lam) * h2
    ax.plot([b1, b2], [h1, h2], color=ORANGE, linewidth=2, linestyle="--", marker="s", markersize=8,
            label="chord: averages of the two entropies")
    ax.plot([bm], [hm], marker="o", markersize=10, color=RED, zorder=3)
    ax.plot([bm], [chord], marker="x", markersize=10, markeredgewidth=2.5, color="black", zorder=3)
    ax.vlines(bm, chord, hm, color=RED, linewidth=2)
    ax.annotate(f"entropy of the mixture\nH({bm:g}) = {hm:.3f} bits", xy=(bm, hm), xytext=(min(bm + 0.04, 0.72), min(hm + 0.12, 1.0)),
                fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate(f"average of the entropies\n= {chord:.3f} bits", xy=(bm, chord), xytext=(max(bm - 0.36, 0.02), max(chord - 0.3, 0.03)),
                fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    hmark = _entropy_bits([mark, 1 - mark])
    ax.plot([mark], [hmark], marker="^", markersize=9, color=GREEN, zorder=3)
    ax.annotate(f"b = {mark:g}: {hmark:.3f} bits", xy=(mark, hmark), xytext=(min(mark + 0.03, 0.93), hmark + 0.3), fontsize=10.5,
                ha="center", arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate("fair coin: 1 bit (the maximum)", xy=(0.5, 1.0), xytext=(0.08, 1.07), fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1.18)
    ax.set_xlabel("b = probability of heads", fontsize=12)
    ax.set_ylabel("entropy in bits", fontsize=12)
    ax.set_title("A coin's entropy: 0 when the outcome is certain, 1 bit when fair; the curve lies above every chord",
                 fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _kl_bars(plt, path: Path, p=(0.5, 0.25, 0.125, 0.125), q=(0.125, 0.5, 0.125, 0.25)) -> Path:
    """Top: bars for p and q. Bottom: each outcome's contribution to D(p||q) and to D(q||p), in bits."""
    n = len(p)
    xs = list(range(1, n + 1))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for col, (first, second, a_name, b_name) in enumerate(((p, q, "p", "q"), (q, p, "q", "p"))):
        top, bottom = axes[0][col], axes[1][col]
        top.bar([x - 0.2 for x in xs], first, width=0.4, color=BLUE, hatch="//", edgecolor="black",
                label=f"{a_name}: the weights (what happens)")
        top.bar([x + 0.2 for x in xs], second, width=0.4, color=ORANGE, hatch="..", edgecolor="black",
                label=f"{b_name}: the prediction (inside the log)")
        for x, a, b in zip(xs, first, second):
            top.text(x - 0.2, a + 0.015, f"{a:g}", ha="center", fontsize=9)
            top.text(x + 0.2, b + 0.015, f"{b:g}", ha="center", fontsize=9)
        top.set_ylim(0, max(max(p), max(q)) + 0.28)
        top.set_xticks(xs)
        top.set_ylabel("probability", fontsize=11)
        top.set_title(f"direction D({a_name} || {b_name})", fontsize=12)
        top.legend(loc="upper right", fontsize=9)
        terms = [a * math.log2(a / b) if a > 0 else 0.0 for a, b in zip(first, second)]
        colours = [GREEN if t >= 0 else RED for t in terms]
        hatches = ["" if t >= 0 else "xx" for t in terms]
        bars = bottom.bar(xs, terms, width=0.55, color=colours, edgecolor="black")
        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)
        for x, t in zip(xs, terms):
            bottom.text(x, t + (0.04 if t >= 0 else -0.11), f"{t:+.3f}", ha="center", fontsize=10)
        bottom.axhline(0, color="black", linewidth=0.8)
        lo, hi = min(terms + [0.0]), max(terms + [0.0])
        bottom.set_ylim(lo - 0.25, hi + 0.3)
        bottom.set_xticks(xs)
        bottom.set_xlabel("outcome", fontsize=11)
        bottom.set_ylabel(f"{a_name}_i × log2({a_name}_i / {b_name}_i)  in bits", fontsize=10)
        bottom.set_title(f"contributions (crossed bars are negative); total = {sum(terms):.3f} bits", fontsize=11)
        bottom.grid(axis="y", alpha=0.3)
    fig.suptitle("KL divergence has a direction: the same two distributions, two different totals", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _kl_scatter(plt, path: Path, n: int = 2000, k: int = 3, seed: int = 72) -> Path:
    """D(p||q) against D(q||p) for random pairs: never negative, rarely equal."""
    import numpy as np

    gen = np.random.default_rng(seed)
    P = gen.dirichlet(np.ones(k), size=n)
    Q = gen.dirichlet(np.ones(k), size=n)
    forward = (P * (np.log(P) - np.log(Q))).sum(axis=1)
    backward = (Q * (np.log(Q) - np.log(P))).sum(axis=1)
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    ax.scatter(forward, backward, s=7, color=BLUE, alpha=0.45, label=f"{n} random pairs on {k} outcomes")
    top = 4.0
    ax.plot([0, top], [0, top], color=RED, linestyle="--", linewidth=2, label="equal in both directions")
    ax.set_xlim(-0.15, top)
    ax.set_ylim(-0.15, top)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("D(p || q) in nats", fontsize=12)
    ax.set_ylabel("D(q || p) in nats", fontsize=12)
    ax.set_title(f"No point is left of or below zero (smallest values {forward.min():.4f} and {backward.min():.4f});\n"
                 "few points lie on the dashed line", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _loss_vs_prob(plt, path: Path, token_probs=(0.5, 0.25, 0.0625), ppl: float = 20.0) -> Path:
    """Loss -ln(p) against the probability the model gave to the correct token."""
    xs = [k / 1000 for k in range(10, 1001)]
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.plot(xs, [math.log(1 / x) for x in xs], color=BLUE, linewidth=2.5, label="loss of one token = −ln p(correct)")
    for i, t in enumerate(token_probs, start=1):
        loss = math.log(1 / t)
        ax.plot([t], [loss], marker="o", markersize=9, color=RED, zorder=3)
        ax.annotate(f"token {i}: p = {t:g}, loss {loss:.3f}", xy=(t, loss), xytext=(t + 0.1, loss + 0.35), fontsize=10.5,
                    arrowprops=dict(arrowstyle="->", color="black"))
    mean = sum(math.log(1 / t) for t in token_probs) / len(token_probs)
    ax.axhline(mean, color=GREEN, linestyle="--", linewidth=2,
               label=f"mean loss of the marked tokens = {mean:.3f} nats (perplexity {math.exp(mean):.2f})")
    ax.plot([math.exp(-mean)], [mean], marker="D", markersize=8, color=GREEN, zorder=3)
    ax.axhline(math.log(ppl), color=ORANGE, linestyle=":", linewidth=2.5,
               label=f"loss ln {ppl:g} = {math.log(ppl):.3f} nats, the level of perplexity {ppl:g}")
    ax.plot([1 / ppl], [math.log(ppl)], marker="s", markersize=8, color=ORANGE, zorder=3)
    ax.annotate(f"p = 1/{ppl:g}", xy=(1 / ppl, math.log(ppl)), xytext=(1 / ppl + 0.03, math.log(ppl) + 0.5), fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 4.8)
    ax.set_xlabel("probability the model gave to the correct token", fontsize=12)
    ax.set_ylabel("loss in nats", fontsize=12)
    ax.set_title("Cross-entropy loss of one token: 0 at p = 1, steep near p = 0", fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _smoothing_floor(plt, path: Path, K: int = 4, eps: float = 0.1) -> Path:
    """Plain and label-smoothed loss against p(correct); the smoothed loss has a floor above zero."""
    correct = 1 - eps + eps / K
    other = eps / K
    floor = -correct * math.log(correct) - (K - 1) * other * math.log(other)
    xs = [k / 2000 for k in range(500, 2000)]
    plain = [math.log(1 / x) for x in xs]
    smooth = [-correct * math.log(x) - (K - 1) * other * math.log((1 - x) / (K - 1)) for x in xs]
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.plot(xs, plain, color=BLUE, linewidth=2.5, linestyle="--", label="plain loss (one-hot target): −ln p(correct)")
    ax.plot(xs, smooth, color=RED, linewidth=2.5, label=f"smoothed loss (target {correct:g} / {other:g} each)")
    ax.axhline(floor, color=GREY, linestyle=":", linewidth=2, label=f"floor = entropy of the smoothed target = {floor:.4f} nats")
    ax.plot([correct], [floor], marker="o", markersize=10, color=RED, zorder=3)
    ax.annotate(f"minimum at p(correct) = {correct:g}:\nthe prediction equals the target", xy=(correct, floor),
                xytext=(correct - 0.42, floor + 0.55), fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate("the plain loss keeps falling to 0;\nthe smoothed loss turns back up", xy=(0.995, smooth[-10]),
                xytext=(0.62, 1.15), fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlim(0.25, 1.01)
    ax.set_ylim(0, 1.5)
    ax.set_xlabel("probability the model gives to the correct class (the rest is shared equally)", fontsize=11.5)
    ax.set_ylabel("loss in nats", fontsize=12)
    ax.set_title(f"Label smoothing (K = {K}, ε = {eps:g}) moves the target, so the lowest possible loss is no longer 0",
                 fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", fontsize=9.5)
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
        _surprise(plt, outdir / "072_surprise.png"),
        _log_tangent(plt, outdir / "072_log_tangent.png"),
        _coin_entropy(plt, outdir / "072_coin_entropy.png"),
        _kl_bars(plt, outdir / "072_kl_bars.png"),
        _kl_scatter(plt, outdir / "072_kl_scatter.png"),
        _loss_vs_prob(plt, outdir / "072_loss_vs_prob.png"),
        _smoothing_floor(plt, outdir / "072_smoothing_floor.png"),
    ]
