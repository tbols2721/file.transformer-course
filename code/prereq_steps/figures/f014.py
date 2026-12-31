"""f014.py -- figures for prereq lesson 014 (exponential functions and logarithms).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#555555"


def _power_vs_exponential(plt, np, outdir: Path) -> Path:
    xs = np.linspace(0.0, 10.0, 400)
    ks = np.arange(0, 11)
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.plot(xs, xs**2, color=BLUE, linewidth=2.4, label="x²: the input is the base")
    ax.plot(ks, ks**2, linestyle="none", marker="o", color=BLUE, markersize=7)
    ax.plot(xs, 2.0**xs, color=RED, linestyle="--", linewidth=2.4, label="2ˣ: the input is the exponent")
    ax.plot(ks, 2.0**ks, linestyle="none", marker="s", color=RED, markersize=7)
    ax.annotate("equal at x = 2 and x = 4\n(4 and 16)", xy=(4, 16), xytext=(0.6, 330), fontsize=11,
                arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate("x = 10:  2ˣ = 1024", xy=(10, 1024), xytext=(5.6, 960), fontsize=11,
                arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate("x = 10:  x² = 100", xy=(10, 100), xytext=(6.6, 330), fontsize=11,
                arrowprops=dict(arrowstyle="->", color=GREY))
    ax.set_xlabel("input x", fontsize=13)
    ax.set_ylabel("output", fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title("Same two symbols, different roles: after x = 4 the exponential pulls away", fontsize=13)
    fig.tight_layout()
    path = outdir / "014_power_vs_exponential.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _add_vs_multiply(plt, np, outdir: Path) -> Path:
    ks = np.arange(0, 26)
    add = 100 + 20 * ks
    mul = 100 * 1.2**ks
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    for ax, log_axis in zip(axes, (False, True)):
        ax.plot(ks, add, marker="o", color=BLUE, linewidth=1.8, markersize=5, label="add 20 each step: 100 + 20k")
        ax.plot(ks, mul, marker="s", color=RED, linestyle="--", linewidth=1.8, markersize=5,
                label="multiply by 1.2 each step: 100·1.2ᵏ")
        ax.set_xlabel("step k", fontsize=12)
        ax.grid(True, which="both" if log_axis else "major", alpha=0.3)
        if log_axis:
            ax.set_yscale("log")
            ax.set_ylabel("value (logarithmic axis)", fontsize=12)
            ax.set_title("Logarithmic vertical axis:\nthe multiplying rule is the straight line", fontsize=12)
        else:
            ax.set_ylabel("value (ordinary axis)", fontsize=12)
            ax.set_title("Ordinary vertical axis:\nthe adding rule is the straight line", fontsize=12)
        ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    path = outdir / "014_add_vs_multiply.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _exp_log_mirror(plt, np, outdir: Path) -> Path:
    xs = np.linspace(-3.0, 3.25, 400)
    ys = np.linspace(2.0**-3, 9.5, 400)
    fig, ax = plt.subplots(figsize=(7.4, 7.0))
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.plot(xs, 2.0**xs, color=RED, linewidth=2.4, label="y = 2ˣ: exponent in, value out")
    ax.plot(ys, np.log2(ys), color=BLUE, linestyle="--", linewidth=2.4, label="y = log₂(x): value in, exponent out")
    ax.plot([-3, 9.5], [-3, 9.5], color=GREY, linestyle=":", linewidth=1.5, label="mirror line y = x")
    pairs = [(3, 8), (0, 1), (-2, 0.25)]
    for a, b in pairs:
        ax.plot([a], [b], marker="s", color=RED, markersize=9)
        ax.plot([b], [a], marker="o", color=BLUE, markersize=9)
        ax.plot([a, b], [b, a], color=GREY, linewidth=0.9)
    ax.annotate("(3, 8):  2³ = 8", xy=(3, 8), xytext=(-2.6, 8.2), fontsize=11, arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate("(8, 3):  log₂(8) = 3", xy=(8, 3), xytext=(4.6, 1.2), fontsize=11, arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate("(0, 1):  2⁰ = 1", xy=(0, 1), xytext=(-2.9, 2.6), fontsize=11, arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate("(1, 0):  log₂(1) = 0", xy=(1, 0), xytext=(2.2, -0.9), fontsize=11, arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate("log₂ has no value\nat or left of x = 0", xy=(0.02, -2.7), xytext=(-2.95, -2.2), fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color=GREY))
    ax.set_xlim(-3.2, 9.6)
    ax.set_ylim(-3.2, 9.6)
    ax.set_aspect("equal")
    ax.set_xlabel("input", fontsize=13)
    ax.set_ylabel("output", fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=11)
    ax.set_title("A logarithm is the exponential read backwards:\nswap the two coordinates of every point", fontsize=13)
    fig.tight_layout()
    path = outdir / "014_exp_log_mirror.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _slide_rule(plt, np, outdir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11.0, 4.2))
    ax.plot([0, 1], [0, 0], color="black", linewidth=2)
    for v in range(1, 11):
        pos = math.log10(v)
        ax.plot([pos, pos], [-0.06, 0.06], color="black", linewidth=1.5)
        ax.text(pos, -0.17, str(v), ha="center", fontsize=12)
    ax.text(0.5, -0.33, "each number v is drawn at the distance log₁₀(v) from the mark for 1", ha="center", fontsize=11)
    a, b = math.log10(2), math.log10(3)
    ax.annotate("", xy=(a, 0.22), xytext=(0, 0.22), arrowprops=dict(arrowstyle="->", color=BLUE, linewidth=2.5))
    ax.text(a / 2, 0.28, "log₁₀(2) ≈ 0.301", ha="center", fontsize=11)
    ax.annotate("", xy=(a + b, 0.22), xytext=(a, 0.22),
                arrowprops=dict(arrowstyle="->", color=RED, linewidth=2.5, linestyle="--"))
    ax.text(a + b / 2, 0.28, "log₁₀(3) ≈ 0.477", ha="center", fontsize=11)
    ax.annotate("", xy=(a + b, 0.50), xytext=(0, 0.50), arrowprops=dict(arrowstyle="->", color=GREEN, linewidth=2.5))
    ax.text((a + b) / 2, 0.56, "log₁₀(6) ≈ 0.778 = 0.301 + 0.477", ha="center", fontsize=11)
    ax.plot([a + b, a + b], [0.06, 0.50], color=GREY, linestyle=":", linewidth=1.2)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.42, 0.72)
    ax.axis("off")
    ax.set_title("Adding lengths on a logarithmic ruler multiplies the numbers: 2 × 3 = 6", fontsize=13)
    fig.tight_layout()
    path = outdir / "014_log_ruler.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _threshold(plt, np, outdir: Path) -> Path:
    xs = np.linspace(0.0, 5.0, 300)
    ks = np.arange(0, 6)
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.plot(xs, 100 * 2.0**xs, color=GREY, linestyle=":", linewidth=1.5, label="100·2ˣ for real x (a guide, not data)")
    ax.plot(ks, 100 * 2.0**ks, linestyle="none", marker="o", color=BLUE, markersize=10,
            label="the counts at whole steps k = 0, 1, …, 5")
    ax.axhline(1000, color=RED, linestyle="--", linewidth=1.8, label="threshold 1000")
    x_star = math.log2(10)
    ax.axvline(x_star, color=GREEN, linestyle="-.", linewidth=1.8, label="x = log₂(10) ≈ 3.32: not a whole step")
    ax.annotate("k = 3: 800, still below", xy=(3, 800), xytext=(0.4, 1250), fontsize=11,
                arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate("k = 4: 1600, first at or above\n4 = ceiling of 3.32", xy=(4, 1600), xytext=(0.9, 1950), fontsize=11,
                arrowprops=dict(arrowstyle="->", color=GREY))
    for k in ks:
        ax.text(k + 0.08, 100 * 2.0**k - 140, str(100 * 2**k), fontsize=10)
    ax.set_xlabel("step k", fontsize=13)
    ax.set_ylabel("count", fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=10.5)
    ax.set_title("A threshold over whole steps: solve with a logarithm, then round up and check", fontsize=13)
    fig.tight_layout()
    path = outdir / "014_threshold.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def underflow_series(p: float = 0.1, n_max: int = 400):
    """(ns, float products, sums of logs) for n factors of p, by repeated multiplication and repeated addition."""
    ns, products, sums = [], [], []
    product, log_sum = 1.0, 0.0
    for n in range(1, n_max + 1):
        product *= p
        log_sum += math.log(p)
        ns.append(n)
        products.append(product)
        sums.append(log_sum)
    return ns, products, sums


def _underflow(plt, np, outdir: Path) -> Path:
    ns, products, sums = underflow_series()
    first_zero = next(n for n, v in zip(ns, products) if v == 0.0)
    alive = [(n, v) for n, v in zip(ns, products) if v > 0.0]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
    ax = axes[0]
    ax.semilogy([n for n, _ in alive], [v for _, v in alive], color=RED, linewidth=2.4,
                label="product of n probabilities of 0.1")
    ax.axhline(1e-320, color=GREY, linestyle=":", linewidth=1.5)
    ax.text(8, 1e-312, "the float range ends near here\n(smallest positive float: 5e-324)", fontsize=10.5)
    ax.axvspan(first_zero, 400, facecolor=ORANGE, alpha=0.35, hatch="//", edgecolor=GREY)
    ax.text((first_zero + 400) / 2, 1e-150, f"from n = {first_zero}\nthe float is\nexactly 0.0", ha="center", fontsize=11)
    ax.set_ylim(1e-322, 10)
    ax.set_xlim(0, 400)
    ax.set_xlabel("number of tokens n", fontsize=12)
    ax.set_ylabel("probability of the sequence (logarithmic axis)", fontsize=11)
    ax.set_title("Multiplying probabilities:\nthe float runs out of range and becomes 0.0", fontsize=12)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(loc="upper right", fontsize=10)
    ax = axes[1]
    ax.plot(ns, sums, color=BLUE, linewidth=2.4, label="sum of n copies of ln(0.1)")
    ax.plot([first_zero], [sums[first_zero - 1]], marker="o", color="black", markersize=8)
    ax.annotate(f"n = {first_zero}: {sums[first_zero - 1]:.1f}\nnothing special happens", xy=(first_zero, sums[first_zero - 1]),
                xytext=(120, -850), fontsize=11, arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate(f"n = 400: {sums[-1]:.1f}", xy=(400, sums[-1]), xytext=(215, -330), fontsize=11,
                arrowprops=dict(arrowstyle="->", color=GREY))
    ax.set_xlim(0, 400)
    ax.set_xlabel("number of tokens n", fontsize=12)
    ax.set_ylabel("log-probability of the sequence (ordinary axis)", fontsize=11)
    ax.set_title("Adding log-probabilities:\nan ordinary number at every length", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    path = outdir / "014_underflow.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _neg_log(plt, np, outdir: Path) -> Path:
    ps = np.linspace(0.004, 1.0, 600)
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.plot(ps, -np.log(ps), color=BLUE, linewidth=2.4, label="loss = −ln(p), p = probability given to the correct answer")
    marks = [(1.0, "p = 1: loss 0", (0.80, 0.95)),
             (0.6652, "p = 0.665: loss 0.408", (0.56, 1.75)),
             (1 / 3, "p = 1/3 (uniform over 3): loss ln 3 ≈ 1.099", (0.42, 2.6)),
             (0.09, "p = 0.090: loss 2.408", (0.2, 3.7)),
             (0.01, "p = 0.01: loss 4.605", (0.12, 4.8))]
    for p, label, where in marks:
        ax.plot([p], [-math.log(p)], marker="o", color=RED, markersize=9)
        ax.annotate(label, xy=(p, -math.log(p)), xytext=where, fontsize=10.5, arrowprops=dict(arrowstyle="->", color=GREY))
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(-0.2, 5.8)
    ax.set_xlabel("probability p given to the correct answer", fontsize=12)
    ax.set_ylabel("cross-entropy loss, in nats", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=10.5)
    ax.set_title("The loss −ln(p): zero when sure and right, without bound as p goes to 0", fontsize=13)
    fig.tight_layout()
    path = outdir / "014_neg_log.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def noam_lr(step, d_model=512, warmup=4000):
    """The learning-rate schedule of 'Attention Is All You Need', equation (3)."""
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


def _schedule(plt, np, outdir: Path) -> Path:
    steps = np.unique(np.round(np.logspace(0, 5, 400)).astype(int))
    lrs = np.array([noam_lr(int(s)) for s in steps])
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
    for ax, loglog in zip(axes, (False, True)):
        ax.plot(steps, lrs, color=BLUE, linewidth=2.4, label="learning rate, d_model = 512, warmup = 4000")
        ax.plot([4000], [noam_lr(4000)], marker="s", color=RED, markersize=9, linestyle="none",
                label="peak at step 4000: 6.99e-4")
        ax.set_xlabel("training step" + (" (logarithmic axis)" if loglog else ""), fontsize=12)
        ax.set_ylabel("learning rate" + (" (logarithmic axis)" if loglog else ""), fontsize=12)
        ax.grid(True, which="major", alpha=0.3)
        if loglog:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title("Both axes logarithmic: two straight lines,\nslope +1 (warm-up) then slope −1/2 (decay)", fontsize=12)
            ax.legend(loc="lower center", fontsize=10)
        else:
            ax.set_title("Ordinary axes: a spike near zero\nand a long curve", fontsize=12)
            ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    path = outdir / "014_schedule.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _power_vs_exponential(plt, np, outdir),
        _add_vs_multiply(plt, np, outdir),
        _exp_log_mirror(plt, np, outdir),
        _slide_rule(plt, np, outdir),
        _threshold(plt, np, outdir),
        _underflow(plt, np, outdir),
        _neg_log(plt, np, outdir),
        _schedule(plt, np, outdir),
    ]
