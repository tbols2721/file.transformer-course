"""f044.py -- figures for prereq lesson 044 (the fundamental theorem and integration methods).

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


def _midpoint(f, a, b, n=2000):
    width = (b - a) / n
    return sum(f(a + (k + 0.5) * width) for k in range(n)) * width


def _accumulation(plt, path: Path, x: float = 0.7, h: float = 0.4) -> Path:
    """Left: the rate with the area up to x and the strip from x to x+h. Right: the accumulation function."""
    import numpy as np

    def f(t):
        return np.exp(-t * t)

    def G(v):
        return _midpoint(lambda t: math.exp(-t * t), 0.0, v)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    ax = axes[0]
    ts = np.linspace(0, 1.6, 400)
    ax.plot(ts, f(ts), color="black", linewidth=2, label="rate f(t) = exp(−t²)")
    left = np.linspace(0, x, 200)
    ax.fill_between(left, f(left), 0, facecolor=BLUE, alpha=0.45, hatch="//", edgecolor="black",
                    label=f"G(x): area from 0 to x = {G(x):.3f}")
    lo, hi = min(x, x + h), max(x, x + h)
    strip = np.linspace(lo, hi, 100)
    ax.fill_between(strip, f(strip), 0, facecolor=ORANGE, alpha=0.6, hatch="..", edgecolor="black",
                    label=f"strip: G(x+h) − G(x) = {G(x + h) - G(x):.3f}")
    average = (G(x + h) - G(x)) / h
    ax.plot([lo, hi], [average, average], color=RED, linestyle="--", linewidth=2.2,
            label=f"strip ÷ h = average height {average:.3f}")
    ax.plot([x], [f(x)], marker="o", color="black", markersize=8)
    ax.annotate(f"f(x) = {f(x):.3f}", xy=(x, f(x)), xytext=(x - 0.42, f(x) + 0.2), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"), bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xticks([0, x, x + h])
    ax.set_xticklabels(["0", f"x = {x:g}", f"x + h = {x + h:g}"])
    ax.set_xlabel("t (the integration variable)", fontsize=11)
    ax.set_ylabel("rate", fontsize=11)
    ax.set_ylim(0, 1.45)
    ax.set_xlim(0, 1.6)
    ax.legend(fontsize=9.3, loc="upper right")
    ax.set_title("The strip's area is h × (an average height of f on the strip)", fontsize=11)
    ax2 = axes[1]
    xs = np.linspace(0, 1.6, 60)
    gs = np.array([G(v) for v in xs])
    ax2.plot(xs, gs, color="black", linewidth=2, label="accumulation G(x) = ∫₀ˣ f(t) dt")
    gx, gxh = G(x), G(x + h)
    ax2.plot([x, x + h], [gx, gxh], color=RED, linestyle="--", marker="s", linewidth=2,
             label=f"secant: slope {average:.3f} (the average height)")
    tx = np.array([x - 0.45, x + 0.6])
    ax2.plot(tx, gx + f(x) * (tx - x), color=BLUE, linestyle=":", linewidth=2.4,
             label=f"tangent at x: slope f(x) = {f(x):.3f}")
    ax2.plot([x], [gx], marker="o", color="black", markersize=8)
    ax2.set_xticks([0, x, x + h])
    ax2.set_xticklabels(["0", f"x = {x:g}", f"x + h = {x + h:g}"])
    ax2.set_xlabel("x (the upper limit)", fontsize=11)
    ax2.set_ylabel("accumulated amount G(x)", fontsize=11)
    ax2.set_xlim(0, 1.6)
    ax2.legend(fontsize=9.3, loc="lower right")
    ax2.set_title("As h → 0 the secant slope tends to f(x): G′(x) = f(x)", fontsize=11)
    fig.suptitle("Accumulating a continuous rate gives a function whose slope is that rate", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _corner(plt, path: Path) -> Path:
    """A rate with a jump: its accumulation is continuous but has a corner at the jump."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.plot([0, 0.5], [0, 0], color="black", linewidth=3)
    ax.plot([0.5, 1], [1, 1], color="black", linewidth=3)
    ax.plot([0.5], [0], marker="o", markerfacecolor="white", markeredgecolor="black", markersize=10, zorder=5)
    ax.plot([0.5], [1], marker="o", color="black", markersize=10, zorder=5)
    ax.set_title("Rate f: 0 before t = 1/2, then 1 (a jump)", fontsize=11)
    ax.set_xlabel("t", fontsize=11)
    ax.set_ylabel("f(t)", fontsize=11)
    ax.set_ylim(-0.2, 1.4)
    ax2 = axes[1]
    ax2.plot([0, 0.5, 1], [0, 0, 0.5], color="black", linewidth=3)
    ax2.plot([0.5], [0], marker="o", color=RED, markersize=10, zorder=5)
    ax2.annotate("corner: slope 0 from the left,\nslope 1 from the right;\nno derivative here", xy=(0.5, 0),
                 xytext=(0.05, 0.3), fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    ax2.set_title("Accumulation G(x) = ∫₀ˣ f: continuous, with a corner", fontsize=11)
    ax2.set_xlabel("x", fontsize=11)
    ax2.set_ylabel("G(x)", fontsize=11)
    ax2.set_ylim(-0.08, 0.6)
    for a in axes:
        a.set_xticks([0, 0.5, 1])
        a.set_xticklabels(["0", "1/2", "1"])
        a.grid(True, alpha=0.3)
    fig.suptitle("Where the rate is not continuous, G′ = f can fail: the theorem needs continuity at the point",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _evaluation(plt, path: Path, constants=(0.0, 0.3, -0.2)) -> Path:
    """Left: the area under x*x on [0, 1]. Right: antiderivatives x^3/3 + C all rise by the same 1/3."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    xs = np.linspace(0, 1, 200)
    ax = axes[0]
    ax.plot(xs, xs ** 2, color="black", linewidth=2)
    ax.fill_between(xs, xs ** 2, 0, facecolor=BLUE, alpha=0.45, hatch="//", edgecolor="black")
    ax.text(0.72, 0.16, "∫₀¹ x² dx = 1/3", ha="center", fontsize=12, bbox=dict(facecolor="white", edgecolor="none"))
    ax.set_title("The accumulation: area under f(x) = x²", fontsize=11)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("f(x)", fontsize=11)
    ax2 = axes[1]
    styles = ["-", "--", ":"]
    colours = [BLUE, RED, GREEN]
    for C, line, colour in zip(constants, styles, colours):
        ax2.plot(xs, xs ** 3 / 3 + C, color=colour, linestyle=line, linewidth=2.2, label=f"F(x) = x³/3 + ({C:g})")
        ax2.annotate("", xy=(1.0, 1 / 3 + C), xytext=(1.0, C), arrowprops=dict(arrowstyle="<->", color=colour))
        ax2.plot([0, 1], [C, C], color=colour, linewidth=0.8, linestyle=line)
        ax2.text(1.03, C + 1 / 6, "1/3", fontsize=10.5, color=colour, va="center")
    ax2.set_xlim(0, 1.15)
    ax2.set_title("Every antiderivative rises by F(1) − F(0) = 1/3", fontsize=11)
    ax2.set_xlabel("x", fontsize=11)
    ax2.set_ylabel("F(x)", fontsize=11)
    ax2.legend(fontsize=9.5, loc="upper left")
    fig.suptitle("Evaluation: the definite integral equals the rise of any antiderivative; the constant cancels",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _substitution(plt, path: Path, pieces: int = 4) -> Path:
    """The integral of 2t/(1+t^2) on [0, 1] and of 1/u on [1, 2]: matching pieces have equal areas."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    colours = [BLUE, ORANGE, GREEN, PURPLE, RED, GREY]
    hatches = ["//", "..", "xx", "\\\\", "--", "++"]
    ts = np.linspace(0, 1, 300)
    us = np.linspace(1, 2, 300)
    axes[0].plot(ts, 2 * ts / (1 + ts ** 2), color="black", linewidth=2)
    axes[1].plot(us, 1 / us, color="black", linewidth=2)
    for k in range(pieces):
        t0, t1 = k / pieces, (k + 1) / pieces
        u0, u1 = 1 + t0 ** 2, 1 + t1 ** 2
        area = math.log(u1) - math.log(u0)
        seg_t = np.linspace(t0, t1, 60)
        seg_u = np.linspace(u0, u1, 60)
        c, hch = colours[k % 6], hatches[k % 6]
        axes[0].fill_between(seg_t, 2 * seg_t / (1 + seg_t ** 2), 0, facecolor=c, alpha=0.5, hatch=hch, edgecolor="black")
        axes[1].fill_between(seg_u, 1 / seg_u, 0, facecolor=c, alpha=0.5, hatch=hch, edgecolor="black")
        if pieces <= 6:
            axes[0].text((t0 + t1) / 2, 0.08 + 0.1 * (k % 2), f"{k + 1}: {area:.3f}", ha="center", fontsize=10,
                         bbox=dict(facecolor="white", edgecolor="none", pad=1))
            axes[1].text((u0 + u1) / 2, 0.08 + 0.1 * (k % 2), f"{k + 1}: {area:.3f}", ha="center", fontsize=10,
                         bbox=dict(facecolor="white", edgecolor="none", pad=1))
    axes[0].set_title("In t: ∫₀¹ 2t/(1+t²) dt, equal widths in t", fontsize=11)
    axes[0].set_xlabel("t", fontsize=11)
    axes[0].set_ylabel("2t/(1+t²)", fontsize=11)
    axes[0].set_ylim(0, 1.15)
    axes[1].set_title("In u = 1+t²: ∫₁² (1/u) du, widths stretched by g′(t) = 2t", fontsize=11)
    axes[1].set_xlabel("u", fontsize=11)
    axes[1].set_ylabel("1/u", fontsize=11)
    axes[1].set_ylim(0, 1.15)
    fig.suptitle("Substitution: piece k in t and piece k in u have the same area; both totals are ln 2 ≈ 0.693",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _parts_rectangle(plt, path: Path) -> Path:
    """The curve (u, v) = (x, e^x) for x in [0, 1]: the two integrals of the parts formula fill a difference of rectangles."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    xs = np.linspace(0, 1, 200)
    u, v = xs, np.exp(xs)
    ax.fill_between(u, v, 0, facecolor=BLUE, alpha=0.45, hatch="//", edgecolor="black",
                    label="∫ v du = ∫₀¹ eˣ·1 dx = e − 1 ≈ 1.718")
    ax.fill_betweenx(v, u, 0, facecolor=ORANGE, alpha=0.6, hatch="..", edgecolor="black",
                     label="∫ u dv = ∫₀¹ x·eˣ dx = 1")
    ax.plot(u, v, color="black", linewidth=2.5, label="the path (u, v) = (x, eˣ), x from 0 to 1")
    ax.plot([0, 1], [1, math.e], linestyle="none", marker="o", color="black", markersize=8)
    ax.text(0.03, 1.13, "start (0, 1)", fontsize=10, va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(0.97, math.e + 0.04, "end (1, e)", fontsize=10, ha="right", va="bottom")
    ax.plot([0, 1, 1], [math.e, math.e, 0], color="black", linestyle="--", linewidth=1.2)
    ax.text(0.4, 0.8, "below the path", ha="center", fontsize=11, bbox=dict(facecolor="white", edgecolor="none"))
    ax.text(0.27, 2.25, "left of\nthe path", ha="center", fontsize=11, bbox=dict(facecolor="white", edgecolor="none"))
    ax.set_xlim(0, 1.12)
    ax.set_ylim(0, 3.15)
    ax.set_xlabel("u = x", fontsize=11)
    ax.set_ylabel("v = eˣ", fontsize=11)
    ax.set_title("Integration by parts as areas:\nbig rectangle u(1)v(1) = e, minus start rectangle u(0)v(0) = 0,\n"
                 "equals the two shaded regions: e = 1 + (e − 1)", fontsize=11)
    ax.legend(fontsize=9.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _improper(plt, path: Path) -> Path:
    """Truncated integrals against the cutoff: some level off (converge), some keep growing (diverge)."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    eps = np.logspace(-8, 0, 200)
    ax = axes[0]
    ax.semilogx(eps, 2 - 2 * np.sqrt(eps), color=BLUE, linewidth=2.4, label="∫ x^(−1/2) dx on [ε, 1] = 2 − 2√ε")
    ax.semilogx(eps, -np.log(eps), color=RED, linewidth=2.4, linestyle="--", label="∫ (1/x) dx on [ε, 1] = −ln ε")
    ax.axhline(2, color=BLUE, linewidth=1, linestyle=":")
    ax.text(1e-4, 2.7, "levels off at 2 (converges)", color=BLUE, fontsize=10)
    ax.text(1e-5, 6.5, "keeps growing (diverges)", color=RED, fontsize=10)
    ax.invert_xaxis()
    ax.set_xlabel("lower cutoff ε (logarithmic axis; ε shrinks to the right)", fontsize=10.5)
    ax.set_ylabel("value of the truncated integral", fontsize=10.5)
    ax.set_title("Unbounded near 0: the cutoff ε → 0+", fontsize=11)
    ax.legend(fontsize=9.5, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax2 = axes[1]
    R = np.logspace(0, 8, 200)
    ax2.semilogx(R, 1 - 1 / R, color=BLUE, linewidth=2.4, label="p = 2: 1 − 1/R")
    ax2.semilogx(R, np.log(R), color=RED, linewidth=2.4, linestyle="--", label="p = 1: ln R")
    ax2.semilogx(R, np.minimum(2 * np.sqrt(R) - 2, 25), color=GREEN, linewidth=2.4, linestyle=":",
                 label="p = 1/2: 2√R − 2 (leaves the plot)")
    ax2.axhline(1, color=BLUE, linewidth=1, linestyle=":")
    ax2.text(2e4, 1.7, "levels off at 1 (converges)", color=BLUE, fontsize=10)
    ax2.set_ylim(0, 20)
    ax2.set_xlabel("upper cutoff R (logarithmic axis)", fontsize=10.5)
    ax2.set_ylabel("value of ∫ x^(−p) dx on [1, R]", fontsize=10.5)
    ax2.set_title("Infinite interval: the cutoff R → ∞", fontsize=11)
    ax2.legend(fontsize=9.5, loc="upper left")
    ax2.grid(True, alpha=0.3)
    fig.suptitle("An improper integral is the limit of truncated integrals, when that limit is finite", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _principal_value(plt, path: Path, eps: float = 0.15) -> Path:
    """1/x on [-1, 1] with a symmetric cut and with an asymmetric cut: the sums differ."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for ax, right_cut, label in zip(axes, (eps, 2 * eps), ("symmetric cut: (−ε, ε)", "asymmetric cut: (−ε, 2ε)")):
        left = np.linspace(-1, -eps, 200)
        right = np.linspace(right_cut, 1, 200)
        ax.plot(left, 1 / left, color="black", linewidth=2)
        ax.plot(right, 1 / right, color="black", linewidth=2)
        ax.fill_between(left, 1 / left, 0, facecolor=RED, alpha=0.5, hatch="\\\\", edgecolor="black")
        ax.fill_between(right, 1 / right, 0, facecolor=BLUE, alpha=0.5, hatch="//", edgecolor="black")
        neg, pos = math.log(eps), -math.log(right_cut)
        ax.text(-0.55, -4.6, f"area counts {neg:.3f}", ha="center", fontsize=10.5,
                bbox=dict(facecolor="white", edgecolor="none"))
        ax.text(0.58, 4.3, f"area counts +{pos:.3f}", ha="center", fontsize=10.5,
                bbox=dict(facecolor="white", edgecolor="none"))
        ax.axvspan(-eps, right_cut, color=GREY, alpha=0.25)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_ylim(-7.5, 7.5)
        ax.set_xlim(-1, 1)
        ax.set_xlabel("x (the grey band is cut out)", fontsize=10.5)
        ax.set_title(f"{label}\nsum = {neg + pos:+.3f}", fontsize=11)
    axes[0].set_ylabel("1/x", fontsize=11)
    fig.suptitle("∫ of 1/x across 0: the answer depends on how the two cuts are tied together, so it does not converge",
                 fontsize=11.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _midpoint_tangent(plt, path: Path) -> Path:
    """One piece of the midpoint rule: the rectangle has the same area as the trapezium under the tangent line."""
    import numpy as np

    def f(x):
        return np.exp(x)

    a, b = 0.2, 1.4
    m = (a + b) / 2
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    xs = np.linspace(a, b, 200)
    tangent = f(m) + f(m) * (xs - m)
    ax.fill_between(xs, f(xs), tangent, facecolor=ORANGE, alpha=0.7, hatch="..", edgecolor="black",
                    label="between curve and tangent: the error, at most (M/2)(x − m)² high")
    ax.fill_between(xs, tangent, 0, facecolor=BLUE, alpha=0.3, hatch="//", edgecolor="black",
                    label="under the tangent line: same area as the rectangle")
    ax.plot(xs, f(xs), color="black", linewidth=2.5, label="f(x) = eˣ")
    ax.plot(xs, tangent, color=BLUE, linewidth=2, linestyle="--", label="tangent line at the midpoint m")
    ax.plot([a, b], [f(m), f(m)], color=RED, linewidth=2.2, linestyle=":", label="top of the midpoint rectangle, height f(m)")
    ax.plot([m], [f(m)], marker="o", color="black", markersize=9, zorder=5)
    ax.annotate("this triangle\n(tangent above the rectangle)", xy=(b - 0.12, f(m) + 0.6 * f(m) * (b - m) * 0.6),
                xytext=(1.0, 0.75), fontsize=9.5, ha="center", arrowprops=dict(arrowstyle="->", color="black"),
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.annotate("equals this triangle\n(tangent below the rectangle)", xy=(a + 0.12, f(m) - 0.3 * f(m) * (m - a)),
                xytext=(0.52, 3.05), fontsize=9.5, ha="center", arrowprops=dict(arrowstyle="->", color="black"),
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xticks([a, m, b])
    ax.set_xticklabels(["m − Δ/2", "m", "m + Δ/2"])
    ax.set_xlim(a - 0.1, b + 0.1)
    ax.set_ylim(0, 4.6)
    ax.set_xlabel("one piece of width Δ", fontsize=11)
    ax.set_ylabel("height", fontsize=11)
    ax.set_title("Why the midpoint rule is second order: the linear term cancels by symmetry", fontsize=11.5)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _quadrature_error(plt, path: Path, counts=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)) -> Path:
    """Midpoint and trapezoid errors for e^x on [0, 1] with their proven bounds, on log-log axes."""
    exact = math.e - 1
    mid, trap = [], []
    for n in counts:
        w = 1 / n
        mid.append(abs(sum(math.exp((k + 0.5) * w) for k in range(n)) * w - exact))
        trap.append(abs((0.5 + sum(math.exp(k * w) for k in range(1, n)) + math.e / 2) * w - exact))
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.loglog(counts, mid, color=GREEN, marker="s", linewidth=2, markersize=7, label="midpoint rule: measured error")
    ax.loglog(counts, [math.e / (24 * n * n) for n in counts], color=GREEN, linestyle="--", linewidth=1.5,
              label="midpoint bound M(b−a)³/(24n²), M = e")
    ax.loglog(counts, trap, color=RED, marker="^", linewidth=2, markersize=7, label="trapezoid rule: measured error")
    ax.loglog(counts, [math.e / (12 * n * n) for n in counts], color=RED, linestyle=":", linewidth=1.8,
              label="trapezoid bound M(b−a)³/(12n²), M = e")
    ax.set_xlabel("number of equal pieces n (logarithmic axis)", fontsize=10.5)
    ax.set_ylabel("|rule − (e − 1)| (logarithmic axis)", fontsize=10.5)
    ax.set_title("∫₀¹ eˣ dx: each measured error lies under its bound\n"
                 "Bound lines have slope −2; measured slopes approach −2", fontsize=11.5)
    ax.grid(True, which="major", alpha=0.35)
    ax.legend(fontsize=9.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _order_drop(plt, path: Path, counts=(4, 8, 16, 32, 64, 128, 256, 512, 1024)) -> Path:
    """Midpoint error for x*x (bounded second derivative) and for sqrt(x) (unbounded second derivative)."""
    smooth, rough = [], []
    for n in counts:
        w = 1 / n
        smooth.append(abs(sum(((k + 0.5) * w) ** 2 for k in range(n)) * w - 1 / 3))
        rough.append(abs(sum(math.sqrt((k + 0.5) * w) for k in range(n)) * w - 2 / 3))
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.loglog(counts, smooth, color=GREEN, marker="s", linewidth=2, markersize=7, label="x² : slope −2")
    ax.loglog(counts, rough, color=RED, marker="^", linestyle="--", linewidth=2, markersize=7,
              label="√x : slope about −1.5")
    ax.loglog(counts, [rough[0] * (counts[0] / n) ** 2 for n in counts], color=GREY, linestyle=":", linewidth=1.5,
              label="where √x would be with slope −2")
    ax.set_xlabel("number of equal pieces n (logarithmic axis)", fontsize=10.5)
    ax.set_ylabel("midpoint-rule error (logarithmic axis)", fontsize=10.5)
    ax.set_title("The bound needs |f″| ≤ M on the whole interval: for √x, f″ is unbounded near 0\nand the order falls from 2 to about 1.5",
                 fontsize=11)
    ax.grid(True, which="major", alpha=0.35)
    ax.legend(fontsize=10, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _exponential_density(plt, path: Path, rate: float = 2.0, seed: int = 0, samples: int = 20000) -> Path:
    """The density rate*exp(-rate*x): area one, its mean, a tail probability, and samples made by inverting the CDF."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    xs = np.linspace(0, 3, 400)
    p = rate * np.exp(-rate * xs)
    ax = axes[0]
    ax.plot(xs, p, color="black", linewidth=2, label=f"density p(x) = {rate:g}·exp(−{rate:g}x)")
    body = xs <= 1
    ax.fill_between(xs[body], p[body], 0, facecolor=BLUE, alpha=0.45, hatch="//", edgecolor="black",
                    label=f"P(X ≤ 1) = 1 − exp(−{rate:g}) = {1 - math.exp(-rate):.3f}")
    ax.fill_between(xs[~body], p[~body], 0, facecolor=ORANGE, alpha=0.7, hatch="..", edgecolor="black",
                    label=f"tail P(X > 1) = exp(−{rate:g}) = {math.exp(-rate):.3f}")
    ax.axvline(1 / rate, color=RED, linestyle="--", linewidth=2, label=f"mean 1/{rate:g} = {1 / rate:g}")
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("density", fontsize=11)
    ax.set_title("Total area 1 (an improper integral)", fontsize=11)
    ax.legend(fontsize=9.5)
    ax2 = axes[1]
    rng = np.random.default_rng(seed)
    draws = -np.log(1 - rng.random(samples)) / rate
    ax2.hist(draws, bins=60, range=(0, 3), density=True, color=BLUE, alpha=0.5, edgecolor="black", linewidth=0.4,
             label=f"{samples} samples x = −ln(1 − u)/{rate:g}")
    ax2.plot(xs, p, color="black", linewidth=2, label="the density")
    ax2.axvline(draws.mean(), color=RED, linestyle="--", linewidth=2, label=f"sample mean {draws.mean():.3f}")
    ax2.set_xlabel("x", fontsize=11)
    ax2.set_ylabel("share of samples per unit of x", fontsize=11)
    ax2.set_title("Samples made by inverting the accumulation function", fontsize=11)
    ax2.legend(fontsize=9.5)
    fig.suptitle("An exponential density: normalised, averaged and sampled with the tools of this lesson", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


FIGURES = (
    ("044_accumulation.png", _accumulation),
    ("044_corner.png", _corner),
    ("044_evaluation.png", _evaluation),
    ("044_substitution.png", _substitution),
    ("044_parts_rectangle.png", _parts_rectangle),
    ("044_improper.png", _improper),
    ("044_principal_value.png", _principal_value),
    ("044_midpoint_tangent.png", _midpoint_tangent),
    ("044_quadrature_error.png", _quadrature_error),
    ("044_order_drop.png", _order_drop),
    ("044_exponential_density.png", _exponential_density),
)


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 044 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [draw(plt, outdir / name) for name, draw in FIGURES]


if __name__ == "__main__":
    import sys

    for made in make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("prereq/figures")):
        print(made)
