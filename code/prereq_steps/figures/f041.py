"""f041.py -- figures for prereq lesson 041 (elementary and inverse derivatives).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a hatch pattern, a marker shape or a text label.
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


def _sector_squeeze(plt, path: Path, h: float = 1.0) -> Path:
    """Left: triangle inside sector inside tangent triangle. Right: cos h <= sin(h)/h <= 1."""
    import numpy as np

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 5.2))
    theta = np.linspace(0, math.pi / 2, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="black", linewidth=1.2)
    ax.plot([0, 1.25], [0, 0], color="black", linewidth=0.8)
    ax.plot([0, 0], [0, 1.1], color="black", linewidth=0.8)
    c, s, t = math.cos(h), math.sin(h), math.tan(h)
    ax.fill([0, 1, 1], [0, 0, t], facecolor=ORANGE, alpha=0.30, hatch="..", edgecolor=ORANGE,
            label=f"tangent triangle, area tan(h)/2 = {t / 2:.4f}")
    arc = np.linspace(0, h, 100)
    ax.fill(np.concatenate([[0], np.cos(arc)]), np.concatenate([[0], np.sin(arc)]), facecolor=BLUE, alpha=0.35,
            hatch="//", edgecolor=BLUE, label=f"sector, area h/2 = {h / 2:.4f}")
    ax.fill([0, 1, c], [0, 0, s], facecolor=GREEN, alpha=0.55, hatch="xx", edgecolor=GREEN,
            label=f"inner triangle, area sin(h)/2 = {s / 2:.4f}")
    ax.plot([c, c], [0, s], color=GREY, linestyle=":", linewidth=1.2)
    ax.text(c + 0.02, s / 2, "sin h", fontsize=11, color="black")
    ax.text(1.02, min(t, 1.55) / 2, "tan h", fontsize=11, color="black")
    ax.text(0.16 * math.cos(h / 2), 0.16 * math.sin(h / 2), "h", fontsize=12, fontweight="bold")
    ax.plot([1], [0], marker="o", color="black")
    ax.text(1.0, -0.07, "(1, 0)", ha="center", fontsize=10)
    ax.set_xlim(-0.05, 1.3)
    ax.set_ylim(-0.12, max(1.15, min(t, 1.6) + 0.05))
    ax.set_aspect("equal")
    ax.set_xlabel("horizontal coordinate")
    ax.set_ylabel("vertical coordinate")
    ax.set_title(f"Unit circle, angle h = {h:g} radian: three nested regions", fontsize=11)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.95)

    hs = np.linspace(-1.5, 1.5, 601)
    hs = hs[np.abs(hs) > 1e-9]
    bx.plot(hs, np.ones_like(hs), color=ORANGE, linestyle="--", linewidth=2, label="upper bound: 1")
    bx.plot(hs, np.sin(hs) / hs, color=BLUE, linewidth=2.2, label="sin(h)/h")
    bx.plot(hs, np.cos(hs), color=GREEN, linestyle="-.", linewidth=2, label="lower bound: cos h")
    bx.plot([0], [1], marker="o", markerfacecolor="white", markeredgecolor="black", markersize=9, zorder=5)
    bx.annotate("hole at h = 0:\nthe ratio is not defined there,\nits limit is 1", xy=(0, 1), xytext=(-0.62, 0.3),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="black"))
    bx.set_xlabel("angle h in radians")
    bx.set_ylabel("value")
    bx.set_ylim(0, 1.15)
    bx.grid(alpha=0.3)
    bx.set_title("sin(h)/h is squeezed between cos h and 1", fontsize=11)
    bx.legend(loc="lower center", fontsize=9)
    fig.suptitle("Area comparison sin h <= h <= tan h gives the limit sin(h)/h -> 1", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _exp_partial_sums(plt, path: Path, x: float = 2.0, terms: int = 9) -> Path:
    """Left: bars for the terms x^n/n! and the running partial sum. Right: (E(h)-1)/h against its bounds."""
    import numpy as np

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ns = list(range(terms))
    term_values = [x**n / math.factorial(n) for n in ns]
    partial = np.cumsum(term_values)
    ax.bar(ns, term_values, color=BLUE, alpha=0.6, hatch="//", edgecolor=BLUE, label="term x^n / n!")
    ax.plot(ns, partial, color=RED, marker="o", linewidth=1.8, label="partial sum up to n")
    ax.axhline(math.exp(x), color="black", linestyle="--", linewidth=1.2, label=f"exp({x:g}) = {math.exp(x):.4f}")
    ax.set_xlabel("index n of the term")
    ax.set_ylabel("value")
    ax.set_xticks(ns)
    ax.set_title(f"x = {x:g}: terms shrink once n + 1 > |x|; partial sums level off", fontsize=11)
    ax.legend(fontsize=9, loc="center right")
    ax.grid(alpha=0.3)

    hs = np.linspace(-0.5, 0.5, 401)
    hs = hs[np.abs(hs) > 1e-9]
    bx.plot(hs, (np.exp(hs) - 1) / hs, color=BLUE, linewidth=2.2, label="(E(h) - 1)/h")
    bx.plot(hs, 1 + 2 * np.abs(hs), color=ORANGE, linestyle="--", linewidth=1.8, label="1 + 2|h|  (upper bound)")
    bx.plot(hs, 1 - 2 * np.abs(hs), color=GREEN, linestyle="-.", linewidth=1.8, label="1 - 2|h|  (lower bound)")
    bx.plot([0], [1], marker="o", markerfacecolor="white", markeredgecolor="black", markersize=9, zorder=5)
    bx.set_xlabel("increment h")
    bx.set_ylabel("slope of E from 0 to h")
    bx.set_title("The bound |E(h) - 1 - h| <= 2h^2 traps the slope at 1", fontsize=11)
    bx.legend(fontsize=9, loc="upper center")
    bx.grid(alpha=0.3)
    fig.suptitle("The exponential as a limit of finite sums, and its slope at zero", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _inverse_reflection(plt, path: Path, c: float = 1.0) -> Path:
    """exp and ln as mirror images in the line y = x, with reciprocal tangent slopes at matching points."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    xs = np.linspace(-2.5, 2.2, 300)
    ax.plot(xs, np.exp(xs), color=BLUE, linewidth=2.2, label="f(x) = exp(x)")
    ys = np.linspace(0.05, 9, 400)
    ax.plot(ys, np.log(ys), color=RED, linewidth=2.2, linestyle="--", label="g(x) = ln(x), the inverse")
    ax.plot([-2.5, 9], [-2.5, 9], color=GREY, linestyle=":", linewidth=1.2, label="mirror line y = x")
    d = math.exp(c)
    run = 0.9
    ax.plot([c - run, c + run], [d - run * d, d + run * d], color=BLUE, linewidth=1.2)
    ax.plot([c], [d], marker="o", color=BLUE, markersize=8)
    ax.annotate(f"point (c, d) = ({c:g}, {d:.3f})\ntangent slope f'(c) = {d:.3f}", xy=(c, d), xytext=(-2.3, d + 1.6),
                fontsize=10, arrowprops=dict(arrowstyle="->", color=BLUE))
    run2 = 2.4
    ax.plot([d - run2, d + run2], [c - run2 / d, c + run2 / d], color=RED, linewidth=1.2)
    ax.plot([d], [c], marker="s", color=RED, markersize=8)
    ax.annotate(f"mirror point (d, c) = ({d:.3f}, {c:g})\ntangent slope g'(d) = 1/{d:.3f} = {1 / d:.3f}",
                xy=(d, c), xytext=(3.3, -1.7), fontsize=10, arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_xlim(-2.5, 9)
    ax.set_ylim(-2.5, 9)
    ax.set_aspect("equal")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("input")
    ax.set_ylabel("output")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("Swapping input and output turns rise/run into run/rise:\nthe inverse's slope is the reciprocal",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _inverse_trig(plt, path: Path) -> Path:
    """arcsin and arctan with their derivatives; the arcsin slope grows without bound at the endpoints."""
    import numpy as np

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    xs = np.linspace(-1, 1, 801)
    inner = np.linspace(-0.995, 0.995, 801)
    ax.plot(xs, np.arcsin(xs), color=BLUE, linewidth=2.2, label="arcsin x")
    ax.plot(inner, 1 / np.sqrt(1 - inner**2), color=RED, linestyle="--", linewidth=2, label="its derivative 1/sqrt(1 - x^2)")
    ax.axvline(-1, color=GREY, linestyle=":", linewidth=1.2)
    ax.axvline(1, color=GREY, linestyle=":", linewidth=1.2)
    ax.plot([-1, 1], [-math.pi / 2, math.pi / 2], linestyle="none", marker="o", color=BLUE, markersize=7)
    ax.annotate("endpoint value exists\n(pi/2), slope does not", xy=(1, math.pi / 2), xytext=(-0.25, 4.6), fontsize=10,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_ylim(-2, 6.5)
    ax.set_xlabel("x")
    ax.set_ylabel("value")
    ax.set_title("arcsin: defined on [-1, 1], finite slope only on (-1, 1)", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)

    ts = np.linspace(-6, 6, 601)
    bx.plot(ts, np.arctan(ts), color=BLUE, linewidth=2.2, label="arctan x")
    bx.plot(ts, 1 / (1 + ts**2), color=RED, linestyle="--", linewidth=2, label="its derivative 1/(1 + x^2)")
    bx.axhline(math.pi / 2, color=GREY, linestyle=":", linewidth=1.2)
    bx.axhline(-math.pi / 2, color=GREY, linestyle=":", linewidth=1.2)
    bx.text(-5.8, math.pi / 2 - 0.17, "pi/2 (never reached)", fontsize=9)
    bx.text(1.6, -math.pi / 2 + 0.07, "-pi/2 (never reached)", fontsize=9)
    bx.set_xlabel("x")
    bx.set_ylabel("value")
    bx.set_title("arctan: slope 1 at zero, slope near 0 far out (it saturates)", fontsize=11)
    bx.legend(loc="center right", fontsize=9)
    bx.grid(alpha=0.3)
    fig.suptitle("Inverse trigonometric functions (solid) and their derivatives (dashed)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _activations(plt, path: Path, lo: float = -6.0, hi: float = 6.0, threshold: float = 0.05) -> Path:
    """Five activation functions (solid) with their derivatives (dashed); shading where |slope| < threshold."""
    import numpy as np

    xs = np.linspace(lo, hi, 1201)
    sig = 1 / (1 + np.exp(-xs))
    Phi = 0.5 * (1 + np.array([math.erf(v / math.sqrt(2)) for v in xs]))
    phi = np.exp(-xs**2 / 2) / math.sqrt(2 * math.pi)
    panels = [
        ("sigmoid", sig, sig * (1 - sig), "slope = s(1 - s), at most 1/4"),
        ("tanh", np.tanh(xs), 1 - np.tanh(xs) ** 2, "slope = 1 - tanh^2, at most 1"),
        ("softplus", np.maximum(xs, 0) + np.log1p(np.exp(-np.abs(xs))), sig, "slope = sigmoid"),
        ("ReLU", np.maximum(xs, 0), (xs > 0).astype(float), "slope 0 or 1; none at the corner"),
        ("GELU", xs * Phi, Phi + xs * phi, "slope = Phi(x) + x phi(x)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    flat = axes.ravel()
    for ax, (name, value, slope, note) in zip(flat, panels):
        small = np.abs(slope) < threshold
        ax.fill_between(xs, -1.3, 3.2, where=small, color=RED, alpha=0.13, hatch="..", edgecolor=RED, linewidth=0)
        if name == "ReLU":
            left, right = xs < 0, xs > 0
            ax.plot(xs, value, color=BLUE, linewidth=2.2, label="function")
            ax.plot(xs[left], slope[left], color=ORANGE, linestyle="--", linewidth=2.2, label="derivative")
            ax.plot(xs[right], slope[right], color=ORANGE, linestyle="--", linewidth=2.2)
            ax.plot([0, 0], [0, 1], linestyle="none", marker="o", markerfacecolor="white", markeredgecolor=ORANGE,
                    markersize=8, zorder=5)
            ax.annotate("corner: left slope 0,\nright slope 1,\nno derivative", xy=(0, 0.02), xytext=(-5.6, 1.7),
                        fontsize=9, arrowprops=dict(arrowstyle="->", color="black"))
        else:
            ax.plot(xs, value, color=BLUE, linewidth=2.2, label="function")
            ax.plot(xs, slope, color=ORANGE, linestyle="--", linewidth=2.2, label="derivative")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_ylim(-1.3, 3.2)
        ax.set_xlim(lo, hi)
        ax.set_title(f"{name}: {note}", fontsize=10.5)
        ax.set_xlabel("input x")
        ax.set_ylabel("value")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)
    last = flat[5]
    last.axis("off")
    last.text(0.0, 0.95, "How to read the panels", fontsize=12, fontweight="bold", va="top")
    last.text(0.0, 0.80,
              "solid blue line: the function\n"
              "dashed orange line: its derivative\n"
              f"dotted red band: |derivative| < {threshold:g}\n"
              "   the slope multiplies the incoming\n"
              "   gradient by a small factor;\n"
              "   the product need not be zero\n"
              "   or small.\n\n"
              "sigmoid and tanh saturate on both sides.\n"
              "softplus, ReLU and GELU saturate only\n"
              "on the negative side.", fontsize=10.5, va="top")
    fig.suptitle("Activation functions and their derivatives on one set of axes: where slopes are small", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _fd_error(plt, path: Path, x: float = 1.0) -> Path:
    """Error of the central difference for the sigmoid slope at x, against the step h, on log-log axes."""
    def sigmoid(v):
        return 1 / (1 + math.exp(-v))

    s = sigmoid(x)
    exact = s * (1 - s)
    hs = [10.0 ** (-k / 2) for k in range(2, 27)]
    central = [abs((sigmoid(x + h) - sigmoid(x - h)) / (2 * h) - exact) for h in hs]
    forward = [abs((sigmoid(x + h) - sigmoid(x)) / h - exact) for h in hs]
    floor = 1e-17
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.loglog(hs, [max(e, floor) for e in forward], color=ORANGE, marker="s", linestyle="--", linewidth=1.6,
              label="one-sided difference [f(x+h) - f(x)]/h")
    ax.loglog(hs, [max(e, floor) for e in central], color=BLUE, marker="o", linewidth=1.8,
              label="central difference [f(x+h) - f(x-h)]/(2h)")
    ax.loglog(hs, [1e-16 / h for h in hs], color=GREY, linestyle=":", linewidth=1.4, label="rounding guide: 1e-16 / h")
    best = min(range(len(hs)), key=lambda i: central[i])
    ax.annotate(f"best central step\nh about {hs[best]:.0e}", xy=(hs[best], max(central[best], floor)),
                xytext=(hs[best] * 30, 3e-15), fontsize=10, arrowprops=dict(arrowstyle="->", color="black"))
    ax.text(2e-7, 1e-4, "truncation error\n(step too large:\nthe secant is not the tangent)", fontsize=9.5)
    ax.text(2e-13, 1e-9, "rounding error\n(step too small:\nthe subtraction loses digits)", fontsize=9.5)
    ax.set_xlabel("step h (log scale); smaller steps are to the left")
    ax.set_ylabel("absolute error of the slope estimate (log scale)")
    ax.set_title(f"Finite-difference error for the sigmoid slope at x = {x:g}:\nsmaller h helps, then hurts", fontsize=12)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9, loc="lower left")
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
        _sector_squeeze(plt, outdir / "041_sector_squeeze.png"),
        _exp_partial_sums(plt, outdir / "041_exp_partial_sums.png"),
        _inverse_reflection(plt, outdir / "041_inverse_reflection.png"),
        _inverse_trig(plt, outdir / "041_inverse_trig.png"),
        _activations(plt, outdir / "041_activations.png"),
        _fd_error(plt, outdir / "041_fd_error.png"),
    ]
