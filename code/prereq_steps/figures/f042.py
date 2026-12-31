"""f042.py -- figures for prereq lesson 042 (mean value and Taylor theorems).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a marker shape or a text label.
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


def _fermat_rolle(plt, path: Path) -> Path:
    """Fermat: secant slopes change sign across an interior maximum. Rolle: one case that holds, two that fail."""
    import numpy as np

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.4))
    ax = axes[0]
    xs = np.linspace(0.8, 3.2, 300)
    f = lambda x: 1 - (x - 2) ** 2
    ax.plot(xs, f(xs), color=BLUE, linewidth=2.2, label="f(x) = 1 - (x-2)^2")
    ax.plot([2], [1], marker="o", color="black", markersize=7, zorder=5)
    ax.plot([1.2, 2.8], [1, 1], color=GREEN, linestyle="-.", linewidth=1.8, label="tangent at c: slope 0")
    for h, colour, style, label in [(0.8, RED, "--", "secant to the right: slope < 0"),
                                    (-0.8, ORANGE, ":", "secant to the left: slope > 0")]:
        ax.plot([2, 2 + h], [1, f(2 + h)], color=colour, linestyle=style, linewidth=2.2, label=label)
        ax.plot([2 + h], [f(2 + h)], marker="s", color=colour, markersize=6)
    ax.set_title("Fermat: at an interior maximum the\nsecant slopes have opposite signs", fontsize=10.5)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_ylim(-0.6, 1.9)
    ax.legend(fontsize=8, loc="lower center")
    ax.grid(alpha=0.3)

    ax = axes[1]
    xs = np.linspace(0, 1, 200)
    ax.plot(xs, xs**2 - xs, color=BLUE, linewidth=2.2, label="f(x) = x^2 - x")
    ax.plot([0, 1], [0, 0], linestyle="none", marker="o", color="black", markersize=7, label="equal endpoint values")
    ax.plot([0.2, 0.8], [-0.25, -0.25], color=GREEN, linestyle="-.", linewidth=2, label="slope 0 at c = 1/2")
    ax.plot([0.5], [-0.25], marker="D", color=GREEN, markersize=7)
    ax.set_title("Rolle holds: continuous on [0,1],\ndifferentiable on (0,1), f(0) = f(1)", fontsize=10.5)
    ax.set_xlabel("x")
    ax.set_ylim(-0.4, 0.25)
    ax.legend(fontsize=8, loc="upper center")
    ax.grid(alpha=0.3)

    ax = axes[2]
    xs = np.linspace(-1, 1, 201)
    ax.plot(xs, np.abs(xs), color=BLUE, linewidth=2.2, label="f(x) = |x|")
    ax.plot([-1, 1], [1, 1], linestyle="none", marker="o", color="black", markersize=7, label="equal endpoint values")
    ax.plot([0], [0], marker="X", color=RED, markersize=11, label="corner: no derivative")
    ax.text(-0.9, 0.3, "slope -1", fontsize=10)
    ax.text(0.45, 0.3, "slope +1", fontsize=10)
    ax.set_title("Rolle fails: not differentiable\nat one interior point", fontsize=10.5)
    ax.set_xlabel("x")
    ax.set_ylim(-0.2, 1.6)
    ax.legend(fontsize=8, loc="upper center")
    ax.grid(alpha=0.3)

    ax = axes[3]
    xs = np.linspace(0.0, 1, 200)[1:]
    ax.plot(xs, xs - 1, color=BLUE, linewidth=2.2, label="f(x) = x - 1 for 0 < x <= 1")
    ax.plot([0], [-1], marker="o", markerfacecolor="white", markeredgecolor=BLUE, markersize=8)
    ax.plot([0, 1], [0, 0], linestyle="none", marker="o", color="black", markersize=7, label="f(0) = 0 and f(1) = 0")
    ax.annotate("jump at 0:\nnot continuous\non [0, 1]", xy=(0, -0.5), xytext=(0.07, -0.34), fontsize=9.5,
                arrowprops=dict(arrowstyle="->", color=RED))
    ax.text(0.5, -0.3, "slope +1 on (0, 1)", fontsize=10, rotation=28)
    ax.set_title("Rolle fails: not continuous\nat an endpoint", fontsize=10.5)
    ax.set_xlabel("x")
    ax.set_ylim(-1.2, 0.6)
    ax.legend(fontsize=8, loc="upper center")
    ax.grid(alpha=0.3)
    fig.suptitle("A zero slope is forced only when every hypothesis holds", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _mvt(plt, path: Path, a: float = 0.0, b: float = 2.0) -> Path:
    """MVT for x^3 on [a, b]: the secant and a parallel tangent; then failures from a corner, an endpoint jump and a domain gap."""
    import numpy as np

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.6))
    ax = axes[0]
    f = lambda x: x**3
    m = (f(b) - f(a)) / (b - a)
    inside = [c for c in (math.sqrt(m / 3), -math.sqrt(m / 3)) if a < c < b]
    c = inside[0]
    xs = np.linspace(a, b, 300)
    ax.plot(xs, f(xs), color=BLUE, linewidth=2.2, label="f(x) = x^3")
    ax.plot([a, b], [f(a), f(b)], color=RED, linestyle="--", linewidth=2, label=f"secant: slope m = {m:.3g}")
    half = 0.3 * (b - a)
    ax.plot([c - half, c + half], [f(c) - m * half, f(c) + m * half], color=GREEN, linestyle="-.", linewidth=2,
            label=f"tangent at c = {c:.4f}: slope {m:.3g}")
    ax.plot([a, b], [f(a), f(b)], linestyle="none", marker="o", color="black", markersize=7)
    ax.plot([c], [f(c)], marker="D", color=GREEN, markersize=8)
    ax.axvline((a + b) / 2, color=GREY, linestyle=":", linewidth=1.2)
    ax.text((a + b) / 2, f(b) * 0.77, " midpoint\n (not c)", fontsize=9, color=GREY)
    ax.set_ylim(-1.2, f(b) * 1.36)
    ax.set_title("MVT holds: some tangent is\nparallel to the secant", fontsize=10.5)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1]
    xs = np.linspace(-1, 2, 301)
    ax.plot(xs, np.abs(xs), color=BLUE, linewidth=2.2, label="f(x) = |x| on [-1, 2]")
    ax.plot([-1, 2], [1, 2], color=RED, linestyle="--", linewidth=2, label="secant: slope 1/3")
    ax.plot([0], [0], marker="X", color=RED, markersize=11, label="corner: no derivative")
    ax.text(-0.95, 0.25, "slope -1", fontsize=10)
    ax.text(0.9, 0.55, "slope +1", fontsize=10)
    ax.set_title("Fails: not differentiable at 0.\nSlopes are -1 or +1, never 1/3", fontsize=10.5)
    ax.set_xlabel("x")
    ax.set_ylim(-0.3, 3.2)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[2]
    xs = np.linspace(0, 1, 200)[1:]
    ax.plot(xs, xs - 1, color=BLUE, linewidth=2.2, label="f(x) = x - 1 for 0 < x <= 1")
    ax.plot([0], [-1], marker="o", markerfacecolor="white", markeredgecolor=BLUE, markersize=8)
    ax.plot([0, 1], [0, 0], color=RED, linestyle="--", linewidth=2, label="secant: slope 0")
    ax.plot([0, 1], [0, 0], linestyle="none", marker="o", color="black", markersize=7)
    ax.text(0.45, -0.9, "slope +1 on (0, 1)", fontsize=10)
    ax.set_title("Fails: jump at the endpoint 0.\nSlope is 1 on (0, 1), never 0", fontsize=10.5)
    ax.set_xlabel("x")
    ax.set_ylim(-1.2, 0.8)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[3]
    ax.plot([-1, 0], [0, 0], color=BLUE, linewidth=2.4, label="f = 0 for x < 0, f = 1 for x > 0")
    ax.plot([0, 1], [1, 1], color=BLUE, linewidth=2.4)
    ax.plot([0, 0], [0, 1], linestyle="none", marker="o", markerfacecolor="white", markeredgecolor=BLUE, markersize=8)
    ax.plot([-1, 1], [0, 1], color=RED, linestyle="--", linewidth=2, label="secant: slope 1/2")
    ax.plot([-1, 1], [0, 1], linestyle="none", marker="o", color="black", markersize=7)
    ax.text(-0.95, -0.2, "slope 0", fontsize=10)
    ax.text(0.45, 1.1, "slope 0", fontsize=10)
    ax.set_title("Fails: the domain has a gap at 0.\nSlope is always 0, never 1/2", fontsize=10.5)
    ax.set_xlabel("x")
    ax.set_ylim(-0.4, 1.9)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.suptitle("Mean value theorem: a valid case, then failures from a corner, an endpoint jump and a domain gap", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _taylor_build(plt, path: Path, x_max: float = 7.0) -> Path:
    """sin with T_1, T_3, T_5, T_7 about 0 (left) and the size of each error on a log scale (right)."""
    import numpy as np

    xs = np.linspace(-x_max, x_max, 1401)
    styles = [(1, ORANGE, "--"), (3, GREEN, "-."), (5, RED, ":"), (7, PURPLE, (0, (5, 1, 1, 1, 1, 1)))]
    cycle = [0, 1, 0, -1]

    def T(n, x):
        return sum(cycle[k % 4] * x**k / math.factorial(k) for k in range(n + 1))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5))
    ax.plot(xs, np.sin(xs), color="black", linewidth=2.6, label="sin x")
    for n, colour, style in styles:
        ax.plot(xs, T(n, xs), color=colour, linestyle=style, linewidth=2, label=f"T_{n}(x)")
        bx.semilogy(xs, np.maximum(np.abs(np.sin(xs) - T(n, xs)), 1e-17), color=colour, linestyle=style, linewidth=2,
                    label=f"|sin x - T_{n}(x)|")
    ax.plot([0], [0], marker="o", color="black", markersize=7)
    ax.set_ylim(-2.6, 2.6)
    ax.set_xlabel("x (the black dot marks the centre a = 0, where all of them agree)")
    ax.set_ylabel("value")
    ax.set_title("Each added term keeps the polynomial close to sin x over a wider range", fontsize=10.5)
    ax.legend(fontsize=9, loc="lower right", ncol=2)
    ax.grid(alpha=0.3)
    bx.set_ylim(1e-12, 1e3)
    bx.set_xlabel("x")
    bx.set_ylabel("absolute error (log scale)")
    bx.set_title("The error is tiny near the centre and grows with distance from it", fontsize=10.5)
    bx.legend(fontsize=9, loc="lower right")
    bx.grid(alpha=0.3, which="both")
    fig.suptitle("Taylor polynomials of sine about 0, built term by term: x, then -x^3/6, then +x^5/120, then -x^7/5040",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _repeated_rolle(plt, path: Path) -> Path:
    """G, G', G'', G''' for exp, a = 0, x = 1, n = 2, with the zero that each use of Rolle produces."""
    import numpy as np

    R = math.e - 2.5
    ts = np.linspace(0, 1, 401)
    curves = [
        ("G(t)", np.exp(ts) - (1 + ts + ts**2 / 2) - R * ts**3, lambda t: math.exp(t) - (1 + t + t * t / 2) - R * t**3),
        ("G'(t)", np.exp(ts) - (1 + ts) - 3 * R * ts**2, lambda t: math.exp(t) - (1 + t) - 3 * R * t * t),
        ("G''(t)", np.exp(ts) - 1 - 6 * R * ts, lambda t: math.exp(t) - 1 - 6 * R * t),
        ("G'''(t)", np.exp(ts) - 6 * R, lambda t: math.exp(t) - 6 * R),
    ]

    def zero(fn, low, high):
        sign = fn(low) > 0
        for _ in range(80):
            mid = (low + high) / 2
            if (fn(mid) > 0) == sign:
                low = mid
            else:
                high = mid
        return (low + high) / 2

    c1 = zero(curves[1][2], 0.2, 1.0)
    c2 = zero(curves[2][2], 0.2, c1)
    xi = zero(curves[3][2], 0.0, c2)
    zeros = [[(0.0, "a"), (1.0, "x")], [(0.0, "a"), (c1, f"c1 = {c1:.3f}")], [(0.0, "a"), (c2, f"c2 = {c2:.3f}")],
             [(xi, f"xi = {xi:.3f}")]]
    notes = ["zeros at a and x (arranged by the choice of R)", "zero at a (matching), and Rolle gives c1 between a and x",
             "zero at a (matching), and Rolle gives c2 between a and c1", "Rolle gives xi between a and c2"]
    fig, axes = plt.subplots(4, 1, figsize=(9.5, 9.5), sharex=True)
    colours = [BLUE, GREEN, RED, PURPLE]
    for ax, (name, ys, _), zs, note, colour in zip(axes, curves, zeros, notes, colours):
        ax.plot(ts, ys, color=colour, linewidth=2.2)
        ax.axhline(0, color="black", linewidth=0.8)
        span = float(np.max(np.abs(ys)))
        for z, label in zs:
            ax.plot([z], [0], marker="o", color="black", markersize=8, zorder=5)
            ax.annotate(label, xy=(z, 0), xytext=(z + 0.015, 0.35 * span), fontsize=10)
        ax.set_ylabel(name, fontsize=11)
        ax.set_ylim(-1.15 * span, 1.15 * span)
        ax.set_title(f"{name}: {note}", fontsize=10.5, loc="left")
        ax.grid(alpha=0.3)
    for z, ax in [(c1, axes[1]), (c2, axes[2]), (xi, axes[3])]:
        ax.axvline(z, color=GREY, linestyle=":", linewidth=1.2)
    axes[0].axvspan(0, 1, color=BLUE, alpha=0.06)
    axes[1].axvspan(0, c1, color=GREEN, alpha=0.08)
    axes[2].axvspan(0, c2, color=RED, alpha=0.08)
    axes[3].set_xlabel("t (from the centre a = 0 to the point x = 1)")
    fig.suptitle("Repeated Rolle for exp, n = 2: G, G' and G'' vanish at a; G''' has a zero between a and c2",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _error_vs_bound(plt, path: Path, M: float = 3.0) -> Path:
    """exp about 0: measured error against the Lagrange bound, as a function of x (left) and of n at x = 1 (right)."""
    import numpy as np

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5))
    xs = np.linspace(0.01, 1.0, 200)
    for n, colour, marker in [(1, ORANGE, "s"), (2, GREEN, "o"), (4, PURPLE, "^")]:
        Tn = sum(xs**k / math.factorial(k) for k in range(n + 1))
        ax.loglog(xs, np.exp(xs) - Tn, color=colour, linewidth=2.2, marker=marker, markevery=40,
                  label=f"measured error, n = {n}")
        ax.loglog(xs, M * xs ** (n + 1) / math.factorial(n + 1), color=colour, linestyle="--", linewidth=1.6,
                  label=f"bound {M:g} x^{n + 1}/{n + 1}!")
    ax.set_xlabel("x (distance from the centre 0, log scale)")
    ax.set_ylabel("error of T_n(x) for exp (log scale)")
    ax.set_title("Each solid line stays below its dashed bound;\nbound slope is n + 1; error approaches this slope near 0", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.3, which="both")

    ns = list(range(0, 13))
    errors, bounds = [], []
    total = 0.0
    for n in ns:
        total += 1 / math.factorial(n)
        errors.append(abs(math.e - total))
        bounds.append(M / math.factorial(n + 1))
    bx.semilogy(ns, errors, color=BLUE, marker="o", linewidth=2, label="measured error |e - T_n(1)|")
    bx.semilogy(ns, bounds, color=RED, marker="s", linestyle="--", linewidth=1.8, label=f"bound {M:g}/(n+1)!")
    bx.set_xlabel("degree n of the Taylor polynomial")
    bx.set_ylabel("error at x = 1 (log scale)")
    bx.set_xticks(ns)
    bx.set_title("At x = 1 the bound and the error fall together\nas n grows; the bound is always above", fontsize=10.5)
    bx.legend(fontsize=9)
    bx.grid(alpha=0.3, which="both")
    fig.suptitle(f"Taylor error for exp about 0: what was measured (solid) against what is guaranteed (dashed), M = {M:g}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _flat_function(plt, path: Path) -> Path:
    """exp(-1/x^2) for x > 0, zero otherwise: smooth, positive for x > 0, with Taylor series identically zero."""
    import numpy as np

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8))
    xs = np.linspace(-1, 2, 601)
    ys = np.where(xs > 0, np.exp(-1 / np.maximum(xs, 1e-12) ** 2), 0.0)
    ax.plot(xs, ys, color=BLUE, linewidth=2.4, label="f(x) = exp(-1/x^2) for x > 0, else 0")
    ax.plot(xs, np.zeros_like(xs), color=RED, linestyle="--", linewidth=2, label="every Taylor polynomial about 0: the zero function")
    ax.plot([0], [0], marker="o", color="black", markersize=7)
    ax.set_xlabel("x")
    ax.set_ylabel("value")
    ax.set_ylim(-0.1, 1.0)
    ax.set_title("The function leaves zero so gently that\nevery derivative at 0 is 0", fontsize=10.5)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)

    pos = np.linspace(0.08, 1.0, 400)
    bx.semilogy(pos, np.exp(-1 / pos**2), color=BLUE, linewidth=2.4, label="f(x)")
    for m, colour, style in [(2, ORANGE, "--"), (6, GREEN, "-."), (12, PURPLE, ":")]:
        bx.semilogy(pos, pos**m, color=colour, linestyle=style, linewidth=1.8, label=f"x^{m}")
    bx.set_ylim(1e-40, 10)
    bx.set_xlabel("x (positive side only)")
    bx.set_ylabel("value (log scale)")
    bx.set_title("For each fixed power, f(x)/x^m tends to 0,\nso no power of x can be its leading term", fontsize=10.5)
    bx.legend(fontsize=9, loc="lower right")
    bx.grid(alpha=0.3, which="both")
    fig.suptitle("Smooth but not equal to its Taylor series: the series is 0, the function is positive for x > 0",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _learning_rate(plt, path: Path, curvature: float = 100.0, etas=(0.005, 0.015, 0.019, 0.02, 0.021),
                   steps: int = 25) -> Path:
    """Gradient descent on f(x) = (curvature/2) x^2: iterates on the parabola (left) and |x_k| per step (right)."""
    import numpy as np

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5))
    xs = np.linspace(-1.6, 1.6, 300)
    ax.plot(xs, 0.5 * curvature * xs**2, color="black", linewidth=1.6, label=f"f(x) = {curvature / 2:g} x^2")
    styles = [(BLUE, "o", "-"), (GREEN, "s", "--"), (ORANGE, "^", "-."), (GREY, "D", ":"), (RED, "X", "-")]
    threshold = 2 / curvature
    for index, (eta, (colour, marker, line)) in enumerate(zip(etas, styles)):
        x = 1.0
        path_x = [x]
        for _ in range(steps):
            x = x - eta * curvature * x
            path_x.append(x)
        factor = 1 - eta * curvature
        label = f"eta = {eta:g}: factor {factor:+.2f}"
        shown = np.array(path_x[:7])
        ax.plot(shown, 0.5 * curvature * shown**2, color=colour, marker=marker, linestyle=line, linewidth=1.3,
                markersize=6, label=label)
        bx.semilogy(range(steps + 1), np.maximum(np.abs(path_x), 1e-17), color=colour, marker=marker, linestyle=line,
                    linewidth=3.2 if index == 0 else 1.6, alpha=0.55 if index == 0 else 1.0,
                    markersize=9 if index == 0 else 5, markevery=(index % 2, 2), label=label)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-5, 0.5 * curvature * 1.6**2 * 2.2)
    ax.set_xlabel("parameter x")
    ax.set_ylabel("loss f(x)")
    ax.set_title("First six steps from x = 1: a negative factor\njumps across the minimum every step", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="upper center")
    ax.grid(alpha=0.3)
    bx.set_xlabel("step k")
    bx.set_ylabel("|x_k| (log scale)")
    bx.set_ylim(1e-9, 1e2)
    bx.set_title(f"|x_k| = |1 - eta*{curvature:g}|^k: shrinks below eta = {threshold:g},\nstays level at it, grows above it",
                 fontsize=10.5)
    bx.legend(fontsize=8.5, loc="lower left")
    bx.grid(alpha=0.3, which="both")
    fig.suptitle(f"Gradient descent on a quadratic with second derivative {curvature:g}: the steps shrink only for eta below the threshold 2/{curvature:g} = {threshold:g}",
                 fontsize=12)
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
        _fermat_rolle(plt, outdir / "042_fermat_rolle.png"),
        _mvt(plt, outdir / "042_mvt.png"),
        _taylor_build(plt, outdir / "042_taylor_build.png"),
        _repeated_rolle(plt, outdir / "042_repeated_rolle.png"),
        _error_vs_bound(plt, outdir / "042_error_vs_bound.png"),
        _flat_function(plt, outdir / "042_flat_function.png"),
        _learning_rate(plt, outdir / "042_learning_rate.png"),
    ]
