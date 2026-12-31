"""f079.py -- figures for prereq lesson 079 (polynomial root residuals, conditioning and Newton methods).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Run it as a script to write the tracked copies into prereq/figures/.
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GREY = "#555555"


# ----------------------------------------------------------------------------- helpers used by the notebook too
def newton_sqrt2(start=Fraction(1), steps=4):
    """Exact Newton iterates for x^2 - 2."""
    xs = [Fraction(start)]
    for _ in range(steps):
        x = xs[-1]
        xs.append(x - (x * x - 2) / (2 * x))
    return xs


def basin_labels(coeffs_desc, roots, side=301, span=2.0, max_steps=60, tol=1e-8):
    """Newton's method from every point of a square grid; returns (axis, labels).

    labels: 0, 1, 2, ... = index of the root reached; -1 = step cap reached; -2 = derivative exactly zero.
    """
    import numpy as np

    p = np.poly1d(coeffs_desc)
    dp = p.deriv()
    axis = np.linspace(-span, span, side)
    z = axis[None, :] + 1j * axis[:, None]
    label = np.full(z.shape, -1)
    active = np.ones(z.shape, dtype=bool)
    # Apply the declared distance gate at the start, before any derivative division.
    for index, root in enumerate(roots):
        hit = active & (np.abs(z - root) < tol)
        label[hit] = index
        active &= ~hit
    for _ in range(max_steps):
        slope = dp(z)
        refused = active & (slope == 0) & (p(z) != 0)
        label[refused] = -2
        active &= ~refused
        step = np.zeros_like(z)
        step[active] = p(z[active]) / slope[active]
        z = z - step
        for index, root in enumerate(roots):
            hit = active & (np.abs(z - root) < tol)
            label[hit] = index
            active &= ~hit
    return axis, label


def wilkinson_roots(tau=Fraction(-1, 2**23), degree=20):
    """Roots of prod (x - k), k = 1..degree, after adding tau * x^(degree-1). Returns complex floats."""
    import sympy as sp

    x = sp.symbols("x")
    p = sp.Poly(sp.prod([x - k for k in range(1, degree + 1)]), x)
    q = sp.Poly(p.as_expr() + sp.Rational(tau.numerator, tau.denominator) * x ** (degree - 1), x)
    return [complex(r) for r in q.nroots(n=30, maxsteps=400)]


# ----------------------------------------------------------------------------- the figures
def tangent_steps(plt, outdir: Path) -> Path:
    """Four Newton steps on x^2 - 2 from x = 1, each with its tangent line, each panel zoomed further in."""
    import numpy as np

    xs = newton_sqrt2(Fraction(1), 4)
    root = math.sqrt(2)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))
    for k, ax in enumerate(axes.ravel()):
        x0, x1 = float(xs[k]), float(xs[k + 1])
        lo, hi = min(x0, x1, root), max(x0, x1, root)
        pad = 0.35 * (hi - lo)
        grid = np.linspace(lo - pad, hi + pad, 400)
        y0, slope = x0 * x0 - 2, 2 * x0
        ax.axhline(0, color="black", lw=0.9)
        ax.plot(grid, grid * grid - 2, color=BLUE, lw=2.2, label="curve y = x² − 2")
        ax.plot(grid, y0 + slope * (grid - x0), color=RED, lw=1.8, linestyle="--",
                label=f"tangent at x_{k}: slope {xs[k] * 2}")
        ax.plot([x0, x0], [0, y0], color=GREY, lw=1.0, linestyle=":")
        ax.plot([x0], [y0], "o", color=RED, ms=9, zorder=5)
        ax.plot([x1], [0], "s", color=GREEN, ms=10, zorder=6, label=f"tangent crosses the axis: x_{k + 1} = {xs[k + 1]}")
        ax.plot([root], [0], "*", color=ORANGE, ms=16, zorder=7, mec="black", mew=0.6, label="the root √2")
        ax.plot([x0], [0], "|", color="black", ms=14, mew=2)
        ax.annotate(f"x_{k} = {xs[k]}", (x0, 0), textcoords="offset points", xytext=(0, -22), ha="center", fontsize=10)
        ax.set_title(f"Step {k + 1}: from x_{k} = {xs[k]} to x_{k + 1} = {xs[k + 1]}\n"
                     f"error before {abs(x0 - root):.1e}, after {abs(x1 - root):.1e}", fontsize=12)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(axis="x", labelrotation=20)
        ax.grid(True, color="#dddddd", lw=0.6)
        ax.legend(fontsize=9, loc="upper left")
    fig.suptitle("Newton's method on x² − 2: follow the tangent line down to the axis, four times.\n"
                 "Each panel is zoomed in on the previous one; the curve looks straighter every time.", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = outdir / "079_tangent_steps.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def newton_vs_bisection(plt, outdir: Path) -> Path:
    """Error against step number: Newton at a simple root, bisection, Newton at a double root, modified Newton."""
    from decimal import Decimal, getcontext

    getcontext().prec = 150
    root = Decimal(2).sqrt()
    steps = list(range(9))
    newton = newton_sqrt2(Fraction(1), 8)
    newton_err = [float(abs(Decimal(x.numerator) / Decimal(x.denominator) - root).log10()) for x in newton]
    bisect_err = [math.log10(0.5 ** (k + 1)) for k in steps]

    def p(z):
        return z ** 3 - z ** 2 - z + 1

    def dp(z):
        return 3 * z ** 2 - 2 * z - 1

    plain, mod = [Fraction(2)], [Fraction(2)]
    for _ in range(8):
        z = plain[-1]
        plain.append(z - p(z) / dp(z))
        z = mod[-1]
        mod.append(z if z == 1 else z - 2 * p(z) / dp(z))
    plain_err = [math.log10(float(z - 1)) for z in plain]
    mod_err = [float(Decimal((z - 1).numerator).log10() - Decimal((z - 1).denominator).log10()) for z in mod if z != 1]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8))
    for ax, (low, title) in zip(axes, [(-105, "the whole range"), (-17, "zoom on the first 16 digits")]):
        ax.plot(steps, newton_err, "o-", color=RED, ms=8, lw=1.6, label="Newton on x² − 2 (simple root): digits double")
        ax.plot(steps, bisect_err, "s--", color=BLUE, ms=7, lw=1.6,
                label="bisection on [1, 2]: bracket half-width, halves per step")
        ax.plot(steps, plain_err, "^:", color=ORANGE, ms=8, lw=1.6,
                label="Newton on (x−1)²(x+1) (double root): factor → 1/2")
        ax.plot(range(len(mod_err)), mod_err, "D-.", color=GREEN, ms=7, lw=1.6,
                label="modified step x − 2p/p′ on the same double root")
        ax.axhline(math.log10(2.2e-16), color=GREY, lw=1.0)
        ax.set_ylim(low, 1)
        ax.set_xlabel("step k")
        ax.set_ylabel("log10 of the error  (−12 means an error of 1e−12)")
        ax.set_title(title)
        ax.grid(True, color="#dddddd", lw=0.6)
    axes[0].text(0.1, math.log10(2.2e-16) - 4.5, "float64 round-off level\n(exact fractions go below it)", fontsize=10,
                 color=GREY, va="top")
    axes[0].legend(fontsize=9.5, loc="lower left")
    fig.suptitle("Quadratic against linear convergence, in exact arithmetic. A straight line is a fixed factor per step; "
                 "a curve that bends down is digits multiplying", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = outdir / "079_newton_vs_bisection.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def newton_failures(plt, outdir: Path) -> Path:
    """A two-cycle on a cubic, and divergence on arctan from a start that is too far."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.3))
    ax = axes[0]
    grid = np.linspace(-0.6, 1.6, 400)
    ax.axhline(0, color="black", lw=0.9)
    ax.plot(grid, grid ** 3 - 2 * grid + 2, color=BLUE, lw=2.2, label="y = x³ − 2x + 2")
    ax.plot([0, 1], [2, 0], color=RED, lw=1.8, linestyle="--", label="tangent at x = 0 (slope −2) reaches the axis at 1")
    ax.plot([1, 0], [1, 0], color=GREEN, lw=1.8, linestyle="-.", label="tangent at x = 1 (slope 1) reaches the axis at 0")
    ax.plot([0, 0], [0, 2], color=GREY, lw=1.0, linestyle=":")
    ax.plot([1, 1], [0, 1], color=GREY, lw=1.0, linestyle=":")
    ax.plot([0], [2], "o", color=RED, ms=9)
    ax.plot([1], [1], "o", color=GREEN, ms=9)
    ax.plot([0, 1], [0, 0], "s", color="black", ms=8)
    ax.annotate("p(0) = 2", (0, 2), textcoords="offset points", xytext=(8, 6), fontsize=11)
    ax.annotate("p(1) = 1", (1, 1), textcoords="offset points", xytext=(8, -4), fontsize=11)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_ylim(-0.4, 3.4)
    ax.set_title("A cycle: 0 → 1 → 0 → 1 → …\nneither point is a root (the real root is near −1.77)")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.legend(fontsize=9, loc="upper right")

    ax = axes[1]
    grid = np.linspace(-6, 6, 600)
    ax.axhline(0, color="black", lw=0.9)
    ax.plot(grid, np.arctan(grid), color=BLUE, lw=2.2, label="y = arctan(x), root at 0")
    x = 1.5
    styles = [(RED, "--"), (GREEN, "-."), (PURPLE, ":")]
    for k, (colour, line) in enumerate(styles):
        y = math.atan(x)
        new = x - y * (1 + x * x)
        ax.plot([x, new], [y, 0], color=colour, lw=1.8, linestyle=line, label=f"tangent {k + 1}: from {x:.3f} to {new:.3f}")
        ax.plot([x, x], [0, y], color=GREY, lw=1.0, linestyle=":")
        ax.plot([x], [y], "o", color=colour, ms=8)
        ax.plot([new], [0], "s", color="black", ms=7)
        x = new
    ax.set_xlim(-6, 6)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("A start that is too far: from 1.5 each tangent lands\nfarther from the root than the last (1.5, −1.69, 2.32, −5.11, …)")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    path = outdir / "079_newton_failures.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def newton_basins(plt, outdir: Path) -> Path:
    """Which start goes to which root, for two cubics, with capped and refused starts drawn separately."""
    import numpy as np
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap(["#444444", "black", SKY, ORANGE, GREEN])
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 8.6))
    jobs = [("p(z) = z³ − 1", [1, 0, 0, -1], [1.0, -0.5 + 0.8660254037844386j, -0.5 - 0.8660254037844386j]),
            ("p(z) = z³ − 2z + 2", [1, 0, -2, 2], None)]
    for ax, (title, coeffs, roots) in zip(axes, jobs):
        if roots is None:
            roots = list(np.roots(coeffs))
        axis, label = basin_labels(coeffs, roots, side=601)
        ax.imshow(label, origin="lower", extent=(axis[0], axis[-1], axis[0], axis[-1]), cmap=cmap, vmin=-2, vmax=2,
                  interpolation="nearest")
        markers = ["o", "s", "^"]
        for index, root in enumerate(roots):
            ax.plot([root.real], [np.imag(root)], markers[index], color="white", mec="black", mew=1.8, ms=13)
            ax.annotate(f"root {index + 1}", (np.real(root), np.imag(root)), textcoords="offset points", xytext=(10, 8),
                        fontsize=11, fontweight="bold",
                        bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.2"))
        capped = int(np.sum(label == -1))
        refused = int(np.sum(label == -2))
        ax.set_xlabel("real part of the start")
        ax.set_ylabel("imaginary part of the start")
        ax.set_title(f"{title}\n601 × 601 starts; step cap reached: {capped}; derivative refused: {refused}", fontsize=12)
        handles = [Patch(facecolor=SKY, edgecolor="black", label="reaches root 1 (circle)"),
                   Patch(facecolor=ORANGE, edgecolor="black", label="reaches root 2 (square)"),
                   Patch(facecolor=GREEN, edgecolor="black", label="reaches root 3 (triangle)"),
                   Patch(facecolor="black", edgecolor="black", label="no root after 60 steps (capped)")]
    axes[0].annotate("start 0: derivative is zero,\nno Newton step exists", (0, 0), textcoords="offset points",
                     xytext=(-150, 60), fontsize=10, arrowprops=dict(arrowstyle="->", color="black"),
                     bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.2"))
    axes[1].annotate("black: unresolved after 60 steps;\na cap does not identify a cycle", (0.0, 0.0), textcoords="offset points",
                     xytext=(30, 95), fontsize=10, arrowprops=dict(arrowstyle="->", color="white"),
                     bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.2"))
    fig.legend(handles=handles, fontsize=11, loc="lower center", ncol=4, framealpha=0.95)
    fig.suptitle("Which start reaches which root under Newton's method (a finite computed picture, 60 steps at most)",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    path = outdir / "079_newton_basins.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def wilkinson(plt, outdir: Path) -> Path:
    """Roots of (x-1)(x-2)...(x-20) before and after one coefficient changes by 2^-23, and the sensitivity of each root."""
    roots = wilkinson_roots()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    ax.axhline(0, color="black", lw=0.8)
    ax.plot(range(1, 21), [0] * 20, "o", color=BLUE, ms=9, mfc="none", mew=1.8, label="roots before: 1, 2, …, 20")
    ax.plot([r.real for r in roots], [r.imag for r in roots], "x", color=RED, ms=10, mew=2.2,
            label="roots after the x¹⁹ coefficient changes\nfrom −210 to −210 − 2⁻²³")
    ax.set_xlabel("real part")
    ax.set_ylabel("imaginary part")
    ax.set_xlim(0, 22)
    ax.set_ylim(-4.2, 4.2)
    ax.set_xticks(range(0, 23, 2))
    ax.set_title("A relative change of 5.7e−10 in one coefficient\nmoves ten of the twenty roots off the real line")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.legend(fontsize=10, loc="upper left")

    ax = axes[1]
    ks = list(range(1, 21))
    sens = []
    for k in ks:
        slope = 1
        for j in ks:
            if j != k:
                slope *= (k - j)
        sens.append(abs(Fraction(k ** 19, slope)))
    ax.bar(ks, [float(s) for s in sens], color=ORANGE, edgecolor="black")
    ax.set_yscale("log")
    ax.set_xlabel("root k")
    ax.set_ylabel("|k¹⁹ / p′(k)|: root movement per unit change of the x¹⁹ coefficient")
    ax.set_xticks(ks[::2])
    ax.set_title("First-order sensitivity of each root\n(largest near k = 16: about 2.4e9)")
    ax.grid(True, axis="y", color="#dddddd", lw=0.6)
    fig.tight_layout()
    path = outdir / "079_wilkinson.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def residual_vs_error(plt, outdir: Path) -> Path:
    """|p(z)| against |z - 1| for (z - 1)^m: the same residual means very different errors."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    e = np.logspace(-13, 0, 200)
    styles = [(1, BLUE, "-", "o"), (2, ORANGE, "--", "s"), (3, RED, "-.", "^")]
    for m, colour, line, marker in styles:
        ax.loglog(e, e ** m, color=colour, linestyle=line, lw=2, label=f"m = {m}: |p(z)| = |z − 1|^{m}")
        hit = 1e-12 ** (1 / m)
        ax.plot([hit], [1e-12], marker, color=colour, ms=10, mec="black")
        ax.annotate(f"error {hit:.0e}", (hit, 1e-12), textcoords="offset points", xytext=(6, -16), fontsize=11)
    ax.axhline(1e-12, color=GREY, lw=1.2)
    ax.text(1e-10, 2.5e-12, "residual |p(z)| = 1e−12", fontsize=11, color=GREY)
    ax.set_xlabel("error |z − 1| (log scale)")
    ax.set_ylabel("residual |p(z)| (log scale)")
    ax.set_ylim(1e-20, 10)
    ax.set_title("The same small residual, three different errors:\nat a root of multiplicity m the residual is the error to the power m")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.legend(fontsize=11, loc="upper left")
    fig.tight_layout()
    path = outdir / "079_residual_vs_error.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def quadratic_model(plt, outdir: Path) -> Path:
    """Newton's method for a minimum: minimize the second-order Taylor model."""
    import numpy as np

    def f(w):
        return np.exp(w) - 2 * w

    w0 = 2.0
    g, h = math.exp(w0) - 2, math.exp(w0)
    step = -g / h
    grid = np.linspace(0.0, 2.6, 400)
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    ax.plot(grid, f(grid), color=BLUE, lw=2.4, label="loss f(w) = e^w − 2w")
    ax.plot(grid, f(w0) + g * (grid - w0), color=GREY, lw=1.6, linestyle=":",
            label="first-order model (tangent line): no minimum of its own")
    ax.plot(grid, f(w0) + g * (grid - w0) + 0.5 * h * (grid - w0) ** 2, color=RED, lw=2.0, linestyle="--",
            label="second-order model: f + g·s + ½·h·s²")
    ax.plot([w0], [f(w0)], "o", color="black", ms=9, label="current point w = 2")
    w1 = w0 + step
    ax.plot([w1], [f(w0) + g * step + 0.5 * h * step * step], "s", color=RED, ms=10, mec="black",
            label=f"minimum of the model: w + s with s = −g/h = {step:.3f}")
    ax.plot([math.log(2)], [f(math.log(2))], "*", color=ORANGE, ms=18, mec="black", label="true minimum, w = ln 2 ≈ 0.693")
    ax.axvline(w1, color=RED, lw=0.8, linestyle=":")
    ax.set_ylim(0, 6)
    ax.set_xlabel("parameter w")
    ax.set_ylabel("loss")
    ax.set_title("Newton's method for a minimum: build the parabola that matches\nvalue, slope and curvature at the current point, and jump to its lowest point")
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    path = outdir / "079_quadratic_model.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [draw(plt, outdir) for draw in
            (tangent_steps, newton_vs_bisection, newton_failures, newton_basins, wilkinson, residual_vs_error,
             quadratic_model)]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
