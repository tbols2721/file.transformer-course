"""f050.py -- figures for prereq lesson 050 (differential equations and Euler error).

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
STYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D", "v"]


def _direction_field(plt, path: Path, a: float = -0.5, y0: float = 2.0) -> Path:
    """Slope marks of y' = a*y, a family of solutions, and the one selected by y(0) = y0."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for t in np.linspace(0, 4, 17):
        for y in np.linspace(-3, 3, 13):
            slope = a * y
            length = 0.09
            dt = length / math.sqrt(1 + slope**2)
            ax.plot([t - dt, t + dt], [y - slope * dt, y + slope * dt], color=GREY, lw=1.0)
    ts = np.linspace(0, 4, 200)
    for start in (-3, -2, -1, 0, 1, 3):
        ax.plot(ts, start * np.exp(a * ts), color=BLUE, lw=1.0, linestyle="--")
    ax.plot([], [], color=BLUE, lw=1.0, linestyle="--", label="other solutions of the same law (other initial values)")
    ax.plot(ts, y0 * np.exp(a * ts), color=RED, lw=2.6, label=f"the solution with y(0) = {y0:g}")
    ax.plot([0], [y0], marker="o", color=RED, markersize=10, linestyle="none", label="initial condition")
    ax.plot([], [], color=GREY, lw=1.0, label="short marks: the slope a·y the law assigns at that point")
    ax.set_xlabel("time t", fontsize=12)
    ax.set_ylabel("state y", fontsize=12)
    ax.set_xlim(-0.15, 4.15)
    ax.set_ylim(-3.4, 3.4)
    ax.set_title(f"The law y′ = {a:g}·y gives a slope at every point;\nthe initial condition picks one curve that follows the slopes",
                 fontsize=12)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _logistic_and_blowup(plt, path: Path, starts=(0.05, 0.25, 0.5, 0.9)) -> Path:
    """Left: logistic solutions between the equilibria 0 and 1. Right: y = 1/(1-t) leaves every bound before t = 1."""
    import numpy as np

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 5.0))
    ts = np.linspace(0, 8, 300)
    left.axhline(0, color="black", lw=2.2, label="equilibria y = 0 and y = 1")
    left.axhline(1, color="black", lw=2.2)
    for k, start in enumerate(starts):
        ys = 1 / (1 + (1 - start) / start * np.exp(-ts))
        left.plot(ts, ys, color=[BLUE, RED, GREEN, PURPLE][k % 4], lw=2.0, linestyle=STYLES[k % 4],
                  label=f"y(0) = {start:g}")
    left.set_xlabel("time t", fontsize=12)
    left.set_ylabel("state y", fontsize=12)
    left.set_ylim(-0.12, 1.12)
    left.set_title("y′ = y(1 − y): solutions between the equilibria\nrise toward 1 and never touch it", fontsize=12)
    left.legend(fontsize=9, loc="lower right")

    tb = np.linspace(0, 0.97, 300)
    right.plot(tb, 1 / (1 - tb), color=RED, lw=2.4, label="y(t) = 1/(1 − t), solution of y′ = y², y(0) = 1")
    right.axvline(1.0, color="black", lw=1.4, linestyle="--", label="t = 1: no finite value can continue the solution")
    right.set_xlabel("time t", fontsize=12)
    right.set_ylabel("state y", fontsize=12)
    right.set_xlim(0, 1.25)
    right.set_ylim(0, 35)
    right.set_title("y′ = y²: a smooth law whose solution\nleaves every bound in finite time", fontsize=12)
    right.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _picard_iterates(plt, path: Path, count: int = 4, radius: float = 0.5) -> Path:
    """Left: Picard iterates u_0..u_count for y' = -y, y(0) = 1. Right: uniform distances and the proved bound."""
    import numpy as np

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 5.0))
    ts = np.linspace(-radius, radius, 300)

    def iterate(n, t):
        return sum((-t) ** k / math.factorial(k) for k in range(n + 1))

    colours = [GREY, ORANGE, GREEN, PURPLE, BLUE, RED]
    for n in range(count + 1):
        left.plot(ts, iterate(n, ts), color=colours[n % 6], lw=1.8, linestyle=STYLES[n % 4], label=f"u_{n}")
    left.plot(ts, np.exp(-ts), color="black", lw=3.0, alpha=0.45, label="exact solution exp(−t)")
    left.set_xlabel("time t (the interval I)", fontsize=12)
    left.set_ylabel("value of the candidate function", fontsize=12)
    left.set_title("Each Picard iterate is a whole function on I;\neach is closer to the solution everywhere", fontsize=12)
    left.legend(fontsize=9, loc="upper right")

    ns = list(range(0, 7))
    dist = [float(np.max(np.abs(np.exp(-ts) - iterate(n, ts)))) for n in ns]
    q = radius * 1.0
    d10 = radius
    bound = [q**n * d10 / (1 - q) for n in ns]
    right.semilogy(ns, dist, color=BLUE, marker="o", lw=2.0, label="measured uniform distance d(u, u_n)")
    right.semilogy(ns, bound, color=RED, marker="s", lw=2.0, linestyle="--", label="proved bound qⁿ·d(u₁,u₀)/(1 − q), q = 1/2")
    right.set_xlabel("iteration n", fontsize=12)
    right.set_ylabel("uniform distance on I (logarithmic scale)", fontsize=12)
    right.set_title("The distance to the solution falls at least\ngeometrically, as the contraction proof says", fontsize=12)
    right.legend(fontsize=9, loc="lower left")
    right.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _nonunique(plt, path: Path, delays=(0.0, 1.0, 2.0, 3.0)) -> Path:
    """Several solutions of y' = 2 sqrt(|y|) through the same initial point y(0) = 0."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ts = np.linspace(0, 4.5, 400)
    colours = [BLUE, RED, GREEN, PURPLE]
    for k, c in enumerate(delays):
        ax.plot(ts, np.where(ts <= c, 0.0, (ts - c) ** 2), color=colours[k % 4], lw=2.2, linestyle=STYLES[k % 4],
                label=f"waits until t = {c:g}, then (t − {c:g})²")
    ax.plot(ts, np.zeros_like(ts), color="black", lw=1.2, linestyle=":", label="y = 0 for all time (also a solution)")
    ax.plot([0], [0], marker="o", color="black", markersize=10, linestyle="none", label="the one initial condition y(0) = 0")
    ax.set_xlabel("time t", fontsize=12)
    ax.set_ylabel("state y", fontsize=12)
    ax.set_ylim(-0.6, 8)
    ax.set_title("y′ = 2√|y|, y(0) = 0: one initial condition, many solutions\n(the rate is continuous but not Lipschitz at y = 0)",
                 fontsize=12)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _euler_steps(plt, path: Path, count: int = 4, final_time: float = 1.0) -> Path:
    """Euler's tangent steps for y' = -y, y(0) = 1, beside the exact solution, with the solution curves each step follows."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    step = final_time / count
    ts = np.linspace(0, final_time, 300)
    ax.plot(ts, np.exp(-ts), color=BLUE, lw=2.6, label="exact solution y(t) = exp(−t)")
    times = [n * step for n in range(count + 1)]
    states = [1.0]
    for n in range(count):
        states.append(states[n] + step * (-states[n]))
    for n in range(1, count):
        local = np.linspace(times[n], final_time, 100)
        ax.plot(local, states[n] * np.exp(-(local - times[n])), color=GREY, lw=1.0, linestyle=":")
    ax.plot([], [], color=GREY, lw=1.0, linestyle=":", label="exact solutions through the computed points")
    ax.plot(times, states, color=RED, lw=2.0, marker="o", markersize=8, label=f"Euler, {count} steps of size {step:g}")
    for n in range(count + 1):
        exact = math.exp(-times[n])
        if n > 0:
            ax.plot([times[n], times[n]], [states[n], exact], color=ORANGE, lw=3.0)
        if n == 0:
            ax.text(times[n] + 0.02, states[n] + 0.012, f"Y_{n} = {states[n]:.4f}", fontsize=10, color=RED)
        else:
            ax.text(times[n] - 0.015, states[n] - 0.035, f"Y_{n} = {states[n]:.4f}", fontsize=10, color=RED, ha="right")
    ax.plot([], [], color=ORANGE, lw=3.0, label="error at each grid time: the gap |Y_n − y(t_n)|")
    ax.set_xlabel("time t", fontsize=12)
    ax.set_ylabel("state y", fontsize=12)
    ax.set_xlim(-0.03, final_time * 1.06)
    ax.set_ylim(min(states) - 0.09, 1.07)
    ax.set_title("Euler follows the tangent for one whole step, then recomputes the slope;\neach step uses the rate at its current computed state",
                 fontsize=12)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _error_loglog(plt, path: Path, max_power: int = 10) -> Path:
    """Global error at t = 1 and one-step defect against the step, on log-log axes, with slope guides."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    steps = np.array([1 / 2**k for k in range(1, max_power + 1)])
    exact = math.exp(-1.0)
    global_error = np.array([abs((1 - s) ** round(1 / s) - exact) for s in steps])
    defect = np.array([math.exp(-s) - (1 - s) for s in steps])
    ax.loglog(steps, global_error, color=BLUE, marker="o", lw=2.0, label="global error at t = 1 (many steps)")
    ax.loglog(steps, defect, color=RED, marker="s", lw=2.0, linestyle="--", label="one-step defect (one step from the exact state)")
    ax.loglog(steps, 0.5 * (math.e - 1) * steps, color=GREY, lw=1.4, linestyle=":", label="proved bound (Δ/2)(e − 1): slope 1")
    ax.loglog(steps, 0.5 * steps**2, color=GREY, lw=1.4, linestyle="-.", label="proved bound Δ²/2: slope 2")
    ax.set_xlabel("step size Δ (logarithmic scale)", fontsize=12)
    ax.set_ylabel("error (logarithmic scale)", fontsize=12)
    ax.set_title("As the step shrinks here, the global-error slope approaches 1\nand the one-step-defect slope approaches 2", fontsize=12)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _instability(plt, path: Path, products=(0.5, 1.5, 2.0, 2.5), count: int = 8) -> Path:
    """Euler on y' = -y for several steps: the multiplier 1 - a*step decides decay, oscillation or growth."""
    import numpy as np

    fig, axes = plt.subplots(1, len(products), figsize=(3.4 * len(products), 4.6), sharey=True)
    for k, (ax, product) in enumerate(zip(np.atleast_1d(axes), products)):
        multiplier = 1 - product
        times = [n * product for n in range(count + 1)]
        states = [multiplier**n for n in range(count + 1)]
        fine = np.linspace(0, max(times), 200)
        ax.plot(fine, np.exp(-fine), color=BLUE, lw=2.0, label="exact exp(−t)")
        ax.plot(times, states, color=RED, lw=1.6, marker=MARKERS[k % 5], markersize=6, linestyle="--", label="Euler")
        ax.axhline(0, color=GREY, lw=0.8)
        if abs(multiplier) < 1:
            verdict = "decays"
        elif abs(multiplier) == 1:
            verdict = "never decays"
        else:
            verdict = "grows"
        ax.set_title(f"a·Δ = {product:g}\nmultiplier {multiplier:g}: {verdict}", fontsize=11)
        ax.set_xlabel("time t", fontsize=11)
        ax.set_ylim(-4.5, 4.5)
        if k == 0:
            ax.set_ylabel("state y", fontsize=12)
            ax.legend(fontsize=9, loc="lower left")
    fig.suptitle("The exact solution of y′ = −y always decays; Euler's values decay only when |1 − a·Δ| < 1", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _gradient_flow(plt, path: Path, alphas=(0.02, 0.15, 0.19), steps: int = 25) -> Path:
    """Contours of f = (x^2 + 10 y^2)/2, the exact gradient-flow path and gradient-descent iterates for several steps."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    grid_x = np.linspace(-0.25, 1.15, 300)
    grid_y = np.linspace(-1.15, 1.15, 300)
    xx, yy = np.meshgrid(grid_x, grid_y)
    ax.contour(xx, yy, 0.5 * (xx**2 + 10 * yy**2), levels=[0.05, 0.3, 1.0, 2.5, 5.0], colors=GREY, linewidths=0.9)
    ts = np.linspace(0, 6, 600)
    ax.plot(np.exp(-ts), np.exp(-10 * ts), color="black", lw=3.0, label="gradient flow x′ = −∇f(x): exact path")
    colours = [BLUE, GREEN, RED, PURPLE]
    for k, alpha in enumerate(alphas):
        p = np.array([1.0, 1.0])
        pts = [p.copy()]
        for _ in range(steps):
            p = p - alpha * np.array([1.0, 10.0]) * p
            pts.append(p.copy())
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], color=colours[k % 4], lw=1.4, linestyle=STYLES[(k + 1) % 4], marker=MARKERS[k % 5],
                markersize=5, label=f"gradient descent, step α = {alpha:g} (10α = {10 * alpha:g})")
    ax.plot([1], [1], marker="*", color="black", markersize=16, linestyle="none", label="start (1, 1)")
    ax.plot([0], [0], marker="x", color="black", markersize=10, mew=2, linestyle="none", label="minimum (0, 0)")
    ax.set_xlabel("x (curvature 1: the slow direction)", fontsize=12)
    ax.set_ylabel("y (curvature 10: the fast direction)", fontsize=12)
    ax.set_xlim(-0.25, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_title("Gradient descent is Euler's method on the gradient-flow equation:\nsmall steps follow the flow; steps near 2/10 overshoot in the steep direction",
                 fontsize=12)
    ax.legend(fontsize=9, loc="lower left", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 050 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _direction_field(plt, outdir / "050_direction_field.png"),
        _logistic_and_blowup(plt, outdir / "050_logistic_and_blowup.png"),
        _picard_iterates(plt, outdir / "050_picard_iterates.png"),
        _nonunique(plt, outdir / "050_nonunique.png"),
        _euler_steps(plt, outdir / "050_euler_steps.png"),
        _error_loglog(plt, outdir / "050_error_loglog.png"),
        _instability(plt, outdir / "050_instability.png"),
        _gradient_flow(plt, outdir / "050_gradient_flow.png"),
    ]
