"""f048.py -- figures for prereq lesson 048 (convexity, smoothness and gradient descent).

make(outdir) draws every figure of the lesson into outdir and returns the paths.
Importing this file does nothing. Colours are from the Okabe-Ito colour-blind-safe set, and every
colour difference is repeated by a line style, a marker shape, a hatch pattern or a text label.
"""
from __future__ import annotations

import math
from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
GREY = "#777777"


def descend(H, start, alpha, steps):
    """Gradient descent on (1/2) p^T H p for a symmetric 2 x 2 matrix H; returns the list of points."""
    (a, b), (_, c) = H
    x, y = start
    points = [(x, y)]
    for _ in range(steps):
        gx, gy = a * x + b * y, b * x + c * y
        x, y = x - alpha * gx, y - alpha * gy
        points.append((x, y))
    return points


def _chord(plt, path: Path, left=1.0, right=3.0, t=0.25) -> Path:
    """x^2 with a chord above and a tangent below; x^3 with a chord below the graph."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    ax = axes[0]
    xs = np.linspace(-0.6, 3.6, 300)
    ax.plot(xs, xs**2, color="black", linewidth=2, label="f(x) = x²")
    ax.plot([left, right], [left**2, right**2], "-", color=RED, linewidth=2.2, marker="o", markersize=8,
            label="chord (never below the graph)")
    ax.plot(xs, left**2 + 2 * left * (xs - left), "--", color=BLUE, linewidth=2,
            label=f"tangent at x = {left:g} (never above the graph)")
    z = (1 - t) * left + t * right
    chord_value = (1 - t) * left**2 + t * right**2
    ax.plot([z, z], [z**2, chord_value], ":", color="black", linewidth=2)
    ax.plot([z], [z**2], "s", color="black", markersize=7)
    ax.annotate(f"at x = {z:g}: chord {chord_value:g}, graph {z * z:g}\ngap = t(1−t)(x−y)² = {chord_value - z * z:g}",
                xy=(z, (z**2 + chord_value) / 2), xytext=(z - 1.9, chord_value + 3.2), fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("value", fontsize=12)
    ax.set_ylim(-2.5, 13)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10, loc="upper left")
    ax.set_title("Convex: every chord above, every tangent below", fontsize=12)

    ax = axes[1]
    xs = np.linspace(-2.6, 1.6, 300)
    ax.plot(xs, xs**3, color="black", linewidth=2, label="f(x) = x³")
    ax.plot([-2, 0], [-8, 0], "-", color=RED, linewidth=2.2, marker="o", markersize=8,
            label="chord from x = −2 to x = 0")
    ax.plot([-1, -1], [-4, -1], ":", color="black", linewidth=2)
    ax.plot([-1], [-1], "s", color="black", markersize=7)
    ax.annotate("at x = −1: chord −4, graph −1\nthe graph is ABOVE the chord", xy=(-1, -2.5), xytext=(-0.55, -9.5),
                fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("value", fontsize=12)
    ax.set_ylim(-14, 5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10, loc="upper left")
    ax.set_title("Not convex on ℝ: one chord below the graph is enough", fontsize=12)
    fig.suptitle("The chord inequality: mix-then-evaluate is at most evaluate-then-mix", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _upper_lower(plt, path: Path, x0=2.0) -> Path:
    """f(x) = sqrt(1 + x^2) (L = 1) between its tangent and the descent lemma's parabola at x0."""
    import numpy as np

    L = 1.0
    f = lambda x: np.sqrt(1 + x * x)
    df = lambda x: x / np.sqrt(1 + x * x)
    xs = np.linspace(-1.2, 4.2, 400)
    tangent = f(x0) + df(x0) * (xs - x0)
    upper = tangent + 0.5 * L * (xs - x0) ** 2
    x1 = x0 - df(x0) / L
    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    ax.fill_between(xs, tangent, upper, facecolor=ORANGE, alpha=0.18, hatch="..", edgecolor=ORANGE, linewidth=0)
    ax.plot(xs, f(xs), color="black", linewidth=2.4, label="f(x) = √(1 + x²), with L = 1")
    ax.plot(xs, tangent, "--", color=BLUE, linewidth=2, label="tangent at the current point: lower bound (convexity)")
    ax.plot(xs, upper, "-.", color=RED, linewidth=2, label="tangent + (L/2)(x − x₀)²: upper bound (descent lemma)")
    ax.plot([x0], [f(x0)], "o", color="black", markersize=10, zorder=5)
    ax.annotate(f"current point x₀ = {x0:g}", xy=(x0, f(x0)), xytext=(x0 + 0.25, f(x0) - 0.55), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"))
    low = float(f(x0) - df(x0) ** 2 / (2 * L))
    ax.plot([x1], [low], "s", color=RED, markersize=10, zorder=5)
    ax.annotate(f"lowest point of the parabola:\nx₀ − f′(x₀)/L = {x1:.3f}\n(one step with step size 1/L)", xy=(x1, low),
                xytext=(x1 - 2.2, low + 1.35), fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate("", xy=(x1, low), xytext=(x1, float(f(x0))), arrowprops=dict(arrowstyle="<->", color=GREEN, linewidth=2))
    ax.annotate(f"guaranteed decrease\nf′(x₀)²/(2L) = {df(x0) ** 2 / (2 * L):.3f}", xy=(x1, (low + float(f(x0))) / 2),
                xytext=(2.45, 1.05), fontsize=10.5, va="center", arrowprops=dict(arrowstyle="->", color="black"))
    ax.plot([x1], [f(x1)], "D", color=GREEN, markersize=8, zorder=5)
    ax.annotate(f"actual value after the step: {float(f(x1)):.3f}", xy=(x1, float(f(x1))), xytext=(x1 - 2.25, 0.62),
                fontsize=10.5, arrowprops=dict(arrowstyle="->", color="black"))
    ax.axhline(float(f(x0)), color=GREY, linewidth=0.8, linestyle=":")
    ax.set_xlim(-1.2, 4.2)
    ax.set_ylim(0.3, 4.3)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("value", fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10, loc="upper left")
    ax.set_title("A gradient step of size 1/L minimizes a parabola that lies above the function", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _scalar_factor(plt, path: Path, marks=(0.5, 1.0, 1.5, 2.0, 2.5)) -> Path:
    """|1 - alpha*lambda| against alpha*lambda with the three regimes shaded."""
    import numpy as np

    u = np.linspace(0, 3, 301)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.axvspan(0, 1, facecolor=GREEN, alpha=0.15, hatch="//", edgecolor=GREEN, linewidth=0)
    ax.axvspan(1, 2, facecolor=ORANGE, alpha=0.18, hatch="..", edgecolor=ORANGE, linewidth=0)
    ax.axvspan(2, 3, facecolor=RED, alpha=0.13, hatch="xx", edgecolor=RED, linewidth=0)
    ax.plot(u, np.abs(1 - u), color="black", linewidth=2.5)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.3)
    ax.text(0.03, 1.03, "size 1: the error neither shrinks nor grows", fontsize=10, va="bottom")
    ax.text(0.5, 1.72, "shrinks,\nno sign change", ha="center", fontsize=11.5, fontweight="bold")
    ax.text(1.5, 1.72, "overshoots,\nstill shrinks", ha="center", fontsize=11.5, fontweight="bold")
    ax.text(2.5, 1.72, "diverges", ha="center", fontsize=11.5, fontweight="bold")
    for m in marks:
        factor = 1 - m
        ax.plot([m], [abs(factor)], "o", color="black", markersize=9, zorder=5)
        label = f"factor {factor:g}".replace("-", "−")
        offset = (0.07, 0.2) if m < 2 else (0.1, -0.24)
        ax.annotate(label, xy=(m, abs(factor)), xytext=(m + offset[0], abs(factor) + offset[1]), fontsize=10.5,
                    arrowprops=dict(arrowstyle="-", color=GREY))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2.1)
    ax.set_xlabel("αλ  (step size × curvature, a pure number)", fontsize=12)
    ax.set_ylabel("|1 − αλ|  (size of the factor per step)", fontsize=12)
    ax.set_title("One-variable quadratic: the error is multiplied by 1 − αλ at every step; stable for 0 < αλ < 2",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _three_trajectories(plt, path: Path, H=((6.0, 2.0), (2.0, 6.0)), start=(2.0, 0.0),
                        alphas=(0.02, 1 / 6, 0.275), steps=(25, 8, 5), limit=3.4) -> Path:
    """Three gradient-descent paths on the contours of (1/2) p^T H p: too small, good, diverging."""
    import numpy as np

    Hm = np.array(H, dtype=float)
    values, vectors = np.linalg.eigh(Hm)
    grid = np.linspace(-limit, limit, 401)
    X, Y = np.meshgrid(grid, grid)
    F = 0.5 * (Hm[0, 0] * X**2 + 2 * Hm[0, 1] * X * Y + Hm[1, 1] * Y**2)
    fig, ax = plt.subplots(figsize=(9.6, 9.0))
    top = float(F.max())
    ax.contour(X, Y, F, levels=[top * f for f in (0.004, 0.02, 0.06, 0.13, 0.25, 0.42, 0.65)], colors="#aaaaaa",
               linewidths=1.0)
    for i, label in ((1, "steep"), (0, "shallow")):
        v = vectors[:, i]
        if v[0] < 0:
            v = -v
        ax.plot([-limit * v[0], limit * v[0]], [-limit * v[1], limit * v[1]], color=GREY, linewidth=1.2,
                linestyle="-" if i == 1 else "--")
        ax.text(0.86 * limit * v[0], 0.86 * limit * v[1], f"{label} direction\ncurvature λ = {values[i]:g}", fontsize=10.5,
                ha="center", va="center", bbox=dict(facecolor="white", edgecolor=GREY, pad=2))
    styles = [("o", ":", BLUE, "too small"), ("s", "-", GREEN, "good"), ("^", "--", RED, "too large: diverges")]
    threshold = 2 / float(values[-1])
    for alpha, n, (marker, line, colour, name) in zip(alphas, steps, styles):
        pts = descend(H, start, alpha, n)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, line, color=colour, marker=marker, markersize=7.5, linewidth=1.8, clip_on=True,
                label=f"α = {alpha:.3g} ({name}), {n} steps shown; factors "
                      f"{1 - alpha * values[1]:+.2f} steep, {1 - alpha * values[0]:+.2f} shallow")
    ax.plot([start[0]], [start[1]], "o", color="black", markersize=11, zorder=6)
    ax.annotate("start", xy=start, xytext=(start[0] + 0.25, start[1] - 0.45), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.plot([0], [0], "*", color="black", markersize=15, zorder=6)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.legend(fontsize=10, loc="lower left", framealpha=0.95)
    ax.set_title(f"Gradient descent on a quadratic bowl: the largest stable step size is 2/λ_max = {threshold:.3g}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _rates(plt, path: Path, steps=1000) -> Path:
    """Measured objective gaps against the O(1/K) bound and the geometric bound."""
    def flat_value(x):
        return x**4 / 4 if abs(x) <= 1 else abs(x) - 0.75

    def flat_grad(x):
        return x**3 if abs(x) <= 1 else math.copysign(1.0, x)

    x = 2.0
    ks, gaps = [], []
    for k in range(1, steps + 1):
        x = x - flat_grad(x) / 3.0
        ks.append(k)
        gaps.append(flat_value(x))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6))
    ax = axes[0]
    shown = [i for i in range(len(ks)) if ks[i] in (1, 2, 3, 5, 8, 13, 20, 32, 50, 80, 130, 200, 320, 500, 800, 1000)]
    ax.loglog([ks[i] for i in shown], [gaps[i] for i in shown], "o-", color=BLUE, markersize=7, linewidth=1.4,
              label="measured gap f(x_K) − f*")
    ax.loglog(ks, [3.0 * 4.0 / (2 * k) for k in ks], "--", color=RED, linewidth=2, label="bound L‖x₀ − x*‖²/(2K) = 6/K")
    ax.text(30, 0.5, "bound: slope −1", color=RED, fontsize=11)
    ax.text(90, 1.2e-3, "measured: slope −2", color=BLUE, fontsize=11)
    ax.set_xlabel("number of steps K (logarithmic scale)", fontsize=12)
    ax.set_ylabel("objective gap (logarithmic scale)", fontsize=12)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=10, loc="lower left")
    ax.set_title("Convex, flat-bottomed, not strongly convex:\nslow decay, and still below the 1/K bound", fontsize=11.5)

    ax = axes[1]
    pts = descend(((6.0, 2.0), (2.0, 6.0)), (2.0, 0.0), 1 / 8, 14)
    q = [3 * p[0] ** 2 + 2 * p[0] * p[1] + 3 * p[1] ** 2 for p in pts]
    k2 = list(range(1, 15))
    ax.semilogy(k2, q[1:], "s-", color=BLUE, markersize=7, linewidth=1.4, label="measured gap (ratio 1/4 per step)")
    ax.semilogy(k2, [16.0 / k for k in k2], "--", color=RED, linewidth=2, label="1/K bound: 16/K")
    ax.semilogy(k2, [12.0 * 0.5**k for k in k2], "-.", color=GREEN, linewidth=2,
                label="geometric bound: 12·(1 − μ/L)^K = 12·(1/2)^K")
    ax.set_xlabel("number of steps K (linear scale)", fontsize=12)
    ax.set_ylabel("objective gap (logarithmic scale)", fontsize=12)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=10, loc="lower left")
    ax.set_title("Strongly convex quadratic 3x² + 2xy + 3y² (μ = 4, L = 8):\na straight line on this scale is geometric decay",
                 fontsize=11.5)
    fig.suptitle("Bounds are guarantees, not predictions: measured gaps against the two theorems", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def product_path(start, alpha, steps):
    """Gradient descent on (w1 w2 - 1)^2; stops early if the weights leave a large box."""
    w1, w2 = start
    points = [(w1, w2)]
    for _ in range(steps):
        r = w1 * w2 - 1
        w1, w2 = w1 - alpha * 2 * r * w2, w2 - alpha * 2 * r * w1
        points.append((w1, w2))
        if abs(w1) > 1e3 or abs(w2) > 1e3:
            break
    return points


def _nonconvex(plt, path: Path, start=(4.0, 0.3), alphas=(0.02, 0.1), steps=400) -> Path:
    """(w1 w2 - 1)^2: the same start ends at different minimizers for different step sizes."""
    import numpy as np

    g1 = np.linspace(-0.6, 5.2, 500)
    g2 = np.linspace(-2.1, 2.6, 400)
    X, Y = np.meshgrid(g1, g2)
    F = (X * Y - 1) ** 2
    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    ax.contour(X, Y, F, levels=[0.02, 0.1, 0.4, 1.0, 2.5, 6, 14, 30], colors="#aaaaaa", linewidths=0.9)
    curve = np.linspace(1 / 2.6, 5.2, 300)
    ax.plot(curve, 1 / curve, color="black", linewidth=3, label="minimizers: w₁w₂ = 1 (loss 0)")
    styles = [("o", ":", BLUE), ("s", "-", GREEN), ("^", "--", RED)]
    notes = []
    for alpha, (marker, line, colour) in zip(alphas, styles):
        pts = product_path(start, alpha, steps)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        end = pts[-1]
        sharp = 2 * end[0] ** 2 + 2 * end[1] ** 2
        ax.plot(xs, ys, line, color=colour, marker=marker, markersize=5.5, linewidth=1.2, alpha=0.9,
                label=f"α = {alpha:g}: ends at ({end[0]:.2f}, {end[1]:.2f}); curvature there {sharp:.1f}; limit 2/α = {2 / alpha:.0f}")
        ax.plot([end[0]], [end[1]], marker, color=colour, markersize=13, markeredgecolor="black", zorder=6)
        notes.append((end, alpha, sharp))
    ax.plot([start[0]], [start[1]], "o", color="black", markersize=10, zorder=7)
    ax.annotate("start (4, 0.3)", xy=start, xytext=(start[0] + 0.35, start[1] + 0.75), fontsize=11,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.plot([0], [0], "X", color="black", markersize=11, zorder=6)
    ax.annotate("saddle (0, 0): gradient 0, loss 1", xy=(0, 0), xytext=(0.3, -1.2), fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.text(4.55, -0.42, "narrow valley\n(sharp minimizers)", fontsize=10.5, ha="center")
    ax.text(1.75, 1.05, "wide valley\n(flat minimizers)", fontsize=10.5, ha="center")
    ax.set_xlim(-0.6, 5.2)
    ax.set_ylim(-2.1, 2.6)
    ax.set_xlabel("w₁", fontsize=12)
    ax.set_ylabel("w₂", fontsize=12)
    ax.legend(fontsize=10, loc="upper right", framealpha=0.95)
    ax.set_title("Non-convex loss (w₁w₂ − 1)²: these two step sizes lead to different endpoints", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _subgradient_support(plt, path: Path, abs_slope=0.5) -> Path:
    """Global supports at the corners of absolute value, ReLU, and a hinge."""
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.1), constrained_layout=True)
    t = np.linspace(-2, 2, 401)
    ax = axes[0]
    ax.plot(t, np.abs(t), color="black", linewidth=2.5, label="graph |x|")
    ax.plot(t, abs_slope * t, "--", color=BLUE, linewidth=2,
            label=f"candidate g = {abs_slope:g}")
    ax.plot(t, 1.5 * t, ":", color=RED, linewidth=2, label="invalid g = 3/2")
    ax.axhline(0, color=GREY, linestyle="-.", label="support g = 0")
    ax.plot([0], [0], "o", color="black", markersize=7)
    ax.plot([2, 2], [2, 3], color=RED, linewidth=2)
    ax.set_title("|x|: allowable slopes [−1, 1]")
    ax.set_xlabel("input x")
    ax.set_ylim(-3.2, 3.4)

    ax = axes[1]
    ax.plot(t, np.maximum(0, t), color="black", linewidth=2.5, label="graph max(0, x)")
    ax.plot(t, 0.5 * t, "--", color=BLUE, linewidth=2, label="support g = 1/2")
    ax.axhline(0, color=GREY, linestyle="-.", label="support g = 0")
    ax.plot([0], [0], "o", color="black", markersize=7)
    ax.set_title("ReLU: allowable slopes [0, 1]")
    ax.set_xlabel("input x")
    ax.set_ylim(-1.3, 3.4)

    ax = axes[2]
    s = t + 1
    ax.plot(s, np.maximum(0, 1 - s), color="black", linewidth=2.5, label="graph max(0, 1 − s)")
    ax.plot(s, -0.5 * (s - 1), "--", color=BLUE, linewidth=2, label="support g = −1/2")
    ax.axhline(0, color=GREY, linestyle="-.", label="support g = 0")
    ax.plot([1], [0], "o", color="black", markersize=7)
    ax.set_title("Hinge, label +1: slopes [−1, 0]")
    ax.set_xlabel("score s (corner at s = 1)")
    ax.set_ylim(-1.3, 3.4)
    for ax in axes:
        ax.set_ylabel("graph or line height")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9, loc="upper left")
    fig.suptitle("A subgradient defines a line through the corner that stays at or below the whole graph", fontsize=13)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _subgradient_trace(start, steps, diminishing, fixed_step):
    """Exact iterates for |x|, with the choice zero at zero."""
    from fractions import Fraction

    x = Fraction(start)
    trace = [x]
    for k in range(1, steps + 1):
        g = (x > 0) - (x < 0)
        alpha = Fraction(1, k) if diminishing else Fraction(fixed_step)
        x = x - alpha * g
        trace.append(x)
    return trace


def _subgradient_steps(plt, path: Path, start="3/4", fixed_step="1/2", steps=100) -> Path:
    """A fixed step cycles; the 1/k schedule approaches the corner."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.1), constrained_layout=True)
    for diminishing, label, colour, marker in (
        (False, f"fixed step {fixed_step}", BLUE, "o"), (True, "step 1/k", ORANGE, "s")
    ):
        trace = _subgradient_trace(start, steps, diminishing, fixed_step)
        xs = [float(x) for x in trace]
        shown = min(12, steps)
        axes[0].plot(range(shown + 1), xs[:shown + 1], marker=marker, color=colour,
                     linestyle="--" if diminishing else "-", linewidth=1.5, label=label)
        axes[1].plot(range(steps + 1), [abs(x) for x in xs], marker=marker,
                     markevery=max(1, steps // 12), markersize=4, color=colour,
                     linestyle="--" if diminishing else "-", linewidth=1.5, label=label)
    axes[0].set_title("Early iterates: crossing zero can repeat")
    axes[0].set_ylabel("signed iterate xₖ")
    axes[1].set_title("Distance to zero: diminishing jumps shrink")
    axes[1].set_ylabel("|xₖ| = objective value")
    for ax in axes:
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("update number k (0 is the start)")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f"Subgradient updates on |x| from {start}; choose g = 0 at zero", fontsize=13)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _subgradient_limits(plt, path: Path) -> Path:
    """Failure of descent and failure of a whole-network optimality certificate."""
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), constrained_layout=True)
    alpha = np.linspace(0, 0.6, 121)
    ax = axes[0]
    ax.plot(alpha, 2 * alpha, color=BLUE, linewidth=2.4, label="F(−α, 0) = 2α")
    ax.plot([0.01, 0.1, 0.5], [0.02, 0.2, 1], "s", color=BLUE, label="three checked steps")
    ax.axhline(0, color=GREY, linestyle=":", label="starting value F(0,0) = 0")
    ax.set_xlabel("step size α along −g = (−1, 0)")
    ax.set_ylabel("F after the step")
    ax.set_title("Convex F(u,v) = max(u, −2u + v)\nA valid negative subgradient can point uphill")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(alpha=0.25)

    ax = axes[1]
    w = np.linspace(-1.5, 2.2, 371)
    loss = (np.maximum(0, w) - 1) ** 2
    ax.plot(w, loss, color="black", linewidth=2.4, label="loss L(w) = (ReLU(w) − 1)²")
    ax.plot([-1, 1], [1, 0], "--o", color=BLUE, linewidth=2, label="chord between −1 and 1")
    ax.axhline(1, color=RED, linestyle=":", linewidth=2, label="false support from backward value 0")
    ax.plot([0], [1], "s", color="black", markersize=8)
    ax.plot([0], [0.5], "D", color=BLUE, markersize=7)
    ax.annotate("midpoint loss 1 > chord 1/2", xy=(0, 0.75), xytext=(-1.4, 0.25),
                arrowprops=dict(arrowstyle="->"), fontsize=10)
    ax.set_xlabel("weight w (input and target fixed at 1)")
    ax.set_ylabel("loss or line height")
    ax.set_ylim(-0.15, 2)
    ax.set_title("A ReLU loss need not be convex\nBackward value zero does not certify a minimum")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 048 into outdir and return the paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _chord(plt, outdir / "048_chord.png"),
        _upper_lower(plt, outdir / "048_upper_lower.png"),
        _scalar_factor(plt, outdir / "048_scalar_factor.png"),
        _three_trajectories(plt, outdir / "048_three_trajectories.png"),
        _rates(plt, outdir / "048_rates.png"),
        _nonconvex(plt, outdir / "048_nonconvex.png"),
        _subgradient_support(plt, outdir / "048_subgradient_support.png"),
        _subgradient_steps(plt, outdir / "048_subgradient_steps.png"),
        _subgradient_limits(plt, outdir / "048_subgradient_limits.png"),
    ]
