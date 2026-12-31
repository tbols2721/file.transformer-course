"""f049.py -- figures for prereq lesson 049 (constraints and Lagrange multipliers).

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


def _arrow(ax, start, vector, colour, label=None, offset=(0.04, 0.04), style="-", width=2.2):
    """Draw the arrow start -> start + vector and put a label near its head."""
    ax.annotate("", xy=(start[0] + vector[0], start[1] + vector[1]), xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=width, linestyle=style, mutation_scale=16),
                zorder=5)
    if label:
        ax.text(start[0] + vector[0] + offset[0], start[1] + vector[1] + offset[1], label, color=colour,
                fontsize=11, fontweight="bold", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.0))


def _line_on_contours(plt, path: Path, level: float = 1.0) -> Path:
    """Contours of x^2 + y^2, the line x + y = level, and the gradients at the solution and at one other point."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    grid = np.linspace(-0.6, 1.7, 300)
    xx, yy = np.meshgrid(grid, grid)
    half = level / 2
    levels = sorted({0.05, 0.2, round(2 * half * half, 6), 1.0, 1.6, 2.4})
    contours = ax.contour(xx, yy, xx**2 + yy**2, levels=levels, colors=GREY, linewidths=1.0)
    ax.clabel(contours, fmt="f = %.2g", fontsize=9)
    ax.plot([-0.6, 1.7], [level + 0.6, level - 1.7], color=BLUE, lw=2.6, label=f"constraint: x + y = {level:g}")
    ax.plot([0], [0], marker="x", color="black", markersize=10, mew=2, linestyle="none",
            label="unconstrained minimum (0, 0): not on the line")
    ax.plot([half], [half], marker="o", color=RED, markersize=10, linestyle="none",
            label=f"constrained minimum ({half:g}, {half:g})")
    scale = 0.3
    _arrow(ax, (half, half), (scale * 1.9, scale * 1.9), BLUE, "∇h = (1, 1), dashed", offset=(0.03, 0.03), style="--", width=3.6)
    _arrow(ax, (half, half), (scale * 2 * half, scale * 2 * half), RED, "∇f", offset=(0.05, -0.1))
    other = (0.1 * level, 0.9 * level)
    grad = (2 * other[0], 2 * other[1])
    _arrow(ax, other, (scale * grad[0], scale * grad[1]), RED, "∇f", offset=(0.04, 0.0))
    along = (grad[0] - grad[1]) / 2
    _arrow(ax, other, (scale * along, -scale * along), GREEN, "part of ∇f\nalong the line", offset=(-0.42, -0.02), style=":")
    ax.plot([other[0]], [other[1]], marker="s", color=ORANGE, markersize=9, linestyle="none",
            label=f"another feasible point ({other[0]:g}, {other[1]:g})")
    ax.set_xlim(-0.6, 1.7)
    ax.set_ylim(-0.6, 1.7)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_title("At the constrained minimum ∇f is parallel to ∇h;\nat any other point of the line, ∇f has a part along the line",
                 fontsize=12)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _tangent_direction(plt, path: Path, angle_degrees: float = 0.0) -> Path:
    """A feasible curve on the unit circle, its velocity (tangent) and the constraint gradient (normal)."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), color=BLUE, lw=2.2, label="feasible set: x² + y² = 1")
    t0 = math.radians(angle_degrees)
    a = (math.cos(t0), math.sin(t0))
    arc = np.linspace(t0 - 0.6, t0 + 0.6, 60)
    ax.plot(np.cos(arc), np.sin(arc), color=ORANGE, lw=5, alpha=0.7, label="a feasible curve c(t) through a")
    v = (-math.sin(t0), math.cos(t0))
    ax.plot([a[0] - 1.1 * v[0], a[0] + 1.1 * v[0]], [a[1] - 1.1 * v[1], a[1] + 1.1 * v[1]],
            color=GREEN, lw=1.2, linestyle=":", label="tangent line: a + (kernel of J_h(a))")
    _arrow(ax, a, (0.7 * v[0], 0.7 * v[1]), GREEN, "v = c′(0)\nJ_h(a)v = 0", offset=(0.05, 0.0))
    _arrow(ax, a, (0.35 * 2 * a[0], 0.35 * 2 * a[1]), RED, "∇h(a) = 2a", offset=(-0.2, 0.09))
    w = (a[0], a[1])
    end = (a[0] + 0.3 * w[0], a[1] + 0.3 * w[1])
    ax.plot([end[0]], [end[1]], marker="x", color="black", markersize=10, mew=2, linestyle="none",
            label="a moved along ∇h: no longer on the circle")
    ax.plot([a[0]], [a[1]], marker="o", color="black", markersize=8, linestyle="none", label="the point a")
    ax.set_xlim(-1.5, 2.0)
    ax.set_ylim(-1.5, 1.6)
    ax.set_aspect("equal")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_title("Velocities of feasible curves are perpendicular to the constraint gradient", fontsize=12)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _circle_gradients(plt, path: Path, cx: float = 3.0, cy: float = 4.0) -> Path:
    """Level lines of cx*x + cy*y, the unit circle, and the gradients at both candidates and at (1, 0)."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(7.6, 7.4))
    norm = math.hypot(cx, cy)
    grid = np.linspace(-1.9, 1.9, 300)
    xx, yy = np.meshgrid(grid, grid)
    levels = [-norm, -norm / 2, 0.0, norm / 2, norm]
    contours = ax.contour(xx, yy, cx * xx + cy * yy, levels=levels, colors=GREY, linewidths=1.0, linestyles="solid")
    ax.clabel(contours, fmt="f = %.3g", fontsize=9)
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), color=BLUE, lw=2.4, label="constraint: x² + y² = 1")
    top = (cx / norm, cy / norm)
    bottom = (-top[0], -top[1])
    s = 0.6 / norm
    ax.plot([top[0]], [top[1]], marker="^", color=RED, markersize=11, linestyle="none",
            label=f"maximum ({top[0]:.3g}, {top[1]:.3g}), f = {norm:.3g}")
    ax.plot([bottom[0]], [bottom[1]], marker="v", color=PURPLE, markersize=11, linestyle="none",
            label=f"minimum ({bottom[0]:.3g}, {bottom[1]:.3g}), f = {-norm:.3g}")
    _arrow(ax, top, (s * cx, s * cy), RED, "∇f", offset=(0.04, 0.0))
    _arrow(ax, top, (0.42 * top[0], 0.42 * top[1]), BLUE, "∇h (same direction)", offset=(-1.1, 0.02), style="--", width=3.4)
    _arrow(ax, bottom, (s * cx, s * cy), RED, "∇f", offset=(0.06, -0.06))
    _arrow(ax, bottom, (0.42 * bottom[0], 0.42 * bottom[1]), BLUE, "∇h (opposite)", offset=(-0.3, -0.16), style="--")
    other = (1.0, 0.0)
    _arrow(ax, other, (s * cx, s * cy), RED, "∇f", offset=(0.04, 0.02))
    _arrow(ax, other, (0.0, s * cy), GREEN, "part of ∇f\nalong the circle", offset=(-1.0, -0.78), style=":")
    _arrow(ax, other, (0.42, 0.0), BLUE, "∇h", offset=(0.03, -0.14), style="--")
    ax.plot([other[0]], [other[1]], marker="s", color=ORANGE, markersize=9, linestyle="none",
            label="another feasible point (1, 0)")
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.9, 1.9)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_title(f"f = {cx:g}x + {cy:g}y on the unit circle: the level line touches the circle\n"
                 "exactly where ∇f and ∇h lie on one line", fontsize=12)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _entropy(p):
    return -sum(x * math.log(x) for x in p if x > 0)


def _tilted_die(target: float, faces=(1, 2, 3, 4, 5, 6)):
    """The maximum-entropy distribution on the faces with the given mean, by bisection on x = exp(-mu)."""
    def dist(x):
        w = [x ** face for face in faces]
        z = sum(w)
        return [v / z for v in w]

    low, high = 1e-6, 1e6
    for _ in range(200):
        mid = math.sqrt(low * high)
        if sum(f * p for f, p in zip(faces, dist(mid))) < target:
            low = mid
        else:
            high = mid
    return dist(math.sqrt(low * high))


def _max_entropy(plt, path: Path, target: float = 4.5) -> Path:
    """Left: the uniform die and the maximum-entropy die with a fixed mean. Right: entropy along the feasible line."""
    import numpy as np

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 5.0))
    faces = np.arange(1, 7)
    uniform = [1 / 6] * 6
    tilted = _tilted_die(target)
    width = 0.38
    left.bar(faces - width / 2, uniform, width, color=BLUE, label=f"only Σp = 1: uniform, H = {_entropy(uniform):.3f}")
    left.bar(faces + width / 2, tilted, width, color=ORANGE, hatch="//", edgecolor="black",
             label=f"Σp = 1 and mean = {target:g}: H = {_entropy(tilted):.3f}")
    for face, p in zip(faces, tilted):
        left.text(face + width / 2, p + 0.006, f"{p:.3f}", ha="center", fontsize=9)
    left.set_xlabel("face of the die", fontsize=12)
    left.set_ylabel("probability", fontsize=12)
    left.set_title("Maximum entropy on six faces:\neach bar is a fixed multiple of the bar before it", fontsize=12)
    left.legend(fontsize=9, loc="upper left")
    left.set_ylim(0, max(max(tilted), 1 / 6) * 1.35)

    s = np.linspace(-0.139, 0.139, 300)
    h = [_entropy([4 / 7 + v, 2 / 7 - 2 * v, 1 / 7 + v]) for v in s]
    right.plot(s, h, color=BLUE, lw=2.2)
    right.plot([0], [_entropy([4 / 7, 2 / 7, 1 / 7])], marker="o", color=RED, markersize=10, linestyle="none",
               label="s = 0: p = (4/7, 2/7, 1/7), the geometric one")
    right.axvline(0, color=GREY, lw=0.8, linestyle=":")
    right.set_xlabel("s, position on the feasible line p = (4/7 + s, 2/7 − 2s, 1/7 + s)", fontsize=11)
    right.set_ylabel("entropy H(p), in nats", fontsize=12)
    right.set_title("Three outcomes 0, 1, 2 with mean 4/7:\nentropy along every feasible distribution", fontsize=12)
    right.legend(fontsize=9, loc="lower center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _kl_update(plt, path: Path, q=(0.5, 0.25, 0.25), r=(0.0, 1.0, 2.0), eps: float = math.log(2) / 4) -> Path:
    """The KL budget around q, the level lines of expected reward, and the exponential path q*exp(eta r)/Z."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    grid = np.linspace(0.001, 0.999, 500)
    p1, p2 = np.meshgrid(grid, grid)
    p3 = 1 - p1 - p2
    inside = p3 > 0.001
    safe3 = np.where(inside, p3, 1.0)
    kl = np.where(inside, p1 * np.log(p1 / q[0]) + p2 * np.log(p2 / q[1]) + safe3 * np.log(safe3 / q[2]), np.nan)
    reward = np.where(inside, r[0] * p1 + r[1] * p2 + r[2] * p3, np.nan)
    ax.plot([0, 1, 0, 0], [0, 0, 1, 0], color="black", lw=1.2)

    def tilt(eta):
        w = [qi * math.exp(eta * ri) for qi, ri in zip(q, r)]
        z = sum(w)
        return [v / z for v in w]

    def kl_of(p):
        return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))

    low, high = 0.0, 60.0
    for _ in range(100):
        mid = (low + high) / 2
        if kl_of(tilt(mid)) < eps:
            low = mid
        else:
            high = mid
    eta = (low + high) / 2
    star = tilt(eta)
    best = sum(pi * ri for pi, ri in zip(star, r))
    base = sum(qi * ri for qi, ri in zip(q, r))
    levels = sorted({round(base, 6), round((base + best) / 2, 6), round(best, 6), round(best + (best - base) / 2, 6)})
    lines = ax.contour(p1, p2, reward, levels=levels, colors=GREY, linewidths=1.0)
    ax.clabel(lines, fmt="reward %.3g", fontsize=9)
    ax.contour(p1, p2, kl, levels=[eps], colors=[BLUE], linewidths=2.4)
    ax.plot([], [], color=BLUE, lw=2.4, label=f"budget edge: KL(p‖q) = {eps:.4g}")
    etas = np.linspace(0, 3.0, 100)
    pathway = np.array([tilt(e) for e in etas])
    ax.plot(pathway[:, 0], pathway[:, 1], color=ORANGE, lw=2.0, linestyle="--",
            label="path q·exp(ηr)/Z for η from 0 to 3")
    ax.plot([q[0]], [q[1]], marker="s", color="black", markersize=9, linestyle="none",
            label=f"old distribution q = ({q[0]:g}, {q[1]:g}, {q[2]:g})")
    ax.plot([star[0]], [star[1]], marker="o", color=RED, markersize=11, linestyle="none",
            label=f"best inside the budget p* = ({star[0]:.3g}, {star[1]:.3g}, {star[2]:.3g}), η = {eta:.4g}")
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.02, 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel("p₁ (probability of outcome 1)", fontsize=12)
    ax.set_ylabel("p₂ (probability of outcome 2);   p₃ = 1 − p₁ − p₂", fontsize=12)
    ax.set_title("The best move inside a KL budget lies on the exponential path:\n"
                 "a reward level line touches the budget edge at p*", fontsize=12)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _constraint_curvature(plt, path: Path, cx: float = 3.0, cy: float = 4.0) -> Path:
    """The linear objective along the circle and along the straight tangent line through the maximum."""
    import numpy as np

    norm = math.hypot(cx, cy)
    a = np.array([cx / norm, cy / norm])
    v = np.array([-cy / norm, cx / norm])
    t = np.linspace(-1.2, 1.2, 300)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 5.0))
    theta = np.linspace(0, 2 * np.pi, 300)
    left.plot(np.cos(theta), np.sin(theta), color=BLUE, lw=2.2, label="circle (feasible)")
    line = a[:, None] + v[:, None] * t[None, :]
    left.plot(line[0], line[1], color=ORANGE, lw=2.2, linestyle="--", label="tangent line at the maximum (not feasible)")
    left.plot([a[0]], [a[1]], marker="o", color=RED, markersize=9, linestyle="none", label="maximum a")
    _arrow(left, tuple(a), tuple(0.5 * v), GREEN, "v", offset=(-0.12, 0.05))
    left.set_aspect("equal")
    left.set_xlim(-1.7, 1.9)
    left.set_ylim(-2.3, 1.9)
    left.set_xlabel("x", fontsize=12)
    left.set_ylabel("y", fontsize=12)
    left.set_title("Two paths that leave a with the same velocity v", fontsize=12)
    left.legend(fontsize=9, loc="lower left")

    on_circle = norm * np.cos(t)
    on_line = np.full_like(t, norm)
    right.plot(t, on_circle, color=BLUE, lw=2.2, label="along the circle: f = 5 cos t")
    right.plot(t, on_line, color=ORANGE, lw=2.2, linestyle="--", label="along the tangent line: f = 5 (flat)")
    right.plot(t, norm - norm / 2 * t**2, color=GREY, lw=1.4, linestyle=":", label="5 − (5/2)t², from vᵀH_Lv = −5")
    right.set_ylim(norm * math.cos(1.2) - 0.6, norm + 0.5)
    right.set_xlabel("t, distance travelled from a", fontsize=12)
    right.set_ylabel("objective f = 3x + 4y", fontsize=12)
    right.set_title("The objective has zero Hessian, yet it bends along the circle:\nthe bending comes from the constraint",
                    fontsize=12)
    right.legend(fontsize=9, loc="lower center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _boundary_minimum(plt, path: Path, centre: float = 2.0) -> Path:
    """(x - centre)^2 on the interval [0, 1]: the minimum sits at an endpoint where the slope is not zero."""
    import numpy as np

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    x = np.linspace(-0.4, 2.8, 300)
    ax.plot(x, (x - centre) ** 2, color=GREY, lw=1.4, linestyle=":", label="f(x) = (x − 2)² outside the interval")
    inside = np.linspace(0, 1, 100)
    ax.plot(inside, (inside - centre) ** 2, color=BLUE, lw=3.0, label="f on the feasible interval [0, 1]")
    ax.axvspan(0, 1, color=BLUE, alpha=0.08)
    best = min(max(centre, 0.0), 1.0)
    ax.plot([best], [(best - centre) ** 2], marker="o", color=RED, markersize=11, linestyle="none",
            label=f"constrained minimum x = {best:g}, slope f′ = {2 * (best - centre):g}")
    ax.plot([centre], [0], marker="x", color="black", markersize=10, mew=2, linestyle="none",
            label=f"unconstrained minimum x = {centre:g}: not feasible")
    slope = 2 * (best - centre)
    xs = np.array([best - 0.45, best + 0.45])
    ax.plot(xs, (best - centre) ** 2 + slope * (xs - best), color=RED, lw=1.4, linestyle="--", label="tangent line at the minimum")
    ax.annotate("", xy=(best - 0.4, 3.3), xytext=(best, 3.3), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.2))
    ax.text(best - 0.2, 3.45, "inward: d < 0,\nf rises", color=GREEN, ha="center", fontsize=10, fontweight="bold")
    ax.annotate("", xy=(best + 0.4, 3.3), xytext=(best, 3.3),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=2.2, linestyle=":"))
    ax.text(best + 0.33, 3.45, "outward:\nnot allowed", color=GREY, ha="center", fontsize=10, fontweight="bold")
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("f(x)", fontsize=12)
    ax.set_ylim(-0.4, 5.9)
    ax.set_title("A minimum at a boundary: the slope is not zero,\nbut every allowed direction goes uphill", fontsize=12)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    """Draw every figure of lesson 049 into outdir and return the paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        _line_on_contours(plt, outdir / "049_line_on_contours.png"),
        _tangent_direction(plt, outdir / "049_tangent_direction.png"),
        _circle_gradients(plt, outdir / "049_circle_gradients.png"),
        _max_entropy(plt, outdir / "049_max_entropy.png"),
        _kl_update(plt, outdir / "049_kl_update.png"),
        _constraint_curvature(plt, outdir / "049_constraint_curvature.png"),
        _boundary_minimum(plt, outdir / "049_boundary_minimum.png"),
    ]
